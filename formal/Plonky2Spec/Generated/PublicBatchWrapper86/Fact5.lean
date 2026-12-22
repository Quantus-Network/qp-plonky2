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

theorem publicBatchWrapper86_f3826 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 378 79) = a (.wire 7 55) * a (.virt 1112) := by
  have c24603 := (publicBatchWrapper86_copies768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24604 := (publicBatchWrapper86_copies768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24605 := (publicBatchWrapper86_copies768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_378_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row378 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_378_19
  simp only [← c24603, ← c24604, ← c24605] at e_378_19
  have hr := e_378_19
  linear_combination hr

theorem publicBatchWrapper86_f3827 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 379 3) = a (.wire 7 55) * a (.virt 1113) := by
  have c24606 := (publicBatchWrapper86_copies768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24607 := (publicBatchWrapper86_copies768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c24608 := (publicBatchWrapper86_copies769 a h).1
  have e_379_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row379 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_379_0
  simp only [← c24606, ← c24607, ← c24608] at e_379_0
  have hr := e_379_0
  linear_combination hr

theorem publicBatchWrapper86_f3828 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 379 7) = a (.wire 7 55) * a (.virt 1114) := by
  have c24609 := (publicBatchWrapper86_copies769 a h).2.1
  have c24610 := (publicBatchWrapper86_copies769 a h).2.2.1
  have c24611 := (publicBatchWrapper86_copies769 a h).2.2.2.1
  have e_379_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row379 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_379_1
  simp only [← c24609, ← c24610, ← c24611] at e_379_1
  have hr := e_379_1
  linear_combination hr

theorem publicBatchWrapper86_f3829 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 379 11) = a (.wire 7 55) * a (.virt 1115) := by
  have c24612 := (publicBatchWrapper86_copies769 a h).2.2.2.2.1
  have c24613 := (publicBatchWrapper86_copies769 a h).2.2.2.2.2.1
  have c24614 := (publicBatchWrapper86_copies769 a h).2.2.2.2.2.2.1
  have e_379_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row379 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_379_2
  simp only [← c24612, ← c24613, ← c24614] at e_379_2
  have hr := e_379_2
  linear_combination hr

theorem publicBatchWrapper86_f3830 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 379 15) = a (.wire 7 55) * a (.virt 1116) := by
  have c24615 := (publicBatchWrapper86_copies769 a h).2.2.2.2.2.2.2.1
  have c24616 := (publicBatchWrapper86_copies769 a h).2.2.2.2.2.2.2.2.1
  have c24617 := (publicBatchWrapper86_copies769 a h).2.2.2.2.2.2.2.2.2.1
  have e_379_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row379 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_379_3
  simp only [← c24615, ← c24616, ← c24617] at e_379_3
  have hr := e_379_3
  linear_combination hr

theorem publicBatchWrapper86_f3831 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 379 19) = a (.wire 7 55) * a (.virt 1117) := by
  have c24618 := (publicBatchWrapper86_copies769 a h).2.2.2.2.2.2.2.2.2.2.1
  have c24619 := (publicBatchWrapper86_copies769 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c24620 := (publicBatchWrapper86_copies769 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_379_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row379 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_379_4
  simp only [← c24618, ← c24619, ← c24620] at e_379_4
  have hr := e_379_4
  linear_combination hr

theorem publicBatchWrapper86_f3832 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 379 23) = a (.wire 7 55) * a (.virt 1118) := by
  have c24621 := (publicBatchWrapper86_copies769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24622 := (publicBatchWrapper86_copies769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24623 := (publicBatchWrapper86_copies769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_379_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row379 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_379_5
  simp only [← c24621, ← c24622, ← c24623] at e_379_5
  have hr := e_379_5
  linear_combination hr

theorem publicBatchWrapper86_f3833 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 379 27) = a (.wire 7 55) * a (.virt 1119) := by
  have c24624 := (publicBatchWrapper86_copies769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24625 := (publicBatchWrapper86_copies769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24626 := (publicBatchWrapper86_copies769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_379_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row379 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_379_6
  simp only [← c24624, ← c24625, ← c24626] at e_379_6
  have hr := e_379_6
  linear_combination hr

theorem publicBatchWrapper86_f3834 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 379 31) = a (.wire 7 55) * a (.virt 1120) := by
  have c24627 := (publicBatchWrapper86_copies769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24628 := (publicBatchWrapper86_copies769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24629 := (publicBatchWrapper86_copies769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_379_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row379 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_379_7
  simp only [← c24627, ← c24628, ← c24629] at e_379_7
  have hr := e_379_7
  linear_combination hr

theorem publicBatchWrapper86_f3835 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 379 35) = a (.wire 7 55) * a (.virt 1121) := by
  have c24630 := (publicBatchWrapper86_copies769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24631 := (publicBatchWrapper86_copies769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24632 := (publicBatchWrapper86_copies769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_379_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row379 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_379_8
  simp only [← c24630, ← c24631, ← c24632] at e_379_8
  have hr := e_379_8
  linear_combination hr

theorem publicBatchWrapper86_f3836 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 379 39) = a (.wire 7 55) * a (.virt 1122) := by
  have c24633 := (publicBatchWrapper86_copies769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24634 := (publicBatchWrapper86_copies769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24635 := (publicBatchWrapper86_copies769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_379_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row379 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_379_9
  simp only [← c24633, ← c24634, ← c24635] at e_379_9
  have hr := e_379_9
  linear_combination hr

theorem publicBatchWrapper86_f3837 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 379 43) = a (.wire 7 55) * a (.virt 1123) := by
  have c24636 := (publicBatchWrapper86_copies769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24637 := (publicBatchWrapper86_copies769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24638 := (publicBatchWrapper86_copies769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_379_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row379 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_379_10
  simp only [← c24636, ← c24637, ← c24638] at e_379_10
  have hr := e_379_10
  linear_combination hr

theorem publicBatchWrapper86_f3838 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 379 47) = a (.wire 7 55) * a (.virt 1124) := by
  have c24639 := (publicBatchWrapper86_copies769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c24640 := (publicBatchWrapper86_copies770 a h).1
  have c24641 := (publicBatchWrapper86_copies770 a h).2.1
  have e_379_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row379 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_379_11
  simp only [← c24639, ← c24640, ← c24641] at e_379_11
  have hr := e_379_11
  linear_combination hr

theorem publicBatchWrapper86_f3839 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 379 51) = a (.wire 7 55) * a (.virt 1125) := by
  have c24642 := (publicBatchWrapper86_copies770 a h).2.2.1
  have c24643 := (publicBatchWrapper86_copies770 a h).2.2.2.1
  have c24644 := (publicBatchWrapper86_copies770 a h).2.2.2.2.1
  have e_379_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row379 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_379_12
  simp only [← c24642, ← c24643, ← c24644] at e_379_12
  have hr := e_379_12
  linear_combination hr

theorem publicBatchWrapper86_f3840 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 379 55) = a (.wire 7 55) * a (.virt 1126) := by
  have c24645 := (publicBatchWrapper86_copies770 a h).2.2.2.2.2.1
  have c24646 := (publicBatchWrapper86_copies770 a h).2.2.2.2.2.2.1
  have c24647 := (publicBatchWrapper86_copies770 a h).2.2.2.2.2.2.2.1
  have e_379_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row379 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_379_13
  simp only [← c24645, ← c24646, ← c24647] at e_379_13
  have hr := e_379_13
  linear_combination hr

theorem publicBatchWrapper86_f3841 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 379 59) = a (.wire 7 55) * a (.virt 1127) := by
  have c24648 := (publicBatchWrapper86_copies770 a h).2.2.2.2.2.2.2.2.1
  have c24649 := (publicBatchWrapper86_copies770 a h).2.2.2.2.2.2.2.2.2.1
  have c24650 := (publicBatchWrapper86_copies770 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_379_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row379 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_379_14
  simp only [← c24648, ← c24649, ← c24650] at e_379_14
  have hr := e_379_14
  linear_combination hr

theorem publicBatchWrapper86_f3842 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 379 63) = a (.wire 7 55) * a (.virt 1128) := by
  have c24651 := (publicBatchWrapper86_copies770 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c24652 := (publicBatchWrapper86_copies770 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24653 := (publicBatchWrapper86_copies770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_379_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row379 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_379_15
  simp only [← c24651, ← c24652, ← c24653] at e_379_15
  have hr := e_379_15
  linear_combination hr

theorem publicBatchWrapper86_f3843 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 379 67) = a (.wire 7 55) * a (.virt 1129) := by
  have c24654 := (publicBatchWrapper86_copies770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24655 := (publicBatchWrapper86_copies770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24656 := (publicBatchWrapper86_copies770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_379_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row379 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_379_16
  simp only [← c24654, ← c24655, ← c24656] at e_379_16
  have hr := e_379_16
  linear_combination hr

theorem publicBatchWrapper86_f3844 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 379 71) = a (.wire 7 55) * a (.virt 1130) := by
  have c24657 := (publicBatchWrapper86_copies770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24658 := (publicBatchWrapper86_copies770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24659 := (publicBatchWrapper86_copies770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_379_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row379 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_379_17
  simp only [← c24657, ← c24658, ← c24659] at e_379_17
  have hr := e_379_17
  linear_combination hr

theorem publicBatchWrapper86_f3845 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 379 75) = a (.wire 7 55) * a (.virt 1131) := by
  have c24660 := (publicBatchWrapper86_copies770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24661 := (publicBatchWrapper86_copies770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24662 := (publicBatchWrapper86_copies770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_379_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row379 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_379_18
  simp only [← c24660, ← c24661, ← c24662] at e_379_18
  have hr := e_379_18
  linear_combination hr

theorem publicBatchWrapper86_f3846 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 379 79) = a (.wire 7 55) * a (.virt 1132) := by
  have c24663 := (publicBatchWrapper86_copies770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24664 := (publicBatchWrapper86_copies770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24665 := (publicBatchWrapper86_copies770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_379_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row379 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_379_19
  simp only [← c24663, ← c24664, ← c24665] at e_379_19
  have hr := e_379_19
  linear_combination hr

theorem publicBatchWrapper86_f3847 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 380 3) = a (.wire 7 55) * a (.virt 1133) := by
  have c24666 := (publicBatchWrapper86_copies770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24667 := (publicBatchWrapper86_copies770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24668 := (publicBatchWrapper86_copies770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_380_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row380 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_380_0
  simp only [← c24666, ← c24667, ← c24668] at e_380_0
  have hr := e_380_0
  linear_combination hr

theorem publicBatchWrapper86_f3848 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 380 7) = a (.wire 7 55) * a (.virt 1134) := by
  have c24669 := (publicBatchWrapper86_copies770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24670 := (publicBatchWrapper86_copies770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24671 := (publicBatchWrapper86_copies770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_380_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row380 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_380_1
  simp only [← c24669, ← c24670, ← c24671] at e_380_1
  have hr := e_380_1
  linear_combination hr

theorem publicBatchWrapper86_f3849 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 380 11) = a (.wire 7 55) * a (.virt 1135) := by
  have c24672 := (publicBatchWrapper86_copies771 a h).1
  have c24673 := (publicBatchWrapper86_copies771 a h).2.1
  have c24674 := (publicBatchWrapper86_copies771 a h).2.2.1
  have e_380_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row380 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_380_2
  simp only [← c24672, ← c24673, ← c24674] at e_380_2
  have hr := e_380_2
  linear_combination hr

theorem publicBatchWrapper86_f3850 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 380 15) = a (.wire 7 55) * a (.virt 1136) := by
  have c24675 := (publicBatchWrapper86_copies771 a h).2.2.2.1
  have c24676 := (publicBatchWrapper86_copies771 a h).2.2.2.2.1
  have c24677 := (publicBatchWrapper86_copies771 a h).2.2.2.2.2.1
  have e_380_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row380 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_380_3
  simp only [← c24675, ← c24676, ← c24677] at e_380_3
  have hr := e_380_3
  linear_combination hr

theorem publicBatchWrapper86_f3851 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 380 19) = a (.wire 7 55) * a (.virt 1137) := by
  have c24678 := (publicBatchWrapper86_copies771 a h).2.2.2.2.2.2.1
  have c24679 := (publicBatchWrapper86_copies771 a h).2.2.2.2.2.2.2.1
  have c24680 := (publicBatchWrapper86_copies771 a h).2.2.2.2.2.2.2.2.1
  have e_380_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row380 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_380_4
  simp only [← c24678, ← c24679, ← c24680] at e_380_4
  have hr := e_380_4
  linear_combination hr

theorem publicBatchWrapper86_f3852 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 380 23) = a (.wire 7 55) * a (.virt 1138) := by
  have c24681 := (publicBatchWrapper86_copies771 a h).2.2.2.2.2.2.2.2.2.1
  have c24682 := (publicBatchWrapper86_copies771 a h).2.2.2.2.2.2.2.2.2.2.1
  have c24683 := (publicBatchWrapper86_copies771 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_380_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row380 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_380_5
  simp only [← c24681, ← c24682, ← c24683] at e_380_5
  have hr := e_380_5
  linear_combination hr

theorem publicBatchWrapper86_f3853 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 380 27) = a (.wire 7 55) * a (.virt 1139) := by
  have c24684 := (publicBatchWrapper86_copies771 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24685 := (publicBatchWrapper86_copies771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24686 := (publicBatchWrapper86_copies771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_380_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row380 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_380_6
  simp only [← c24684, ← c24685, ← c24686] at e_380_6
  have hr := e_380_6
  linear_combination hr

theorem publicBatchWrapper86_f3854 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 380 31) = a (.wire 7 55) * a (.virt 1140) := by
  have c24687 := (publicBatchWrapper86_copies771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24688 := (publicBatchWrapper86_copies771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24689 := (publicBatchWrapper86_copies771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_380_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row380 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_380_7
  simp only [← c24687, ← c24688, ← c24689] at e_380_7
  have hr := e_380_7
  linear_combination hr

theorem publicBatchWrapper86_f3855 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 380 35) = a (.wire 7 55) * a (.virt 1141) := by
  have c24690 := (publicBatchWrapper86_copies771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24691 := (publicBatchWrapper86_copies771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24692 := (publicBatchWrapper86_copies771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_380_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row380 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_380_8
  simp only [← c24690, ← c24691, ← c24692] at e_380_8
  have hr := e_380_8
  linear_combination hr

theorem publicBatchWrapper86_f3856 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 380 39) = a (.wire 7 55) * a (.virt 1142) := by
  have c24693 := (publicBatchWrapper86_copies771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24694 := (publicBatchWrapper86_copies771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24695 := (publicBatchWrapper86_copies771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_380_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row380 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_380_9
  simp only [← c24693, ← c24694, ← c24695] at e_380_9
  have hr := e_380_9
  linear_combination hr

theorem publicBatchWrapper86_f3857 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 380 43) = a (.wire 7 55) * a (.virt 1143) := by
  have c24696 := (publicBatchWrapper86_copies771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24697 := (publicBatchWrapper86_copies771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24698 := (publicBatchWrapper86_copies771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_380_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row380 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_380_10
  simp only [← c24696, ← c24697, ← c24698] at e_380_10
  have hr := e_380_10
  linear_combination hr

theorem publicBatchWrapper86_f3858 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 380 47) = a (.wire 7 55) * a (.virt 1144) := by
  have c24699 := (publicBatchWrapper86_copies771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24700 := (publicBatchWrapper86_copies771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24701 := (publicBatchWrapper86_copies771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_380_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row380 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_380_11
  simp only [← c24699, ← c24700, ← c24701] at e_380_11
  have hr := e_380_11
  linear_combination hr

theorem publicBatchWrapper86_f3859 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 380 51) = a (.wire 7 55) * a (.virt 1145) := by
  have c24702 := (publicBatchWrapper86_copies771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24703 := (publicBatchWrapper86_copies771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c24704 := (publicBatchWrapper86_copies772 a h).1
  have e_380_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row380 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_380_12
  simp only [← c24702, ← c24703, ← c24704] at e_380_12
  have hr := e_380_12
  linear_combination hr

theorem publicBatchWrapper86_f3860 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 380 55) = a (.wire 7 55) * a (.virt 1146) := by
  have c24705 := (publicBatchWrapper86_copies772 a h).2.1
  have c24706 := (publicBatchWrapper86_copies772 a h).2.2.1
  have c24707 := (publicBatchWrapper86_copies772 a h).2.2.2.1
  have e_380_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row380 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_380_13
  simp only [← c24705, ← c24706, ← c24707] at e_380_13
  have hr := e_380_13
  linear_combination hr

theorem publicBatchWrapper86_f3861 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 380 59) = a (.wire 7 55) * a (.virt 1147) := by
  have c24708 := (publicBatchWrapper86_copies772 a h).2.2.2.2.1
  have c24709 := (publicBatchWrapper86_copies772 a h).2.2.2.2.2.1
  have c24710 := (publicBatchWrapper86_copies772 a h).2.2.2.2.2.2.1
  have e_380_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row380 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_380_14
  simp only [← c24708, ← c24709, ← c24710] at e_380_14
  have hr := e_380_14
  linear_combination hr

theorem publicBatchWrapper86_f3862 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 380 63) = a (.wire 7 55) * a (.virt 1148) := by
  have c24711 := (publicBatchWrapper86_copies772 a h).2.2.2.2.2.2.2.1
  have c24712 := (publicBatchWrapper86_copies772 a h).2.2.2.2.2.2.2.2.1
  have c24713 := (publicBatchWrapper86_copies772 a h).2.2.2.2.2.2.2.2.2.1
  have e_380_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row380 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_380_15
  simp only [← c24711, ← c24712, ← c24713] at e_380_15
  have hr := e_380_15
  linear_combination hr

theorem publicBatchWrapper86_f3863 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 380 67) = a (.wire 7 55) * a (.virt 1149) := by
  have c24714 := (publicBatchWrapper86_copies772 a h).2.2.2.2.2.2.2.2.2.2.1
  have c24715 := (publicBatchWrapper86_copies772 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c24716 := (publicBatchWrapper86_copies772 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_380_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row380 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_380_16
  simp only [← c24714, ← c24715, ← c24716] at e_380_16
  have hr := e_380_16
  linear_combination hr

theorem publicBatchWrapper86_f3864 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 380 71) = a (.wire 7 55) * a (.virt 1150) := by
  have c24717 := (publicBatchWrapper86_copies772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24718 := (publicBatchWrapper86_copies772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24719 := (publicBatchWrapper86_copies772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_380_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row380 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_380_17
  simp only [← c24717, ← c24718, ← c24719] at e_380_17
  have hr := e_380_17
  linear_combination hr

theorem publicBatchWrapper86_f3865 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 380 75) = a (.wire 7 55) * a (.virt 1151) := by
  have c24720 := (publicBatchWrapper86_copies772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24721 := (publicBatchWrapper86_copies772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24722 := (publicBatchWrapper86_copies772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_380_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row380 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_380_18
  simp only [← c24720, ← c24721, ← c24722] at e_380_18
  have hr := e_380_18
  linear_combination hr

theorem publicBatchWrapper86_f3866 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 380 79) = a (.wire 7 55) * a (.virt 1152) := by
  have c24723 := (publicBatchWrapper86_copies772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24724 := (publicBatchWrapper86_copies772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24725 := (publicBatchWrapper86_copies772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_380_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row380 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_380_19
  simp only [← c24723, ← c24724, ← c24725] at e_380_19
  have hr := e_380_19
  linear_combination hr

theorem publicBatchWrapper86_f3867 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 381 3) = a (.wire 7 55) * a (.virt 1153) := by
  have c24726 := (publicBatchWrapper86_copies772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24727 := (publicBatchWrapper86_copies772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24728 := (publicBatchWrapper86_copies772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_381_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row381 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_381_0
  simp only [← c24726, ← c24727, ← c24728] at e_381_0
  have hr := e_381_0
  linear_combination hr

theorem publicBatchWrapper86_f3868 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 381 7) = a (.wire 7 55) * a (.virt 1154) := by
  have c24729 := (publicBatchWrapper86_copies772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24730 := (publicBatchWrapper86_copies772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24731 := (publicBatchWrapper86_copies772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_381_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row381 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_381_1
  simp only [← c24729, ← c24730, ← c24731] at e_381_1
  have hr := e_381_1
  linear_combination hr

theorem publicBatchWrapper86_f3869 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 381 11) = a (.wire 7 55) * a (.virt 1155) := by
  have c24732 := (publicBatchWrapper86_copies772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24733 := (publicBatchWrapper86_copies772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24734 := (publicBatchWrapper86_copies772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_381_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row381 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_381_2
  simp only [← c24732, ← c24733, ← c24734] at e_381_2
  have hr := e_381_2
  linear_combination hr

theorem publicBatchWrapper86_f3870 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 381 15) = a (.wire 7 55) * a (.virt 1156) := by
  have c24735 := (publicBatchWrapper86_copies772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c24736 := (publicBatchWrapper86_copies773 a h).1
  have c24737 := (publicBatchWrapper86_copies773 a h).2.1
  have e_381_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row381 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_381_3
  simp only [← c24735, ← c24736, ← c24737] at e_381_3
  have hr := e_381_3
  linear_combination hr

theorem publicBatchWrapper86_f3871 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 381 19) = a (.wire 7 55) * a (.virt 1157) := by
  have c24738 := (publicBatchWrapper86_copies773 a h).2.2.1
  have c24739 := (publicBatchWrapper86_copies773 a h).2.2.2.1
  have c24740 := (publicBatchWrapper86_copies773 a h).2.2.2.2.1
  have e_381_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row381 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_381_4
  simp only [← c24738, ← c24739, ← c24740] at e_381_4
  have hr := e_381_4
  linear_combination hr

theorem publicBatchWrapper86_f3872 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 381 23) = a (.wire 7 55) * a (.virt 1158) := by
  have c24741 := (publicBatchWrapper86_copies773 a h).2.2.2.2.2.1
  have c24742 := (publicBatchWrapper86_copies773 a h).2.2.2.2.2.2.1
  have c24743 := (publicBatchWrapper86_copies773 a h).2.2.2.2.2.2.2.1
  have e_381_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row381 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_381_5
  simp only [← c24741, ← c24742, ← c24743] at e_381_5
  have hr := e_381_5
  linear_combination hr

theorem publicBatchWrapper86_f3873 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 381 27) = a (.wire 7 55) * a (.virt 1159) := by
  have c24744 := (publicBatchWrapper86_copies773 a h).2.2.2.2.2.2.2.2.1
  have c24745 := (publicBatchWrapper86_copies773 a h).2.2.2.2.2.2.2.2.2.1
  have c24746 := (publicBatchWrapper86_copies773 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_381_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row381 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_381_6
  simp only [← c24744, ← c24745, ← c24746] at e_381_6
  have hr := e_381_6
  linear_combination hr

theorem publicBatchWrapper86_f3874 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 381 31) = a (.wire 7 55) * a (.virt 1160) := by
  have c24747 := (publicBatchWrapper86_copies773 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c24748 := (publicBatchWrapper86_copies773 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24749 := (publicBatchWrapper86_copies773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_381_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row381 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_381_7
  simp only [← c24747, ← c24748, ← c24749] at e_381_7
  have hr := e_381_7
  linear_combination hr

theorem publicBatchWrapper86_f3875 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 381 35) = a (.wire 7 55) * a (.virt 1161) := by
  have c24750 := (publicBatchWrapper86_copies773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24751 := (publicBatchWrapper86_copies773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24752 := (publicBatchWrapper86_copies773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_381_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row381 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_381_8
  simp only [← c24750, ← c24751, ← c24752] at e_381_8
  have hr := e_381_8
  linear_combination hr

theorem publicBatchWrapper86_f3876 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 381 39) = a (.wire 7 55) * a (.virt 1162) := by
  have c24753 := (publicBatchWrapper86_copies773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24754 := (publicBatchWrapper86_copies773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24755 := (publicBatchWrapper86_copies773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_381_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row381 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_381_9
  simp only [← c24753, ← c24754, ← c24755] at e_381_9
  have hr := e_381_9
  linear_combination hr

theorem publicBatchWrapper86_f3877 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 381 43) = a (.wire 7 55) * a (.virt 1163) := by
  have c24756 := (publicBatchWrapper86_copies773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24757 := (publicBatchWrapper86_copies773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24758 := (publicBatchWrapper86_copies773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_381_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row381 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_381_10
  simp only [← c24756, ← c24757, ← c24758] at e_381_10
  have hr := e_381_10
  linear_combination hr

theorem publicBatchWrapper86_f3878 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 381 47) = a (.wire 7 55) * a (.virt 1164) := by
  have c24759 := (publicBatchWrapper86_copies773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24760 := (publicBatchWrapper86_copies773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24761 := (publicBatchWrapper86_copies773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_381_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row381 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_381_11
  simp only [← c24759, ← c24760, ← c24761] at e_381_11
  have hr := e_381_11
  linear_combination hr

theorem publicBatchWrapper86_f3879 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 381 51) = a (.wire 7 55) * a (.virt 1165) := by
  have c24762 := (publicBatchWrapper86_copies773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24763 := (publicBatchWrapper86_copies773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24764 := (publicBatchWrapper86_copies773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_381_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row381 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_381_12
  simp only [← c24762, ← c24763, ← c24764] at e_381_12
  have hr := e_381_12
  linear_combination hr

theorem publicBatchWrapper86_f3880 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 381 55) = a (.wire 7 55) * a (.virt 1166) := by
  have c24765 := (publicBatchWrapper86_copies773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24766 := (publicBatchWrapper86_copies773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24767 := (publicBatchWrapper86_copies773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_381_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row381 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_381_13
  simp only [← c24765, ← c24766, ← c24767] at e_381_13
  have hr := e_381_13
  linear_combination hr

theorem publicBatchWrapper86_f3881 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 381 59) = a (.wire 7 55) * a (.virt 1167) := by
  have c24768 := (publicBatchWrapper86_copies774 a h).1
  have c24769 := (publicBatchWrapper86_copies774 a h).2.1
  have c24770 := (publicBatchWrapper86_copies774 a h).2.2.1
  have e_381_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row381 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_381_14
  simp only [← c24768, ← c24769, ← c24770] at e_381_14
  have hr := e_381_14
  linear_combination hr

theorem publicBatchWrapper86_f3882 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 381 63) = a (.wire 7 55) * a (.virt 1168) := by
  have c24771 := (publicBatchWrapper86_copies774 a h).2.2.2.1
  have c24772 := (publicBatchWrapper86_copies774 a h).2.2.2.2.1
  have c24773 := (publicBatchWrapper86_copies774 a h).2.2.2.2.2.1
  have e_381_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row381 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_381_15
  simp only [← c24771, ← c24772, ← c24773] at e_381_15
  have hr := e_381_15
  linear_combination hr

theorem publicBatchWrapper86_f3883 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 381 67) = a (.wire 7 55) * a (.virt 1169) := by
  have c24774 := (publicBatchWrapper86_copies774 a h).2.2.2.2.2.2.1
  have c24775 := (publicBatchWrapper86_copies774 a h).2.2.2.2.2.2.2.1
  have c24776 := (publicBatchWrapper86_copies774 a h).2.2.2.2.2.2.2.2.1
  have e_381_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row381 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_381_16
  simp only [← c24774, ← c24775, ← c24776] at e_381_16
  have hr := e_381_16
  linear_combination hr

theorem publicBatchWrapper86_f3884 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 381 71) = a (.wire 9 11) * a (.virt 1210) := by
  have c24777 := (publicBatchWrapper86_copies774 a h).2.2.2.2.2.2.2.2.2.1
  have c24778 := (publicBatchWrapper86_copies774 a h).2.2.2.2.2.2.2.2.2.2.1
  have c24779 := (publicBatchWrapper86_copies774 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_381_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row381 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_381_17
  simp only [← c24777, ← c24778, ← c24779] at e_381_17
  have hr := e_381_17
  linear_combination hr

theorem publicBatchWrapper86_f3885 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 381 75) = a (.wire 9 11) * a (.virt 1211) := by
  have c24780 := (publicBatchWrapper86_copies774 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24781 := (publicBatchWrapper86_copies774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24782 := (publicBatchWrapper86_copies774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_381_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row381 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_381_18
  simp only [← c24780, ← c24781, ← c24782] at e_381_18
  have hr := e_381_18
  linear_combination hr

theorem publicBatchWrapper86_f3886 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 381 79) = a (.wire 9 11) * a (.virt 1212) := by
  have c24783 := (publicBatchWrapper86_copies774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24784 := (publicBatchWrapper86_copies774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24785 := (publicBatchWrapper86_copies774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_381_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row381 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_381_19
  simp only [← c24783, ← c24784, ← c24785] at e_381_19
  have hr := e_381_19
  linear_combination hr

theorem publicBatchWrapper86_f3887 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 382 3) = a (.wire 9 11) * a (.virt 1213) := by
  have c24786 := (publicBatchWrapper86_copies774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24787 := (publicBatchWrapper86_copies774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24788 := (publicBatchWrapper86_copies774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_382_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row382 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_382_0
  simp only [← c24786, ← c24787, ← c24788] at e_382_0
  have hr := e_382_0
  linear_combination hr

theorem publicBatchWrapper86_f3888 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 382 7) = a (.wire 9 11) * a (.virt 1214) := by
  have c24789 := (publicBatchWrapper86_copies774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24790 := (publicBatchWrapper86_copies774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24791 := (publicBatchWrapper86_copies774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_382_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row382 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_382_1
  simp only [← c24789, ← c24790, ← c24791] at e_382_1
  have hr := e_382_1
  linear_combination hr

theorem publicBatchWrapper86_f3889 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 382 11) = a (.wire 9 11) * a (.virt 1215) := by
  have c24792 := (publicBatchWrapper86_copies774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24793 := (publicBatchWrapper86_copies774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24794 := (publicBatchWrapper86_copies774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_382_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row382 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_382_2
  simp only [← c24792, ← c24793, ← c24794] at e_382_2
  have hr := e_382_2
  linear_combination hr

theorem publicBatchWrapper86_f3890 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 382 15) = a (.wire 9 11) * a (.virt 1216) := by
  have c24795 := (publicBatchWrapper86_copies774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24796 := (publicBatchWrapper86_copies774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24797 := (publicBatchWrapper86_copies774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_382_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row382 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_382_3
  simp only [← c24795, ← c24796, ← c24797] at e_382_3
  have hr := e_382_3
  linear_combination hr

theorem publicBatchWrapper86_f3891 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 382 19) = a (.wire 9 11) * a (.virt 1217) := by
  have c24798 := (publicBatchWrapper86_copies774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24799 := (publicBatchWrapper86_copies774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c24800 := (publicBatchWrapper86_copies775 a h).1
  have e_382_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row382 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_382_4
  simp only [← c24798, ← c24799, ← c24800] at e_382_4
  have hr := e_382_4
  linear_combination hr

theorem publicBatchWrapper86_f3892 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 382 23) = a (.wire 9 11) * a (.virt 1218) := by
  have c24801 := (publicBatchWrapper86_copies775 a h).2.1
  have c24802 := (publicBatchWrapper86_copies775 a h).2.2.1
  have c24803 := (publicBatchWrapper86_copies775 a h).2.2.2.1
  have e_382_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row382 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_382_5
  simp only [← c24801, ← c24802, ← c24803] at e_382_5
  have hr := e_382_5
  linear_combination hr

theorem publicBatchWrapper86_f3893 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 382 27) = a (.wire 9 11) * a (.virt 1219) := by
  have c24804 := (publicBatchWrapper86_copies775 a h).2.2.2.2.1
  have c24805 := (publicBatchWrapper86_copies775 a h).2.2.2.2.2.1
  have c24806 := (publicBatchWrapper86_copies775 a h).2.2.2.2.2.2.1
  have e_382_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row382 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_382_6
  simp only [← c24804, ← c24805, ← c24806] at e_382_6
  have hr := e_382_6
  linear_combination hr

theorem publicBatchWrapper86_f3894 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 382 31) = a (.wire 9 11) * a (.virt 1220) := by
  have c24807 := (publicBatchWrapper86_copies775 a h).2.2.2.2.2.2.2.1
  have c24808 := (publicBatchWrapper86_copies775 a h).2.2.2.2.2.2.2.2.1
  have c24809 := (publicBatchWrapper86_copies775 a h).2.2.2.2.2.2.2.2.2.1
  have e_382_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row382 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_382_7
  simp only [← c24807, ← c24808, ← c24809] at e_382_7
  have hr := e_382_7
  linear_combination hr

theorem publicBatchWrapper86_f3895 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 382 35) = a (.wire 9 11) * a (.virt 1221) := by
  have c24810 := (publicBatchWrapper86_copies775 a h).2.2.2.2.2.2.2.2.2.2.1
  have c24811 := (publicBatchWrapper86_copies775 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c24812 := (publicBatchWrapper86_copies775 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_382_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row382 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_382_8
  simp only [← c24810, ← c24811, ← c24812] at e_382_8
  have hr := e_382_8
  linear_combination hr

theorem publicBatchWrapper86_f3896 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 382 39) = a (.wire 9 11) * a (.virt 1222) := by
  have c24813 := (publicBatchWrapper86_copies775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24814 := (publicBatchWrapper86_copies775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24815 := (publicBatchWrapper86_copies775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_382_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row382 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_382_9
  simp only [← c24813, ← c24814, ← c24815] at e_382_9
  have hr := e_382_9
  linear_combination hr

theorem publicBatchWrapper86_f3897 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 382 43) = a (.wire 9 11) * a (.virt 1223) := by
  have c24816 := (publicBatchWrapper86_copies775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24817 := (publicBatchWrapper86_copies775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24818 := (publicBatchWrapper86_copies775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_382_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row382 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_382_10
  simp only [← c24816, ← c24817, ← c24818] at e_382_10
  have hr := e_382_10
  linear_combination hr

theorem publicBatchWrapper86_f3898 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 382 47) = a (.wire 9 11) * a (.virt 1224) := by
  have c24819 := (publicBatchWrapper86_copies775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24820 := (publicBatchWrapper86_copies775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24821 := (publicBatchWrapper86_copies775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_382_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row382 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_382_11
  simp only [← c24819, ← c24820, ← c24821] at e_382_11
  have hr := e_382_11
  linear_combination hr

theorem publicBatchWrapper86_f3899 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 382 51) = a (.wire 9 11) * a (.virt 1225) := by
  have c24822 := (publicBatchWrapper86_copies775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24823 := (publicBatchWrapper86_copies775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24824 := (publicBatchWrapper86_copies775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_382_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row382 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_382_12
  simp only [← c24822, ← c24823, ← c24824] at e_382_12
  have hr := e_382_12
  linear_combination hr

theorem publicBatchWrapper86_f3900 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 382 55) = a (.wire 9 11) * a (.virt 1226) := by
  have c24825 := (publicBatchWrapper86_copies775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24826 := (publicBatchWrapper86_copies775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24827 := (publicBatchWrapper86_copies775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_382_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row382 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_382_13
  simp only [← c24825, ← c24826, ← c24827] at e_382_13
  have hr := e_382_13
  linear_combination hr

theorem publicBatchWrapper86_f3901 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 382 59) = a (.wire 9 11) * a (.virt 1227) := by
  have c24828 := (publicBatchWrapper86_copies775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24829 := (publicBatchWrapper86_copies775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24830 := (publicBatchWrapper86_copies775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_382_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row382 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_382_14
  simp only [← c24828, ← c24829, ← c24830] at e_382_14
  have hr := e_382_14
  linear_combination hr

theorem publicBatchWrapper86_f3902 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 382 63) = a (.wire 9 11) * a (.virt 1228) := by
  have c24831 := (publicBatchWrapper86_copies775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c24832 := (publicBatchWrapper86_copies776 a h).1
  have c24833 := (publicBatchWrapper86_copies776 a h).2.1
  have e_382_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row382 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_382_15
  simp only [← c24831, ← c24832, ← c24833] at e_382_15
  have hr := e_382_15
  linear_combination hr

theorem publicBatchWrapper86_f3903 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 382 67) = a (.wire 9 11) * a (.virt 1229) := by
  have c24834 := (publicBatchWrapper86_copies776 a h).2.2.1
  have c24835 := (publicBatchWrapper86_copies776 a h).2.2.2.1
  have c24836 := (publicBatchWrapper86_copies776 a h).2.2.2.2.1
  have e_382_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row382 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_382_16
  simp only [← c24834, ← c24835, ← c24836] at e_382_16
  have hr := e_382_16
  linear_combination hr

theorem publicBatchWrapper86_f3904 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 382 71) = a (.wire 9 11) * a (.virt 1230) := by
  have c24837 := (publicBatchWrapper86_copies776 a h).2.2.2.2.2.1
  have c24838 := (publicBatchWrapper86_copies776 a h).2.2.2.2.2.2.1
  have c24839 := (publicBatchWrapper86_copies776 a h).2.2.2.2.2.2.2.1
  have e_382_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row382 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_382_17
  simp only [← c24837, ← c24838, ← c24839] at e_382_17
  have hr := e_382_17
  linear_combination hr

theorem publicBatchWrapper86_f3905 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 382 75) = a (.wire 9 11) * a (.virt 1231) := by
  have c24840 := (publicBatchWrapper86_copies776 a h).2.2.2.2.2.2.2.2.1
  have c24841 := (publicBatchWrapper86_copies776 a h).2.2.2.2.2.2.2.2.2.1
  have c24842 := (publicBatchWrapper86_copies776 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_382_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row382 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_382_18
  simp only [← c24840, ← c24841, ← c24842] at e_382_18
  have hr := e_382_18
  linear_combination hr

theorem publicBatchWrapper86_f3906 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 382 79) = a (.wire 9 11) * a (.virt 1232) := by
  have c24843 := (publicBatchWrapper86_copies776 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c24844 := (publicBatchWrapper86_copies776 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24845 := (publicBatchWrapper86_copies776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_382_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row382 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_382_19
  simp only [← c24843, ← c24844, ← c24845] at e_382_19
  have hr := e_382_19
  linear_combination hr

theorem publicBatchWrapper86_f3907 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 383 3) = a (.wire 9 11) * a (.virt 1233) := by
  have c24846 := (publicBatchWrapper86_copies776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24847 := (publicBatchWrapper86_copies776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24848 := (publicBatchWrapper86_copies776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_383_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row383 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_383_0
  simp only [← c24846, ← c24847, ← c24848] at e_383_0
  have hr := e_383_0
  linear_combination hr

theorem publicBatchWrapper86_f3908 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 383 7) = a (.wire 9 11) * a (.virt 1234) := by
  have c24849 := (publicBatchWrapper86_copies776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24850 := (publicBatchWrapper86_copies776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24851 := (publicBatchWrapper86_copies776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_383_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row383 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_383_1
  simp only [← c24849, ← c24850, ← c24851] at e_383_1
  have hr := e_383_1
  linear_combination hr

theorem publicBatchWrapper86_f3909 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 383 11) = a (.wire 9 11) * a (.virt 1235) := by
  have c24852 := (publicBatchWrapper86_copies776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24853 := (publicBatchWrapper86_copies776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24854 := (publicBatchWrapper86_copies776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_383_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row383 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_383_2
  simp only [← c24852, ← c24853, ← c24854] at e_383_2
  have hr := e_383_2
  linear_combination hr

theorem publicBatchWrapper86_f3910 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 383 15) = a (.wire 9 11) * a (.virt 1236) := by
  have c24855 := (publicBatchWrapper86_copies776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24856 := (publicBatchWrapper86_copies776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24857 := (publicBatchWrapper86_copies776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_383_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row383 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_383_3
  simp only [← c24855, ← c24856, ← c24857] at e_383_3
  have hr := e_383_3
  linear_combination hr

theorem publicBatchWrapper86_f3911 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 383 19) = a (.wire 9 11) * a (.virt 1237) := by
  have c24858 := (publicBatchWrapper86_copies776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24859 := (publicBatchWrapper86_copies776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24860 := (publicBatchWrapper86_copies776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_383_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row383 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_383_4
  simp only [← c24858, ← c24859, ← c24860] at e_383_4
  have hr := e_383_4
  linear_combination hr

theorem publicBatchWrapper86_f3912 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 383 23) = a (.wire 9 11) * a (.virt 1238) := by
  have c24861 := (publicBatchWrapper86_copies776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24862 := (publicBatchWrapper86_copies776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24863 := (publicBatchWrapper86_copies776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_383_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row383 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_383_5
  simp only [← c24861, ← c24862, ← c24863] at e_383_5
  have hr := e_383_5
  linear_combination hr

theorem publicBatchWrapper86_f3913 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 383 27) = a (.wire 9 11) * a (.virt 1239) := by
  have c24864 := (publicBatchWrapper86_copies777 a h).1
  have c24865 := (publicBatchWrapper86_copies777 a h).2.1
  have c24866 := (publicBatchWrapper86_copies777 a h).2.2.1
  have e_383_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row383 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_383_6
  simp only [← c24864, ← c24865, ← c24866] at e_383_6
  have hr := e_383_6
  linear_combination hr

theorem publicBatchWrapper86_f3914 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 383 31) = a (.wire 9 11) * a (.virt 1240) := by
  have c24867 := (publicBatchWrapper86_copies777 a h).2.2.2.1
  have c24868 := (publicBatchWrapper86_copies777 a h).2.2.2.2.1
  have c24869 := (publicBatchWrapper86_copies777 a h).2.2.2.2.2.1
  have e_383_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row383 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_383_7
  simp only [← c24867, ← c24868, ← c24869] at e_383_7
  have hr := e_383_7
  linear_combination hr

theorem publicBatchWrapper86_f3915 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 383 35) = a (.wire 9 11) * a (.virt 1241) := by
  have c24870 := (publicBatchWrapper86_copies777 a h).2.2.2.2.2.2.1
  have c24871 := (publicBatchWrapper86_copies777 a h).2.2.2.2.2.2.2.1
  have c24872 := (publicBatchWrapper86_copies777 a h).2.2.2.2.2.2.2.2.1
  have e_383_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row383 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_383_8
  simp only [← c24870, ← c24871, ← c24872] at e_383_8
  have hr := e_383_8
  linear_combination hr

theorem publicBatchWrapper86_f3916 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 383 39) = a (.wire 9 11) * a (.virt 1242) := by
  have c24873 := (publicBatchWrapper86_copies777 a h).2.2.2.2.2.2.2.2.2.1
  have c24874 := (publicBatchWrapper86_copies777 a h).2.2.2.2.2.2.2.2.2.2.1
  have c24875 := (publicBatchWrapper86_copies777 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_383_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row383 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_383_9
  simp only [← c24873, ← c24874, ← c24875] at e_383_9
  have hr := e_383_9
  linear_combination hr

theorem publicBatchWrapper86_f3917 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 383 43) = a (.wire 9 11) * a (.virt 1243) := by
  have c24876 := (publicBatchWrapper86_copies777 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24877 := (publicBatchWrapper86_copies777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24878 := (publicBatchWrapper86_copies777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_383_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row383 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_383_10
  simp only [← c24876, ← c24877, ← c24878] at e_383_10
  have hr := e_383_10
  linear_combination hr

theorem publicBatchWrapper86_f3918 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 383 47) = a (.wire 9 11) * a (.virt 1244) := by
  have c24879 := (publicBatchWrapper86_copies777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24880 := (publicBatchWrapper86_copies777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24881 := (publicBatchWrapper86_copies777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_383_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row383 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_383_11
  simp only [← c24879, ← c24880, ← c24881] at e_383_11
  have hr := e_383_11
  linear_combination hr

theorem publicBatchWrapper86_f3919 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 383 51) = a (.wire 9 11) * a (.virt 1245) := by
  have c24882 := (publicBatchWrapper86_copies777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24883 := (publicBatchWrapper86_copies777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24884 := (publicBatchWrapper86_copies777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_383_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row383 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_383_12
  simp only [← c24882, ← c24883, ← c24884] at e_383_12
  have hr := e_383_12
  linear_combination hr

theorem publicBatchWrapper86_f3920 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 383 55) = a (.wire 9 11) * a (.virt 1246) := by
  have c24885 := (publicBatchWrapper86_copies777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24886 := (publicBatchWrapper86_copies777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24887 := (publicBatchWrapper86_copies777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_383_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row383 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_383_13
  simp only [← c24885, ← c24886, ← c24887] at e_383_13
  have hr := e_383_13
  linear_combination hr

theorem publicBatchWrapper86_f3921 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 383 59) = a (.wire 9 11) * a (.virt 1247) := by
  have c24888 := (publicBatchWrapper86_copies777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24889 := (publicBatchWrapper86_copies777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24890 := (publicBatchWrapper86_copies777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_383_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row383 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_383_14
  simp only [← c24888, ← c24889, ← c24890] at e_383_14
  have hr := e_383_14
  linear_combination hr

theorem publicBatchWrapper86_f3922 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 383 63) = a (.wire 9 11) * a (.virt 1248) := by
  have c24891 := (publicBatchWrapper86_copies777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24892 := (publicBatchWrapper86_copies777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24893 := (publicBatchWrapper86_copies777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_383_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row383 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_383_15
  simp only [← c24891, ← c24892, ← c24893] at e_383_15
  have hr := e_383_15
  linear_combination hr

theorem publicBatchWrapper86_f3923 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 383 67) = a (.wire 9 11) * a (.virt 1249) := by
  have c24894 := (publicBatchWrapper86_copies777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24895 := (publicBatchWrapper86_copies777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c24896 := (publicBatchWrapper86_copies778 a h).1
  have e_383_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row383 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_383_16
  simp only [← c24894, ← c24895, ← c24896] at e_383_16
  have hr := e_383_16
  linear_combination hr

theorem publicBatchWrapper86_f3924 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 383 71) = a (.wire 9 11) * a (.virt 1250) := by
  have c24897 := (publicBatchWrapper86_copies778 a h).2.1
  have c24898 := (publicBatchWrapper86_copies778 a h).2.2.1
  have c24899 := (publicBatchWrapper86_copies778 a h).2.2.2.1
  have e_383_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row383 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_383_17
  simp only [← c24897, ← c24898, ← c24899] at e_383_17
  have hr := e_383_17
  linear_combination hr

theorem publicBatchWrapper86_f3925 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 383 75) = a (.wire 9 11) * a (.virt 1251) := by
  have c24900 := (publicBatchWrapper86_copies778 a h).2.2.2.2.1
  have c24901 := (publicBatchWrapper86_copies778 a h).2.2.2.2.2.1
  have c24902 := (publicBatchWrapper86_copies778 a h).2.2.2.2.2.2.1
  have e_383_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row383 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_383_18
  simp only [← c24900, ← c24901, ← c24902] at e_383_18
  have hr := e_383_18
  linear_combination hr

theorem publicBatchWrapper86_f3926 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 383 79) = a (.wire 9 11) * a (.virt 1252) := by
  have c24903 := (publicBatchWrapper86_copies778 a h).2.2.2.2.2.2.2.1
  have c24904 := (publicBatchWrapper86_copies778 a h).2.2.2.2.2.2.2.2.1
  have c24905 := (publicBatchWrapper86_copies778 a h).2.2.2.2.2.2.2.2.2.1
  have e_383_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row383 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_383_19
  simp only [← c24903, ← c24904, ← c24905] at e_383_19
  have hr := e_383_19
  linear_combination hr

theorem publicBatchWrapper86_f3927 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 384 3) = a (.wire 9 11) * a (.virt 1253) := by
  have c24906 := (publicBatchWrapper86_copies778 a h).2.2.2.2.2.2.2.2.2.2.1
  have c24907 := (publicBatchWrapper86_copies778 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c24908 := (publicBatchWrapper86_copies778 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_384_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row384 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_384_0
  simp only [← c24906, ← c24907, ← c24908] at e_384_0
  have hr := e_384_0
  linear_combination hr

theorem publicBatchWrapper86_f3928 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 384 7) = a (.wire 9 11) * a (.virt 1254) := by
  have c24909 := (publicBatchWrapper86_copies778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24910 := (publicBatchWrapper86_copies778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24911 := (publicBatchWrapper86_copies778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_384_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row384 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_384_1
  simp only [← c24909, ← c24910, ← c24911] at e_384_1
  have hr := e_384_1
  linear_combination hr

theorem publicBatchWrapper86_f3929 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 384 11) = a (.wire 9 11) * a (.virt 1255) := by
  have c24912 := (publicBatchWrapper86_copies778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24913 := (publicBatchWrapper86_copies778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24914 := (publicBatchWrapper86_copies778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_384_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row384 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_384_2
  simp only [← c24912, ← c24913, ← c24914] at e_384_2
  have hr := e_384_2
  linear_combination hr

theorem publicBatchWrapper86_f3930 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 384 15) = a (.wire 9 11) * a (.virt 1256) := by
  have c24915 := (publicBatchWrapper86_copies778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24916 := (publicBatchWrapper86_copies778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24917 := (publicBatchWrapper86_copies778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_384_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row384 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_384_3
  simp only [← c24915, ← c24916, ← c24917] at e_384_3
  have hr := e_384_3
  linear_combination hr

theorem publicBatchWrapper86_f3931 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 384 19) = a (.wire 9 11) * a (.virt 1257) := by
  have c24918 := (publicBatchWrapper86_copies778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24919 := (publicBatchWrapper86_copies778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24920 := (publicBatchWrapper86_copies778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_384_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row384 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_384_4
  simp only [← c24918, ← c24919, ← c24920] at e_384_4
  have hr := e_384_4
  linear_combination hr

theorem publicBatchWrapper86_f3932 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 384 23) = a (.wire 9 11) * a (.virt 1258) := by
  have c24921 := (publicBatchWrapper86_copies778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24922 := (publicBatchWrapper86_copies778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24923 := (publicBatchWrapper86_copies778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_384_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row384 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_384_5
  simp only [← c24921, ← c24922, ← c24923] at e_384_5
  have hr := e_384_5
  linear_combination hr

theorem publicBatchWrapper86_f3933 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 384 27) = a (.wire 9 11) * a (.virt 1259) := by
  have c24924 := (publicBatchWrapper86_copies778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24925 := (publicBatchWrapper86_copies778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24926 := (publicBatchWrapper86_copies778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_384_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row384 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_384_6
  simp only [← c24924, ← c24925, ← c24926] at e_384_6
  have hr := e_384_6
  linear_combination hr

theorem publicBatchWrapper86_f3934 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 384 31) = a (.wire 9 11) * a (.virt 1260) := by
  have c24927 := (publicBatchWrapper86_copies778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c24928 := (publicBatchWrapper86_copies779 a h).1
  have c24929 := (publicBatchWrapper86_copies779 a h).2.1
  have e_384_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row384 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_384_7
  simp only [← c24927, ← c24928, ← c24929] at e_384_7
  have hr := e_384_7
  linear_combination hr

theorem publicBatchWrapper86_f3935 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 384 35) = a (.wire 9 11) * a (.virt 1261) := by
  have c24930 := (publicBatchWrapper86_copies779 a h).2.2.1
  have c24931 := (publicBatchWrapper86_copies779 a h).2.2.2.1
  have c24932 := (publicBatchWrapper86_copies779 a h).2.2.2.2.1
  have e_384_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row384 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_384_8
  simp only [← c24930, ← c24931, ← c24932] at e_384_8
  have hr := e_384_8
  linear_combination hr

theorem publicBatchWrapper86_f3936 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 384 39) = a (.wire 9 11) * a (.virt 1262) := by
  have c24933 := (publicBatchWrapper86_copies779 a h).2.2.2.2.2.1
  have c24934 := (publicBatchWrapper86_copies779 a h).2.2.2.2.2.2.1
  have c24935 := (publicBatchWrapper86_copies779 a h).2.2.2.2.2.2.2.1
  have e_384_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row384 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_384_9
  simp only [← c24933, ← c24934, ← c24935] at e_384_9
  have hr := e_384_9
  linear_combination hr

theorem publicBatchWrapper86_f3937 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 384 43) = a (.wire 9 11) * a (.virt 1263) := by
  have c24936 := (publicBatchWrapper86_copies779 a h).2.2.2.2.2.2.2.2.1
  have c24937 := (publicBatchWrapper86_copies779 a h).2.2.2.2.2.2.2.2.2.1
  have c24938 := (publicBatchWrapper86_copies779 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_384_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row384 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_384_10
  simp only [← c24936, ← c24937, ← c24938] at e_384_10
  have hr := e_384_10
  linear_combination hr

theorem publicBatchWrapper86_f3938 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 384 47) = a (.wire 9 11) * a (.virt 1264) := by
  have c24939 := (publicBatchWrapper86_copies779 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c24940 := (publicBatchWrapper86_copies779 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24941 := (publicBatchWrapper86_copies779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_384_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row384 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_384_11
  simp only [← c24939, ← c24940, ← c24941] at e_384_11
  have hr := e_384_11
  linear_combination hr

theorem publicBatchWrapper86_f3939 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 384 51) = a (.wire 9 11) * a (.virt 1265) := by
  have c24942 := (publicBatchWrapper86_copies779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24943 := (publicBatchWrapper86_copies779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24944 := (publicBatchWrapper86_copies779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_384_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row384 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_384_12
  simp only [← c24942, ← c24943, ← c24944] at e_384_12
  have hr := e_384_12
  linear_combination hr

theorem publicBatchWrapper86_f3940 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 384 55) = a (.wire 9 11) * a (.virt 1266) := by
  have c24945 := (publicBatchWrapper86_copies779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24946 := (publicBatchWrapper86_copies779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24947 := (publicBatchWrapper86_copies779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_384_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row384 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_384_13
  simp only [← c24945, ← c24946, ← c24947] at e_384_13
  have hr := e_384_13
  linear_combination hr

theorem publicBatchWrapper86_f3941 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 384 59) = a (.wire 9 11) * a (.virt 1267) := by
  have c24948 := (publicBatchWrapper86_copies779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24949 := (publicBatchWrapper86_copies779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24950 := (publicBatchWrapper86_copies779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_384_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row384 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_384_14
  simp only [← c24948, ← c24949, ← c24950] at e_384_14
  have hr := e_384_14
  linear_combination hr

theorem publicBatchWrapper86_f3942 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 384 63) = a (.wire 9 11) * a (.virt 1268) := by
  have c24951 := (publicBatchWrapper86_copies779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24952 := (publicBatchWrapper86_copies779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24953 := (publicBatchWrapper86_copies779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_384_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row384 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_384_15
  simp only [← c24951, ← c24952, ← c24953] at e_384_15
  have hr := e_384_15
  linear_combination hr

theorem publicBatchWrapper86_f3943 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 384 67) = a (.wire 9 11) * a (.virt 1269) := by
  have c24954 := (publicBatchWrapper86_copies779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24955 := (publicBatchWrapper86_copies779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24956 := (publicBatchWrapper86_copies779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_384_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row384 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_384_16
  simp only [← c24954, ← c24955, ← c24956] at e_384_16
  have hr := e_384_16
  linear_combination hr

theorem publicBatchWrapper86_f3944 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 384 71) = a (.wire 9 11) * a (.virt 1270) := by
  have c24957 := (publicBatchWrapper86_copies779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24958 := (publicBatchWrapper86_copies779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24959 := (publicBatchWrapper86_copies779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_384_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row384 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_384_17
  simp only [← c24957, ← c24958, ← c24959] at e_384_17
  have hr := e_384_17
  linear_combination hr

theorem publicBatchWrapper86_f3945 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 384 75) = a (.wire 9 11) * a (.virt 1271) := by
  have c24960 := (publicBatchWrapper86_copies780 a h).1
  have c24961 := (publicBatchWrapper86_copies780 a h).2.1
  have c24962 := (publicBatchWrapper86_copies780 a h).2.2.1
  have e_384_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row384 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_384_18
  simp only [← c24960, ← c24961, ← c24962] at e_384_18
  have hr := e_384_18
  linear_combination hr

theorem publicBatchWrapper86_f3946 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 384 79) = a (.wire 9 11) * a (.virt 1272) := by
  have c24963 := (publicBatchWrapper86_copies780 a h).2.2.2.1
  have c24964 := (publicBatchWrapper86_copies780 a h).2.2.2.2.1
  have c24965 := (publicBatchWrapper86_copies780 a h).2.2.2.2.2.1
  have e_384_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row384 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_384_19
  simp only [← c24963, ← c24964, ← c24965] at e_384_19
  have hr := e_384_19
  linear_combination hr

theorem publicBatchWrapper86_f3947 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 385 3) = a (.wire 9 11) * a (.virt 1273) := by
  have c24966 := (publicBatchWrapper86_copies780 a h).2.2.2.2.2.2.1
  have c24967 := (publicBatchWrapper86_copies780 a h).2.2.2.2.2.2.2.1
  have c24968 := (publicBatchWrapper86_copies780 a h).2.2.2.2.2.2.2.2.1
  have e_385_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row385 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_385_0
  simp only [← c24966, ← c24967, ← c24968] at e_385_0
  have hr := e_385_0
  linear_combination hr

theorem publicBatchWrapper86_f3948 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 385 7) = a (.wire 9 11) * a (.virt 1274) := by
  have c24969 := (publicBatchWrapper86_copies780 a h).2.2.2.2.2.2.2.2.2.1
  have c24970 := (publicBatchWrapper86_copies780 a h).2.2.2.2.2.2.2.2.2.2.1
  have c24971 := (publicBatchWrapper86_copies780 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_385_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row385 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_385_1
  simp only [← c24969, ← c24970, ← c24971] at e_385_1
  have hr := e_385_1
  linear_combination hr

theorem publicBatchWrapper86_f3949 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 385 11) = a (.wire 9 11) * a (.virt 1275) := by
  have c24972 := (publicBatchWrapper86_copies780 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24973 := (publicBatchWrapper86_copies780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24974 := (publicBatchWrapper86_copies780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_385_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row385 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_385_2
  simp only [← c24972, ← c24973, ← c24974] at e_385_2
  have hr := e_385_2
  linear_combination hr

theorem publicBatchWrapper86_f3950 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 385 15) = a (.wire 9 11) * a (.virt 1276) := by
  have c24975 := (publicBatchWrapper86_copies780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24976 := (publicBatchWrapper86_copies780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24977 := (publicBatchWrapper86_copies780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_385_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row385 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_385_3
  simp only [← c24975, ← c24976, ← c24977] at e_385_3
  have hr := e_385_3
  linear_combination hr

theorem publicBatchWrapper86_f3951 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 385 19) = a (.wire 9 11) * a (.virt 1277) := by
  have c24978 := (publicBatchWrapper86_copies780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24979 := (publicBatchWrapper86_copies780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24980 := (publicBatchWrapper86_copies780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_385_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row385 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_385_4
  simp only [← c24978, ← c24979, ← c24980] at e_385_4
  have hr := e_385_4
  linear_combination hr

theorem publicBatchWrapper86_f3952 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 385 23) = a (.wire 9 11) * a (.virt 1278) := by
  have c24981 := (publicBatchWrapper86_copies780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24982 := (publicBatchWrapper86_copies780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24983 := (publicBatchWrapper86_copies780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_385_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row385 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_385_5
  simp only [← c24981, ← c24982, ← c24983] at e_385_5
  have hr := e_385_5
  linear_combination hr

theorem publicBatchWrapper86_f3953 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 385 27) = a (.wire 9 11) * a (.virt 1279) := by
  have c24984 := (publicBatchWrapper86_copies780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24985 := (publicBatchWrapper86_copies780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24986 := (publicBatchWrapper86_copies780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_385_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row385 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_385_6
  simp only [← c24984, ← c24985, ← c24986] at e_385_6
  have hr := e_385_6
  linear_combination hr

theorem publicBatchWrapper86_f3954 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 385 31) = a (.wire 9 11) * a (.virt 1280) := by
  have c24987 := (publicBatchWrapper86_copies780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24988 := (publicBatchWrapper86_copies780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24989 := (publicBatchWrapper86_copies780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_385_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row385 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_385_7
  simp only [← c24987, ← c24988, ← c24989] at e_385_7
  have hr := e_385_7
  linear_combination hr

theorem publicBatchWrapper86_f3955 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 385 35) = a (.wire 9 11) * a (.virt 1281) := by
  have c24990 := (publicBatchWrapper86_copies780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c24991 := (publicBatchWrapper86_copies780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c24992 := (publicBatchWrapper86_copies781 a h).1
  have e_385_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row385 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_385_8
  simp only [← c24990, ← c24991, ← c24992] at e_385_8
  have hr := e_385_8
  linear_combination hr

theorem publicBatchWrapper86_f3956 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 385 39) = a (.wire 9 11) * a (.virt 1282) := by
  have c24993 := (publicBatchWrapper86_copies781 a h).2.1
  have c24994 := (publicBatchWrapper86_copies781 a h).2.2.1
  have c24995 := (publicBatchWrapper86_copies781 a h).2.2.2.1
  have e_385_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row385 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_385_9
  simp only [← c24993, ← c24994, ← c24995] at e_385_9
  have hr := e_385_9
  linear_combination hr

theorem publicBatchWrapper86_f3957 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 385 43) = a (.wire 9 11) * a (.virt 1283) := by
  have c24996 := (publicBatchWrapper86_copies781 a h).2.2.2.2.1
  have c24997 := (publicBatchWrapper86_copies781 a h).2.2.2.2.2.1
  have c24998 := (publicBatchWrapper86_copies781 a h).2.2.2.2.2.2.1
  have e_385_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row385 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_385_10
  simp only [← c24996, ← c24997, ← c24998] at e_385_10
  have hr := e_385_10
  linear_combination hr

theorem publicBatchWrapper86_f3958 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 385 47) = a (.wire 9 11) * a (.virt 1284) := by
  have c24999 := (publicBatchWrapper86_copies781 a h).2.2.2.2.2.2.2.1
  have c25000 := (publicBatchWrapper86_copies781 a h).2.2.2.2.2.2.2.2.1
  have c25001 := (publicBatchWrapper86_copies781 a h).2.2.2.2.2.2.2.2.2.1
  have e_385_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row385 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_385_11
  simp only [← c24999, ← c25000, ← c25001] at e_385_11
  have hr := e_385_11
  linear_combination hr

theorem publicBatchWrapper86_f3959 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 385 51) = a (.wire 9 11) * a (.virt 1285) := by
  have c25002 := (publicBatchWrapper86_copies781 a h).2.2.2.2.2.2.2.2.2.2.1
  have c25003 := (publicBatchWrapper86_copies781 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c25004 := (publicBatchWrapper86_copies781 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_385_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row385 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_385_12
  simp only [← c25002, ← c25003, ← c25004] at e_385_12
  have hr := e_385_12
  linear_combination hr

theorem publicBatchWrapper86_f3960 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 385 55) = a (.wire 9 11) * a (.virt 1286) := by
  have c25005 := (publicBatchWrapper86_copies781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25006 := (publicBatchWrapper86_copies781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25007 := (publicBatchWrapper86_copies781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_385_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row385 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_385_13
  simp only [← c25005, ← c25006, ← c25007] at e_385_13
  have hr := e_385_13
  linear_combination hr

theorem publicBatchWrapper86_f3961 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 385 59) = a (.wire 9 11) * a (.virt 1287) := by
  have c25008 := (publicBatchWrapper86_copies781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25009 := (publicBatchWrapper86_copies781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25010 := (publicBatchWrapper86_copies781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_385_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row385 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_385_14
  simp only [← c25008, ← c25009, ← c25010] at e_385_14
  have hr := e_385_14
  linear_combination hr

theorem publicBatchWrapper86_f3962 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 385 63) = a (.wire 9 11) * a (.virt 1288) := by
  have c25011 := (publicBatchWrapper86_copies781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25012 := (publicBatchWrapper86_copies781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25013 := (publicBatchWrapper86_copies781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_385_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row385 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_385_15
  simp only [← c25011, ← c25012, ← c25013] at e_385_15
  have hr := e_385_15
  linear_combination hr

theorem publicBatchWrapper86_f3963 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 385 67) = a (.wire 9 11) * a (.virt 1289) := by
  have c25014 := (publicBatchWrapper86_copies781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25015 := (publicBatchWrapper86_copies781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25016 := (publicBatchWrapper86_copies781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_385_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row385 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_385_16
  simp only [← c25014, ← c25015, ← c25016] at e_385_16
  have hr := e_385_16
  linear_combination hr

theorem publicBatchWrapper86_f3964 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 385 71) = a (.wire 9 11) * a (.virt 1290) := by
  have c25017 := (publicBatchWrapper86_copies781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25018 := (publicBatchWrapper86_copies781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25019 := (publicBatchWrapper86_copies781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_385_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row385 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_385_17
  simp only [← c25017, ← c25018, ← c25019] at e_385_17
  have hr := e_385_17
  linear_combination hr

theorem publicBatchWrapper86_f3965 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 385 75) = a (.wire 9 11) * a (.virt 1291) := by
  have c25020 := (publicBatchWrapper86_copies781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25021 := (publicBatchWrapper86_copies781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25022 := (publicBatchWrapper86_copies781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_385_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row385 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_385_18
  simp only [← c25020, ← c25021, ← c25022] at e_385_18
  have hr := e_385_18
  linear_combination hr

theorem publicBatchWrapper86_f3966 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 385 79) = a (.wire 9 11) * a (.virt 1292) := by
  have c25023 := (publicBatchWrapper86_copies781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c25024 := (publicBatchWrapper86_copies782 a h).1
  have c25025 := (publicBatchWrapper86_copies782 a h).2.1
  have e_385_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row385 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_385_19
  simp only [← c25023, ← c25024, ← c25025] at e_385_19
  have hr := e_385_19
  linear_combination hr

theorem publicBatchWrapper86_f3967 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 386 3) = a (.wire 9 11) * a (.virt 1293) := by
  have c25026 := (publicBatchWrapper86_copies782 a h).2.2.1
  have c25027 := (publicBatchWrapper86_copies782 a h).2.2.2.1
  have c25028 := (publicBatchWrapper86_copies782 a h).2.2.2.2.1
  have e_386_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row386 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_386_0
  simp only [← c25026, ← c25027, ← c25028] at e_386_0
  have hr := e_386_0
  linear_combination hr

theorem publicBatchWrapper86_f3968 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 386 7) = a (.wire 9 11) * a (.virt 1294) := by
  have c25029 := (publicBatchWrapper86_copies782 a h).2.2.2.2.2.1
  have c25030 := (publicBatchWrapper86_copies782 a h).2.2.2.2.2.2.1
  have c25031 := (publicBatchWrapper86_copies782 a h).2.2.2.2.2.2.2.1
  have e_386_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row386 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_386_1
  simp only [← c25029, ← c25030, ← c25031] at e_386_1
  have hr := e_386_1
  linear_combination hr

theorem publicBatchWrapper86_f3969 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 386 11) = a (.wire 9 11) * a (.virt 1295) := by
  have c25032 := (publicBatchWrapper86_copies782 a h).2.2.2.2.2.2.2.2.1
  have c25033 := (publicBatchWrapper86_copies782 a h).2.2.2.2.2.2.2.2.2.1
  have c25034 := (publicBatchWrapper86_copies782 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_386_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row386 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_386_2
  simp only [← c25032, ← c25033, ← c25034] at e_386_2
  have hr := e_386_2
  linear_combination hr

theorem publicBatchWrapper86_f3970 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 386 15) = a (.wire 9 11) * a (.virt 1296) := by
  have c25035 := (publicBatchWrapper86_copies782 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c25036 := (publicBatchWrapper86_copies782 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25037 := (publicBatchWrapper86_copies782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_386_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row386 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_386_3
  simp only [← c25035, ← c25036, ← c25037] at e_386_3
  have hr := e_386_3
  linear_combination hr

theorem publicBatchWrapper86_f3971 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 386 19) = a (.wire 9 11) * a (.virt 1297) := by
  have c25038 := (publicBatchWrapper86_copies782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25039 := (publicBatchWrapper86_copies782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25040 := (publicBatchWrapper86_copies782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_386_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row386 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_386_4
  simp only [← c25038, ← c25039, ← c25040] at e_386_4
  have hr := e_386_4
  linear_combination hr

theorem publicBatchWrapper86_f3972 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 386 23) = a (.wire 9 11) * a (.virt 1298) := by
  have c25041 := (publicBatchWrapper86_copies782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25042 := (publicBatchWrapper86_copies782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25043 := (publicBatchWrapper86_copies782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_386_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row386 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_386_5
  simp only [← c25041, ← c25042, ← c25043] at e_386_5
  have hr := e_386_5
  linear_combination hr

theorem publicBatchWrapper86_f3973 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 386 27) = a (.wire 9 11) * a (.virt 1299) := by
  have c25044 := (publicBatchWrapper86_copies782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25045 := (publicBatchWrapper86_copies782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25046 := (publicBatchWrapper86_copies782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_386_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row386 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_386_6
  simp only [← c25044, ← c25045, ← c25046] at e_386_6
  have hr := e_386_6
  linear_combination hr

theorem publicBatchWrapper86_f3974 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 386 31) = a (.wire 9 11) * a (.virt 1300) := by
  have c25047 := (publicBatchWrapper86_copies782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25048 := (publicBatchWrapper86_copies782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25049 := (publicBatchWrapper86_copies782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_386_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row386 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_386_7
  simp only [← c25047, ← c25048, ← c25049] at e_386_7
  have hr := e_386_7
  linear_combination hr

theorem publicBatchWrapper86_f3975 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 386 35) = a (.wire 9 11) * a (.virt 1301) := by
  have c25050 := (publicBatchWrapper86_copies782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25051 := (publicBatchWrapper86_copies782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25052 := (publicBatchWrapper86_copies782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_386_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row386 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_386_8
  simp only [← c25050, ← c25051, ← c25052] at e_386_8
  have hr := e_386_8
  linear_combination hr

theorem publicBatchWrapper86_f3976 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 386 39) = a (.wire 9 11) * a (.virt 1302) := by
  have c25053 := (publicBatchWrapper86_copies782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25054 := (publicBatchWrapper86_copies782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25055 := (publicBatchWrapper86_copies782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_386_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row386 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_386_9
  simp only [← c25053, ← c25054, ← c25055] at e_386_9
  have hr := e_386_9
  linear_combination hr

theorem publicBatchWrapper86_f3977 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 386 43) = a (.wire 9 11) * a (.virt 1303) := by
  have c25056 := (publicBatchWrapper86_copies783 a h).1
  have c25057 := (publicBatchWrapper86_copies783 a h).2.1
  have c25058 := (publicBatchWrapper86_copies783 a h).2.2.1
  have e_386_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row386 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_386_10
  simp only [← c25056, ← c25057, ← c25058] at e_386_10
  have hr := e_386_10
  linear_combination hr

theorem publicBatchWrapper86_f3978 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 386 47) = a (.wire 9 11) * a (.virt 1304) := by
  have c25059 := (publicBatchWrapper86_copies783 a h).2.2.2.1
  have c25060 := (publicBatchWrapper86_copies783 a h).2.2.2.2.1
  have c25061 := (publicBatchWrapper86_copies783 a h).2.2.2.2.2.1
  have e_386_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row386 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_386_11
  simp only [← c25059, ← c25060, ← c25061] at e_386_11
  have hr := e_386_11
  linear_combination hr

theorem publicBatchWrapper86_f3979 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 386 51) = a (.wire 9 11) * a (.virt 1305) := by
  have c25062 := (publicBatchWrapper86_copies783 a h).2.2.2.2.2.2.1
  have c25063 := (publicBatchWrapper86_copies783 a h).2.2.2.2.2.2.2.1
  have c25064 := (publicBatchWrapper86_copies783 a h).2.2.2.2.2.2.2.2.1
  have e_386_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row386 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_386_12
  simp only [← c25062, ← c25063, ← c25064] at e_386_12
  have hr := e_386_12
  linear_combination hr

theorem publicBatchWrapper86_f3980 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 386 55) = a (.wire 9 11) * a (.virt 1306) := by
  have c25065 := (publicBatchWrapper86_copies783 a h).2.2.2.2.2.2.2.2.2.1
  have c25066 := (publicBatchWrapper86_copies783 a h).2.2.2.2.2.2.2.2.2.2.1
  have c25067 := (publicBatchWrapper86_copies783 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_386_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row386 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_386_13
  simp only [← c25065, ← c25066, ← c25067] at e_386_13
  have hr := e_386_13
  linear_combination hr

theorem publicBatchWrapper86_f3981 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 386 59) = a (.wire 9 11) * a (.virt 1307) := by
  have c25068 := (publicBatchWrapper86_copies783 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25069 := (publicBatchWrapper86_copies783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25070 := (publicBatchWrapper86_copies783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_386_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row386 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_386_14
  simp only [← c25068, ← c25069, ← c25070] at e_386_14
  have hr := e_386_14
  linear_combination hr

theorem publicBatchWrapper86_f3982 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 386 63) = a (.wire 9 11) * a (.virt 1308) := by
  have c25071 := (publicBatchWrapper86_copies783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25072 := (publicBatchWrapper86_copies783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25073 := (publicBatchWrapper86_copies783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_386_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row386 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_386_15
  simp only [← c25071, ← c25072, ← c25073] at e_386_15
  have hr := e_386_15
  linear_combination hr

theorem publicBatchWrapper86_f3983 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 386 67) = a (.wire 9 11) * a (.virt 1309) := by
  have c25074 := (publicBatchWrapper86_copies783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25075 := (publicBatchWrapper86_copies783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25076 := (publicBatchWrapper86_copies783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_386_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row386 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_386_16
  simp only [← c25074, ← c25075, ← c25076] at e_386_16
  have hr := e_386_16
  linear_combination hr

theorem publicBatchWrapper86_f3984 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 386 71) = a (.wire 9 11) * a (.virt 1310) := by
  have c25077 := (publicBatchWrapper86_copies783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25078 := (publicBatchWrapper86_copies783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25079 := (publicBatchWrapper86_copies783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_386_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row386 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_386_17
  simp only [← c25077, ← c25078, ← c25079] at e_386_17
  have hr := e_386_17
  linear_combination hr

theorem publicBatchWrapper86_f3985 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 386 75) = a (.wire 9 11) * a (.virt 1311) := by
  have c25080 := (publicBatchWrapper86_copies783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25081 := (publicBatchWrapper86_copies783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25082 := (publicBatchWrapper86_copies783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_386_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row386 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_386_18
  simp only [← c25080, ← c25081, ← c25082] at e_386_18
  have hr := e_386_18
  linear_combination hr

theorem publicBatchWrapper86_f3986 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 386 79) = a (.wire 9 11) * a (.virt 1312) := by
  have c25083 := (publicBatchWrapper86_copies783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25084 := (publicBatchWrapper86_copies783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25085 := (publicBatchWrapper86_copies783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_386_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row386 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_386_19
  simp only [← c25083, ← c25084, ← c25085] at e_386_19
  have hr := e_386_19
  linear_combination hr

theorem publicBatchWrapper86_f3987 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 387 3) = a (.wire 9 11) * a (.virt 1313) := by
  have c25086 := (publicBatchWrapper86_copies783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25087 := (publicBatchWrapper86_copies783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c25088 := (publicBatchWrapper86_copies784 a h).1
  have e_387_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row387 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_387_0
  simp only [← c25086, ← c25087, ← c25088] at e_387_0
  have hr := e_387_0
  linear_combination hr

theorem publicBatchWrapper86_f3988 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 387 7) = a (.wire 9 11) * a (.virt 1314) := by
  have c25089 := (publicBatchWrapper86_copies784 a h).2.1
  have c25090 := (publicBatchWrapper86_copies784 a h).2.2.1
  have c25091 := (publicBatchWrapper86_copies784 a h).2.2.2.1
  have e_387_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row387 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_387_1
  simp only [← c25089, ← c25090, ← c25091] at e_387_1
  have hr := e_387_1
  linear_combination hr

theorem publicBatchWrapper86_f3989 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 387 11) = a (.wire 9 11) * a (.virt 1315) := by
  have c25092 := (publicBatchWrapper86_copies784 a h).2.2.2.2.1
  have c25093 := (publicBatchWrapper86_copies784 a h).2.2.2.2.2.1
  have c25094 := (publicBatchWrapper86_copies784 a h).2.2.2.2.2.2.1
  have e_387_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row387 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_387_2
  simp only [← c25092, ← c25093, ← c25094] at e_387_2
  have hr := e_387_2
  linear_combination hr

theorem publicBatchWrapper86_f3990 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 387 15) = a (.wire 9 11) * a (.virt 1316) := by
  have c25095 := (publicBatchWrapper86_copies784 a h).2.2.2.2.2.2.2.1
  have c25096 := (publicBatchWrapper86_copies784 a h).2.2.2.2.2.2.2.2.1
  have c25097 := (publicBatchWrapper86_copies784 a h).2.2.2.2.2.2.2.2.2.1
  have e_387_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row387 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_387_3
  simp only [← c25095, ← c25096, ← c25097] at e_387_3
  have hr := e_387_3
  linear_combination hr

theorem publicBatchWrapper86_f3991 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 387 19) = a (.wire 9 11) * a (.virt 1317) := by
  have c25098 := (publicBatchWrapper86_copies784 a h).2.2.2.2.2.2.2.2.2.2.1
  have c25099 := (publicBatchWrapper86_copies784 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c25100 := (publicBatchWrapper86_copies784 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_387_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row387 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_387_4
  simp only [← c25098, ← c25099, ← c25100] at e_387_4
  have hr := e_387_4
  linear_combination hr

theorem publicBatchWrapper86_f3992 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 387 23) = a (.wire 9 11) * a (.virt 1318) := by
  have c25101 := (publicBatchWrapper86_copies784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25102 := (publicBatchWrapper86_copies784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25103 := (publicBatchWrapper86_copies784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_387_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row387 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_387_5
  simp only [← c25101, ← c25102, ← c25103] at e_387_5
  have hr := e_387_5
  linear_combination hr

theorem publicBatchWrapper86_f3993 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 387 27) = a (.wire 9 11) * a (.virt 1319) := by
  have c25104 := (publicBatchWrapper86_copies784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25105 := (publicBatchWrapper86_copies784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25106 := (publicBatchWrapper86_copies784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_387_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row387 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_387_6
  simp only [← c25104, ← c25105, ← c25106] at e_387_6
  have hr := e_387_6
  linear_combination hr

theorem publicBatchWrapper86_f3994 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 387 31) = a (.wire 9 11) * a (.virt 1320) := by
  have c25107 := (publicBatchWrapper86_copies784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25108 := (publicBatchWrapper86_copies784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25109 := (publicBatchWrapper86_copies784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_387_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row387 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_387_7
  simp only [← c25107, ← c25108, ← c25109] at e_387_7
  have hr := e_387_7
  linear_combination hr

theorem publicBatchWrapper86_f3995 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 387 35) = a (.wire 9 11) * a (.virt 1321) := by
  have c25110 := (publicBatchWrapper86_copies784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25111 := (publicBatchWrapper86_copies784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25112 := (publicBatchWrapper86_copies784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_387_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row387 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_387_8
  simp only [← c25110, ← c25111, ← c25112] at e_387_8
  have hr := e_387_8
  linear_combination hr

theorem publicBatchWrapper86_f3996 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 387 39) = a (.wire 9 11) * a (.virt 1322) := by
  have c25113 := (publicBatchWrapper86_copies784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25114 := (publicBatchWrapper86_copies784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25115 := (publicBatchWrapper86_copies784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_387_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row387 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_387_9
  simp only [← c25113, ← c25114, ← c25115] at e_387_9
  have hr := e_387_9
  linear_combination hr

theorem publicBatchWrapper86_f3997 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 387 43) = a (.wire 9 11) * a (.virt 1323) := by
  have c25116 := (publicBatchWrapper86_copies784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25117 := (publicBatchWrapper86_copies784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25118 := (publicBatchWrapper86_copies784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_387_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row387 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_387_10
  simp only [← c25116, ← c25117, ← c25118] at e_387_10
  have hr := e_387_10
  linear_combination hr

theorem publicBatchWrapper86_f3998 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 387 47) = a (.wire 9 11) * a (.virt 1324) := by
  have c25119 := (publicBatchWrapper86_copies784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c25120 := (publicBatchWrapper86_copies785 a h).1
  have c25121 := (publicBatchWrapper86_copies785 a h).2.1
  have e_387_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row387 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_387_11
  simp only [← c25119, ← c25120, ← c25121] at e_387_11
  have hr := e_387_11
  linear_combination hr

theorem publicBatchWrapper86_f3999 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 387 51) = a (.wire 9 11) * a (.virt 1325) := by
  have c25122 := (publicBatchWrapper86_copies785 a h).2.2.1
  have c25123 := (publicBatchWrapper86_copies785 a h).2.2.2.1
  have c25124 := (publicBatchWrapper86_copies785 a h).2.2.2.2.1
  have e_387_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row387 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_387_12
  simp only [← c25122, ← c25123, ← c25124] at e_387_12
  have hr := e_387_12
  linear_combination hr

theorem publicBatchWrapper86_f4000 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 387 55) = a (.wire 9 11) * a (.virt 1326) := by
  have c25125 := (publicBatchWrapper86_copies785 a h).2.2.2.2.2.1
  have c25126 := (publicBatchWrapper86_copies785 a h).2.2.2.2.2.2.1
  have c25127 := (publicBatchWrapper86_copies785 a h).2.2.2.2.2.2.2.1
  have e_387_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row387 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_387_13
  simp only [← c25125, ← c25126, ← c25127] at e_387_13
  have hr := e_387_13
  linear_combination hr

theorem publicBatchWrapper86_f4001 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 387 59) = a (.wire 9 11) * a (.virt 1327) := by
  have c25128 := (publicBatchWrapper86_copies785 a h).2.2.2.2.2.2.2.2.1
  have c25129 := (publicBatchWrapper86_copies785 a h).2.2.2.2.2.2.2.2.2.1
  have c25130 := (publicBatchWrapper86_copies785 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_387_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row387 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_387_14
  simp only [← c25128, ← c25129, ← c25130] at e_387_14
  have hr := e_387_14
  linear_combination hr

theorem publicBatchWrapper86_f4002 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 387 63) = a (.wire 9 11) * a (.virt 1328) := by
  have c25131 := (publicBatchWrapper86_copies785 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c25132 := (publicBatchWrapper86_copies785 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25133 := (publicBatchWrapper86_copies785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_387_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row387 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_387_15
  simp only [← c25131, ← c25132, ← c25133] at e_387_15
  have hr := e_387_15
  linear_combination hr

theorem publicBatchWrapper86_f4003 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 387 67) = a (.wire 9 11) * a (.virt 1329) := by
  have c25134 := (publicBatchWrapper86_copies785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25135 := (publicBatchWrapper86_copies785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25136 := (publicBatchWrapper86_copies785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_387_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row387 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_387_16
  simp only [← c25134, ← c25135, ← c25136] at e_387_16
  have hr := e_387_16
  linear_combination hr

theorem publicBatchWrapper86_f4004 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 387 71) = a (.wire 9 11) * a (.virt 1330) := by
  have c25137 := (publicBatchWrapper86_copies785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25138 := (publicBatchWrapper86_copies785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25139 := (publicBatchWrapper86_copies785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_387_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row387 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_387_17
  simp only [← c25137, ← c25138, ← c25139] at e_387_17
  have hr := e_387_17
  linear_combination hr

theorem publicBatchWrapper86_f4005 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 387 75) = a (.wire 9 11) * a (.virt 1331) := by
  have c25140 := (publicBatchWrapper86_copies785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25141 := (publicBatchWrapper86_copies785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25142 := (publicBatchWrapper86_copies785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_387_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row387 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_387_18
  simp only [← c25140, ← c25141, ← c25142] at e_387_18
  have hr := e_387_18
  linear_combination hr

theorem publicBatchWrapper86_f4006 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 387 79) = a (.wire 9 11) * a (.virt 1332) := by
  have c25143 := (publicBatchWrapper86_copies785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25144 := (publicBatchWrapper86_copies785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25145 := (publicBatchWrapper86_copies785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_387_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row387 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_387_19
  simp only [← c25143, ← c25144, ← c25145] at e_387_19
  have hr := e_387_19
  linear_combination hr

theorem publicBatchWrapper86_f4007 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 388 3) = a (.wire 9 11) * a (.virt 1333) := by
  have c25146 := (publicBatchWrapper86_copies785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25147 := (publicBatchWrapper86_copies785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25148 := (publicBatchWrapper86_copies785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_388_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row388 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_388_0
  simp only [← c25146, ← c25147, ← c25148] at e_388_0
  have hr := e_388_0
  linear_combination hr

theorem publicBatchWrapper86_f4008 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 388 7) = a (.wire 9 11) * a (.virt 1334) := by
  have c25149 := (publicBatchWrapper86_copies785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25150 := (publicBatchWrapper86_copies785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25151 := (publicBatchWrapper86_copies785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_388_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row388 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_388_1
  simp only [← c25149, ← c25150, ← c25151] at e_388_1
  have hr := e_388_1
  linear_combination hr

theorem publicBatchWrapper86_f4009 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 388 11) = a (.wire 9 11) * a (.virt 1335) := by
  have c25152 := (publicBatchWrapper86_copies786 a h).1
  have c25153 := (publicBatchWrapper86_copies786 a h).2.1
  have c25154 := (publicBatchWrapper86_copies786 a h).2.2.1
  have e_388_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row388 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_388_2
  simp only [← c25152, ← c25153, ← c25154] at e_388_2
  have hr := e_388_2
  linear_combination hr

theorem publicBatchWrapper86_f4010 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 388 15) = a (.wire 9 11) * a (.virt 1336) := by
  have c25155 := (publicBatchWrapper86_copies786 a h).2.2.2.1
  have c25156 := (publicBatchWrapper86_copies786 a h).2.2.2.2.1
  have c25157 := (publicBatchWrapper86_copies786 a h).2.2.2.2.2.1
  have e_388_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row388 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_388_3
  simp only [← c25155, ← c25156, ← c25157] at e_388_3
  have hr := e_388_3
  linear_combination hr

theorem publicBatchWrapper86_f4011 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 388 19) = a (.wire 9 11) * a (.virt 1337) := by
  have c25158 := (publicBatchWrapper86_copies786 a h).2.2.2.2.2.2.1
  have c25159 := (publicBatchWrapper86_copies786 a h).2.2.2.2.2.2.2.1
  have c25160 := (publicBatchWrapper86_copies786 a h).2.2.2.2.2.2.2.2.1
  have e_388_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row388 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_388_4
  simp only [← c25158, ← c25159, ← c25160] at e_388_4
  have hr := e_388_4
  linear_combination hr

theorem publicBatchWrapper86_f4012 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 388 23) = a (.wire 9 11) * a (.virt 1338) := by
  have c25161 := (publicBatchWrapper86_copies786 a h).2.2.2.2.2.2.2.2.2.1
  have c25162 := (publicBatchWrapper86_copies786 a h).2.2.2.2.2.2.2.2.2.2.1
  have c25163 := (publicBatchWrapper86_copies786 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_388_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row388 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_388_5
  simp only [← c25161, ← c25162, ← c25163] at e_388_5
  have hr := e_388_5
  linear_combination hr

theorem publicBatchWrapper86_f4013 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 388 27) = a (.wire 9 11) * a (.virt 1339) := by
  have c25164 := (publicBatchWrapper86_copies786 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25165 := (publicBatchWrapper86_copies786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25166 := (publicBatchWrapper86_copies786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_388_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row388 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_388_6
  simp only [← c25164, ← c25165, ← c25166] at e_388_6
  have hr := e_388_6
  linear_combination hr

theorem publicBatchWrapper86_f4014 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 388 31) = a (.wire 9 11) * a (.virt 1340) := by
  have c25167 := (publicBatchWrapper86_copies786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25168 := (publicBatchWrapper86_copies786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25169 := (publicBatchWrapper86_copies786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_388_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row388 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_388_7
  simp only [← c25167, ← c25168, ← c25169] at e_388_7
  have hr := e_388_7
  linear_combination hr

theorem publicBatchWrapper86_f4015 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 388 35) = a (.wire 9 11) * a (.virt 1341) := by
  have c25170 := (publicBatchWrapper86_copies786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25171 := (publicBatchWrapper86_copies786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25172 := (publicBatchWrapper86_copies786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_388_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row388 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_388_8
  simp only [← c25170, ← c25171, ← c25172] at e_388_8
  have hr := e_388_8
  linear_combination hr

theorem publicBatchWrapper86_f4016 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 388 39) = a (.wire 9 11) * a (.virt 1342) := by
  have c25173 := (publicBatchWrapper86_copies786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25174 := (publicBatchWrapper86_copies786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25175 := (publicBatchWrapper86_copies786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_388_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row388 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_388_9
  simp only [← c25173, ← c25174, ← c25175] at e_388_9
  have hr := e_388_9
  linear_combination hr

theorem publicBatchWrapper86_f4017 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 388 43) = a (.wire 9 11) * a (.virt 1343) := by
  have c25176 := (publicBatchWrapper86_copies786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25177 := (publicBatchWrapper86_copies786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25178 := (publicBatchWrapper86_copies786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_388_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row388 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_388_10
  simp only [← c25176, ← c25177, ← c25178] at e_388_10
  have hr := e_388_10
  linear_combination hr

theorem publicBatchWrapper86_f4018 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 388 47) = a (.wire 9 11) * a (.virt 1344) := by
  have c25179 := (publicBatchWrapper86_copies786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25180 := (publicBatchWrapper86_copies786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25181 := (publicBatchWrapper86_copies786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_388_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row388 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_388_11
  simp only [← c25179, ← c25180, ← c25181] at e_388_11
  have hr := e_388_11
  linear_combination hr

theorem publicBatchWrapper86_f4019 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 388 51) = a (.wire 9 11) * a (.virt 1345) := by
  have c25182 := (publicBatchWrapper86_copies786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25183 := (publicBatchWrapper86_copies786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c25184 := (publicBatchWrapper86_copies787 a h).1
  have e_388_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row388 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_388_12
  simp only [← c25182, ← c25183, ← c25184] at e_388_12
  have hr := e_388_12
  linear_combination hr

theorem publicBatchWrapper86_f4020 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 388 55) = a (.wire 9 11) * a (.virt 1346) := by
  have c25185 := (publicBatchWrapper86_copies787 a h).2.1
  have c25186 := (publicBatchWrapper86_copies787 a h).2.2.1
  have c25187 := (publicBatchWrapper86_copies787 a h).2.2.2.1
  have e_388_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row388 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_388_13
  simp only [← c25185, ← c25186, ← c25187] at e_388_13
  have hr := e_388_13
  linear_combination hr

theorem publicBatchWrapper86_f4021 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 388 59) = a (.wire 9 11) * a (.virt 1347) := by
  have c25188 := (publicBatchWrapper86_copies787 a h).2.2.2.2.1
  have c25189 := (publicBatchWrapper86_copies787 a h).2.2.2.2.2.1
  have c25190 := (publicBatchWrapper86_copies787 a h).2.2.2.2.2.2.1
  have e_388_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row388 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_388_14
  simp only [← c25188, ← c25189, ← c25190] at e_388_14
  have hr := e_388_14
  linear_combination hr

theorem publicBatchWrapper86_f4022 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 388 63) = a (.wire 9 11) * a (.virt 1348) := by
  have c25191 := (publicBatchWrapper86_copies787 a h).2.2.2.2.2.2.2.1
  have c25192 := (publicBatchWrapper86_copies787 a h).2.2.2.2.2.2.2.2.1
  have c25193 := (publicBatchWrapper86_copies787 a h).2.2.2.2.2.2.2.2.2.1
  have e_388_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row388 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_388_15
  simp only [← c25191, ← c25192, ← c25193] at e_388_15
  have hr := e_388_15
  linear_combination hr

theorem publicBatchWrapper86_f4023 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 388 67) = a (.wire 9 11) * a (.virt 1349) := by
  have c25194 := (publicBatchWrapper86_copies787 a h).2.2.2.2.2.2.2.2.2.2.1
  have c25195 := (publicBatchWrapper86_copies787 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c25196 := (publicBatchWrapper86_copies787 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_388_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row388 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_388_16
  simp only [← c25194, ← c25195, ← c25196] at e_388_16
  have hr := e_388_16
  linear_combination hr

theorem publicBatchWrapper86_f4024 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 388 71) = a (.wire 9 11) * a (.virt 1350) := by
  have c25197 := (publicBatchWrapper86_copies787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25198 := (publicBatchWrapper86_copies787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25199 := (publicBatchWrapper86_copies787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_388_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row388 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_388_17
  simp only [← c25197, ← c25198, ← c25199] at e_388_17
  have hr := e_388_17
  linear_combination hr

theorem publicBatchWrapper86_f4025 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 388 75) = a (.wire 9 11) * a (.virt 1351) := by
  have c25200 := (publicBatchWrapper86_copies787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25201 := (publicBatchWrapper86_copies787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25202 := (publicBatchWrapper86_copies787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_388_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row388 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_388_18
  simp only [← c25200, ← c25201, ← c25202] at e_388_18
  have hr := e_388_18
  linear_combination hr

theorem publicBatchWrapper86_f4026 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 388 79) = a (.wire 9 11) * a (.virt 1352) := by
  have c25203 := (publicBatchWrapper86_copies787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25204 := (publicBatchWrapper86_copies787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25205 := (publicBatchWrapper86_copies787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_388_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row388 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_388_19
  simp only [← c25203, ← c25204, ← c25205] at e_388_19
  have hr := e_388_19
  linear_combination hr

theorem publicBatchWrapper86_f4027 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 389 3) = a (.wire 9 11) * a (.virt 1353) := by
  have c25206 := (publicBatchWrapper86_copies787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25207 := (publicBatchWrapper86_copies787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25208 := (publicBatchWrapper86_copies787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_389_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row389 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_389_0
  simp only [← c25206, ← c25207, ← c25208] at e_389_0
  have hr := e_389_0
  linear_combination hr

theorem publicBatchWrapper86_f4028 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 389 7) = a (.wire 9 11) * a (.virt 1354) := by
  have c25209 := (publicBatchWrapper86_copies787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25210 := (publicBatchWrapper86_copies787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25211 := (publicBatchWrapper86_copies787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_389_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row389 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_389_1
  simp only [← c25209, ← c25210, ← c25211] at e_389_1
  have hr := e_389_1
  linear_combination hr

theorem publicBatchWrapper86_f4029 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 389 11) = a (.wire 9 11) * a (.virt 1355) := by
  have c25212 := (publicBatchWrapper86_copies787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25213 := (publicBatchWrapper86_copies787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25214 := (publicBatchWrapper86_copies787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_389_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row389 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_389_2
  simp only [← c25212, ← c25213, ← c25214] at e_389_2
  have hr := e_389_2
  linear_combination hr

theorem publicBatchWrapper86_f4030 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 389 15) = a (.wire 9 11) * a (.virt 1356) := by
  have c25215 := (publicBatchWrapper86_copies787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c25216 := (publicBatchWrapper86_copies788 a h).1
  have c25217 := (publicBatchWrapper86_copies788 a h).2.1
  have e_389_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row389 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_389_3
  simp only [← c25215, ← c25216, ← c25217] at e_389_3
  have hr := e_389_3
  linear_combination hr

theorem publicBatchWrapper86_f4031 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 389 19) = a (.wire 9 11) * a (.virt 1357) := by
  have c25218 := (publicBatchWrapper86_copies788 a h).2.2.1
  have c25219 := (publicBatchWrapper86_copies788 a h).2.2.2.1
  have c25220 := (publicBatchWrapper86_copies788 a h).2.2.2.2.1
  have e_389_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row389 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_389_4
  simp only [← c25218, ← c25219, ← c25220] at e_389_4
  have hr := e_389_4
  linear_combination hr

theorem publicBatchWrapper86_f4032 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 389 23) = a (.wire 9 11) * a (.virt 1358) := by
  have c25221 := (publicBatchWrapper86_copies788 a h).2.2.2.2.2.1
  have c25222 := (publicBatchWrapper86_copies788 a h).2.2.2.2.2.2.1
  have c25223 := (publicBatchWrapper86_copies788 a h).2.2.2.2.2.2.2.1
  have e_389_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row389 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_389_5
  simp only [← c25221, ← c25222, ← c25223] at e_389_5
  have hr := e_389_5
  linear_combination hr

theorem publicBatchWrapper86_f4033 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 389 27) = a (.wire 9 11) * a (.virt 1359) := by
  have c25224 := (publicBatchWrapper86_copies788 a h).2.2.2.2.2.2.2.2.1
  have c25225 := (publicBatchWrapper86_copies788 a h).2.2.2.2.2.2.2.2.2.1
  have c25226 := (publicBatchWrapper86_copies788 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_389_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row389 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_389_6
  simp only [← c25224, ← c25225, ← c25226] at e_389_6
  have hr := e_389_6
  linear_combination hr

theorem publicBatchWrapper86_f4034 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 389 31) = a (.wire 9 11) * a (.virt 1360) := by
  have c25227 := (publicBatchWrapper86_copies788 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c25228 := (publicBatchWrapper86_copies788 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25229 := (publicBatchWrapper86_copies788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_389_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row389 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_389_7
  simp only [← c25227, ← c25228, ← c25229] at e_389_7
  have hr := e_389_7
  linear_combination hr

theorem publicBatchWrapper86_f4035 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 389 35) = a (.wire 9 11) * a (.virt 1361) := by
  have c25230 := (publicBatchWrapper86_copies788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25231 := (publicBatchWrapper86_copies788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25232 := (publicBatchWrapper86_copies788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_389_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row389 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_389_8
  simp only [← c25230, ← c25231, ← c25232] at e_389_8
  have hr := e_389_8
  linear_combination hr

theorem publicBatchWrapper86_f4036 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 389 39) = a (.wire 9 11) * a (.virt 1362) := by
  have c25233 := (publicBatchWrapper86_copies788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25234 := (publicBatchWrapper86_copies788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25235 := (publicBatchWrapper86_copies788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_389_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row389 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_389_9
  simp only [← c25233, ← c25234, ← c25235] at e_389_9
  have hr := e_389_9
  linear_combination hr

theorem publicBatchWrapper86_f4037 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 389 43) = a (.wire 9 11) * a (.virt 1363) := by
  have c25236 := (publicBatchWrapper86_copies788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25237 := (publicBatchWrapper86_copies788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25238 := (publicBatchWrapper86_copies788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_389_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row389 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_389_10
  simp only [← c25236, ← c25237, ← c25238] at e_389_10
  have hr := e_389_10
  linear_combination hr

theorem publicBatchWrapper86_f4038 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 389 47) = a (.wire 9 11) * a (.virt 1364) := by
  have c25239 := (publicBatchWrapper86_copies788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25240 := (publicBatchWrapper86_copies788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25241 := (publicBatchWrapper86_copies788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_389_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row389 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_389_11
  simp only [← c25239, ← c25240, ← c25241] at e_389_11
  have hr := e_389_11
  linear_combination hr

theorem publicBatchWrapper86_f4039 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 389 51) = a (.wire 9 11) * a (.virt 1365) := by
  have c25242 := (publicBatchWrapper86_copies788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25243 := (publicBatchWrapper86_copies788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25244 := (publicBatchWrapper86_copies788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_389_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row389 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_389_12
  simp only [← c25242, ← c25243, ← c25244] at e_389_12
  have hr := e_389_12
  linear_combination hr

theorem publicBatchWrapper86_f4040 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 389 55) = a (.wire 9 11) * a (.virt 1366) := by
  have c25245 := (publicBatchWrapper86_copies788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25246 := (publicBatchWrapper86_copies788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25247 := (publicBatchWrapper86_copies788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_389_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row389 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_389_13
  simp only [← c25245, ← c25246, ← c25247] at e_389_13
  have hr := e_389_13
  linear_combination hr

theorem publicBatchWrapper86_f4041 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 389 59) = a (.wire 9 11) * a (.virt 1367) := by
  have c25248 := (publicBatchWrapper86_copies789 a h).1
  have c25249 := (publicBatchWrapper86_copies789 a h).2.1
  have c25250 := (publicBatchWrapper86_copies789 a h).2.2.1
  have e_389_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row389 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_389_14
  simp only [← c25248, ← c25249, ← c25250] at e_389_14
  have hr := e_389_14
  linear_combination hr

theorem publicBatchWrapper86_f4042 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 389 63) = a (.wire 9 11) * a (.virt 1368) := by
  have c25251 := (publicBatchWrapper86_copies789 a h).2.2.2.1
  have c25252 := (publicBatchWrapper86_copies789 a h).2.2.2.2.1
  have c25253 := (publicBatchWrapper86_copies789 a h).2.2.2.2.2.1
  have e_389_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row389 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_389_15
  simp only [← c25251, ← c25252, ← c25253] at e_389_15
  have hr := e_389_15
  linear_combination hr

theorem publicBatchWrapper86_f4043 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 389 67) = a (.wire 9 11) * a (.virt 1369) := by
  have c25254 := (publicBatchWrapper86_copies789 a h).2.2.2.2.2.2.1
  have c25255 := (publicBatchWrapper86_copies789 a h).2.2.2.2.2.2.2.1
  have c25256 := (publicBatchWrapper86_copies789 a h).2.2.2.2.2.2.2.2.1
  have e_389_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row389 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_389_16
  simp only [← c25254, ← c25255, ← c25256] at e_389_16
  have hr := e_389_16
  linear_combination hr

theorem publicBatchWrapper86_f4044 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 389 71) = a (.wire 9 47) * a (.virt 1410) := by
  have c25257 := (publicBatchWrapper86_copies789 a h).2.2.2.2.2.2.2.2.2.1
  have c25258 := (publicBatchWrapper86_copies789 a h).2.2.2.2.2.2.2.2.2.2.1
  have c25259 := (publicBatchWrapper86_copies789 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_389_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row389 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_389_17
  simp only [← c25257, ← c25258, ← c25259] at e_389_17
  have hr := e_389_17
  linear_combination hr

theorem publicBatchWrapper86_f4045 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 389 75) = a (.wire 9 47) * a (.virt 1411) := by
  have c25260 := (publicBatchWrapper86_copies789 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25261 := (publicBatchWrapper86_copies789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25262 := (publicBatchWrapper86_copies789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_389_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row389 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_389_18
  simp only [← c25260, ← c25261, ← c25262] at e_389_18
  have hr := e_389_18
  linear_combination hr

theorem publicBatchWrapper86_f4046 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 389 79) = a (.wire 9 47) * a (.virt 1412) := by
  have c25263 := (publicBatchWrapper86_copies789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25264 := (publicBatchWrapper86_copies789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25265 := (publicBatchWrapper86_copies789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_389_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row389 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_389_19
  simp only [← c25263, ← c25264, ← c25265] at e_389_19
  have hr := e_389_19
  linear_combination hr

theorem publicBatchWrapper86_f4047 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 390 3) = a (.wire 9 47) * a (.virt 1413) := by
  have c25266 := (publicBatchWrapper86_copies789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25267 := (publicBatchWrapper86_copies789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25268 := (publicBatchWrapper86_copies789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_390_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row390 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_390_0
  simp only [← c25266, ← c25267, ← c25268] at e_390_0
  have hr := e_390_0
  linear_combination hr

theorem publicBatchWrapper86_f4048 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 390 7) = a (.wire 9 47) * a (.virt 1414) := by
  have c25269 := (publicBatchWrapper86_copies789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25270 := (publicBatchWrapper86_copies789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25271 := (publicBatchWrapper86_copies789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_390_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row390 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_390_1
  simp only [← c25269, ← c25270, ← c25271] at e_390_1
  have hr := e_390_1
  linear_combination hr

theorem publicBatchWrapper86_f4049 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 390 11) = a (.wire 9 47) * a (.virt 1415) := by
  have c25272 := (publicBatchWrapper86_copies789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25273 := (publicBatchWrapper86_copies789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25274 := (publicBatchWrapper86_copies789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_390_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row390 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_390_2
  simp only [← c25272, ← c25273, ← c25274] at e_390_2
  have hr := e_390_2
  linear_combination hr

theorem publicBatchWrapper86_f4050 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 390 15) = a (.wire 9 47) * a (.virt 1416) := by
  have c25275 := (publicBatchWrapper86_copies789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25276 := (publicBatchWrapper86_copies789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25277 := (publicBatchWrapper86_copies789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_390_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row390 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_390_3
  simp only [← c25275, ← c25276, ← c25277] at e_390_3
  have hr := e_390_3
  linear_combination hr

theorem publicBatchWrapper86_f4051 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 390 19) = a (.wire 9 47) * a (.virt 1417) := by
  have c25278 := (publicBatchWrapper86_copies789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25279 := (publicBatchWrapper86_copies789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c25280 := (publicBatchWrapper86_copies790 a h).1
  have e_390_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row390 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_390_4
  simp only [← c25278, ← c25279, ← c25280] at e_390_4
  have hr := e_390_4
  linear_combination hr

theorem publicBatchWrapper86_f4052 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 390 23) = a (.wire 9 47) * a (.virt 1418) := by
  have c25281 := (publicBatchWrapper86_copies790 a h).2.1
  have c25282 := (publicBatchWrapper86_copies790 a h).2.2.1
  have c25283 := (publicBatchWrapper86_copies790 a h).2.2.2.1
  have e_390_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row390 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_390_5
  simp only [← c25281, ← c25282, ← c25283] at e_390_5
  have hr := e_390_5
  linear_combination hr

theorem publicBatchWrapper86_f4053 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 390 27) = a (.wire 9 47) * a (.virt 1419) := by
  have c25284 := (publicBatchWrapper86_copies790 a h).2.2.2.2.1
  have c25285 := (publicBatchWrapper86_copies790 a h).2.2.2.2.2.1
  have c25286 := (publicBatchWrapper86_copies790 a h).2.2.2.2.2.2.1
  have e_390_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row390 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_390_6
  simp only [← c25284, ← c25285, ← c25286] at e_390_6
  have hr := e_390_6
  linear_combination hr

theorem publicBatchWrapper86_f4054 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 390 31) = a (.wire 9 47) * a (.virt 1420) := by
  have c25287 := (publicBatchWrapper86_copies790 a h).2.2.2.2.2.2.2.1
  have c25288 := (publicBatchWrapper86_copies790 a h).2.2.2.2.2.2.2.2.1
  have c25289 := (publicBatchWrapper86_copies790 a h).2.2.2.2.2.2.2.2.2.1
  have e_390_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row390 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_390_7
  simp only [← c25287, ← c25288, ← c25289] at e_390_7
  have hr := e_390_7
  linear_combination hr

theorem publicBatchWrapper86_f4055 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 390 35) = a (.wire 9 47) * a (.virt 1421) := by
  have c25290 := (publicBatchWrapper86_copies790 a h).2.2.2.2.2.2.2.2.2.2.1
  have c25291 := (publicBatchWrapper86_copies790 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c25292 := (publicBatchWrapper86_copies790 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_390_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row390 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_390_8
  simp only [← c25290, ← c25291, ← c25292] at e_390_8
  have hr := e_390_8
  linear_combination hr

theorem publicBatchWrapper86_f4056 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 390 39) = a (.wire 9 47) * a (.virt 1422) := by
  have c25293 := (publicBatchWrapper86_copies790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25294 := (publicBatchWrapper86_copies790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25295 := (publicBatchWrapper86_copies790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_390_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row390 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_390_9
  simp only [← c25293, ← c25294, ← c25295] at e_390_9
  have hr := e_390_9
  linear_combination hr

theorem publicBatchWrapper86_f4057 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 390 43) = a (.wire 9 47) * a (.virt 1423) := by
  have c25296 := (publicBatchWrapper86_copies790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25297 := (publicBatchWrapper86_copies790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25298 := (publicBatchWrapper86_copies790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_390_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row390 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_390_10
  simp only [← c25296, ← c25297, ← c25298] at e_390_10
  have hr := e_390_10
  linear_combination hr

theorem publicBatchWrapper86_f4058 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 390 47) = a (.wire 9 47) * a (.virt 1424) := by
  have c25299 := (publicBatchWrapper86_copies790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25300 := (publicBatchWrapper86_copies790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25301 := (publicBatchWrapper86_copies790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_390_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row390 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_390_11
  simp only [← c25299, ← c25300, ← c25301] at e_390_11
  have hr := e_390_11
  linear_combination hr

theorem publicBatchWrapper86_f4059 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 390 51) = a (.wire 9 47) * a (.virt 1425) := by
  have c25302 := (publicBatchWrapper86_copies790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25303 := (publicBatchWrapper86_copies790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25304 := (publicBatchWrapper86_copies790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_390_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row390 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_390_12
  simp only [← c25302, ← c25303, ← c25304] at e_390_12
  have hr := e_390_12
  linear_combination hr

theorem publicBatchWrapper86_f4060 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 390 55) = a (.wire 9 47) * a (.virt 1426) := by
  have c25305 := (publicBatchWrapper86_copies790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25306 := (publicBatchWrapper86_copies790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25307 := (publicBatchWrapper86_copies790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_390_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row390 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_390_13
  simp only [← c25305, ← c25306, ← c25307] at e_390_13
  have hr := e_390_13
  linear_combination hr

theorem publicBatchWrapper86_f4061 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 390 59) = a (.wire 9 47) * a (.virt 1427) := by
  have c25308 := (publicBatchWrapper86_copies790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25309 := (publicBatchWrapper86_copies790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25310 := (publicBatchWrapper86_copies790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_390_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row390 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_390_14
  simp only [← c25308, ← c25309, ← c25310] at e_390_14
  have hr := e_390_14
  linear_combination hr

theorem publicBatchWrapper86_f4062 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 390 63) = a (.wire 9 47) * a (.virt 1428) := by
  have c25311 := (publicBatchWrapper86_copies790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c25312 := (publicBatchWrapper86_copies791 a h).1
  have c25313 := (publicBatchWrapper86_copies791 a h).2.1
  have e_390_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row390 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_390_15
  simp only [← c25311, ← c25312, ← c25313] at e_390_15
  have hr := e_390_15
  linear_combination hr

theorem publicBatchWrapper86_f4063 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 390 67) = a (.wire 9 47) * a (.virt 1429) := by
  have c25314 := (publicBatchWrapper86_copies791 a h).2.2.1
  have c25315 := (publicBatchWrapper86_copies791 a h).2.2.2.1
  have c25316 := (publicBatchWrapper86_copies791 a h).2.2.2.2.1
  have e_390_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row390 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_390_16
  simp only [← c25314, ← c25315, ← c25316] at e_390_16
  have hr := e_390_16
  linear_combination hr

theorem publicBatchWrapper86_f4064 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 390 71) = a (.wire 9 47) * a (.virt 1430) := by
  have c25317 := (publicBatchWrapper86_copies791 a h).2.2.2.2.2.1
  have c25318 := (publicBatchWrapper86_copies791 a h).2.2.2.2.2.2.1
  have c25319 := (publicBatchWrapper86_copies791 a h).2.2.2.2.2.2.2.1
  have e_390_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row390 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_390_17
  simp only [← c25317, ← c25318, ← c25319] at e_390_17
  have hr := e_390_17
  linear_combination hr

theorem publicBatchWrapper86_f4065 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 390 75) = a (.wire 9 47) * a (.virt 1431) := by
  have c25320 := (publicBatchWrapper86_copies791 a h).2.2.2.2.2.2.2.2.1
  have c25321 := (publicBatchWrapper86_copies791 a h).2.2.2.2.2.2.2.2.2.1
  have c25322 := (publicBatchWrapper86_copies791 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_390_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row390 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_390_18
  simp only [← c25320, ← c25321, ← c25322] at e_390_18
  have hr := e_390_18
  linear_combination hr

theorem publicBatchWrapper86_f4066 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 390 79) = a (.wire 9 47) * a (.virt 1432) := by
  have c25323 := (publicBatchWrapper86_copies791 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c25324 := (publicBatchWrapper86_copies791 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25325 := (publicBatchWrapper86_copies791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_390_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row390 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_390_19
  simp only [← c25323, ← c25324, ← c25325] at e_390_19
  have hr := e_390_19
  linear_combination hr

theorem publicBatchWrapper86_f4067 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 391 3) = a (.wire 9 47) * a (.virt 1433) := by
  have c25326 := (publicBatchWrapper86_copies791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25327 := (publicBatchWrapper86_copies791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25328 := (publicBatchWrapper86_copies791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_391_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row391 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_391_0
  simp only [← c25326, ← c25327, ← c25328] at e_391_0
  have hr := e_391_0
  linear_combination hr

theorem publicBatchWrapper86_f4068 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 391 7) = a (.wire 9 47) * a (.virt 1434) := by
  have c25329 := (publicBatchWrapper86_copies791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25330 := (publicBatchWrapper86_copies791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25331 := (publicBatchWrapper86_copies791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_391_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row391 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_391_1
  simp only [← c25329, ← c25330, ← c25331] at e_391_1
  have hr := e_391_1
  linear_combination hr

theorem publicBatchWrapper86_f4069 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 391 11) = a (.wire 9 47) * a (.virt 1435) := by
  have c25332 := (publicBatchWrapper86_copies791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25333 := (publicBatchWrapper86_copies791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25334 := (publicBatchWrapper86_copies791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_391_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row391 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_391_2
  simp only [← c25332, ← c25333, ← c25334] at e_391_2
  have hr := e_391_2
  linear_combination hr

theorem publicBatchWrapper86_f4070 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 391 15) = a (.wire 9 47) * a (.virt 1436) := by
  have c25335 := (publicBatchWrapper86_copies791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25336 := (publicBatchWrapper86_copies791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25337 := (publicBatchWrapper86_copies791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_391_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row391 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_391_3
  simp only [← c25335, ← c25336, ← c25337] at e_391_3
  have hr := e_391_3
  linear_combination hr

theorem publicBatchWrapper86_f4071 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 391 19) = a (.wire 9 47) * a (.virt 1437) := by
  have c25338 := (publicBatchWrapper86_copies791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25339 := (publicBatchWrapper86_copies791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25340 := (publicBatchWrapper86_copies791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_391_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row391 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_391_4
  simp only [← c25338, ← c25339, ← c25340] at e_391_4
  have hr := e_391_4
  linear_combination hr

theorem publicBatchWrapper86_f4072 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 391 23) = a (.wire 9 47) * a (.virt 1438) := by
  have c25341 := (publicBatchWrapper86_copies791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25342 := (publicBatchWrapper86_copies791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25343 := (publicBatchWrapper86_copies791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_391_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row391 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_391_5
  simp only [← c25341, ← c25342, ← c25343] at e_391_5
  have hr := e_391_5
  linear_combination hr

theorem publicBatchWrapper86_f4073 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 391 27) = a (.wire 9 47) * a (.virt 1439) := by
  have c25344 := (publicBatchWrapper86_copies792 a h).1
  have c25345 := (publicBatchWrapper86_copies792 a h).2.1
  have c25346 := (publicBatchWrapper86_copies792 a h).2.2.1
  have e_391_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row391 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_391_6
  simp only [← c25344, ← c25345, ← c25346] at e_391_6
  have hr := e_391_6
  linear_combination hr

theorem publicBatchWrapper86_f4074 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 391 31) = a (.wire 9 47) * a (.virt 1440) := by
  have c25347 := (publicBatchWrapper86_copies792 a h).2.2.2.1
  have c25348 := (publicBatchWrapper86_copies792 a h).2.2.2.2.1
  have c25349 := (publicBatchWrapper86_copies792 a h).2.2.2.2.2.1
  have e_391_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row391 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_391_7
  simp only [← c25347, ← c25348, ← c25349] at e_391_7
  have hr := e_391_7
  linear_combination hr

theorem publicBatchWrapper86_f4075 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 391 35) = a (.wire 9 47) * a (.virt 1441) := by
  have c25350 := (publicBatchWrapper86_copies792 a h).2.2.2.2.2.2.1
  have c25351 := (publicBatchWrapper86_copies792 a h).2.2.2.2.2.2.2.1
  have c25352 := (publicBatchWrapper86_copies792 a h).2.2.2.2.2.2.2.2.1
  have e_391_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row391 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_391_8
  simp only [← c25350, ← c25351, ← c25352] at e_391_8
  have hr := e_391_8
  linear_combination hr

theorem publicBatchWrapper86_f4076 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 391 39) = a (.wire 9 47) * a (.virt 1442) := by
  have c25353 := (publicBatchWrapper86_copies792 a h).2.2.2.2.2.2.2.2.2.1
  have c25354 := (publicBatchWrapper86_copies792 a h).2.2.2.2.2.2.2.2.2.2.1
  have c25355 := (publicBatchWrapper86_copies792 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_391_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row391 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_391_9
  simp only [← c25353, ← c25354, ← c25355] at e_391_9
  have hr := e_391_9
  linear_combination hr

theorem publicBatchWrapper86_f4077 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 391 43) = a (.wire 9 47) * a (.virt 1443) := by
  have c25356 := (publicBatchWrapper86_copies792 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25357 := (publicBatchWrapper86_copies792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25358 := (publicBatchWrapper86_copies792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_391_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row391 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_391_10
  simp only [← c25356, ← c25357, ← c25358] at e_391_10
  have hr := e_391_10
  linear_combination hr

theorem publicBatchWrapper86_f4078 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 391 47) = a (.wire 9 47) * a (.virt 1444) := by
  have c25359 := (publicBatchWrapper86_copies792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25360 := (publicBatchWrapper86_copies792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25361 := (publicBatchWrapper86_copies792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_391_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row391 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_391_11
  simp only [← c25359, ← c25360, ← c25361] at e_391_11
  have hr := e_391_11
  linear_combination hr

theorem publicBatchWrapper86_f4079 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 391 51) = a (.wire 9 47) * a (.virt 1445) := by
  have c25362 := (publicBatchWrapper86_copies792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25363 := (publicBatchWrapper86_copies792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25364 := (publicBatchWrapper86_copies792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_391_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row391 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_391_12
  simp only [← c25362, ← c25363, ← c25364] at e_391_12
  have hr := e_391_12
  linear_combination hr

theorem publicBatchWrapper86_f4080 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 391 55) = a (.wire 9 47) * a (.virt 1446) := by
  have c25365 := (publicBatchWrapper86_copies792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25366 := (publicBatchWrapper86_copies792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25367 := (publicBatchWrapper86_copies792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_391_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row391 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_391_13
  simp only [← c25365, ← c25366, ← c25367] at e_391_13
  have hr := e_391_13
  linear_combination hr

theorem publicBatchWrapper86_f4081 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 391 59) = a (.wire 9 47) * a (.virt 1447) := by
  have c25368 := (publicBatchWrapper86_copies792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25369 := (publicBatchWrapper86_copies792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25370 := (publicBatchWrapper86_copies792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_391_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row391 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_391_14
  simp only [← c25368, ← c25369, ← c25370] at e_391_14
  have hr := e_391_14
  linear_combination hr

theorem publicBatchWrapper86_f4082 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 391 63) = a (.wire 9 47) * a (.virt 1448) := by
  have c25371 := (publicBatchWrapper86_copies792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25372 := (publicBatchWrapper86_copies792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25373 := (publicBatchWrapper86_copies792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_391_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row391 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_391_15
  simp only [← c25371, ← c25372, ← c25373] at e_391_15
  have hr := e_391_15
  linear_combination hr

theorem publicBatchWrapper86_f4083 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 391 67) = a (.wire 9 47) * a (.virt 1449) := by
  have c25374 := (publicBatchWrapper86_copies792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25375 := (publicBatchWrapper86_copies792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c25376 := (publicBatchWrapper86_copies793 a h).1
  have e_391_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row391 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_391_16
  simp only [← c25374, ← c25375, ← c25376] at e_391_16
  have hr := e_391_16
  linear_combination hr

theorem publicBatchWrapper86_f4084 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 391 71) = a (.wire 9 47) * a (.virt 1450) := by
  have c25377 := (publicBatchWrapper86_copies793 a h).2.1
  have c25378 := (publicBatchWrapper86_copies793 a h).2.2.1
  have c25379 := (publicBatchWrapper86_copies793 a h).2.2.2.1
  have e_391_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row391 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_391_17
  simp only [← c25377, ← c25378, ← c25379] at e_391_17
  have hr := e_391_17
  linear_combination hr

theorem publicBatchWrapper86_f4085 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 391 75) = a (.wire 9 47) * a (.virt 1451) := by
  have c25380 := (publicBatchWrapper86_copies793 a h).2.2.2.2.1
  have c25381 := (publicBatchWrapper86_copies793 a h).2.2.2.2.2.1
  have c25382 := (publicBatchWrapper86_copies793 a h).2.2.2.2.2.2.1
  have e_391_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row391 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_391_18
  simp only [← c25380, ← c25381, ← c25382] at e_391_18
  have hr := e_391_18
  linear_combination hr

theorem publicBatchWrapper86_f4086 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 391 79) = a (.wire 9 47) * a (.virt 1452) := by
  have c25383 := (publicBatchWrapper86_copies793 a h).2.2.2.2.2.2.2.1
  have c25384 := (publicBatchWrapper86_copies793 a h).2.2.2.2.2.2.2.2.1
  have c25385 := (publicBatchWrapper86_copies793 a h).2.2.2.2.2.2.2.2.2.1
  have e_391_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row391 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_391_19
  simp only [← c25383, ← c25384, ← c25385] at e_391_19
  have hr := e_391_19
  linear_combination hr

theorem publicBatchWrapper86_f4087 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 392 3) = a (.wire 9 47) * a (.virt 1453) := by
  have c25386 := (publicBatchWrapper86_copies793 a h).2.2.2.2.2.2.2.2.2.2.1
  have c25387 := (publicBatchWrapper86_copies793 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c25388 := (publicBatchWrapper86_copies793 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_392_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row392 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_392_0
  simp only [← c25386, ← c25387, ← c25388] at e_392_0
  have hr := e_392_0
  linear_combination hr

theorem publicBatchWrapper86_f4088 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 392 7) = a (.wire 9 47) * a (.virt 1454) := by
  have c25389 := (publicBatchWrapper86_copies793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25390 := (publicBatchWrapper86_copies793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25391 := (publicBatchWrapper86_copies793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_392_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row392 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_392_1
  simp only [← c25389, ← c25390, ← c25391] at e_392_1
  have hr := e_392_1
  linear_combination hr

theorem publicBatchWrapper86_f4089 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 392 11) = a (.wire 9 47) * a (.virt 1455) := by
  have c25392 := (publicBatchWrapper86_copies793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25393 := (publicBatchWrapper86_copies793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25394 := (publicBatchWrapper86_copies793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_392_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row392 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_392_2
  simp only [← c25392, ← c25393, ← c25394] at e_392_2
  have hr := e_392_2
  linear_combination hr

theorem publicBatchWrapper86_f4090 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 392 15) = a (.wire 9 47) * a (.virt 1456) := by
  have c25395 := (publicBatchWrapper86_copies793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25396 := (publicBatchWrapper86_copies793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25397 := (publicBatchWrapper86_copies793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_392_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row392 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_392_3
  simp only [← c25395, ← c25396, ← c25397] at e_392_3
  have hr := e_392_3
  linear_combination hr

theorem publicBatchWrapper86_f4091 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 392 19) = a (.wire 9 47) * a (.virt 1457) := by
  have c25398 := (publicBatchWrapper86_copies793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25399 := (publicBatchWrapper86_copies793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25400 := (publicBatchWrapper86_copies793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_392_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row392 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_392_4
  simp only [← c25398, ← c25399, ← c25400] at e_392_4
  have hr := e_392_4
  linear_combination hr

theorem publicBatchWrapper86_f4092 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 392 23) = a (.wire 9 47) * a (.virt 1458) := by
  have c25401 := (publicBatchWrapper86_copies793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25402 := (publicBatchWrapper86_copies793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25403 := (publicBatchWrapper86_copies793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_392_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row392 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_392_5
  simp only [← c25401, ← c25402, ← c25403] at e_392_5
  have hr := e_392_5
  linear_combination hr

theorem publicBatchWrapper86_f4093 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 392 27) = a (.wire 9 47) * a (.virt 1459) := by
  have c25404 := (publicBatchWrapper86_copies793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25405 := (publicBatchWrapper86_copies793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25406 := (publicBatchWrapper86_copies793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_392_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row392 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_392_6
  simp only [← c25404, ← c25405, ← c25406] at e_392_6
  have hr := e_392_6
  linear_combination hr

theorem publicBatchWrapper86_f4094 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 392 31) = a (.wire 9 47) * a (.virt 1460) := by
  have c25407 := (publicBatchWrapper86_copies793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c25408 := (publicBatchWrapper86_copies794 a h).1
  have c25409 := (publicBatchWrapper86_copies794 a h).2.1
  have e_392_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row392 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_392_7
  simp only [← c25407, ← c25408, ← c25409] at e_392_7
  have hr := e_392_7
  linear_combination hr

theorem publicBatchWrapper86_f4095 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 392 35) = a (.wire 9 47) * a (.virt 1461) := by
  have c25410 := (publicBatchWrapper86_copies794 a h).2.2.1
  have c25411 := (publicBatchWrapper86_copies794 a h).2.2.2.1
  have c25412 := (publicBatchWrapper86_copies794 a h).2.2.2.2.1
  have e_392_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row392 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_392_8
  simp only [← c25410, ← c25411, ← c25412] at e_392_8
  have hr := e_392_8
  linear_combination hr

theorem publicBatchWrapper86_f4096 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 392 39) = a (.wire 9 47) * a (.virt 1462) := by
  have c25413 := (publicBatchWrapper86_copies794 a h).2.2.2.2.2.1
  have c25414 := (publicBatchWrapper86_copies794 a h).2.2.2.2.2.2.1
  have c25415 := (publicBatchWrapper86_copies794 a h).2.2.2.2.2.2.2.1
  have e_392_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row392 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_392_9
  simp only [← c25413, ← c25414, ← c25415] at e_392_9
  have hr := e_392_9
  linear_combination hr

theorem publicBatchWrapper86_f4097 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 392 43) = a (.wire 9 47) * a (.virt 1463) := by
  have c25416 := (publicBatchWrapper86_copies794 a h).2.2.2.2.2.2.2.2.1
  have c25417 := (publicBatchWrapper86_copies794 a h).2.2.2.2.2.2.2.2.2.1
  have c25418 := (publicBatchWrapper86_copies794 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_392_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row392 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_392_10
  simp only [← c25416, ← c25417, ← c25418] at e_392_10
  have hr := e_392_10
  linear_combination hr

theorem publicBatchWrapper86_f4098 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 392 47) = a (.wire 9 47) * a (.virt 1464) := by
  have c25419 := (publicBatchWrapper86_copies794 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c25420 := (publicBatchWrapper86_copies794 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25421 := (publicBatchWrapper86_copies794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_392_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row392 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_392_11
  simp only [← c25419, ← c25420, ← c25421] at e_392_11
  have hr := e_392_11
  linear_combination hr

theorem publicBatchWrapper86_f4099 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 392 51) = a (.wire 9 47) * a (.virt 1465) := by
  have c25422 := (publicBatchWrapper86_copies794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25423 := (publicBatchWrapper86_copies794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25424 := (publicBatchWrapper86_copies794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_392_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row392 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_392_12
  simp only [← c25422, ← c25423, ← c25424] at e_392_12
  have hr := e_392_12
  linear_combination hr

theorem publicBatchWrapper86_f4100 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 392 55) = a (.wire 9 47) * a (.virt 1466) := by
  have c25425 := (publicBatchWrapper86_copies794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25426 := (publicBatchWrapper86_copies794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25427 := (publicBatchWrapper86_copies794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_392_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row392 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_392_13
  simp only [← c25425, ← c25426, ← c25427] at e_392_13
  have hr := e_392_13
  linear_combination hr

theorem publicBatchWrapper86_f4101 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 392 59) = a (.wire 9 47) * a (.virt 1467) := by
  have c25428 := (publicBatchWrapper86_copies794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25429 := (publicBatchWrapper86_copies794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25430 := (publicBatchWrapper86_copies794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_392_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row392 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_392_14
  simp only [← c25428, ← c25429, ← c25430] at e_392_14
  have hr := e_392_14
  linear_combination hr

theorem publicBatchWrapper86_f4102 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 392 63) = a (.wire 9 47) * a (.virt 1468) := by
  have c25431 := (publicBatchWrapper86_copies794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25432 := (publicBatchWrapper86_copies794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25433 := (publicBatchWrapper86_copies794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_392_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row392 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_392_15
  simp only [← c25431, ← c25432, ← c25433] at e_392_15
  have hr := e_392_15
  linear_combination hr

theorem publicBatchWrapper86_f4103 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 392 67) = a (.wire 9 47) * a (.virt 1469) := by
  have c25434 := (publicBatchWrapper86_copies794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25435 := (publicBatchWrapper86_copies794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25436 := (publicBatchWrapper86_copies794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_392_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row392 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_392_16
  simp only [← c25434, ← c25435, ← c25436] at e_392_16
  have hr := e_392_16
  linear_combination hr

theorem publicBatchWrapper86_f4104 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 392 71) = a (.wire 9 47) * a (.virt 1470) := by
  have c25437 := (publicBatchWrapper86_copies794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25438 := (publicBatchWrapper86_copies794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25439 := (publicBatchWrapper86_copies794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_392_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row392 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_392_17
  simp only [← c25437, ← c25438, ← c25439] at e_392_17
  have hr := e_392_17
  linear_combination hr

theorem publicBatchWrapper86_f4105 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 392 75) = a (.wire 9 47) * a (.virt 1471) := by
  have c25440 := (publicBatchWrapper86_copies795 a h).1
  have c25441 := (publicBatchWrapper86_copies795 a h).2.1
  have c25442 := (publicBatchWrapper86_copies795 a h).2.2.1
  have e_392_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row392 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_392_18
  simp only [← c25440, ← c25441, ← c25442] at e_392_18
  have hr := e_392_18
  linear_combination hr

theorem publicBatchWrapper86_f4106 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 392 79) = a (.wire 9 47) * a (.virt 1472) := by
  have c25443 := (publicBatchWrapper86_copies795 a h).2.2.2.1
  have c25444 := (publicBatchWrapper86_copies795 a h).2.2.2.2.1
  have c25445 := (publicBatchWrapper86_copies795 a h).2.2.2.2.2.1
  have e_392_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row392 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_392_19
  simp only [← c25443, ← c25444, ← c25445] at e_392_19
  have hr := e_392_19
  linear_combination hr

theorem publicBatchWrapper86_f4107 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 393 3) = a (.wire 9 47) * a (.virt 1473) := by
  have c25446 := (publicBatchWrapper86_copies795 a h).2.2.2.2.2.2.1
  have c25447 := (publicBatchWrapper86_copies795 a h).2.2.2.2.2.2.2.1
  have c25448 := (publicBatchWrapper86_copies795 a h).2.2.2.2.2.2.2.2.1
  have e_393_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row393 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_393_0
  simp only [← c25446, ← c25447, ← c25448] at e_393_0
  have hr := e_393_0
  linear_combination hr

theorem publicBatchWrapper86_f4108 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 393 7) = a (.wire 9 47) * a (.virt 1474) := by
  have c25449 := (publicBatchWrapper86_copies795 a h).2.2.2.2.2.2.2.2.2.1
  have c25450 := (publicBatchWrapper86_copies795 a h).2.2.2.2.2.2.2.2.2.2.1
  have c25451 := (publicBatchWrapper86_copies795 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_393_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row393 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_393_1
  simp only [← c25449, ← c25450, ← c25451] at e_393_1
  have hr := e_393_1
  linear_combination hr

theorem publicBatchWrapper86_f4109 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 393 11) = a (.wire 9 47) * a (.virt 1475) := by
  have c25452 := (publicBatchWrapper86_copies795 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25453 := (publicBatchWrapper86_copies795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25454 := (publicBatchWrapper86_copies795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_393_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row393 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_393_2
  simp only [← c25452, ← c25453, ← c25454] at e_393_2
  have hr := e_393_2
  linear_combination hr

theorem publicBatchWrapper86_f4110 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 393 15) = a (.wire 9 47) * a (.virt 1476) := by
  have c25455 := (publicBatchWrapper86_copies795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25456 := (publicBatchWrapper86_copies795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25457 := (publicBatchWrapper86_copies795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_393_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row393 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_393_3
  simp only [← c25455, ← c25456, ← c25457] at e_393_3
  have hr := e_393_3
  linear_combination hr

theorem publicBatchWrapper86_f4111 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 393 19) = a (.wire 9 47) * a (.virt 1477) := by
  have c25458 := (publicBatchWrapper86_copies795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25459 := (publicBatchWrapper86_copies795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25460 := (publicBatchWrapper86_copies795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_393_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row393 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_393_4
  simp only [← c25458, ← c25459, ← c25460] at e_393_4
  have hr := e_393_4
  linear_combination hr

theorem publicBatchWrapper86_f4112 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 393 23) = a (.wire 9 47) * a (.virt 1478) := by
  have c25461 := (publicBatchWrapper86_copies795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25462 := (publicBatchWrapper86_copies795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25463 := (publicBatchWrapper86_copies795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_393_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row393 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_393_5
  simp only [← c25461, ← c25462, ← c25463] at e_393_5
  have hr := e_393_5
  linear_combination hr

theorem publicBatchWrapper86_f4113 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 393 27) = a (.wire 9 47) * a (.virt 1479) := by
  have c25464 := (publicBatchWrapper86_copies795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25465 := (publicBatchWrapper86_copies795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25466 := (publicBatchWrapper86_copies795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_393_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row393 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_393_6
  simp only [← c25464, ← c25465, ← c25466] at e_393_6
  have hr := e_393_6
  linear_combination hr

theorem publicBatchWrapper86_f4114 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 393 31) = a (.wire 9 47) * a (.virt 1480) := by
  have c25467 := (publicBatchWrapper86_copies795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25468 := (publicBatchWrapper86_copies795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25469 := (publicBatchWrapper86_copies795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_393_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row393 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_393_7
  simp only [← c25467, ← c25468, ← c25469] at e_393_7
  have hr := e_393_7
  linear_combination hr

theorem publicBatchWrapper86_f4115 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 393 35) = a (.wire 9 47) * a (.virt 1481) := by
  have c25470 := (publicBatchWrapper86_copies795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25471 := (publicBatchWrapper86_copies795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c25472 := (publicBatchWrapper86_copies796 a h).1
  have e_393_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row393 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_393_8
  simp only [← c25470, ← c25471, ← c25472] at e_393_8
  have hr := e_393_8
  linear_combination hr

theorem publicBatchWrapper86_f4116 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 393 39) = a (.wire 9 47) * a (.virt 1482) := by
  have c25473 := (publicBatchWrapper86_copies796 a h).2.1
  have c25474 := (publicBatchWrapper86_copies796 a h).2.2.1
  have c25475 := (publicBatchWrapper86_copies796 a h).2.2.2.1
  have e_393_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row393 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_393_9
  simp only [← c25473, ← c25474, ← c25475] at e_393_9
  have hr := e_393_9
  linear_combination hr

theorem publicBatchWrapper86_f4117 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 393 43) = a (.wire 9 47) * a (.virt 1483) := by
  have c25476 := (publicBatchWrapper86_copies796 a h).2.2.2.2.1
  have c25477 := (publicBatchWrapper86_copies796 a h).2.2.2.2.2.1
  have c25478 := (publicBatchWrapper86_copies796 a h).2.2.2.2.2.2.1
  have e_393_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row393 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_393_10
  simp only [← c25476, ← c25477, ← c25478] at e_393_10
  have hr := e_393_10
  linear_combination hr

theorem publicBatchWrapper86_f4118 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 393 47) = a (.wire 9 47) * a (.virt 1484) := by
  have c25479 := (publicBatchWrapper86_copies796 a h).2.2.2.2.2.2.2.1
  have c25480 := (publicBatchWrapper86_copies796 a h).2.2.2.2.2.2.2.2.1
  have c25481 := (publicBatchWrapper86_copies796 a h).2.2.2.2.2.2.2.2.2.1
  have e_393_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row393 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_393_11
  simp only [← c25479, ← c25480, ← c25481] at e_393_11
  have hr := e_393_11
  linear_combination hr

theorem publicBatchWrapper86_f4119 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 393 51) = a (.wire 9 47) * a (.virt 1485) := by
  have c25482 := (publicBatchWrapper86_copies796 a h).2.2.2.2.2.2.2.2.2.2.1
  have c25483 := (publicBatchWrapper86_copies796 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c25484 := (publicBatchWrapper86_copies796 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_393_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row393 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_393_12
  simp only [← c25482, ← c25483, ← c25484] at e_393_12
  have hr := e_393_12
  linear_combination hr

theorem publicBatchWrapper86_f4120 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 393 55) = a (.wire 9 47) * a (.virt 1486) := by
  have c25485 := (publicBatchWrapper86_copies796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25486 := (publicBatchWrapper86_copies796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25487 := (publicBatchWrapper86_copies796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_393_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row393 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_393_13
  simp only [← c25485, ← c25486, ← c25487] at e_393_13
  have hr := e_393_13
  linear_combination hr

theorem publicBatchWrapper86_f4121 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 393 59) = a (.wire 9 47) * a (.virt 1487) := by
  have c25488 := (publicBatchWrapper86_copies796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25489 := (publicBatchWrapper86_copies796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25490 := (publicBatchWrapper86_copies796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_393_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row393 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_393_14
  simp only [← c25488, ← c25489, ← c25490] at e_393_14
  have hr := e_393_14
  linear_combination hr

theorem publicBatchWrapper86_f4122 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 393 63) = a (.wire 9 47) * a (.virt 1488) := by
  have c25491 := (publicBatchWrapper86_copies796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25492 := (publicBatchWrapper86_copies796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25493 := (publicBatchWrapper86_copies796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_393_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row393 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_393_15
  simp only [← c25491, ← c25492, ← c25493] at e_393_15
  have hr := e_393_15
  linear_combination hr

theorem publicBatchWrapper86_f4123 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 393 67) = a (.wire 9 47) * a (.virt 1489) := by
  have c25494 := (publicBatchWrapper86_copies796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25495 := (publicBatchWrapper86_copies796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25496 := (publicBatchWrapper86_copies796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_393_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row393 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_393_16
  simp only [← c25494, ← c25495, ← c25496] at e_393_16
  have hr := e_393_16
  linear_combination hr

theorem publicBatchWrapper86_f4124 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 393 71) = a (.wire 9 47) * a (.virt 1490) := by
  have c25497 := (publicBatchWrapper86_copies796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25498 := (publicBatchWrapper86_copies796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25499 := (publicBatchWrapper86_copies796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_393_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row393 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_393_17
  simp only [← c25497, ← c25498, ← c25499] at e_393_17
  have hr := e_393_17
  linear_combination hr

theorem publicBatchWrapper86_f4125 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 393 75) = a (.wire 9 47) * a (.virt 1491) := by
  have c25500 := (publicBatchWrapper86_copies796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25501 := (publicBatchWrapper86_copies796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25502 := (publicBatchWrapper86_copies796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_393_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row393 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_393_18
  simp only [← c25500, ← c25501, ← c25502] at e_393_18
  have hr := e_393_18
  linear_combination hr

theorem publicBatchWrapper86_f4126 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 393 79) = a (.wire 9 47) * a (.virt 1492) := by
  have c25503 := (publicBatchWrapper86_copies796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c25504 := (publicBatchWrapper86_copies797 a h).1
  have c25505 := (publicBatchWrapper86_copies797 a h).2.1
  have e_393_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row393 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_393_19
  simp only [← c25503, ← c25504, ← c25505] at e_393_19
  have hr := e_393_19
  linear_combination hr

theorem publicBatchWrapper86_f4127 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 394 3) = a (.wire 9 47) * a (.virt 1493) := by
  have c25506 := (publicBatchWrapper86_copies797 a h).2.2.1
  have c25507 := (publicBatchWrapper86_copies797 a h).2.2.2.1
  have c25508 := (publicBatchWrapper86_copies797 a h).2.2.2.2.1
  have e_394_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row394 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_394_0
  simp only [← c25506, ← c25507, ← c25508] at e_394_0
  have hr := e_394_0
  linear_combination hr

theorem publicBatchWrapper86_f4128 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 394 7) = a (.wire 9 47) * a (.virt 1494) := by
  have c25509 := (publicBatchWrapper86_copies797 a h).2.2.2.2.2.1
  have c25510 := (publicBatchWrapper86_copies797 a h).2.2.2.2.2.2.1
  have c25511 := (publicBatchWrapper86_copies797 a h).2.2.2.2.2.2.2.1
  have e_394_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row394 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_394_1
  simp only [← c25509, ← c25510, ← c25511] at e_394_1
  have hr := e_394_1
  linear_combination hr

theorem publicBatchWrapper86_f4129 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 394 11) = a (.wire 9 47) * a (.virt 1495) := by
  have c25512 := (publicBatchWrapper86_copies797 a h).2.2.2.2.2.2.2.2.1
  have c25513 := (publicBatchWrapper86_copies797 a h).2.2.2.2.2.2.2.2.2.1
  have c25514 := (publicBatchWrapper86_copies797 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_394_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row394 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_394_2
  simp only [← c25512, ← c25513, ← c25514] at e_394_2
  have hr := e_394_2
  linear_combination hr

theorem publicBatchWrapper86_f4130 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 394 15) = a (.wire 9 47) * a (.virt 1496) := by
  have c25515 := (publicBatchWrapper86_copies797 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c25516 := (publicBatchWrapper86_copies797 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25517 := (publicBatchWrapper86_copies797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_394_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row394 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_394_3
  simp only [← c25515, ← c25516, ← c25517] at e_394_3
  have hr := e_394_3
  linear_combination hr

theorem publicBatchWrapper86_f4131 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 394 19) = a (.wire 9 47) * a (.virt 1497) := by
  have c25518 := (publicBatchWrapper86_copies797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25519 := (publicBatchWrapper86_copies797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25520 := (publicBatchWrapper86_copies797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_394_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row394 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_394_4
  simp only [← c25518, ← c25519, ← c25520] at e_394_4
  have hr := e_394_4
  linear_combination hr

theorem publicBatchWrapper86_f4132 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 394 23) = a (.wire 9 47) * a (.virt 1498) := by
  have c25521 := (publicBatchWrapper86_copies797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25522 := (publicBatchWrapper86_copies797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25523 := (publicBatchWrapper86_copies797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_394_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row394 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_394_5
  simp only [← c25521, ← c25522, ← c25523] at e_394_5
  have hr := e_394_5
  linear_combination hr

theorem publicBatchWrapper86_f4133 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 394 27) = a (.wire 9 47) * a (.virt 1499) := by
  have c25524 := (publicBatchWrapper86_copies797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25525 := (publicBatchWrapper86_copies797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25526 := (publicBatchWrapper86_copies797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_394_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row394 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_394_6
  simp only [← c25524, ← c25525, ← c25526] at e_394_6
  have hr := e_394_6
  linear_combination hr

theorem publicBatchWrapper86_f4134 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 394 31) = a (.wire 9 47) * a (.virt 1500) := by
  have c25527 := (publicBatchWrapper86_copies797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25528 := (publicBatchWrapper86_copies797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25529 := (publicBatchWrapper86_copies797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_394_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row394 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_394_7
  simp only [← c25527, ← c25528, ← c25529] at e_394_7
  have hr := e_394_7
  linear_combination hr

theorem publicBatchWrapper86_f4135 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 394 35) = a (.wire 9 47) * a (.virt 1501) := by
  have c25530 := (publicBatchWrapper86_copies797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25531 := (publicBatchWrapper86_copies797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25532 := (publicBatchWrapper86_copies797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_394_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row394 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_394_8
  simp only [← c25530, ← c25531, ← c25532] at e_394_8
  have hr := e_394_8
  linear_combination hr

theorem publicBatchWrapper86_f4136 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 394 39) = a (.wire 9 47) * a (.virt 1502) := by
  have c25533 := (publicBatchWrapper86_copies797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25534 := (publicBatchWrapper86_copies797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25535 := (publicBatchWrapper86_copies797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_394_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row394 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_394_9
  simp only [← c25533, ← c25534, ← c25535] at e_394_9
  have hr := e_394_9
  linear_combination hr

theorem publicBatchWrapper86_f4137 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 394 43) = a (.wire 9 47) * a (.virt 1503) := by
  have c25536 := (publicBatchWrapper86_copies798 a h).1
  have c25537 := (publicBatchWrapper86_copies798 a h).2.1
  have c25538 := (publicBatchWrapper86_copies798 a h).2.2.1
  have e_394_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row394 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_394_10
  simp only [← c25536, ← c25537, ← c25538] at e_394_10
  have hr := e_394_10
  linear_combination hr

theorem publicBatchWrapper86_f4138 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 394 47) = a (.wire 9 47) * a (.virt 1504) := by
  have c25539 := (publicBatchWrapper86_copies798 a h).2.2.2.1
  have c25540 := (publicBatchWrapper86_copies798 a h).2.2.2.2.1
  have c25541 := (publicBatchWrapper86_copies798 a h).2.2.2.2.2.1
  have e_394_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row394 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_394_11
  simp only [← c25539, ← c25540, ← c25541] at e_394_11
  have hr := e_394_11
  linear_combination hr

theorem publicBatchWrapper86_f4139 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 394 51) = a (.wire 9 47) * a (.virt 1505) := by
  have c25542 := (publicBatchWrapper86_copies798 a h).2.2.2.2.2.2.1
  have c25543 := (publicBatchWrapper86_copies798 a h).2.2.2.2.2.2.2.1
  have c25544 := (publicBatchWrapper86_copies798 a h).2.2.2.2.2.2.2.2.1
  have e_394_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row394 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_394_12
  simp only [← c25542, ← c25543, ← c25544] at e_394_12
  have hr := e_394_12
  linear_combination hr

theorem publicBatchWrapper86_f4140 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 394 55) = a (.wire 9 47) * a (.virt 1506) := by
  have c25545 := (publicBatchWrapper86_copies798 a h).2.2.2.2.2.2.2.2.2.1
  have c25546 := (publicBatchWrapper86_copies798 a h).2.2.2.2.2.2.2.2.2.2.1
  have c25547 := (publicBatchWrapper86_copies798 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_394_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row394 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_394_13
  simp only [← c25545, ← c25546, ← c25547] at e_394_13
  have hr := e_394_13
  linear_combination hr

theorem publicBatchWrapper86_f4141 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 394 59) = a (.wire 9 47) * a (.virt 1507) := by
  have c25548 := (publicBatchWrapper86_copies798 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25549 := (publicBatchWrapper86_copies798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25550 := (publicBatchWrapper86_copies798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_394_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row394 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_394_14
  simp only [← c25548, ← c25549, ← c25550] at e_394_14
  have hr := e_394_14
  linear_combination hr

theorem publicBatchWrapper86_f4142 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 394 63) = a (.wire 9 47) * a (.virt 1508) := by
  have c25551 := (publicBatchWrapper86_copies798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25552 := (publicBatchWrapper86_copies798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25553 := (publicBatchWrapper86_copies798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_394_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row394 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_394_15
  simp only [← c25551, ← c25552, ← c25553] at e_394_15
  have hr := e_394_15
  linear_combination hr

theorem publicBatchWrapper86_f4143 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 394 67) = a (.wire 9 47) * a (.virt 1509) := by
  have c25554 := (publicBatchWrapper86_copies798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25555 := (publicBatchWrapper86_copies798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25556 := (publicBatchWrapper86_copies798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_394_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row394 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_394_16
  simp only [← c25554, ← c25555, ← c25556] at e_394_16
  have hr := e_394_16
  linear_combination hr

theorem publicBatchWrapper86_f4144 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 394 71) = a (.wire 9 47) * a (.virt 1510) := by
  have c25557 := (publicBatchWrapper86_copies798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25558 := (publicBatchWrapper86_copies798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25559 := (publicBatchWrapper86_copies798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_394_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row394 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_394_17
  simp only [← c25557, ← c25558, ← c25559] at e_394_17
  have hr := e_394_17
  linear_combination hr

theorem publicBatchWrapper86_f4145 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 394 75) = a (.wire 9 47) * a (.virt 1511) := by
  have c25560 := (publicBatchWrapper86_copies798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25561 := (publicBatchWrapper86_copies798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25562 := (publicBatchWrapper86_copies798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_394_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row394 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_394_18
  simp only [← c25560, ← c25561, ← c25562] at e_394_18
  have hr := e_394_18
  linear_combination hr

theorem publicBatchWrapper86_f4146 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 394 79) = a (.wire 9 47) * a (.virt 1512) := by
  have c25563 := (publicBatchWrapper86_copies798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25564 := (publicBatchWrapper86_copies798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25565 := (publicBatchWrapper86_copies798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_394_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row394 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_394_19
  simp only [← c25563, ← c25564, ← c25565] at e_394_19
  have hr := e_394_19
  linear_combination hr

theorem publicBatchWrapper86_f4147 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 395 3) = a (.wire 9 47) * a (.virt 1513) := by
  have c25566 := (publicBatchWrapper86_copies798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25567 := (publicBatchWrapper86_copies798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c25568 := (publicBatchWrapper86_copies799 a h).1
  have e_395_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row395 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_395_0
  simp only [← c25566, ← c25567, ← c25568] at e_395_0
  have hr := e_395_0
  linear_combination hr

theorem publicBatchWrapper86_f4148 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 395 7) = a (.wire 9 47) * a (.virt 1514) := by
  have c25569 := (publicBatchWrapper86_copies799 a h).2.1
  have c25570 := (publicBatchWrapper86_copies799 a h).2.2.1
  have c25571 := (publicBatchWrapper86_copies799 a h).2.2.2.1
  have e_395_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row395 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_395_1
  simp only [← c25569, ← c25570, ← c25571] at e_395_1
  have hr := e_395_1
  linear_combination hr

theorem publicBatchWrapper86_f4149 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 395 11) = a (.wire 9 47) * a (.virt 1515) := by
  have c25572 := (publicBatchWrapper86_copies799 a h).2.2.2.2.1
  have c25573 := (publicBatchWrapper86_copies799 a h).2.2.2.2.2.1
  have c25574 := (publicBatchWrapper86_copies799 a h).2.2.2.2.2.2.1
  have e_395_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row395 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_395_2
  simp only [← c25572, ← c25573, ← c25574] at e_395_2
  have hr := e_395_2
  linear_combination hr

theorem publicBatchWrapper86_f4150 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 395 15) = a (.wire 9 47) * a (.virt 1516) := by
  have c25575 := (publicBatchWrapper86_copies799 a h).2.2.2.2.2.2.2.1
  have c25576 := (publicBatchWrapper86_copies799 a h).2.2.2.2.2.2.2.2.1
  have c25577 := (publicBatchWrapper86_copies799 a h).2.2.2.2.2.2.2.2.2.1
  have e_395_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row395 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_395_3
  simp only [← c25575, ← c25576, ← c25577] at e_395_3
  have hr := e_395_3
  linear_combination hr

theorem publicBatchWrapper86_f4151 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 395 19) = a (.wire 9 47) * a (.virt 1517) := by
  have c25578 := (publicBatchWrapper86_copies799 a h).2.2.2.2.2.2.2.2.2.2.1
  have c25579 := (publicBatchWrapper86_copies799 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c25580 := (publicBatchWrapper86_copies799 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_395_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row395 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_395_4
  simp only [← c25578, ← c25579, ← c25580] at e_395_4
  have hr := e_395_4
  linear_combination hr

theorem publicBatchWrapper86_f4152 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 395 23) = a (.wire 9 47) * a (.virt 1518) := by
  have c25581 := (publicBatchWrapper86_copies799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25582 := (publicBatchWrapper86_copies799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25583 := (publicBatchWrapper86_copies799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_395_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row395 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_395_5
  simp only [← c25581, ← c25582, ← c25583] at e_395_5
  have hr := e_395_5
  linear_combination hr

theorem publicBatchWrapper86_f4153 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 395 27) = a (.wire 9 47) * a (.virt 1519) := by
  have c25584 := (publicBatchWrapper86_copies799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25585 := (publicBatchWrapper86_copies799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25586 := (publicBatchWrapper86_copies799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_395_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row395 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_395_6
  simp only [← c25584, ← c25585, ← c25586] at e_395_6
  have hr := e_395_6
  linear_combination hr

theorem publicBatchWrapper86_f4154 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 395 31) = a (.wire 9 47) * a (.virt 1520) := by
  have c25587 := (publicBatchWrapper86_copies799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25588 := (publicBatchWrapper86_copies799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25589 := (publicBatchWrapper86_copies799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_395_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row395 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_395_7
  simp only [← c25587, ← c25588, ← c25589] at e_395_7
  have hr := e_395_7
  linear_combination hr

theorem publicBatchWrapper86_f4155 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 395 35) = a (.wire 9 47) * a (.virt 1521) := by
  have c25590 := (publicBatchWrapper86_copies799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25591 := (publicBatchWrapper86_copies799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25592 := (publicBatchWrapper86_copies799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_395_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row395 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_395_8
  simp only [← c25590, ← c25591, ← c25592] at e_395_8
  have hr := e_395_8
  linear_combination hr

theorem publicBatchWrapper86_f4156 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 395 39) = a (.wire 9 47) * a (.virt 1522) := by
  have c25593 := (publicBatchWrapper86_copies799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25594 := (publicBatchWrapper86_copies799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25595 := (publicBatchWrapper86_copies799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_395_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row395 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_395_9
  simp only [← c25593, ← c25594, ← c25595] at e_395_9
  have hr := e_395_9
  linear_combination hr

theorem publicBatchWrapper86_f4157 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 395 43) = a (.wire 9 47) * a (.virt 1523) := by
  have c25596 := (publicBatchWrapper86_copies799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25597 := (publicBatchWrapper86_copies799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25598 := (publicBatchWrapper86_copies799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_395_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row395 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_395_10
  simp only [← c25596, ← c25597, ← c25598] at e_395_10
  have hr := e_395_10
  linear_combination hr

theorem publicBatchWrapper86_f4158 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 395 47) = a (.wire 9 47) * a (.virt 1524) := by
  have c25599 := (publicBatchWrapper86_copies799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c25600 := (publicBatchWrapper86_copies800 a h).1
  have c25601 := (publicBatchWrapper86_copies800 a h).2.1
  have e_395_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row395 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_395_11
  simp only [← c25599, ← c25600, ← c25601] at e_395_11
  have hr := e_395_11
  linear_combination hr

theorem publicBatchWrapper86_f4159 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 395 51) = a (.wire 9 47) * a (.virt 1525) := by
  have c25602 := (publicBatchWrapper86_copies800 a h).2.2.1
  have c25603 := (publicBatchWrapper86_copies800 a h).2.2.2.1
  have c25604 := (publicBatchWrapper86_copies800 a h).2.2.2.2.1
  have e_395_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row395 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_395_12
  simp only [← c25602, ← c25603, ← c25604] at e_395_12
  have hr := e_395_12
  linear_combination hr

theorem publicBatchWrapper86_f4160 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 395 55) = a (.wire 9 47) * a (.virt 1526) := by
  have c25605 := (publicBatchWrapper86_copies800 a h).2.2.2.2.2.1
  have c25606 := (publicBatchWrapper86_copies800 a h).2.2.2.2.2.2.1
  have c25607 := (publicBatchWrapper86_copies800 a h).2.2.2.2.2.2.2.1
  have e_395_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row395 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_395_13
  simp only [← c25605, ← c25606, ← c25607] at e_395_13
  have hr := e_395_13
  linear_combination hr

theorem publicBatchWrapper86_f4161 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 395 59) = a (.wire 9 47) * a (.virt 1527) := by
  have c25608 := (publicBatchWrapper86_copies800 a h).2.2.2.2.2.2.2.2.1
  have c25609 := (publicBatchWrapper86_copies800 a h).2.2.2.2.2.2.2.2.2.1
  have c25610 := (publicBatchWrapper86_copies800 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_395_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row395 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_395_14
  simp only [← c25608, ← c25609, ← c25610] at e_395_14
  have hr := e_395_14
  linear_combination hr

theorem publicBatchWrapper86_f4162 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 395 63) = a (.wire 9 47) * a (.virt 1528) := by
  have c25611 := (publicBatchWrapper86_copies800 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c25612 := (publicBatchWrapper86_copies800 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25613 := (publicBatchWrapper86_copies800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_395_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row395 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_395_15
  simp only [← c25611, ← c25612, ← c25613] at e_395_15
  have hr := e_395_15
  linear_combination hr

theorem publicBatchWrapper86_f4163 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 395 67) = a (.wire 9 47) * a (.virt 1529) := by
  have c25614 := (publicBatchWrapper86_copies800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25615 := (publicBatchWrapper86_copies800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25616 := (publicBatchWrapper86_copies800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_395_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row395 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_395_16
  simp only [← c25614, ← c25615, ← c25616] at e_395_16
  have hr := e_395_16
  linear_combination hr

theorem publicBatchWrapper86_f4164 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 395 71) = a (.wire 9 47) * a (.virt 1530) := by
  have c25617 := (publicBatchWrapper86_copies800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25618 := (publicBatchWrapper86_copies800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25619 := (publicBatchWrapper86_copies800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_395_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row395 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_395_17
  simp only [← c25617, ← c25618, ← c25619] at e_395_17
  have hr := e_395_17
  linear_combination hr

theorem publicBatchWrapper86_f4165 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 395 75) = a (.wire 9 47) * a (.virt 1531) := by
  have c25620 := (publicBatchWrapper86_copies800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25621 := (publicBatchWrapper86_copies800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25622 := (publicBatchWrapper86_copies800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_395_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row395 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_395_18
  simp only [← c25620, ← c25621, ← c25622] at e_395_18
  have hr := e_395_18
  linear_combination hr

theorem publicBatchWrapper86_f4166 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 395 79) = a (.wire 9 47) * a (.virt 1532) := by
  have c25623 := (publicBatchWrapper86_copies800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25624 := (publicBatchWrapper86_copies800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25625 := (publicBatchWrapper86_copies800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_395_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row395 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_395_19
  simp only [← c25623, ← c25624, ← c25625] at e_395_19
  have hr := e_395_19
  linear_combination hr

theorem publicBatchWrapper86_f4167 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 396 3) = a (.wire 9 47) * a (.virt 1533) := by
  have c25626 := (publicBatchWrapper86_copies800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25627 := (publicBatchWrapper86_copies800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25628 := (publicBatchWrapper86_copies800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_396_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row396 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_396_0
  simp only [← c25626, ← c25627, ← c25628] at e_396_0
  have hr := e_396_0
  linear_combination hr

theorem publicBatchWrapper86_f4168 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 396 7) = a (.wire 9 47) * a (.virt 1534) := by
  have c25629 := (publicBatchWrapper86_copies800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25630 := (publicBatchWrapper86_copies800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25631 := (publicBatchWrapper86_copies800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_396_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row396 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_396_1
  simp only [← c25629, ← c25630, ← c25631] at e_396_1
  have hr := e_396_1
  linear_combination hr

theorem publicBatchWrapper86_f4169 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 396 11) = a (.wire 9 47) * a (.virt 1535) := by
  have c25632 := (publicBatchWrapper86_copies801 a h).1
  have c25633 := (publicBatchWrapper86_copies801 a h).2.1
  have c25634 := (publicBatchWrapper86_copies801 a h).2.2.1
  have e_396_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row396 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_396_2
  simp only [← c25632, ← c25633, ← c25634] at e_396_2
  have hr := e_396_2
  linear_combination hr

theorem publicBatchWrapper86_f4170 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 396 15) = a (.wire 9 47) * a (.virt 1536) := by
  have c25635 := (publicBatchWrapper86_copies801 a h).2.2.2.1
  have c25636 := (publicBatchWrapper86_copies801 a h).2.2.2.2.1
  have c25637 := (publicBatchWrapper86_copies801 a h).2.2.2.2.2.1
  have e_396_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row396 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_396_3
  simp only [← c25635, ← c25636, ← c25637] at e_396_3
  have hr := e_396_3
  linear_combination hr

theorem publicBatchWrapper86_f4171 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 396 19) = a (.wire 9 47) * a (.virt 1537) := by
  have c25638 := (publicBatchWrapper86_copies801 a h).2.2.2.2.2.2.1
  have c25639 := (publicBatchWrapper86_copies801 a h).2.2.2.2.2.2.2.1
  have c25640 := (publicBatchWrapper86_copies801 a h).2.2.2.2.2.2.2.2.1
  have e_396_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row396 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_396_4
  simp only [← c25638, ← c25639, ← c25640] at e_396_4
  have hr := e_396_4
  linear_combination hr

theorem publicBatchWrapper86_f4172 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 396 23) = a (.wire 9 47) * a (.virt 1538) := by
  have c25641 := (publicBatchWrapper86_copies801 a h).2.2.2.2.2.2.2.2.2.1
  have c25642 := (publicBatchWrapper86_copies801 a h).2.2.2.2.2.2.2.2.2.2.1
  have c25643 := (publicBatchWrapper86_copies801 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_396_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row396 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_396_5
  simp only [← c25641, ← c25642, ← c25643] at e_396_5
  have hr := e_396_5
  linear_combination hr

theorem publicBatchWrapper86_f4173 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 396 27) = a (.wire 9 47) * a (.virt 1539) := by
  have c25644 := (publicBatchWrapper86_copies801 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25645 := (publicBatchWrapper86_copies801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25646 := (publicBatchWrapper86_copies801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_396_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row396 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_396_6
  simp only [← c25644, ← c25645, ← c25646] at e_396_6
  have hr := e_396_6
  linear_combination hr

theorem publicBatchWrapper86_f4174 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 396 31) = a (.wire 9 47) * a (.virt 1540) := by
  have c25647 := (publicBatchWrapper86_copies801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25648 := (publicBatchWrapper86_copies801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25649 := (publicBatchWrapper86_copies801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_396_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row396 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_396_7
  simp only [← c25647, ← c25648, ← c25649] at e_396_7
  have hr := e_396_7
  linear_combination hr

theorem publicBatchWrapper86_f4175 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 396 35) = a (.wire 9 47) * a (.virt 1541) := by
  have c25650 := (publicBatchWrapper86_copies801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25651 := (publicBatchWrapper86_copies801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25652 := (publicBatchWrapper86_copies801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_396_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row396 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_396_8
  simp only [← c25650, ← c25651, ← c25652] at e_396_8
  have hr := e_396_8
  linear_combination hr

theorem publicBatchWrapper86_f4176 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 396 39) = a (.wire 9 47) * a (.virt 1542) := by
  have c25653 := (publicBatchWrapper86_copies801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25654 := (publicBatchWrapper86_copies801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25655 := (publicBatchWrapper86_copies801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_396_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row396 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_396_9
  simp only [← c25653, ← c25654, ← c25655] at e_396_9
  have hr := e_396_9
  linear_combination hr

theorem publicBatchWrapper86_f4177 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 396 43) = a (.wire 9 47) * a (.virt 1543) := by
  have c25656 := (publicBatchWrapper86_copies801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25657 := (publicBatchWrapper86_copies801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25658 := (publicBatchWrapper86_copies801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_396_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row396 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_396_10
  simp only [← c25656, ← c25657, ← c25658] at e_396_10
  have hr := e_396_10
  linear_combination hr

theorem publicBatchWrapper86_f4178 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 396 47) = a (.wire 9 47) * a (.virt 1544) := by
  have c25659 := (publicBatchWrapper86_copies801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25660 := (publicBatchWrapper86_copies801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25661 := (publicBatchWrapper86_copies801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_396_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row396 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_396_11
  simp only [← c25659, ← c25660, ← c25661] at e_396_11
  have hr := e_396_11
  linear_combination hr

theorem publicBatchWrapper86_f4179 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 396 51) = a (.wire 9 47) * a (.virt 1545) := by
  have c25662 := (publicBatchWrapper86_copies801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25663 := (publicBatchWrapper86_copies801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c25664 := (publicBatchWrapper86_copies802 a h).1
  have e_396_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row396 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_396_12
  simp only [← c25662, ← c25663, ← c25664] at e_396_12
  have hr := e_396_12
  linear_combination hr

theorem publicBatchWrapper86_f4180 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 396 55) = a (.wire 9 47) * a (.virt 1546) := by
  have c25665 := (publicBatchWrapper86_copies802 a h).2.1
  have c25666 := (publicBatchWrapper86_copies802 a h).2.2.1
  have c25667 := (publicBatchWrapper86_copies802 a h).2.2.2.1
  have e_396_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row396 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_396_13
  simp only [← c25665, ← c25666, ← c25667] at e_396_13
  have hr := e_396_13
  linear_combination hr

theorem publicBatchWrapper86_f4181 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 396 59) = a (.wire 9 47) * a (.virt 1547) := by
  have c25668 := (publicBatchWrapper86_copies802 a h).2.2.2.2.1
  have c25669 := (publicBatchWrapper86_copies802 a h).2.2.2.2.2.1
  have c25670 := (publicBatchWrapper86_copies802 a h).2.2.2.2.2.2.1
  have e_396_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row396 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_396_14
  simp only [← c25668, ← c25669, ← c25670] at e_396_14
  have hr := e_396_14
  linear_combination hr

theorem publicBatchWrapper86_f4182 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 396 63) = a (.wire 9 47) * a (.virt 1548) := by
  have c25671 := (publicBatchWrapper86_copies802 a h).2.2.2.2.2.2.2.1
  have c25672 := (publicBatchWrapper86_copies802 a h).2.2.2.2.2.2.2.2.1
  have c25673 := (publicBatchWrapper86_copies802 a h).2.2.2.2.2.2.2.2.2.1
  have e_396_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row396 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_396_15
  simp only [← c25671, ← c25672, ← c25673] at e_396_15
  have hr := e_396_15
  linear_combination hr

theorem publicBatchWrapper86_f4183 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 396 67) = a (.wire 9 47) * a (.virt 1549) := by
  have c25674 := (publicBatchWrapper86_copies802 a h).2.2.2.2.2.2.2.2.2.2.1
  have c25675 := (publicBatchWrapper86_copies802 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c25676 := (publicBatchWrapper86_copies802 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_396_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row396 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_396_16
  simp only [← c25674, ← c25675, ← c25676] at e_396_16
  have hr := e_396_16
  linear_combination hr

theorem publicBatchWrapper86_f4184 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 396 71) = a (.wire 9 47) * a (.virt 1550) := by
  have c25677 := (publicBatchWrapper86_copies802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25678 := (publicBatchWrapper86_copies802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25679 := (publicBatchWrapper86_copies802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_396_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row396 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_396_17
  simp only [← c25677, ← c25678, ← c25679] at e_396_17
  have hr := e_396_17
  linear_combination hr

theorem publicBatchWrapper86_f4185 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 396 75) = a (.wire 9 47) * a (.virt 1551) := by
  have c25680 := (publicBatchWrapper86_copies802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25681 := (publicBatchWrapper86_copies802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25682 := (publicBatchWrapper86_copies802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_396_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row396 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_396_18
  simp only [← c25680, ← c25681, ← c25682] at e_396_18
  have hr := e_396_18
  linear_combination hr

theorem publicBatchWrapper86_f4186 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 396 79) = a (.wire 9 47) * a (.virt 1552) := by
  have c25683 := (publicBatchWrapper86_copies802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25684 := (publicBatchWrapper86_copies802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25685 := (publicBatchWrapper86_copies802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_396_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row396 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_396_19
  simp only [← c25683, ← c25684, ← c25685] at e_396_19
  have hr := e_396_19
  linear_combination hr

theorem publicBatchWrapper86_f4187 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 397 3) = a (.wire 9 47) * a (.virt 1553) := by
  have c25686 := (publicBatchWrapper86_copies802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25687 := (publicBatchWrapper86_copies802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25688 := (publicBatchWrapper86_copies802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_397_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row397 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_397_0
  simp only [← c25686, ← c25687, ← c25688] at e_397_0
  have hr := e_397_0
  linear_combination hr

theorem publicBatchWrapper86_f4188 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 397 7) = a (.wire 9 47) * a (.virt 1554) := by
  have c25689 := (publicBatchWrapper86_copies802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25690 := (publicBatchWrapper86_copies802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25691 := (publicBatchWrapper86_copies802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_397_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row397 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_397_1
  simp only [← c25689, ← c25690, ← c25691] at e_397_1
  have hr := e_397_1
  linear_combination hr

theorem publicBatchWrapper86_f4189 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 397 11) = a (.wire 9 47) * a (.virt 1555) := by
  have c25692 := (publicBatchWrapper86_copies802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25693 := (publicBatchWrapper86_copies802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25694 := (publicBatchWrapper86_copies802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_397_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row397 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_397_2
  simp only [← c25692, ← c25693, ← c25694] at e_397_2
  have hr := e_397_2
  linear_combination hr

theorem publicBatchWrapper86_f4190 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 397 15) = a (.wire 9 47) * a (.virt 1556) := by
  have c25695 := (publicBatchWrapper86_copies802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c25696 := (publicBatchWrapper86_copies803 a h).1
  have c25697 := (publicBatchWrapper86_copies803 a h).2.1
  have e_397_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row397 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_397_3
  simp only [← c25695, ← c25696, ← c25697] at e_397_3
  have hr := e_397_3
  linear_combination hr

theorem publicBatchWrapper86_f4191 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 397 19) = a (.wire 9 47) * a (.virt 1557) := by
  have c25698 := (publicBatchWrapper86_copies803 a h).2.2.1
  have c25699 := (publicBatchWrapper86_copies803 a h).2.2.2.1
  have c25700 := (publicBatchWrapper86_copies803 a h).2.2.2.2.1
  have e_397_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row397 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_397_4
  simp only [← c25698, ← c25699, ← c25700] at e_397_4
  have hr := e_397_4
  linear_combination hr

theorem publicBatchWrapper86_f4192 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 397 23) = a (.wire 9 47) * a (.virt 1558) := by
  have c25701 := (publicBatchWrapper86_copies803 a h).2.2.2.2.2.1
  have c25702 := (publicBatchWrapper86_copies803 a h).2.2.2.2.2.2.1
  have c25703 := (publicBatchWrapper86_copies803 a h).2.2.2.2.2.2.2.1
  have e_397_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row397 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_397_5
  simp only [← c25701, ← c25702, ← c25703] at e_397_5
  have hr := e_397_5
  linear_combination hr

theorem publicBatchWrapper86_f4193 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 397 27) = a (.wire 9 47) * a (.virt 1559) := by
  have c25704 := (publicBatchWrapper86_copies803 a h).2.2.2.2.2.2.2.2.1
  have c25705 := (publicBatchWrapper86_copies803 a h).2.2.2.2.2.2.2.2.2.1
  have c25706 := (publicBatchWrapper86_copies803 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_397_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row397 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_397_6
  simp only [← c25704, ← c25705, ← c25706] at e_397_6
  have hr := e_397_6
  linear_combination hr

theorem publicBatchWrapper86_f4194 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 397 31) = a (.wire 9 47) * a (.virt 1560) := by
  have c25707 := (publicBatchWrapper86_copies803 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c25708 := (publicBatchWrapper86_copies803 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25709 := (publicBatchWrapper86_copies803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_397_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row397 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_397_7
  simp only [← c25707, ← c25708, ← c25709] at e_397_7
  have hr := e_397_7
  linear_combination hr

theorem publicBatchWrapper86_f4195 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 397 35) = a (.wire 9 47) * a (.virt 1561) := by
  have c25710 := (publicBatchWrapper86_copies803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25711 := (publicBatchWrapper86_copies803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25712 := (publicBatchWrapper86_copies803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_397_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row397 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_397_8
  simp only [← c25710, ← c25711, ← c25712] at e_397_8
  have hr := e_397_8
  linear_combination hr

theorem publicBatchWrapper86_f4196 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 397 39) = a (.wire 9 47) * a (.virt 1562) := by
  have c25713 := (publicBatchWrapper86_copies803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25714 := (publicBatchWrapper86_copies803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25715 := (publicBatchWrapper86_copies803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_397_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row397 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_397_9
  simp only [← c25713, ← c25714, ← c25715] at e_397_9
  have hr := e_397_9
  linear_combination hr

theorem publicBatchWrapper86_f4197 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 397 43) = a (.wire 9 47) * a (.virt 1563) := by
  have c25716 := (publicBatchWrapper86_copies803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25717 := (publicBatchWrapper86_copies803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25718 := (publicBatchWrapper86_copies803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_397_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row397 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_397_10
  simp only [← c25716, ← c25717, ← c25718] at e_397_10
  have hr := e_397_10
  linear_combination hr

theorem publicBatchWrapper86_f4198 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 397 47) = a (.wire 9 47) * a (.virt 1564) := by
  have c25719 := (publicBatchWrapper86_copies803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25720 := (publicBatchWrapper86_copies803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25721 := (publicBatchWrapper86_copies803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_397_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row397 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_397_11
  simp only [← c25719, ← c25720, ← c25721] at e_397_11
  have hr := e_397_11
  linear_combination hr

theorem publicBatchWrapper86_f4199 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 397 51) = a (.wire 9 47) * a (.virt 1565) := by
  have c25722 := (publicBatchWrapper86_copies803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25723 := (publicBatchWrapper86_copies803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25724 := (publicBatchWrapper86_copies803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_397_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row397 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_397_12
  simp only [← c25722, ← c25723, ← c25724] at e_397_12
  have hr := e_397_12
  linear_combination hr

theorem publicBatchWrapper86_f4200 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 397 55) = a (.wire 9 47) * a (.virt 1566) := by
  have c25725 := (publicBatchWrapper86_copies803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25726 := (publicBatchWrapper86_copies803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25727 := (publicBatchWrapper86_copies803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_397_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row397 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_397_13
  simp only [← c25725, ← c25726, ← c25727] at e_397_13
  have hr := e_397_13
  linear_combination hr

theorem publicBatchWrapper86_f4201 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 397 59) = a (.wire 9 47) * a (.virt 1567) := by
  have c25728 := (publicBatchWrapper86_copies804 a h).1
  have c25729 := (publicBatchWrapper86_copies804 a h).2.1
  have c25730 := (publicBatchWrapper86_copies804 a h).2.2.1
  have e_397_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row397 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_397_14
  simp only [← c25728, ← c25729, ← c25730] at e_397_14
  have hr := e_397_14
  linear_combination hr

theorem publicBatchWrapper86_f4202 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 397 63) = a (.wire 9 47) * a (.virt 1568) := by
  have c25731 := (publicBatchWrapper86_copies804 a h).2.2.2.1
  have c25732 := (publicBatchWrapper86_copies804 a h).2.2.2.2.1
  have c25733 := (publicBatchWrapper86_copies804 a h).2.2.2.2.2.1
  have e_397_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row397 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_397_15
  simp only [← c25731, ← c25732, ← c25733] at e_397_15
  have hr := e_397_15
  linear_combination hr

theorem publicBatchWrapper86_f4203 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 397 67) = a (.wire 9 47) * a (.virt 1569) := by
  have c25734 := (publicBatchWrapper86_copies804 a h).2.2.2.2.2.2.1
  have c25735 := (publicBatchWrapper86_copies804 a h).2.2.2.2.2.2.2.1
  have c25736 := (publicBatchWrapper86_copies804 a h).2.2.2.2.2.2.2.2.1
  have e_397_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row397 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_397_16
  simp only [← c25734, ← c25735, ← c25736] at e_397_16
  have hr := e_397_16
  linear_combination hr

theorem publicBatchWrapper86_f4204 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 397 71) = a (.wire 11 3) * a (.virt 1610) := by
  have c25737 := (publicBatchWrapper86_copies804 a h).2.2.2.2.2.2.2.2.2.1
  have c25738 := (publicBatchWrapper86_copies804 a h).2.2.2.2.2.2.2.2.2.2.1
  have c25739 := (publicBatchWrapper86_copies804 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_397_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row397 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_397_17
  simp only [← c25737, ← c25738, ← c25739] at e_397_17
  have hr := e_397_17
  linear_combination hr

theorem publicBatchWrapper86_f4205 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 397 75) = a (.wire 11 3) * a (.virt 1611) := by
  have c25740 := (publicBatchWrapper86_copies804 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25741 := (publicBatchWrapper86_copies804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25742 := (publicBatchWrapper86_copies804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_397_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row397 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_397_18
  simp only [← c25740, ← c25741, ← c25742] at e_397_18
  have hr := e_397_18
  linear_combination hr

theorem publicBatchWrapper86_f4206 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 397 79) = a (.wire 11 3) * a (.virt 1612) := by
  have c25743 := (publicBatchWrapper86_copies804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25744 := (publicBatchWrapper86_copies804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25745 := (publicBatchWrapper86_copies804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_397_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row397 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_397_19
  simp only [← c25743, ← c25744, ← c25745] at e_397_19
  have hr := e_397_19
  linear_combination hr

theorem publicBatchWrapper86_f4207 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 398 3) = a (.wire 11 3) * a (.virt 1613) := by
  have c25746 := (publicBatchWrapper86_copies804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25747 := (publicBatchWrapper86_copies804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25748 := (publicBatchWrapper86_copies804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_398_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row398 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_398_0
  simp only [← c25746, ← c25747, ← c25748] at e_398_0
  have hr := e_398_0
  linear_combination hr

theorem publicBatchWrapper86_f4208 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 398 7) = a (.wire 11 3) * a (.virt 1614) := by
  have c25749 := (publicBatchWrapper86_copies804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25750 := (publicBatchWrapper86_copies804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25751 := (publicBatchWrapper86_copies804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_398_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row398 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_398_1
  simp only [← c25749, ← c25750, ← c25751] at e_398_1
  have hr := e_398_1
  linear_combination hr

theorem publicBatchWrapper86_f4209 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 398 11) = a (.wire 11 3) * a (.virt 1615) := by
  have c25752 := (publicBatchWrapper86_copies804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25753 := (publicBatchWrapper86_copies804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25754 := (publicBatchWrapper86_copies804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_398_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row398 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_398_2
  simp only [← c25752, ← c25753, ← c25754] at e_398_2
  have hr := e_398_2
  linear_combination hr

theorem publicBatchWrapper86_f4210 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 398 15) = a (.wire 11 3) * a (.virt 1616) := by
  have c25755 := (publicBatchWrapper86_copies804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25756 := (publicBatchWrapper86_copies804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25757 := (publicBatchWrapper86_copies804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_398_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row398 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_398_3
  simp only [← c25755, ← c25756, ← c25757] at e_398_3
  have hr := e_398_3
  linear_combination hr

theorem publicBatchWrapper86_f4211 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 398 19) = a (.wire 11 3) * a (.virt 1617) := by
  have c25758 := (publicBatchWrapper86_copies804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25759 := (publicBatchWrapper86_copies804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c25760 := (publicBatchWrapper86_copies805 a h).1
  have e_398_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row398 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_398_4
  simp only [← c25758, ← c25759, ← c25760] at e_398_4
  have hr := e_398_4
  linear_combination hr

theorem publicBatchWrapper86_f4212 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 398 23) = a (.wire 11 3) * a (.virt 1618) := by
  have c25761 := (publicBatchWrapper86_copies805 a h).2.1
  have c25762 := (publicBatchWrapper86_copies805 a h).2.2.1
  have c25763 := (publicBatchWrapper86_copies805 a h).2.2.2.1
  have e_398_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row398 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_398_5
  simp only [← c25761, ← c25762, ← c25763] at e_398_5
  have hr := e_398_5
  linear_combination hr

theorem publicBatchWrapper86_f4213 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 398 27) = a (.wire 11 3) * a (.virt 1619) := by
  have c25764 := (publicBatchWrapper86_copies805 a h).2.2.2.2.1
  have c25765 := (publicBatchWrapper86_copies805 a h).2.2.2.2.2.1
  have c25766 := (publicBatchWrapper86_copies805 a h).2.2.2.2.2.2.1
  have e_398_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row398 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_398_6
  simp only [← c25764, ← c25765, ← c25766] at e_398_6
  have hr := e_398_6
  linear_combination hr

theorem publicBatchWrapper86_f4214 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 398 31) = a (.wire 11 3) * a (.virt 1620) := by
  have c25767 := (publicBatchWrapper86_copies805 a h).2.2.2.2.2.2.2.1
  have c25768 := (publicBatchWrapper86_copies805 a h).2.2.2.2.2.2.2.2.1
  have c25769 := (publicBatchWrapper86_copies805 a h).2.2.2.2.2.2.2.2.2.1
  have e_398_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row398 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_398_7
  simp only [← c25767, ← c25768, ← c25769] at e_398_7
  have hr := e_398_7
  linear_combination hr

theorem publicBatchWrapper86_f4215 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 398 35) = a (.wire 11 3) * a (.virt 1621) := by
  have c25770 := (publicBatchWrapper86_copies805 a h).2.2.2.2.2.2.2.2.2.2.1
  have c25771 := (publicBatchWrapper86_copies805 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c25772 := (publicBatchWrapper86_copies805 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_398_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row398 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_398_8
  simp only [← c25770, ← c25771, ← c25772] at e_398_8
  have hr := e_398_8
  linear_combination hr

theorem publicBatchWrapper86_f4216 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 398 39) = a (.wire 11 3) * a (.virt 1622) := by
  have c25773 := (publicBatchWrapper86_copies805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25774 := (publicBatchWrapper86_copies805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25775 := (publicBatchWrapper86_copies805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_398_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row398 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_398_9
  simp only [← c25773, ← c25774, ← c25775] at e_398_9
  have hr := e_398_9
  linear_combination hr

theorem publicBatchWrapper86_f4217 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 398 43) = a (.wire 11 3) * a (.virt 1623) := by
  have c25776 := (publicBatchWrapper86_copies805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25777 := (publicBatchWrapper86_copies805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25778 := (publicBatchWrapper86_copies805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_398_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row398 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_398_10
  simp only [← c25776, ← c25777, ← c25778] at e_398_10
  have hr := e_398_10
  linear_combination hr

theorem publicBatchWrapper86_f4218 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 398 47) = a (.wire 11 3) * a (.virt 1624) := by
  have c25779 := (publicBatchWrapper86_copies805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25780 := (publicBatchWrapper86_copies805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25781 := (publicBatchWrapper86_copies805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_398_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row398 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_398_11
  simp only [← c25779, ← c25780, ← c25781] at e_398_11
  have hr := e_398_11
  linear_combination hr

theorem publicBatchWrapper86_f4219 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 398 51) = a (.wire 11 3) * a (.virt 1625) := by
  have c25782 := (publicBatchWrapper86_copies805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25783 := (publicBatchWrapper86_copies805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25784 := (publicBatchWrapper86_copies805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_398_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row398 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_398_12
  simp only [← c25782, ← c25783, ← c25784] at e_398_12
  have hr := e_398_12
  linear_combination hr

theorem publicBatchWrapper86_f4220 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 398 55) = a (.wire 11 3) * a (.virt 1626) := by
  have c25785 := (publicBatchWrapper86_copies805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25786 := (publicBatchWrapper86_copies805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25787 := (publicBatchWrapper86_copies805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_398_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row398 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_398_13
  simp only [← c25785, ← c25786, ← c25787] at e_398_13
  have hr := e_398_13
  linear_combination hr

theorem publicBatchWrapper86_f4221 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 398 59) = a (.wire 11 3) * a (.virt 1627) := by
  have c25788 := (publicBatchWrapper86_copies805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25789 := (publicBatchWrapper86_copies805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25790 := (publicBatchWrapper86_copies805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_398_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row398 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_398_14
  simp only [← c25788, ← c25789, ← c25790] at e_398_14
  have hr := e_398_14
  linear_combination hr

theorem publicBatchWrapper86_f4222 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 398 63) = a (.wire 11 3) * a (.virt 1628) := by
  have c25791 := (publicBatchWrapper86_copies805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c25792 := (publicBatchWrapper86_copies806 a h).1
  have c25793 := (publicBatchWrapper86_copies806 a h).2.1
  have e_398_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row398 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_398_15
  simp only [← c25791, ← c25792, ← c25793] at e_398_15
  have hr := e_398_15
  linear_combination hr

theorem publicBatchWrapper86_f4223 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 398 67) = a (.wire 11 3) * a (.virt 1629) := by
  have c25794 := (publicBatchWrapper86_copies806 a h).2.2.1
  have c25795 := (publicBatchWrapper86_copies806 a h).2.2.2.1
  have c25796 := (publicBatchWrapper86_copies806 a h).2.2.2.2.1
  have e_398_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row398 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_398_16
  simp only [← c25794, ← c25795, ← c25796] at e_398_16
  have hr := e_398_16
  linear_combination hr

theorem publicBatchWrapper86_f4224 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 398 71) = a (.wire 11 3) * a (.virt 1630) := by
  have c25797 := (publicBatchWrapper86_copies806 a h).2.2.2.2.2.1
  have c25798 := (publicBatchWrapper86_copies806 a h).2.2.2.2.2.2.1
  have c25799 := (publicBatchWrapper86_copies806 a h).2.2.2.2.2.2.2.1
  have e_398_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row398 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_398_17
  simp only [← c25797, ← c25798, ← c25799] at e_398_17
  have hr := e_398_17
  linear_combination hr

theorem publicBatchWrapper86_f4225 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 398 75) = a (.wire 11 3) * a (.virt 1631) := by
  have c25800 := (publicBatchWrapper86_copies806 a h).2.2.2.2.2.2.2.2.1
  have c25801 := (publicBatchWrapper86_copies806 a h).2.2.2.2.2.2.2.2.2.1
  have c25802 := (publicBatchWrapper86_copies806 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_398_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row398 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_398_18
  simp only [← c25800, ← c25801, ← c25802] at e_398_18
  have hr := e_398_18
  linear_combination hr

theorem publicBatchWrapper86_f4226 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 398 79) = a (.wire 11 3) * a (.virt 1632) := by
  have c25803 := (publicBatchWrapper86_copies806 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c25804 := (publicBatchWrapper86_copies806 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25805 := (publicBatchWrapper86_copies806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_398_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row398 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_398_19
  simp only [← c25803, ← c25804, ← c25805] at e_398_19
  have hr := e_398_19
  linear_combination hr

theorem publicBatchWrapper86_f4227 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 399 3) = a (.wire 11 3) * a (.virt 1633) := by
  have c25806 := (publicBatchWrapper86_copies806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25807 := (publicBatchWrapper86_copies806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25808 := (publicBatchWrapper86_copies806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_399_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row399 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_399_0
  simp only [← c25806, ← c25807, ← c25808] at e_399_0
  have hr := e_399_0
  linear_combination hr

theorem publicBatchWrapper86_f4228 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 399 7) = a (.wire 11 3) * a (.virt 1634) := by
  have c25809 := (publicBatchWrapper86_copies806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25810 := (publicBatchWrapper86_copies806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25811 := (publicBatchWrapper86_copies806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_399_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row399 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_399_1
  simp only [← c25809, ← c25810, ← c25811] at e_399_1
  have hr := e_399_1
  linear_combination hr

theorem publicBatchWrapper86_f4229 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 399 11) = a (.wire 11 3) * a (.virt 1635) := by
  have c25812 := (publicBatchWrapper86_copies806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25813 := (publicBatchWrapper86_copies806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25814 := (publicBatchWrapper86_copies806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_399_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row399 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_399_2
  simp only [← c25812, ← c25813, ← c25814] at e_399_2
  have hr := e_399_2
  linear_combination hr

theorem publicBatchWrapper86_f4230 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 399 15) = a (.wire 11 3) * a (.virt 1636) := by
  have c25815 := (publicBatchWrapper86_copies806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25816 := (publicBatchWrapper86_copies806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25817 := (publicBatchWrapper86_copies806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_399_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row399 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_399_3
  simp only [← c25815, ← c25816, ← c25817] at e_399_3
  have hr := e_399_3
  linear_combination hr

theorem publicBatchWrapper86_f4231 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 399 19) = a (.wire 11 3) * a (.virt 1637) := by
  have c25818 := (publicBatchWrapper86_copies806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25819 := (publicBatchWrapper86_copies806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25820 := (publicBatchWrapper86_copies806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_399_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row399 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_399_4
  simp only [← c25818, ← c25819, ← c25820] at e_399_4
  have hr := e_399_4
  linear_combination hr

theorem publicBatchWrapper86_f4232 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 399 23) = a (.wire 11 3) * a (.virt 1638) := by
  have c25821 := (publicBatchWrapper86_copies806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25822 := (publicBatchWrapper86_copies806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25823 := (publicBatchWrapper86_copies806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_399_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row399 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_399_5
  simp only [← c25821, ← c25822, ← c25823] at e_399_5
  have hr := e_399_5
  linear_combination hr

theorem publicBatchWrapper86_f4233 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 399 27) = a (.wire 11 3) * a (.virt 1639) := by
  have c25824 := (publicBatchWrapper86_copies807 a h).1
  have c25825 := (publicBatchWrapper86_copies807 a h).2.1
  have c25826 := (publicBatchWrapper86_copies807 a h).2.2.1
  have e_399_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row399 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_399_6
  simp only [← c25824, ← c25825, ← c25826] at e_399_6
  have hr := e_399_6
  linear_combination hr

theorem publicBatchWrapper86_f4234 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 399 31) = a (.wire 11 3) * a (.virt 1640) := by
  have c25827 := (publicBatchWrapper86_copies807 a h).2.2.2.1
  have c25828 := (publicBatchWrapper86_copies807 a h).2.2.2.2.1
  have c25829 := (publicBatchWrapper86_copies807 a h).2.2.2.2.2.1
  have e_399_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row399 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_399_7
  simp only [← c25827, ← c25828, ← c25829] at e_399_7
  have hr := e_399_7
  linear_combination hr

theorem publicBatchWrapper86_f4235 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 399 35) = a (.wire 11 3) * a (.virt 1641) := by
  have c25830 := (publicBatchWrapper86_copies807 a h).2.2.2.2.2.2.1
  have c25831 := (publicBatchWrapper86_copies807 a h).2.2.2.2.2.2.2.1
  have c25832 := (publicBatchWrapper86_copies807 a h).2.2.2.2.2.2.2.2.1
  have e_399_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row399 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_399_8
  simp only [← c25830, ← c25831, ← c25832] at e_399_8
  have hr := e_399_8
  linear_combination hr

theorem publicBatchWrapper86_f4236 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 399 39) = a (.wire 11 3) * a (.virt 1642) := by
  have c25833 := (publicBatchWrapper86_copies807 a h).2.2.2.2.2.2.2.2.2.1
  have c25834 := (publicBatchWrapper86_copies807 a h).2.2.2.2.2.2.2.2.2.2.1
  have c25835 := (publicBatchWrapper86_copies807 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_399_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row399 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_399_9
  simp only [← c25833, ← c25834, ← c25835] at e_399_9
  have hr := e_399_9
  linear_combination hr

theorem publicBatchWrapper86_f4237 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 399 43) = a (.wire 11 3) * a (.virt 1643) := by
  have c25836 := (publicBatchWrapper86_copies807 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25837 := (publicBatchWrapper86_copies807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25838 := (publicBatchWrapper86_copies807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_399_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row399 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_399_10
  simp only [← c25836, ← c25837, ← c25838] at e_399_10
  have hr := e_399_10
  linear_combination hr

theorem publicBatchWrapper86_f4238 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 399 47) = a (.wire 11 3) * a (.virt 1644) := by
  have c25839 := (publicBatchWrapper86_copies807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25840 := (publicBatchWrapper86_copies807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25841 := (publicBatchWrapper86_copies807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_399_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row399 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_399_11
  simp only [← c25839, ← c25840, ← c25841] at e_399_11
  have hr := e_399_11
  linear_combination hr

theorem publicBatchWrapper86_f4239 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 399 51) = a (.wire 11 3) * a (.virt 1645) := by
  have c25842 := (publicBatchWrapper86_copies807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25843 := (publicBatchWrapper86_copies807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25844 := (publicBatchWrapper86_copies807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_399_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row399 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_399_12
  simp only [← c25842, ← c25843, ← c25844] at e_399_12
  have hr := e_399_12
  linear_combination hr

theorem publicBatchWrapper86_f4240 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 399 55) = a (.wire 11 3) * a (.virt 1646) := by
  have c25845 := (publicBatchWrapper86_copies807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25846 := (publicBatchWrapper86_copies807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25847 := (publicBatchWrapper86_copies807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_399_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row399 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_399_13
  simp only [← c25845, ← c25846, ← c25847] at e_399_13
  have hr := e_399_13
  linear_combination hr

theorem publicBatchWrapper86_f4241 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 399 59) = a (.wire 11 3) * a (.virt 1647) := by
  have c25848 := (publicBatchWrapper86_copies807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25849 := (publicBatchWrapper86_copies807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25850 := (publicBatchWrapper86_copies807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_399_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row399 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_399_14
  simp only [← c25848, ← c25849, ← c25850] at e_399_14
  have hr := e_399_14
  linear_combination hr

theorem publicBatchWrapper86_f4242 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 399 63) = a (.wire 11 3) * a (.virt 1648) := by
  have c25851 := (publicBatchWrapper86_copies807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25852 := (publicBatchWrapper86_copies807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25853 := (publicBatchWrapper86_copies807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_399_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row399 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_399_15
  simp only [← c25851, ← c25852, ← c25853] at e_399_15
  have hr := e_399_15
  linear_combination hr

theorem publicBatchWrapper86_f4243 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 399 67) = a (.wire 11 3) * a (.virt 1649) := by
  have c25854 := (publicBatchWrapper86_copies807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25855 := (publicBatchWrapper86_copies807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c25856 := (publicBatchWrapper86_copies808 a h).1
  have e_399_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row399 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_399_16
  simp only [← c25854, ← c25855, ← c25856] at e_399_16
  have hr := e_399_16
  linear_combination hr

theorem publicBatchWrapper86_f4244 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 399 71) = a (.wire 11 3) * a (.virt 1650) := by
  have c25857 := (publicBatchWrapper86_copies808 a h).2.1
  have c25858 := (publicBatchWrapper86_copies808 a h).2.2.1
  have c25859 := (publicBatchWrapper86_copies808 a h).2.2.2.1
  have e_399_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row399 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_399_17
  simp only [← c25857, ← c25858, ← c25859] at e_399_17
  have hr := e_399_17
  linear_combination hr

theorem publicBatchWrapper86_f4245 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 399 75) = a (.wire 11 3) * a (.virt 1651) := by
  have c25860 := (publicBatchWrapper86_copies808 a h).2.2.2.2.1
  have c25861 := (publicBatchWrapper86_copies808 a h).2.2.2.2.2.1
  have c25862 := (publicBatchWrapper86_copies808 a h).2.2.2.2.2.2.1
  have e_399_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row399 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_399_18
  simp only [← c25860, ← c25861, ← c25862] at e_399_18
  have hr := e_399_18
  linear_combination hr

theorem publicBatchWrapper86_f4246 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 399 79) = a (.wire 11 3) * a (.virt 1652) := by
  have c25863 := (publicBatchWrapper86_copies808 a h).2.2.2.2.2.2.2.1
  have c25864 := (publicBatchWrapper86_copies808 a h).2.2.2.2.2.2.2.2.1
  have c25865 := (publicBatchWrapper86_copies808 a h).2.2.2.2.2.2.2.2.2.1
  have e_399_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row399 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_399_19
  simp only [← c25863, ← c25864, ← c25865] at e_399_19
  have hr := e_399_19
  linear_combination hr

theorem publicBatchWrapper86_f4247 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 400 3) = a (.wire 11 3) * a (.virt 1653) := by
  have c25866 := (publicBatchWrapper86_copies808 a h).2.2.2.2.2.2.2.2.2.2.1
  have c25867 := (publicBatchWrapper86_copies808 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c25868 := (publicBatchWrapper86_copies808 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_400_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row400 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_400_0
  simp only [← c25866, ← c25867, ← c25868] at e_400_0
  have hr := e_400_0
  linear_combination hr

theorem publicBatchWrapper86_f4248 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 400 7) = a (.wire 11 3) * a (.virt 1654) := by
  have c25869 := (publicBatchWrapper86_copies808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25870 := (publicBatchWrapper86_copies808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25871 := (publicBatchWrapper86_copies808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_400_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row400 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_400_1
  simp only [← c25869, ← c25870, ← c25871] at e_400_1
  have hr := e_400_1
  linear_combination hr

theorem publicBatchWrapper86_f4249 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 400 11) = a (.wire 11 3) * a (.virt 1655) := by
  have c25872 := (publicBatchWrapper86_copies808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25873 := (publicBatchWrapper86_copies808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25874 := (publicBatchWrapper86_copies808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_400_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row400 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_400_2
  simp only [← c25872, ← c25873, ← c25874] at e_400_2
  have hr := e_400_2
  linear_combination hr

theorem publicBatchWrapper86_f4250 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 400 15) = a (.wire 11 3) * a (.virt 1656) := by
  have c25875 := (publicBatchWrapper86_copies808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25876 := (publicBatchWrapper86_copies808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25877 := (publicBatchWrapper86_copies808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_400_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row400 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_400_3
  simp only [← c25875, ← c25876, ← c25877] at e_400_3
  have hr := e_400_3
  linear_combination hr

theorem publicBatchWrapper86_f4251 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 400 19) = a (.wire 11 3) * a (.virt 1657) := by
  have c25878 := (publicBatchWrapper86_copies808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25879 := (publicBatchWrapper86_copies808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25880 := (publicBatchWrapper86_copies808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_400_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row400 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_400_4
  simp only [← c25878, ← c25879, ← c25880] at e_400_4
  have hr := e_400_4
  linear_combination hr

theorem publicBatchWrapper86_f4252 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 400 23) = a (.wire 11 3) * a (.virt 1658) := by
  have c25881 := (publicBatchWrapper86_copies808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25882 := (publicBatchWrapper86_copies808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25883 := (publicBatchWrapper86_copies808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_400_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row400 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_400_5
  simp only [← c25881, ← c25882, ← c25883] at e_400_5
  have hr := e_400_5
  linear_combination hr

theorem publicBatchWrapper86_f4253 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 400 27) = a (.wire 11 3) * a (.virt 1659) := by
  have c25884 := (publicBatchWrapper86_copies808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25885 := (publicBatchWrapper86_copies808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25886 := (publicBatchWrapper86_copies808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_400_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row400 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_400_6
  simp only [← c25884, ← c25885, ← c25886] at e_400_6
  have hr := e_400_6
  linear_combination hr

theorem publicBatchWrapper86_f4254 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 400 31) = a (.wire 11 3) * a (.virt 1660) := by
  have c25887 := (publicBatchWrapper86_copies808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c25888 := (publicBatchWrapper86_copies809 a h).1
  have c25889 := (publicBatchWrapper86_copies809 a h).2.1
  have e_400_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row400 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_400_7
  simp only [← c25887, ← c25888, ← c25889] at e_400_7
  have hr := e_400_7
  linear_combination hr

theorem publicBatchWrapper86_f4255 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 400 35) = a (.wire 11 3) * a (.virt 1661) := by
  have c25890 := (publicBatchWrapper86_copies809 a h).2.2.1
  have c25891 := (publicBatchWrapper86_copies809 a h).2.2.2.1
  have c25892 := (publicBatchWrapper86_copies809 a h).2.2.2.2.1
  have e_400_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row400 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_400_8
  simp only [← c25890, ← c25891, ← c25892] at e_400_8
  have hr := e_400_8
  linear_combination hr

theorem publicBatchWrapper86_f4256 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 400 39) = a (.wire 11 3) * a (.virt 1662) := by
  have c25893 := (publicBatchWrapper86_copies809 a h).2.2.2.2.2.1
  have c25894 := (publicBatchWrapper86_copies809 a h).2.2.2.2.2.2.1
  have c25895 := (publicBatchWrapper86_copies809 a h).2.2.2.2.2.2.2.1
  have e_400_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row400 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_400_9
  simp only [← c25893, ← c25894, ← c25895] at e_400_9
  have hr := e_400_9
  linear_combination hr

theorem publicBatchWrapper86_f4257 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 400 43) = a (.wire 11 3) * a (.virt 1663) := by
  have c25896 := (publicBatchWrapper86_copies809 a h).2.2.2.2.2.2.2.2.1
  have c25897 := (publicBatchWrapper86_copies809 a h).2.2.2.2.2.2.2.2.2.1
  have c25898 := (publicBatchWrapper86_copies809 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_400_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row400 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_400_10
  simp only [← c25896, ← c25897, ← c25898] at e_400_10
  have hr := e_400_10
  linear_combination hr

theorem publicBatchWrapper86_f4258 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 400 47) = a (.wire 11 3) * a (.virt 1664) := by
  have c25899 := (publicBatchWrapper86_copies809 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c25900 := (publicBatchWrapper86_copies809 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25901 := (publicBatchWrapper86_copies809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_400_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row400 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_400_11
  simp only [← c25899, ← c25900, ← c25901] at e_400_11
  have hr := e_400_11
  linear_combination hr

theorem publicBatchWrapper86_f4259 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 400 51) = a (.wire 11 3) * a (.virt 1665) := by
  have c25902 := (publicBatchWrapper86_copies809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25903 := (publicBatchWrapper86_copies809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25904 := (publicBatchWrapper86_copies809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_400_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row400 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_400_12
  simp only [← c25902, ← c25903, ← c25904] at e_400_12
  have hr := e_400_12
  linear_combination hr

theorem publicBatchWrapper86_f4260 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 400 55) = a (.wire 11 3) * a (.virt 1666) := by
  have c25905 := (publicBatchWrapper86_copies809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25906 := (publicBatchWrapper86_copies809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25907 := (publicBatchWrapper86_copies809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_400_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row400 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_400_13
  simp only [← c25905, ← c25906, ← c25907] at e_400_13
  have hr := e_400_13
  linear_combination hr

theorem publicBatchWrapper86_f4261 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 400 59) = a (.wire 11 3) * a (.virt 1667) := by
  have c25908 := (publicBatchWrapper86_copies809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25909 := (publicBatchWrapper86_copies809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25910 := (publicBatchWrapper86_copies809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_400_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row400 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_400_14
  simp only [← c25908, ← c25909, ← c25910] at e_400_14
  have hr := e_400_14
  linear_combination hr

theorem publicBatchWrapper86_f4262 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 400 63) = a (.wire 11 3) * a (.virt 1668) := by
  have c25911 := (publicBatchWrapper86_copies809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25912 := (publicBatchWrapper86_copies809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25913 := (publicBatchWrapper86_copies809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_400_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row400 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_400_15
  simp only [← c25911, ← c25912, ← c25913] at e_400_15
  have hr := e_400_15
  linear_combination hr

theorem publicBatchWrapper86_f4263 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 400 67) = a (.wire 11 3) * a (.virt 1669) := by
  have c25914 := (publicBatchWrapper86_copies809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25915 := (publicBatchWrapper86_copies809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25916 := (publicBatchWrapper86_copies809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_400_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row400 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_400_16
  simp only [← c25914, ← c25915, ← c25916] at e_400_16
  have hr := e_400_16
  linear_combination hr

theorem publicBatchWrapper86_f4264 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 400 71) = a (.wire 11 3) * a (.virt 1670) := by
  have c25917 := (publicBatchWrapper86_copies809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25918 := (publicBatchWrapper86_copies809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25919 := (publicBatchWrapper86_copies809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_400_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row400 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_400_17
  simp only [← c25917, ← c25918, ← c25919] at e_400_17
  have hr := e_400_17
  linear_combination hr

theorem publicBatchWrapper86_f4265 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 400 75) = a (.wire 11 3) * a (.virt 1671) := by
  have c25920 := (publicBatchWrapper86_copies810 a h).1
  have c25921 := (publicBatchWrapper86_copies810 a h).2.1
  have c25922 := (publicBatchWrapper86_copies810 a h).2.2.1
  have e_400_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row400 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_400_18
  simp only [← c25920, ← c25921, ← c25922] at e_400_18
  have hr := e_400_18
  linear_combination hr

theorem publicBatchWrapper86_f4266 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 400 79) = a (.wire 11 3) * a (.virt 1672) := by
  have c25923 := (publicBatchWrapper86_copies810 a h).2.2.2.1
  have c25924 := (publicBatchWrapper86_copies810 a h).2.2.2.2.1
  have c25925 := (publicBatchWrapper86_copies810 a h).2.2.2.2.2.1
  have e_400_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row400 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_400_19
  simp only [← c25923, ← c25924, ← c25925] at e_400_19
  have hr := e_400_19
  linear_combination hr

theorem publicBatchWrapper86_f4267 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 401 3) = a (.wire 11 3) * a (.virt 1673) := by
  have c25926 := (publicBatchWrapper86_copies810 a h).2.2.2.2.2.2.1
  have c25927 := (publicBatchWrapper86_copies810 a h).2.2.2.2.2.2.2.1
  have c25928 := (publicBatchWrapper86_copies810 a h).2.2.2.2.2.2.2.2.1
  have e_401_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row401 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_401_0
  simp only [← c25926, ← c25927, ← c25928] at e_401_0
  have hr := e_401_0
  linear_combination hr

theorem publicBatchWrapper86_f4268 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 401 7) = a (.wire 11 3) * a (.virt 1674) := by
  have c25929 := (publicBatchWrapper86_copies810 a h).2.2.2.2.2.2.2.2.2.1
  have c25930 := (publicBatchWrapper86_copies810 a h).2.2.2.2.2.2.2.2.2.2.1
  have c25931 := (publicBatchWrapper86_copies810 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_401_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row401 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_401_1
  simp only [← c25929, ← c25930, ← c25931] at e_401_1
  have hr := e_401_1
  linear_combination hr

theorem publicBatchWrapper86_f4269 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 401 11) = a (.wire 11 3) * a (.virt 1675) := by
  have c25932 := (publicBatchWrapper86_copies810 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25933 := (publicBatchWrapper86_copies810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25934 := (publicBatchWrapper86_copies810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_401_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row401 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_401_2
  simp only [← c25932, ← c25933, ← c25934] at e_401_2
  have hr := e_401_2
  linear_combination hr

theorem publicBatchWrapper86_f4270 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 401 15) = a (.wire 11 3) * a (.virt 1676) := by
  have c25935 := (publicBatchWrapper86_copies810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25936 := (publicBatchWrapper86_copies810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25937 := (publicBatchWrapper86_copies810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_401_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row401 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_401_3
  simp only [← c25935, ← c25936, ← c25937] at e_401_3
  have hr := e_401_3
  linear_combination hr

theorem publicBatchWrapper86_f4271 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 401 19) = a (.wire 11 3) * a (.virt 1677) := by
  have c25938 := (publicBatchWrapper86_copies810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25939 := (publicBatchWrapper86_copies810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25940 := (publicBatchWrapper86_copies810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_401_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row401 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_401_4
  simp only [← c25938, ← c25939, ← c25940] at e_401_4
  have hr := e_401_4
  linear_combination hr

theorem publicBatchWrapper86_f4272 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 401 23) = a (.wire 11 3) * a (.virt 1678) := by
  have c25941 := (publicBatchWrapper86_copies810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25942 := (publicBatchWrapper86_copies810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25943 := (publicBatchWrapper86_copies810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_401_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row401 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_401_5
  simp only [← c25941, ← c25942, ← c25943] at e_401_5
  have hr := e_401_5
  linear_combination hr

theorem publicBatchWrapper86_f4273 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 401 27) = a (.wire 11 3) * a (.virt 1679) := by
  have c25944 := (publicBatchWrapper86_copies810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25945 := (publicBatchWrapper86_copies810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25946 := (publicBatchWrapper86_copies810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_401_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row401 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_401_6
  simp only [← c25944, ← c25945, ← c25946] at e_401_6
  have hr := e_401_6
  linear_combination hr

theorem publicBatchWrapper86_f4274 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 401 31) = a (.wire 11 3) * a (.virt 1680) := by
  have c25947 := (publicBatchWrapper86_copies810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25948 := (publicBatchWrapper86_copies810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25949 := (publicBatchWrapper86_copies810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_401_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row401 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_401_7
  simp only [← c25947, ← c25948, ← c25949] at e_401_7
  have hr := e_401_7
  linear_combination hr

theorem publicBatchWrapper86_f4275 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 401 35) = a (.wire 11 3) * a (.virt 1681) := by
  have c25950 := (publicBatchWrapper86_copies810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25951 := (publicBatchWrapper86_copies810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c25952 := (publicBatchWrapper86_copies811 a h).1
  have e_401_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row401 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_401_8
  simp only [← c25950, ← c25951, ← c25952] at e_401_8
  have hr := e_401_8
  linear_combination hr

theorem publicBatchWrapper86_f4276 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 401 39) = a (.wire 11 3) * a (.virt 1682) := by
  have c25953 := (publicBatchWrapper86_copies811 a h).2.1
  have c25954 := (publicBatchWrapper86_copies811 a h).2.2.1
  have c25955 := (publicBatchWrapper86_copies811 a h).2.2.2.1
  have e_401_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row401 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_401_9
  simp only [← c25953, ← c25954, ← c25955] at e_401_9
  have hr := e_401_9
  linear_combination hr

theorem publicBatchWrapper86_f4277 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 401 43) = a (.wire 11 3) * a (.virt 1683) := by
  have c25956 := (publicBatchWrapper86_copies811 a h).2.2.2.2.1
  have c25957 := (publicBatchWrapper86_copies811 a h).2.2.2.2.2.1
  have c25958 := (publicBatchWrapper86_copies811 a h).2.2.2.2.2.2.1
  have e_401_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row401 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_401_10
  simp only [← c25956, ← c25957, ← c25958] at e_401_10
  have hr := e_401_10
  linear_combination hr

theorem publicBatchWrapper86_f4278 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 401 47) = a (.wire 11 3) * a (.virt 1684) := by
  have c25959 := (publicBatchWrapper86_copies811 a h).2.2.2.2.2.2.2.1
  have c25960 := (publicBatchWrapper86_copies811 a h).2.2.2.2.2.2.2.2.1
  have c25961 := (publicBatchWrapper86_copies811 a h).2.2.2.2.2.2.2.2.2.1
  have e_401_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row401 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_401_11
  simp only [← c25959, ← c25960, ← c25961] at e_401_11
  have hr := e_401_11
  linear_combination hr

theorem publicBatchWrapper86_f4279 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 401 51) = a (.wire 11 3) * a (.virt 1685) := by
  have c25962 := (publicBatchWrapper86_copies811 a h).2.2.2.2.2.2.2.2.2.2.1
  have c25963 := (publicBatchWrapper86_copies811 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c25964 := (publicBatchWrapper86_copies811 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_401_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row401 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_401_12
  simp only [← c25962, ← c25963, ← c25964] at e_401_12
  have hr := e_401_12
  linear_combination hr

theorem publicBatchWrapper86_f4280 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 401 55) = a (.wire 11 3) * a (.virt 1686) := by
  have c25965 := (publicBatchWrapper86_copies811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25966 := (publicBatchWrapper86_copies811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25967 := (publicBatchWrapper86_copies811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_401_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row401 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_401_13
  simp only [← c25965, ← c25966, ← c25967] at e_401_13
  have hr := e_401_13
  linear_combination hr

theorem publicBatchWrapper86_f4281 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 401 59) = a (.wire 11 3) * a (.virt 1687) := by
  have c25968 := (publicBatchWrapper86_copies811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25969 := (publicBatchWrapper86_copies811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25970 := (publicBatchWrapper86_copies811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_401_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row401 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_401_14
  simp only [← c25968, ← c25969, ← c25970] at e_401_14
  have hr := e_401_14
  linear_combination hr

theorem publicBatchWrapper86_f4282 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 401 63) = a (.wire 11 3) * a (.virt 1688) := by
  have c25971 := (publicBatchWrapper86_copies811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25972 := (publicBatchWrapper86_copies811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25973 := (publicBatchWrapper86_copies811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_401_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row401 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_401_15
  simp only [← c25971, ← c25972, ← c25973] at e_401_15
  have hr := e_401_15
  linear_combination hr

theorem publicBatchWrapper86_f4283 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 401 67) = a (.wire 11 3) * a (.virt 1689) := by
  have c25974 := (publicBatchWrapper86_copies811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25975 := (publicBatchWrapper86_copies811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25976 := (publicBatchWrapper86_copies811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_401_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row401 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_401_16
  simp only [← c25974, ← c25975, ← c25976] at e_401_16
  have hr := e_401_16
  linear_combination hr

theorem publicBatchWrapper86_f4284 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 401 71) = a (.wire 11 3) * a (.virt 1690) := by
  have c25977 := (publicBatchWrapper86_copies811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25978 := (publicBatchWrapper86_copies811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25979 := (publicBatchWrapper86_copies811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_401_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row401 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_401_17
  simp only [← c25977, ← c25978, ← c25979] at e_401_17
  have hr := e_401_17
  linear_combination hr

theorem publicBatchWrapper86_f4285 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 401 75) = a (.wire 11 3) * a (.virt 1691) := by
  have c25980 := (publicBatchWrapper86_copies811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25981 := (publicBatchWrapper86_copies811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25982 := (publicBatchWrapper86_copies811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_401_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row401 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_401_18
  simp only [← c25980, ← c25981, ← c25982] at e_401_18
  have hr := e_401_18
  linear_combination hr

theorem publicBatchWrapper86_f4286 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 401 79) = a (.wire 11 3) * a (.virt 1692) := by
  have c25983 := (publicBatchWrapper86_copies811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c25984 := (publicBatchWrapper86_copies812 a h).1
  have c25985 := (publicBatchWrapper86_copies812 a h).2.1
  have e_401_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row401 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_401_19
  simp only [← c25983, ← c25984, ← c25985] at e_401_19
  have hr := e_401_19
  linear_combination hr

theorem publicBatchWrapper86_f4287 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 402 3) = a (.wire 11 3) * a (.virt 1693) := by
  have c25986 := (publicBatchWrapper86_copies812 a h).2.2.1
  have c25987 := (publicBatchWrapper86_copies812 a h).2.2.2.1
  have c25988 := (publicBatchWrapper86_copies812 a h).2.2.2.2.1
  have e_402_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row402 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_402_0
  simp only [← c25986, ← c25987, ← c25988] at e_402_0
  have hr := e_402_0
  linear_combination hr

theorem publicBatchWrapper86_f4288 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 402 7) = a (.wire 11 3) * a (.virt 1694) := by
  have c25989 := (publicBatchWrapper86_copies812 a h).2.2.2.2.2.1
  have c25990 := (publicBatchWrapper86_copies812 a h).2.2.2.2.2.2.1
  have c25991 := (publicBatchWrapper86_copies812 a h).2.2.2.2.2.2.2.1
  have e_402_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row402 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_402_1
  simp only [← c25989, ← c25990, ← c25991] at e_402_1
  have hr := e_402_1
  linear_combination hr

theorem publicBatchWrapper86_f4289 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 402 11) = a (.wire 11 3) * a (.virt 1695) := by
  have c25992 := (publicBatchWrapper86_copies812 a h).2.2.2.2.2.2.2.2.1
  have c25993 := (publicBatchWrapper86_copies812 a h).2.2.2.2.2.2.2.2.2.1
  have c25994 := (publicBatchWrapper86_copies812 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_402_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row402 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_402_2
  simp only [← c25992, ← c25993, ← c25994] at e_402_2
  have hr := e_402_2
  linear_combination hr

theorem publicBatchWrapper86_f4290 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 402 15) = a (.wire 11 3) * a (.virt 1696) := by
  have c25995 := (publicBatchWrapper86_copies812 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c25996 := (publicBatchWrapper86_copies812 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25997 := (publicBatchWrapper86_copies812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_402_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row402 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_402_3
  simp only [← c25995, ← c25996, ← c25997] at e_402_3
  have hr := e_402_3
  linear_combination hr

theorem publicBatchWrapper86_f4291 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 402 19) = a (.wire 11 3) * a (.virt 1697) := by
  have c25998 := (publicBatchWrapper86_copies812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c25999 := (publicBatchWrapper86_copies812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26000 := (publicBatchWrapper86_copies812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_402_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row402 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_402_4
  simp only [← c25998, ← c25999, ← c26000] at e_402_4
  have hr := e_402_4
  linear_combination hr

theorem publicBatchWrapper86_f4292 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 402 23) = a (.wire 11 3) * a (.virt 1698) := by
  have c26001 := (publicBatchWrapper86_copies812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26002 := (publicBatchWrapper86_copies812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26003 := (publicBatchWrapper86_copies812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_402_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row402 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_402_5
  simp only [← c26001, ← c26002, ← c26003] at e_402_5
  have hr := e_402_5
  linear_combination hr

theorem publicBatchWrapper86_f4293 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 402 27) = a (.wire 11 3) * a (.virt 1699) := by
  have c26004 := (publicBatchWrapper86_copies812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26005 := (publicBatchWrapper86_copies812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26006 := (publicBatchWrapper86_copies812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_402_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row402 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_402_6
  simp only [← c26004, ← c26005, ← c26006] at e_402_6
  have hr := e_402_6
  linear_combination hr

theorem publicBatchWrapper86_f4294 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 402 31) = a (.wire 11 3) * a (.virt 1700) := by
  have c26007 := (publicBatchWrapper86_copies812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26008 := (publicBatchWrapper86_copies812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26009 := (publicBatchWrapper86_copies812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_402_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row402 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_402_7
  simp only [← c26007, ← c26008, ← c26009] at e_402_7
  have hr := e_402_7
  linear_combination hr

theorem publicBatchWrapper86_f4295 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 402 35) = a (.wire 11 3) * a (.virt 1701) := by
  have c26010 := (publicBatchWrapper86_copies812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26011 := (publicBatchWrapper86_copies812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26012 := (publicBatchWrapper86_copies812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_402_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row402 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_402_8
  simp only [← c26010, ← c26011, ← c26012] at e_402_8
  have hr := e_402_8
  linear_combination hr

theorem publicBatchWrapper86_f4296 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 402 39) = a (.wire 11 3) * a (.virt 1702) := by
  have c26013 := (publicBatchWrapper86_copies812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26014 := (publicBatchWrapper86_copies812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26015 := (publicBatchWrapper86_copies812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_402_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row402 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_402_9
  simp only [← c26013, ← c26014, ← c26015] at e_402_9
  have hr := e_402_9
  linear_combination hr

theorem publicBatchWrapper86_f4297 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 402 43) = a (.wire 11 3) * a (.virt 1703) := by
  have c26016 := (publicBatchWrapper86_copies813 a h).1
  have c26017 := (publicBatchWrapper86_copies813 a h).2.1
  have c26018 := (publicBatchWrapper86_copies813 a h).2.2.1
  have e_402_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row402 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_402_10
  simp only [← c26016, ← c26017, ← c26018] at e_402_10
  have hr := e_402_10
  linear_combination hr

theorem publicBatchWrapper86_f4298 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 402 47) = a (.wire 11 3) * a (.virt 1704) := by
  have c26019 := (publicBatchWrapper86_copies813 a h).2.2.2.1
  have c26020 := (publicBatchWrapper86_copies813 a h).2.2.2.2.1
  have c26021 := (publicBatchWrapper86_copies813 a h).2.2.2.2.2.1
  have e_402_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row402 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_402_11
  simp only [← c26019, ← c26020, ← c26021] at e_402_11
  have hr := e_402_11
  linear_combination hr

theorem publicBatchWrapper86_f4299 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 402 51) = a (.wire 11 3) * a (.virt 1705) := by
  have c26022 := (publicBatchWrapper86_copies813 a h).2.2.2.2.2.2.1
  have c26023 := (publicBatchWrapper86_copies813 a h).2.2.2.2.2.2.2.1
  have c26024 := (publicBatchWrapper86_copies813 a h).2.2.2.2.2.2.2.2.1
  have e_402_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row402 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_402_12
  simp only [← c26022, ← c26023, ← c26024] at e_402_12
  have hr := e_402_12
  linear_combination hr

theorem publicBatchWrapper86_f4300 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 402 55) = a (.wire 11 3) * a (.virt 1706) := by
  have c26025 := (publicBatchWrapper86_copies813 a h).2.2.2.2.2.2.2.2.2.1
  have c26026 := (publicBatchWrapper86_copies813 a h).2.2.2.2.2.2.2.2.2.2.1
  have c26027 := (publicBatchWrapper86_copies813 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_402_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row402 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_402_13
  simp only [← c26025, ← c26026, ← c26027] at e_402_13
  have hr := e_402_13
  linear_combination hr

theorem publicBatchWrapper86_f4301 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 402 59) = a (.wire 11 3) * a (.virt 1707) := by
  have c26028 := (publicBatchWrapper86_copies813 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26029 := (publicBatchWrapper86_copies813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26030 := (publicBatchWrapper86_copies813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_402_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row402 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_402_14
  simp only [← c26028, ← c26029, ← c26030] at e_402_14
  have hr := e_402_14
  linear_combination hr

theorem publicBatchWrapper86_f4302 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 402 63) = a (.wire 11 3) * a (.virt 1708) := by
  have c26031 := (publicBatchWrapper86_copies813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26032 := (publicBatchWrapper86_copies813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26033 := (publicBatchWrapper86_copies813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_402_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row402 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_402_15
  simp only [← c26031, ← c26032, ← c26033] at e_402_15
  have hr := e_402_15
  linear_combination hr

theorem publicBatchWrapper86_f4303 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 402 67) = a (.wire 11 3) * a (.virt 1709) := by
  have c26034 := (publicBatchWrapper86_copies813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26035 := (publicBatchWrapper86_copies813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26036 := (publicBatchWrapper86_copies813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_402_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row402 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_402_16
  simp only [← c26034, ← c26035, ← c26036] at e_402_16
  have hr := e_402_16
  linear_combination hr

theorem publicBatchWrapper86_f4304 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 402 71) = a (.wire 11 3) * a (.virt 1710) := by
  have c26037 := (publicBatchWrapper86_copies813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26038 := (publicBatchWrapper86_copies813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26039 := (publicBatchWrapper86_copies813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_402_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row402 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_402_17
  simp only [← c26037, ← c26038, ← c26039] at e_402_17
  have hr := e_402_17
  linear_combination hr

theorem publicBatchWrapper86_f4305 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 402 75) = a (.wire 11 3) * a (.virt 1711) := by
  have c26040 := (publicBatchWrapper86_copies813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26041 := (publicBatchWrapper86_copies813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26042 := (publicBatchWrapper86_copies813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_402_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row402 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_402_18
  simp only [← c26040, ← c26041, ← c26042] at e_402_18
  have hr := e_402_18
  linear_combination hr

theorem publicBatchWrapper86_f4306 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 402 79) = a (.wire 11 3) * a (.virt 1712) := by
  have c26043 := (publicBatchWrapper86_copies813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26044 := (publicBatchWrapper86_copies813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26045 := (publicBatchWrapper86_copies813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_402_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row402 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_402_19
  simp only [← c26043, ← c26044, ← c26045] at e_402_19
  have hr := e_402_19
  linear_combination hr

theorem publicBatchWrapper86_f4307 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 403 3) = a (.wire 11 3) * a (.virt 1713) := by
  have c26046 := (publicBatchWrapper86_copies813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26047 := (publicBatchWrapper86_copies813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c26048 := (publicBatchWrapper86_copies814 a h).1
  have e_403_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row403 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_403_0
  simp only [← c26046, ← c26047, ← c26048] at e_403_0
  have hr := e_403_0
  linear_combination hr

theorem publicBatchWrapper86_f4308 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 403 7) = a (.wire 11 3) * a (.virt 1714) := by
  have c26049 := (publicBatchWrapper86_copies814 a h).2.1
  have c26050 := (publicBatchWrapper86_copies814 a h).2.2.1
  have c26051 := (publicBatchWrapper86_copies814 a h).2.2.2.1
  have e_403_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row403 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_403_1
  simp only [← c26049, ← c26050, ← c26051] at e_403_1
  have hr := e_403_1
  linear_combination hr

theorem publicBatchWrapper86_f4309 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 403 11) = a (.wire 11 3) * a (.virt 1715) := by
  have c26052 := (publicBatchWrapper86_copies814 a h).2.2.2.2.1
  have c26053 := (publicBatchWrapper86_copies814 a h).2.2.2.2.2.1
  have c26054 := (publicBatchWrapper86_copies814 a h).2.2.2.2.2.2.1
  have e_403_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row403 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_403_2
  simp only [← c26052, ← c26053, ← c26054] at e_403_2
  have hr := e_403_2
  linear_combination hr

theorem publicBatchWrapper86_f4310 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 403 15) = a (.wire 11 3) * a (.virt 1716) := by
  have c26055 := (publicBatchWrapper86_copies814 a h).2.2.2.2.2.2.2.1
  have c26056 := (publicBatchWrapper86_copies814 a h).2.2.2.2.2.2.2.2.1
  have c26057 := (publicBatchWrapper86_copies814 a h).2.2.2.2.2.2.2.2.2.1
  have e_403_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row403 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_403_3
  simp only [← c26055, ← c26056, ← c26057] at e_403_3
  have hr := e_403_3
  linear_combination hr

theorem publicBatchWrapper86_f4311 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 403 19) = a (.wire 11 3) * a (.virt 1717) := by
  have c26058 := (publicBatchWrapper86_copies814 a h).2.2.2.2.2.2.2.2.2.2.1
  have c26059 := (publicBatchWrapper86_copies814 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c26060 := (publicBatchWrapper86_copies814 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_403_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row403 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_403_4
  simp only [← c26058, ← c26059, ← c26060] at e_403_4
  have hr := e_403_4
  linear_combination hr

theorem publicBatchWrapper86_f4312 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 403 23) = a (.wire 11 3) * a (.virt 1718) := by
  have c26061 := (publicBatchWrapper86_copies814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26062 := (publicBatchWrapper86_copies814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26063 := (publicBatchWrapper86_copies814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_403_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row403 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_403_5
  simp only [← c26061, ← c26062, ← c26063] at e_403_5
  have hr := e_403_5
  linear_combination hr

theorem publicBatchWrapper86_f4313 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 403 27) = a (.wire 11 3) * a (.virt 1719) := by
  have c26064 := (publicBatchWrapper86_copies814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26065 := (publicBatchWrapper86_copies814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26066 := (publicBatchWrapper86_copies814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_403_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row403 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_403_6
  simp only [← c26064, ← c26065, ← c26066] at e_403_6
  have hr := e_403_6
  linear_combination hr

theorem publicBatchWrapper86_f4314 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 403 31) = a (.wire 11 3) * a (.virt 1720) := by
  have c26067 := (publicBatchWrapper86_copies814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26068 := (publicBatchWrapper86_copies814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26069 := (publicBatchWrapper86_copies814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_403_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row403 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_403_7
  simp only [← c26067, ← c26068, ← c26069] at e_403_7
  have hr := e_403_7
  linear_combination hr

theorem publicBatchWrapper86_f4315 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 403 35) = a (.wire 11 3) * a (.virt 1721) := by
  have c26070 := (publicBatchWrapper86_copies814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26071 := (publicBatchWrapper86_copies814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26072 := (publicBatchWrapper86_copies814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_403_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row403 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_403_8
  simp only [← c26070, ← c26071, ← c26072] at e_403_8
  have hr := e_403_8
  linear_combination hr

theorem publicBatchWrapper86_f4316 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 403 39) = a (.wire 11 3) * a (.virt 1722) := by
  have c26073 := (publicBatchWrapper86_copies814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26074 := (publicBatchWrapper86_copies814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26075 := (publicBatchWrapper86_copies814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_403_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row403 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_403_9
  simp only [← c26073, ← c26074, ← c26075] at e_403_9
  have hr := e_403_9
  linear_combination hr

theorem publicBatchWrapper86_f4317 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 403 43) = a (.wire 11 3) * a (.virt 1723) := by
  have c26076 := (publicBatchWrapper86_copies814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26077 := (publicBatchWrapper86_copies814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26078 := (publicBatchWrapper86_copies814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_403_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row403 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_403_10
  simp only [← c26076, ← c26077, ← c26078] at e_403_10
  have hr := e_403_10
  linear_combination hr

theorem publicBatchWrapper86_f4318 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 403 47) = a (.wire 11 3) * a (.virt 1724) := by
  have c26079 := (publicBatchWrapper86_copies814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c26080 := (publicBatchWrapper86_copies815 a h).1
  have c26081 := (publicBatchWrapper86_copies815 a h).2.1
  have e_403_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row403 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_403_11
  simp only [← c26079, ← c26080, ← c26081] at e_403_11
  have hr := e_403_11
  linear_combination hr

theorem publicBatchWrapper86_f4319 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 403 51) = a (.wire 11 3) * a (.virt 1725) := by
  have c26082 := (publicBatchWrapper86_copies815 a h).2.2.1
  have c26083 := (publicBatchWrapper86_copies815 a h).2.2.2.1
  have c26084 := (publicBatchWrapper86_copies815 a h).2.2.2.2.1
  have e_403_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row403 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_403_12
  simp only [← c26082, ← c26083, ← c26084] at e_403_12
  have hr := e_403_12
  linear_combination hr

theorem publicBatchWrapper86_f4320 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 403 55) = a (.wire 11 3) * a (.virt 1726) := by
  have c26085 := (publicBatchWrapper86_copies815 a h).2.2.2.2.2.1
  have c26086 := (publicBatchWrapper86_copies815 a h).2.2.2.2.2.2.1
  have c26087 := (publicBatchWrapper86_copies815 a h).2.2.2.2.2.2.2.1
  have e_403_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row403 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_403_13
  simp only [← c26085, ← c26086, ← c26087] at e_403_13
  have hr := e_403_13
  linear_combination hr

theorem publicBatchWrapper86_f4321 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 403 59) = a (.wire 11 3) * a (.virt 1727) := by
  have c26088 := (publicBatchWrapper86_copies815 a h).2.2.2.2.2.2.2.2.1
  have c26089 := (publicBatchWrapper86_copies815 a h).2.2.2.2.2.2.2.2.2.1
  have c26090 := (publicBatchWrapper86_copies815 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_403_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row403 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_403_14
  simp only [← c26088, ← c26089, ← c26090] at e_403_14
  have hr := e_403_14
  linear_combination hr

theorem publicBatchWrapper86_f4322 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 403 63) = a (.wire 11 3) * a (.virt 1728) := by
  have c26091 := (publicBatchWrapper86_copies815 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c26092 := (publicBatchWrapper86_copies815 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26093 := (publicBatchWrapper86_copies815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_403_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row403 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_403_15
  simp only [← c26091, ← c26092, ← c26093] at e_403_15
  have hr := e_403_15
  linear_combination hr

theorem publicBatchWrapper86_f4323 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 403 67) = a (.wire 11 3) * a (.virt 1729) := by
  have c26094 := (publicBatchWrapper86_copies815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26095 := (publicBatchWrapper86_copies815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26096 := (publicBatchWrapper86_copies815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_403_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row403 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_403_16
  simp only [← c26094, ← c26095, ← c26096] at e_403_16
  have hr := e_403_16
  linear_combination hr

theorem publicBatchWrapper86_f4324 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 403 71) = a (.wire 11 3) * a (.virt 1730) := by
  have c26097 := (publicBatchWrapper86_copies815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26098 := (publicBatchWrapper86_copies815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26099 := (publicBatchWrapper86_copies815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_403_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row403 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_403_17
  simp only [← c26097, ← c26098, ← c26099] at e_403_17
  have hr := e_403_17
  linear_combination hr

theorem publicBatchWrapper86_f4325 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 403 75) = a (.wire 11 3) * a (.virt 1731) := by
  have c26100 := (publicBatchWrapper86_copies815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26101 := (publicBatchWrapper86_copies815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26102 := (publicBatchWrapper86_copies815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_403_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row403 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_403_18
  simp only [← c26100, ← c26101, ← c26102] at e_403_18
  have hr := e_403_18
  linear_combination hr

theorem publicBatchWrapper86_f4326 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 403 79) = a (.wire 11 3) * a (.virt 1732) := by
  have c26103 := (publicBatchWrapper86_copies815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26104 := (publicBatchWrapper86_copies815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26105 := (publicBatchWrapper86_copies815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_403_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row403 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_403_19
  simp only [← c26103, ← c26104, ← c26105] at e_403_19
  have hr := e_403_19
  linear_combination hr

theorem publicBatchWrapper86_f4327 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 404 3) = a (.wire 11 3) * a (.virt 1733) := by
  have c26106 := (publicBatchWrapper86_copies815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26107 := (publicBatchWrapper86_copies815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26108 := (publicBatchWrapper86_copies815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_404_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row404 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_404_0
  simp only [← c26106, ← c26107, ← c26108] at e_404_0
  have hr := e_404_0
  linear_combination hr

theorem publicBatchWrapper86_f4328 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 404 7) = a (.wire 11 3) * a (.virt 1734) := by
  have c26109 := (publicBatchWrapper86_copies815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26110 := (publicBatchWrapper86_copies815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26111 := (publicBatchWrapper86_copies815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_404_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row404 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_404_1
  simp only [← c26109, ← c26110, ← c26111] at e_404_1
  have hr := e_404_1
  linear_combination hr

theorem publicBatchWrapper86_f4329 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 404 11) = a (.wire 11 3) * a (.virt 1735) := by
  have c26112 := (publicBatchWrapper86_copies816 a h).1
  have c26113 := (publicBatchWrapper86_copies816 a h).2.1
  have c26114 := (publicBatchWrapper86_copies816 a h).2.2.1
  have e_404_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row404 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_404_2
  simp only [← c26112, ← c26113, ← c26114] at e_404_2
  have hr := e_404_2
  linear_combination hr

theorem publicBatchWrapper86_f4330 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 404 15) = a (.wire 11 3) * a (.virt 1736) := by
  have c26115 := (publicBatchWrapper86_copies816 a h).2.2.2.1
  have c26116 := (publicBatchWrapper86_copies816 a h).2.2.2.2.1
  have c26117 := (publicBatchWrapper86_copies816 a h).2.2.2.2.2.1
  have e_404_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row404 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_404_3
  simp only [← c26115, ← c26116, ← c26117] at e_404_3
  have hr := e_404_3
  linear_combination hr

theorem publicBatchWrapper86_f4331 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 404 19) = a (.wire 11 3) * a (.virt 1737) := by
  have c26118 := (publicBatchWrapper86_copies816 a h).2.2.2.2.2.2.1
  have c26119 := (publicBatchWrapper86_copies816 a h).2.2.2.2.2.2.2.1
  have c26120 := (publicBatchWrapper86_copies816 a h).2.2.2.2.2.2.2.2.1
  have e_404_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row404 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_404_4
  simp only [← c26118, ← c26119, ← c26120] at e_404_4
  have hr := e_404_4
  linear_combination hr

theorem publicBatchWrapper86_f4332 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 404 23) = a (.wire 11 3) * a (.virt 1738) := by
  have c26121 := (publicBatchWrapper86_copies816 a h).2.2.2.2.2.2.2.2.2.1
  have c26122 := (publicBatchWrapper86_copies816 a h).2.2.2.2.2.2.2.2.2.2.1
  have c26123 := (publicBatchWrapper86_copies816 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_404_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row404 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_404_5
  simp only [← c26121, ← c26122, ← c26123] at e_404_5
  have hr := e_404_5
  linear_combination hr

theorem publicBatchWrapper86_f4333 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 404 27) = a (.wire 11 3) * a (.virt 1739) := by
  have c26124 := (publicBatchWrapper86_copies816 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26125 := (publicBatchWrapper86_copies816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26126 := (publicBatchWrapper86_copies816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_404_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row404 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_404_6
  simp only [← c26124, ← c26125, ← c26126] at e_404_6
  have hr := e_404_6
  linear_combination hr

theorem publicBatchWrapper86_f4334 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 404 31) = a (.wire 11 3) * a (.virt 1740) := by
  have c26127 := (publicBatchWrapper86_copies816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26128 := (publicBatchWrapper86_copies816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26129 := (publicBatchWrapper86_copies816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_404_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row404 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_404_7
  simp only [← c26127, ← c26128, ← c26129] at e_404_7
  have hr := e_404_7
  linear_combination hr

theorem publicBatchWrapper86_f4335 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 404 35) = a (.wire 11 3) * a (.virt 1741) := by
  have c26130 := (publicBatchWrapper86_copies816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26131 := (publicBatchWrapper86_copies816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26132 := (publicBatchWrapper86_copies816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_404_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row404 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_404_8
  simp only [← c26130, ← c26131, ← c26132] at e_404_8
  have hr := e_404_8
  linear_combination hr

theorem publicBatchWrapper86_f4336 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 404 39) = a (.wire 11 3) * a (.virt 1742) := by
  have c26133 := (publicBatchWrapper86_copies816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26134 := (publicBatchWrapper86_copies816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26135 := (publicBatchWrapper86_copies816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_404_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row404 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_404_9
  simp only [← c26133, ← c26134, ← c26135] at e_404_9
  have hr := e_404_9
  linear_combination hr

theorem publicBatchWrapper86_f4337 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 404 43) = a (.wire 11 3) * a (.virt 1743) := by
  have c26136 := (publicBatchWrapper86_copies816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26137 := (publicBatchWrapper86_copies816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26138 := (publicBatchWrapper86_copies816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_404_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row404 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_404_10
  simp only [← c26136, ← c26137, ← c26138] at e_404_10
  have hr := e_404_10
  linear_combination hr

theorem publicBatchWrapper86_f4338 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 404 47) = a (.wire 11 3) * a (.virt 1744) := by
  have c26139 := (publicBatchWrapper86_copies816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26140 := (publicBatchWrapper86_copies816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26141 := (publicBatchWrapper86_copies816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_404_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row404 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_404_11
  simp only [← c26139, ← c26140, ← c26141] at e_404_11
  have hr := e_404_11
  linear_combination hr

theorem publicBatchWrapper86_f4339 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 404 51) = a (.wire 11 3) * a (.virt 1745) := by
  have c26142 := (publicBatchWrapper86_copies816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26143 := (publicBatchWrapper86_copies816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c26144 := (publicBatchWrapper86_copies817 a h).1
  have e_404_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row404 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_404_12
  simp only [← c26142, ← c26143, ← c26144] at e_404_12
  have hr := e_404_12
  linear_combination hr

theorem publicBatchWrapper86_f4340 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 404 55) = a (.wire 11 3) * a (.virt 1746) := by
  have c26145 := (publicBatchWrapper86_copies817 a h).2.1
  have c26146 := (publicBatchWrapper86_copies817 a h).2.2.1
  have c26147 := (publicBatchWrapper86_copies817 a h).2.2.2.1
  have e_404_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row404 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_404_13
  simp only [← c26145, ← c26146, ← c26147] at e_404_13
  have hr := e_404_13
  linear_combination hr

theorem publicBatchWrapper86_f4341 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 404 59) = a (.wire 11 3) * a (.virt 1747) := by
  have c26148 := (publicBatchWrapper86_copies817 a h).2.2.2.2.1
  have c26149 := (publicBatchWrapper86_copies817 a h).2.2.2.2.2.1
  have c26150 := (publicBatchWrapper86_copies817 a h).2.2.2.2.2.2.1
  have e_404_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row404 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_404_14
  simp only [← c26148, ← c26149, ← c26150] at e_404_14
  have hr := e_404_14
  linear_combination hr

theorem publicBatchWrapper86_f4342 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 404 63) = a (.wire 11 3) * a (.virt 1748) := by
  have c26151 := (publicBatchWrapper86_copies817 a h).2.2.2.2.2.2.2.1
  have c26152 := (publicBatchWrapper86_copies817 a h).2.2.2.2.2.2.2.2.1
  have c26153 := (publicBatchWrapper86_copies817 a h).2.2.2.2.2.2.2.2.2.1
  have e_404_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row404 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_404_15
  simp only [← c26151, ← c26152, ← c26153] at e_404_15
  have hr := e_404_15
  linear_combination hr

theorem publicBatchWrapper86_f4343 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 404 67) = a (.wire 11 3) * a (.virt 1749) := by
  have c26154 := (publicBatchWrapper86_copies817 a h).2.2.2.2.2.2.2.2.2.2.1
  have c26155 := (publicBatchWrapper86_copies817 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c26156 := (publicBatchWrapper86_copies817 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_404_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row404 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_404_16
  simp only [← c26154, ← c26155, ← c26156] at e_404_16
  have hr := e_404_16
  linear_combination hr

theorem publicBatchWrapper86_f4344 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 404 71) = a (.wire 11 3) * a (.virt 1750) := by
  have c26157 := (publicBatchWrapper86_copies817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26158 := (publicBatchWrapper86_copies817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26159 := (publicBatchWrapper86_copies817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_404_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row404 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_404_17
  simp only [← c26157, ← c26158, ← c26159] at e_404_17
  have hr := e_404_17
  linear_combination hr

theorem publicBatchWrapper86_f4345 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 404 75) = a (.wire 11 3) * a (.virt 1751) := by
  have c26160 := (publicBatchWrapper86_copies817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26161 := (publicBatchWrapper86_copies817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26162 := (publicBatchWrapper86_copies817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_404_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row404 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_404_18
  simp only [← c26160, ← c26161, ← c26162] at e_404_18
  have hr := e_404_18
  linear_combination hr

theorem publicBatchWrapper86_f4346 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 404 79) = a (.wire 11 3) * a (.virt 1752) := by
  have c26163 := (publicBatchWrapper86_copies817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26164 := (publicBatchWrapper86_copies817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26165 := (publicBatchWrapper86_copies817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_404_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row404 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_404_19
  simp only [← c26163, ← c26164, ← c26165] at e_404_19
  have hr := e_404_19
  linear_combination hr

theorem publicBatchWrapper86_f4347 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 405 3) = a (.wire 11 3) * a (.virt 1753) := by
  have c26166 := (publicBatchWrapper86_copies817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26167 := (publicBatchWrapper86_copies817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26168 := (publicBatchWrapper86_copies817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_405_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row405 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_405_0
  simp only [← c26166, ← c26167, ← c26168] at e_405_0
  have hr := e_405_0
  linear_combination hr

theorem publicBatchWrapper86_f4348 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 405 7) = a (.wire 11 3) * a (.virt 1754) := by
  have c26169 := (publicBatchWrapper86_copies817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26170 := (publicBatchWrapper86_copies817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26171 := (publicBatchWrapper86_copies817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_405_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row405 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_405_1
  simp only [← c26169, ← c26170, ← c26171] at e_405_1
  have hr := e_405_1
  linear_combination hr

theorem publicBatchWrapper86_f4349 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 405 11) = a (.wire 11 3) * a (.virt 1755) := by
  have c26172 := (publicBatchWrapper86_copies817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26173 := (publicBatchWrapper86_copies817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26174 := (publicBatchWrapper86_copies817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_405_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row405 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_405_2
  simp only [← c26172, ← c26173, ← c26174] at e_405_2
  have hr := e_405_2
  linear_combination hr

theorem publicBatchWrapper86_f4350 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 405 15) = a (.wire 11 3) * a (.virt 1756) := by
  have c26175 := (publicBatchWrapper86_copies817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c26176 := (publicBatchWrapper86_copies818 a h).1
  have c26177 := (publicBatchWrapper86_copies818 a h).2.1
  have e_405_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row405 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_405_3
  simp only [← c26175, ← c26176, ← c26177] at e_405_3
  have hr := e_405_3
  linear_combination hr

theorem publicBatchWrapper86_f4351 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 405 19) = a (.wire 11 3) * a (.virt 1757) := by
  have c26178 := (publicBatchWrapper86_copies818 a h).2.2.1
  have c26179 := (publicBatchWrapper86_copies818 a h).2.2.2.1
  have c26180 := (publicBatchWrapper86_copies818 a h).2.2.2.2.1
  have e_405_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row405 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_405_4
  simp only [← c26178, ← c26179, ← c26180] at e_405_4
  have hr := e_405_4
  linear_combination hr

theorem publicBatchWrapper86_f4352 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 405 23) = a (.wire 11 3) * a (.virt 1758) := by
  have c26181 := (publicBatchWrapper86_copies818 a h).2.2.2.2.2.1
  have c26182 := (publicBatchWrapper86_copies818 a h).2.2.2.2.2.2.1
  have c26183 := (publicBatchWrapper86_copies818 a h).2.2.2.2.2.2.2.1
  have e_405_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row405 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_405_5
  simp only [← c26181, ← c26182, ← c26183] at e_405_5
  have hr := e_405_5
  linear_combination hr

theorem publicBatchWrapper86_f4353 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 405 27) = a (.wire 11 3) * a (.virt 1759) := by
  have c26184 := (publicBatchWrapper86_copies818 a h).2.2.2.2.2.2.2.2.1
  have c26185 := (publicBatchWrapper86_copies818 a h).2.2.2.2.2.2.2.2.2.1
  have c26186 := (publicBatchWrapper86_copies818 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_405_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row405 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_405_6
  simp only [← c26184, ← c26185, ← c26186] at e_405_6
  have hr := e_405_6
  linear_combination hr

theorem publicBatchWrapper86_f4354 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 405 31) = a (.wire 11 3) * a (.virt 1760) := by
  have c26187 := (publicBatchWrapper86_copies818 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c26188 := (publicBatchWrapper86_copies818 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26189 := (publicBatchWrapper86_copies818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_405_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row405 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_405_7
  simp only [← c26187, ← c26188, ← c26189] at e_405_7
  have hr := e_405_7
  linear_combination hr

theorem publicBatchWrapper86_f4355 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 405 35) = a (.wire 11 3) * a (.virt 1761) := by
  have c26190 := (publicBatchWrapper86_copies818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26191 := (publicBatchWrapper86_copies818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26192 := (publicBatchWrapper86_copies818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_405_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row405 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_405_8
  simp only [← c26190, ← c26191, ← c26192] at e_405_8
  have hr := e_405_8
  linear_combination hr

theorem publicBatchWrapper86_f4356 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 405 39) = a (.wire 11 3) * a (.virt 1762) := by
  have c26193 := (publicBatchWrapper86_copies818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26194 := (publicBatchWrapper86_copies818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26195 := (publicBatchWrapper86_copies818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_405_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row405 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_405_9
  simp only [← c26193, ← c26194, ← c26195] at e_405_9
  have hr := e_405_9
  linear_combination hr

theorem publicBatchWrapper86_f4357 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 405 43) = a (.wire 11 3) * a (.virt 1763) := by
  have c26196 := (publicBatchWrapper86_copies818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26197 := (publicBatchWrapper86_copies818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26198 := (publicBatchWrapper86_copies818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_405_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row405 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_405_10
  simp only [← c26196, ← c26197, ← c26198] at e_405_10
  have hr := e_405_10
  linear_combination hr

theorem publicBatchWrapper86_f4358 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 405 47) = a (.wire 11 3) * a (.virt 1764) := by
  have c26199 := (publicBatchWrapper86_copies818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26200 := (publicBatchWrapper86_copies818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26201 := (publicBatchWrapper86_copies818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_405_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row405 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_405_11
  simp only [← c26199, ← c26200, ← c26201] at e_405_11
  have hr := e_405_11
  linear_combination hr

theorem publicBatchWrapper86_f4359 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 405 51) = a (.wire 11 3) * a (.virt 1765) := by
  have c26202 := (publicBatchWrapper86_copies818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26203 := (publicBatchWrapper86_copies818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26204 := (publicBatchWrapper86_copies818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_405_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row405 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_405_12
  simp only [← c26202, ← c26203, ← c26204] at e_405_12
  have hr := e_405_12
  linear_combination hr

theorem publicBatchWrapper86_f4360 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 405 55) = a (.wire 11 3) * a (.virt 1766) := by
  have c26205 := (publicBatchWrapper86_copies818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26206 := (publicBatchWrapper86_copies818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26207 := (publicBatchWrapper86_copies818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_405_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row405 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_405_13
  simp only [← c26205, ← c26206, ← c26207] at e_405_13
  have hr := e_405_13
  linear_combination hr

theorem publicBatchWrapper86_f4361 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 405 59) = a (.wire 11 3) * a (.virt 1767) := by
  have c26208 := (publicBatchWrapper86_copies819 a h).1
  have c26209 := (publicBatchWrapper86_copies819 a h).2.1
  have c26210 := (publicBatchWrapper86_copies819 a h).2.2.1
  have e_405_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row405 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_405_14
  simp only [← c26208, ← c26209, ← c26210] at e_405_14
  have hr := e_405_14
  linear_combination hr

theorem publicBatchWrapper86_f4362 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 405 63) = a (.wire 11 3) * a (.virt 1768) := by
  have c26211 := (publicBatchWrapper86_copies819 a h).2.2.2.1
  have c26212 := (publicBatchWrapper86_copies819 a h).2.2.2.2.1
  have c26213 := (publicBatchWrapper86_copies819 a h).2.2.2.2.2.1
  have e_405_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row405 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_405_15
  simp only [← c26211, ← c26212, ← c26213] at e_405_15
  have hr := e_405_15
  linear_combination hr

theorem publicBatchWrapper86_f4363 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 405 67) = a (.wire 11 3) * a (.virt 1769) := by
  have c26214 := (publicBatchWrapper86_copies819 a h).2.2.2.2.2.2.1
  have c26215 := (publicBatchWrapper86_copies819 a h).2.2.2.2.2.2.2.1
  have c26216 := (publicBatchWrapper86_copies819 a h).2.2.2.2.2.2.2.2.1
  have e_405_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row405 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_405_16
  simp only [← c26214, ← c26215, ← c26216] at e_405_16
  have hr := e_405_16
  linear_combination hr

theorem publicBatchWrapper86_f4364 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 405 71) = a (.wire 11 39) * a (.virt 1810) := by
  have c26217 := (publicBatchWrapper86_copies819 a h).2.2.2.2.2.2.2.2.2.1
  have c26218 := (publicBatchWrapper86_copies819 a h).2.2.2.2.2.2.2.2.2.2.1
  have c26219 := (publicBatchWrapper86_copies819 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_405_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row405 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_405_17
  simp only [← c26217, ← c26218, ← c26219] at e_405_17
  have hr := e_405_17
  linear_combination hr

theorem publicBatchWrapper86_f4365 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 405 75) = a (.wire 11 39) * a (.virt 1811) := by
  have c26220 := (publicBatchWrapper86_copies819 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26221 := (publicBatchWrapper86_copies819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26222 := (publicBatchWrapper86_copies819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_405_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row405 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_405_18
  simp only [← c26220, ← c26221, ← c26222] at e_405_18
  have hr := e_405_18
  linear_combination hr

theorem publicBatchWrapper86_f4366 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 405 79) = a (.wire 11 39) * a (.virt 1812) := by
  have c26223 := (publicBatchWrapper86_copies819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26224 := (publicBatchWrapper86_copies819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26225 := (publicBatchWrapper86_copies819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_405_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row405 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_405_19
  simp only [← c26223, ← c26224, ← c26225] at e_405_19
  have hr := e_405_19
  linear_combination hr

theorem publicBatchWrapper86_f4367 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 406 3) = a (.wire 11 39) * a (.virt 1813) := by
  have c26226 := (publicBatchWrapper86_copies819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26227 := (publicBatchWrapper86_copies819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26228 := (publicBatchWrapper86_copies819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_406_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row406 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_406_0
  simp only [← c26226, ← c26227, ← c26228] at e_406_0
  have hr := e_406_0
  linear_combination hr

theorem publicBatchWrapper86_f4368 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 406 7) = a (.wire 11 39) * a (.virt 1814) := by
  have c26229 := (publicBatchWrapper86_copies819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26230 := (publicBatchWrapper86_copies819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26231 := (publicBatchWrapper86_copies819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_406_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row406 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_406_1
  simp only [← c26229, ← c26230, ← c26231] at e_406_1
  have hr := e_406_1
  linear_combination hr

theorem publicBatchWrapper86_f4369 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 406 11) = a (.wire 11 39) * a (.virt 1815) := by
  have c26232 := (publicBatchWrapper86_copies819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26233 := (publicBatchWrapper86_copies819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26234 := (publicBatchWrapper86_copies819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_406_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row406 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_406_2
  simp only [← c26232, ← c26233, ← c26234] at e_406_2
  have hr := e_406_2
  linear_combination hr

theorem publicBatchWrapper86_f4370 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 406 15) = a (.wire 11 39) * a (.virt 1816) := by
  have c26235 := (publicBatchWrapper86_copies819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26236 := (publicBatchWrapper86_copies819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26237 := (publicBatchWrapper86_copies819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_406_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row406 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_406_3
  simp only [← c26235, ← c26236, ← c26237] at e_406_3
  have hr := e_406_3
  linear_combination hr

theorem publicBatchWrapper86_f4371 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 406 19) = a (.wire 11 39) * a (.virt 1817) := by
  have c26238 := (publicBatchWrapper86_copies819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26239 := (publicBatchWrapper86_copies819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c26240 := (publicBatchWrapper86_copies820 a h).1
  have e_406_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row406 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_406_4
  simp only [← c26238, ← c26239, ← c26240] at e_406_4
  have hr := e_406_4
  linear_combination hr

theorem publicBatchWrapper86_f4372 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 406 23) = a (.wire 11 39) * a (.virt 1818) := by
  have c26241 := (publicBatchWrapper86_copies820 a h).2.1
  have c26242 := (publicBatchWrapper86_copies820 a h).2.2.1
  have c26243 := (publicBatchWrapper86_copies820 a h).2.2.2.1
  have e_406_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row406 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_406_5
  simp only [← c26241, ← c26242, ← c26243] at e_406_5
  have hr := e_406_5
  linear_combination hr

theorem publicBatchWrapper86_f4373 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 406 27) = a (.wire 11 39) * a (.virt 1819) := by
  have c26244 := (publicBatchWrapper86_copies820 a h).2.2.2.2.1
  have c26245 := (publicBatchWrapper86_copies820 a h).2.2.2.2.2.1
  have c26246 := (publicBatchWrapper86_copies820 a h).2.2.2.2.2.2.1
  have e_406_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row406 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_406_6
  simp only [← c26244, ← c26245, ← c26246] at e_406_6
  have hr := e_406_6
  linear_combination hr

theorem publicBatchWrapper86_f4374 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 406 31) = a (.wire 11 39) * a (.virt 1820) := by
  have c26247 := (publicBatchWrapper86_copies820 a h).2.2.2.2.2.2.2.1
  have c26248 := (publicBatchWrapper86_copies820 a h).2.2.2.2.2.2.2.2.1
  have c26249 := (publicBatchWrapper86_copies820 a h).2.2.2.2.2.2.2.2.2.1
  have e_406_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row406 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_406_7
  simp only [← c26247, ← c26248, ← c26249] at e_406_7
  have hr := e_406_7
  linear_combination hr

theorem publicBatchWrapper86_f4375 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 406 35) = a (.wire 11 39) * a (.virt 1821) := by
  have c26250 := (publicBatchWrapper86_copies820 a h).2.2.2.2.2.2.2.2.2.2.1
  have c26251 := (publicBatchWrapper86_copies820 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c26252 := (publicBatchWrapper86_copies820 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_406_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row406 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_406_8
  simp only [← c26250, ← c26251, ← c26252] at e_406_8
  have hr := e_406_8
  linear_combination hr

theorem publicBatchWrapper86_f4376 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 406 39) = a (.wire 11 39) * a (.virt 1822) := by
  have c26253 := (publicBatchWrapper86_copies820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26254 := (publicBatchWrapper86_copies820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26255 := (publicBatchWrapper86_copies820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_406_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row406 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_406_9
  simp only [← c26253, ← c26254, ← c26255] at e_406_9
  have hr := e_406_9
  linear_combination hr

theorem publicBatchWrapper86_f4377 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 406 43) = a (.wire 11 39) * a (.virt 1823) := by
  have c26256 := (publicBatchWrapper86_copies820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26257 := (publicBatchWrapper86_copies820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26258 := (publicBatchWrapper86_copies820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_406_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row406 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_406_10
  simp only [← c26256, ← c26257, ← c26258] at e_406_10
  have hr := e_406_10
  linear_combination hr

theorem publicBatchWrapper86_f4378 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 406 47) = a (.wire 11 39) * a (.virt 1824) := by
  have c26259 := (publicBatchWrapper86_copies820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26260 := (publicBatchWrapper86_copies820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26261 := (publicBatchWrapper86_copies820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_406_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row406 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_406_11
  simp only [← c26259, ← c26260, ← c26261] at e_406_11
  have hr := e_406_11
  linear_combination hr

theorem publicBatchWrapper86_f4379 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 406 51) = a (.wire 11 39) * a (.virt 1825) := by
  have c26262 := (publicBatchWrapper86_copies820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26263 := (publicBatchWrapper86_copies820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26264 := (publicBatchWrapper86_copies820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_406_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row406 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_406_12
  simp only [← c26262, ← c26263, ← c26264] at e_406_12
  have hr := e_406_12
  linear_combination hr

theorem publicBatchWrapper86_f4380 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 406 55) = a (.wire 11 39) * a (.virt 1826) := by
  have c26265 := (publicBatchWrapper86_copies820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26266 := (publicBatchWrapper86_copies820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26267 := (publicBatchWrapper86_copies820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_406_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row406 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_406_13
  simp only [← c26265, ← c26266, ← c26267] at e_406_13
  have hr := e_406_13
  linear_combination hr

theorem publicBatchWrapper86_f4381 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 406 59) = a (.wire 11 39) * a (.virt 1827) := by
  have c26268 := (publicBatchWrapper86_copies820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26269 := (publicBatchWrapper86_copies820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26270 := (publicBatchWrapper86_copies820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_406_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row406 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_406_14
  simp only [← c26268, ← c26269, ← c26270] at e_406_14
  have hr := e_406_14
  linear_combination hr

theorem publicBatchWrapper86_f4382 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 406 63) = a (.wire 11 39) * a (.virt 1828) := by
  have c26271 := (publicBatchWrapper86_copies820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c26272 := (publicBatchWrapper86_copies821 a h).1
  have c26273 := (publicBatchWrapper86_copies821 a h).2.1
  have e_406_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row406 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_406_15
  simp only [← c26271, ← c26272, ← c26273] at e_406_15
  have hr := e_406_15
  linear_combination hr

theorem publicBatchWrapper86_f4383 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 406 67) = a (.wire 11 39) * a (.virt 1829) := by
  have c26274 := (publicBatchWrapper86_copies821 a h).2.2.1
  have c26275 := (publicBatchWrapper86_copies821 a h).2.2.2.1
  have c26276 := (publicBatchWrapper86_copies821 a h).2.2.2.2.1
  have e_406_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row406 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_406_16
  simp only [← c26274, ← c26275, ← c26276] at e_406_16
  have hr := e_406_16
  linear_combination hr

theorem publicBatchWrapper86_f4384 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 406 71) = a (.wire 11 39) * a (.virt 1830) := by
  have c26277 := (publicBatchWrapper86_copies821 a h).2.2.2.2.2.1
  have c26278 := (publicBatchWrapper86_copies821 a h).2.2.2.2.2.2.1
  have c26279 := (publicBatchWrapper86_copies821 a h).2.2.2.2.2.2.2.1
  have e_406_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row406 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_406_17
  simp only [← c26277, ← c26278, ← c26279] at e_406_17
  have hr := e_406_17
  linear_combination hr

theorem publicBatchWrapper86_f4385 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 406 75) = a (.wire 11 39) * a (.virt 1831) := by
  have c26280 := (publicBatchWrapper86_copies821 a h).2.2.2.2.2.2.2.2.1
  have c26281 := (publicBatchWrapper86_copies821 a h).2.2.2.2.2.2.2.2.2.1
  have c26282 := (publicBatchWrapper86_copies821 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_406_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row406 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_406_18
  simp only [← c26280, ← c26281, ← c26282] at e_406_18
  have hr := e_406_18
  linear_combination hr

theorem publicBatchWrapper86_f4386 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 406 79) = a (.wire 11 39) * a (.virt 1832) := by
  have c26283 := (publicBatchWrapper86_copies821 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c26284 := (publicBatchWrapper86_copies821 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26285 := (publicBatchWrapper86_copies821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_406_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row406 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_406_19
  simp only [← c26283, ← c26284, ← c26285] at e_406_19
  have hr := e_406_19
  linear_combination hr

theorem publicBatchWrapper86_f4387 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 407 3) = a (.wire 11 39) * a (.virt 1833) := by
  have c26286 := (publicBatchWrapper86_copies821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26287 := (publicBatchWrapper86_copies821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26288 := (publicBatchWrapper86_copies821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_407_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row407 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_407_0
  simp only [← c26286, ← c26287, ← c26288] at e_407_0
  have hr := e_407_0
  linear_combination hr

theorem publicBatchWrapper86_f4388 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 407 7) = a (.wire 11 39) * a (.virt 1834) := by
  have c26289 := (publicBatchWrapper86_copies821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26290 := (publicBatchWrapper86_copies821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26291 := (publicBatchWrapper86_copies821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_407_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row407 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_407_1
  simp only [← c26289, ← c26290, ← c26291] at e_407_1
  have hr := e_407_1
  linear_combination hr

theorem publicBatchWrapper86_f4389 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 407 11) = a (.wire 11 39) * a (.virt 1835) := by
  have c26292 := (publicBatchWrapper86_copies821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26293 := (publicBatchWrapper86_copies821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26294 := (publicBatchWrapper86_copies821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_407_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row407 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_407_2
  simp only [← c26292, ← c26293, ← c26294] at e_407_2
  have hr := e_407_2
  linear_combination hr

theorem publicBatchWrapper86_f4390 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 407 15) = a (.wire 11 39) * a (.virt 1836) := by
  have c26295 := (publicBatchWrapper86_copies821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26296 := (publicBatchWrapper86_copies821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26297 := (publicBatchWrapper86_copies821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_407_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row407 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_407_3
  simp only [← c26295, ← c26296, ← c26297] at e_407_3
  have hr := e_407_3
  linear_combination hr

theorem publicBatchWrapper86_f4391 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 407 19) = a (.wire 11 39) * a (.virt 1837) := by
  have c26298 := (publicBatchWrapper86_copies821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26299 := (publicBatchWrapper86_copies821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26300 := (publicBatchWrapper86_copies821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_407_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row407 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_407_4
  simp only [← c26298, ← c26299, ← c26300] at e_407_4
  have hr := e_407_4
  linear_combination hr

theorem publicBatchWrapper86_f4392 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 407 23) = a (.wire 11 39) * a (.virt 1838) := by
  have c26301 := (publicBatchWrapper86_copies821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26302 := (publicBatchWrapper86_copies821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26303 := (publicBatchWrapper86_copies821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_407_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row407 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_407_5
  simp only [← c26301, ← c26302, ← c26303] at e_407_5
  have hr := e_407_5
  linear_combination hr

theorem publicBatchWrapper86_f4393 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 407 27) = a (.wire 11 39) * a (.virt 1839) := by
  have c26304 := (publicBatchWrapper86_copies822 a h).1
  have c26305 := (publicBatchWrapper86_copies822 a h).2.1
  have c26306 := (publicBatchWrapper86_copies822 a h).2.2.1
  have e_407_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row407 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_407_6
  simp only [← c26304, ← c26305, ← c26306] at e_407_6
  have hr := e_407_6
  linear_combination hr

theorem publicBatchWrapper86_f4394 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 407 31) = a (.wire 11 39) * a (.virt 1840) := by
  have c26307 := (publicBatchWrapper86_copies822 a h).2.2.2.1
  have c26308 := (publicBatchWrapper86_copies822 a h).2.2.2.2.1
  have c26309 := (publicBatchWrapper86_copies822 a h).2.2.2.2.2.1
  have e_407_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row407 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_407_7
  simp only [← c26307, ← c26308, ← c26309] at e_407_7
  have hr := e_407_7
  linear_combination hr

theorem publicBatchWrapper86_f4395 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 407 35) = a (.wire 11 39) * a (.virt 1841) := by
  have c26310 := (publicBatchWrapper86_copies822 a h).2.2.2.2.2.2.1
  have c26311 := (publicBatchWrapper86_copies822 a h).2.2.2.2.2.2.2.1
  have c26312 := (publicBatchWrapper86_copies822 a h).2.2.2.2.2.2.2.2.1
  have e_407_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row407 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_407_8
  simp only [← c26310, ← c26311, ← c26312] at e_407_8
  have hr := e_407_8
  linear_combination hr

theorem publicBatchWrapper86_f4396 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 407 39) = a (.wire 11 39) * a (.virt 1842) := by
  have c26313 := (publicBatchWrapper86_copies822 a h).2.2.2.2.2.2.2.2.2.1
  have c26314 := (publicBatchWrapper86_copies822 a h).2.2.2.2.2.2.2.2.2.2.1
  have c26315 := (publicBatchWrapper86_copies822 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_407_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row407 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_407_9
  simp only [← c26313, ← c26314, ← c26315] at e_407_9
  have hr := e_407_9
  linear_combination hr

theorem publicBatchWrapper86_f4397 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 407 43) = a (.wire 11 39) * a (.virt 1843) := by
  have c26316 := (publicBatchWrapper86_copies822 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26317 := (publicBatchWrapper86_copies822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26318 := (publicBatchWrapper86_copies822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_407_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row407 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_407_10
  simp only [← c26316, ← c26317, ← c26318] at e_407_10
  have hr := e_407_10
  linear_combination hr

theorem publicBatchWrapper86_f4398 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 407 47) = a (.wire 11 39) * a (.virt 1844) := by
  have c26319 := (publicBatchWrapper86_copies822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26320 := (publicBatchWrapper86_copies822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26321 := (publicBatchWrapper86_copies822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_407_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row407 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_407_11
  simp only [← c26319, ← c26320, ← c26321] at e_407_11
  have hr := e_407_11
  linear_combination hr

theorem publicBatchWrapper86_f4399 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 407 51) = a (.wire 11 39) * a (.virt 1845) := by
  have c26322 := (publicBatchWrapper86_copies822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26323 := (publicBatchWrapper86_copies822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26324 := (publicBatchWrapper86_copies822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_407_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row407 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_407_12
  simp only [← c26322, ← c26323, ← c26324] at e_407_12
  have hr := e_407_12
  linear_combination hr

theorem publicBatchWrapper86_f4400 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 407 55) = a (.wire 11 39) * a (.virt 1846) := by
  have c26325 := (publicBatchWrapper86_copies822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26326 := (publicBatchWrapper86_copies822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26327 := (publicBatchWrapper86_copies822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_407_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row407 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_407_13
  simp only [← c26325, ← c26326, ← c26327] at e_407_13
  have hr := e_407_13
  linear_combination hr

theorem publicBatchWrapper86_f4401 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 407 59) = a (.wire 11 39) * a (.virt 1847) := by
  have c26328 := (publicBatchWrapper86_copies822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26329 := (publicBatchWrapper86_copies822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26330 := (publicBatchWrapper86_copies822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_407_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row407 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_407_14
  simp only [← c26328, ← c26329, ← c26330] at e_407_14
  have hr := e_407_14
  linear_combination hr

theorem publicBatchWrapper86_f4402 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 407 63) = a (.wire 11 39) * a (.virt 1848) := by
  have c26331 := (publicBatchWrapper86_copies822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26332 := (publicBatchWrapper86_copies822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26333 := (publicBatchWrapper86_copies822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_407_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row407 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_407_15
  simp only [← c26331, ← c26332, ← c26333] at e_407_15
  have hr := e_407_15
  linear_combination hr

theorem publicBatchWrapper86_f4403 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 407 67) = a (.wire 11 39) * a (.virt 1849) := by
  have c26334 := (publicBatchWrapper86_copies822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26335 := (publicBatchWrapper86_copies822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c26336 := (publicBatchWrapper86_copies823 a h).1
  have e_407_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row407 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_407_16
  simp only [← c26334, ← c26335, ← c26336] at e_407_16
  have hr := e_407_16
  linear_combination hr

theorem publicBatchWrapper86_f4404 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 407 71) = a (.wire 11 39) * a (.virt 1850) := by
  have c26337 := (publicBatchWrapper86_copies823 a h).2.1
  have c26338 := (publicBatchWrapper86_copies823 a h).2.2.1
  have c26339 := (publicBatchWrapper86_copies823 a h).2.2.2.1
  have e_407_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row407 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_407_17
  simp only [← c26337, ← c26338, ← c26339] at e_407_17
  have hr := e_407_17
  linear_combination hr

theorem publicBatchWrapper86_f4405 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 407 75) = a (.wire 11 39) * a (.virt 1851) := by
  have c26340 := (publicBatchWrapper86_copies823 a h).2.2.2.2.1
  have c26341 := (publicBatchWrapper86_copies823 a h).2.2.2.2.2.1
  have c26342 := (publicBatchWrapper86_copies823 a h).2.2.2.2.2.2.1
  have e_407_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row407 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_407_18
  simp only [← c26340, ← c26341, ← c26342] at e_407_18
  have hr := e_407_18
  linear_combination hr

theorem publicBatchWrapper86_f4406 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 407 79) = a (.wire 11 39) * a (.virt 1852) := by
  have c26343 := (publicBatchWrapper86_copies823 a h).2.2.2.2.2.2.2.1
  have c26344 := (publicBatchWrapper86_copies823 a h).2.2.2.2.2.2.2.2.1
  have c26345 := (publicBatchWrapper86_copies823 a h).2.2.2.2.2.2.2.2.2.1
  have e_407_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row407 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_407_19
  simp only [← c26343, ← c26344, ← c26345] at e_407_19
  have hr := e_407_19
  linear_combination hr

theorem publicBatchWrapper86_f4407 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 408 3) = a (.wire 11 39) * a (.virt 1853) := by
  have c26346 := (publicBatchWrapper86_copies823 a h).2.2.2.2.2.2.2.2.2.2.1
  have c26347 := (publicBatchWrapper86_copies823 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c26348 := (publicBatchWrapper86_copies823 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_408_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row408 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_408_0
  simp only [← c26346, ← c26347, ← c26348] at e_408_0
  have hr := e_408_0
  linear_combination hr

theorem publicBatchWrapper86_f4408 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 408 7) = a (.wire 11 39) * a (.virt 1854) := by
  have c26349 := (publicBatchWrapper86_copies823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26350 := (publicBatchWrapper86_copies823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26351 := (publicBatchWrapper86_copies823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_408_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row408 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_408_1
  simp only [← c26349, ← c26350, ← c26351] at e_408_1
  have hr := e_408_1
  linear_combination hr

theorem publicBatchWrapper86_f4409 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 408 11) = a (.wire 11 39) * a (.virt 1855) := by
  have c26352 := (publicBatchWrapper86_copies823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26353 := (publicBatchWrapper86_copies823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26354 := (publicBatchWrapper86_copies823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_408_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row408 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_408_2
  simp only [← c26352, ← c26353, ← c26354] at e_408_2
  have hr := e_408_2
  linear_combination hr

theorem publicBatchWrapper86_f4410 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 408 15) = a (.wire 11 39) * a (.virt 1856) := by
  have c26355 := (publicBatchWrapper86_copies823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26356 := (publicBatchWrapper86_copies823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26357 := (publicBatchWrapper86_copies823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_408_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row408 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_408_3
  simp only [← c26355, ← c26356, ← c26357] at e_408_3
  have hr := e_408_3
  linear_combination hr

theorem publicBatchWrapper86_f4411 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 408 19) = a (.wire 11 39) * a (.virt 1857) := by
  have c26358 := (publicBatchWrapper86_copies823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26359 := (publicBatchWrapper86_copies823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26360 := (publicBatchWrapper86_copies823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_408_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row408 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_408_4
  simp only [← c26358, ← c26359, ← c26360] at e_408_4
  have hr := e_408_4
  linear_combination hr

theorem publicBatchWrapper86_f4412 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 408 23) = a (.wire 11 39) * a (.virt 1858) := by
  have c26361 := (publicBatchWrapper86_copies823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26362 := (publicBatchWrapper86_copies823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26363 := (publicBatchWrapper86_copies823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_408_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row408 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_408_5
  simp only [← c26361, ← c26362, ← c26363] at e_408_5
  have hr := e_408_5
  linear_combination hr

theorem publicBatchWrapper86_f4413 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 408 27) = a (.wire 11 39) * a (.virt 1859) := by
  have c26364 := (publicBatchWrapper86_copies823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26365 := (publicBatchWrapper86_copies823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26366 := (publicBatchWrapper86_copies823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_408_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row408 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_408_6
  simp only [← c26364, ← c26365, ← c26366] at e_408_6
  have hr := e_408_6
  linear_combination hr

theorem publicBatchWrapper86_f4414 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 408 31) = a (.wire 11 39) * a (.virt 1860) := by
  have c26367 := (publicBatchWrapper86_copies823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c26368 := (publicBatchWrapper86_copies824 a h).1
  have c26369 := (publicBatchWrapper86_copies824 a h).2.1
  have e_408_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row408 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_408_7
  simp only [← c26367, ← c26368, ← c26369] at e_408_7
  have hr := e_408_7
  linear_combination hr

theorem publicBatchWrapper86_f4415 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 408 35) = a (.wire 11 39) * a (.virt 1861) := by
  have c26370 := (publicBatchWrapper86_copies824 a h).2.2.1
  have c26371 := (publicBatchWrapper86_copies824 a h).2.2.2.1
  have c26372 := (publicBatchWrapper86_copies824 a h).2.2.2.2.1
  have e_408_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row408 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_408_8
  simp only [← c26370, ← c26371, ← c26372] at e_408_8
  have hr := e_408_8
  linear_combination hr

theorem publicBatchWrapper86_f4416 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 408 39) = a (.wire 11 39) * a (.virt 1862) := by
  have c26373 := (publicBatchWrapper86_copies824 a h).2.2.2.2.2.1
  have c26374 := (publicBatchWrapper86_copies824 a h).2.2.2.2.2.2.1
  have c26375 := (publicBatchWrapper86_copies824 a h).2.2.2.2.2.2.2.1
  have e_408_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row408 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_408_9
  simp only [← c26373, ← c26374, ← c26375] at e_408_9
  have hr := e_408_9
  linear_combination hr

theorem publicBatchWrapper86_f4417 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 408 43) = a (.wire 11 39) * a (.virt 1863) := by
  have c26376 := (publicBatchWrapper86_copies824 a h).2.2.2.2.2.2.2.2.1
  have c26377 := (publicBatchWrapper86_copies824 a h).2.2.2.2.2.2.2.2.2.1
  have c26378 := (publicBatchWrapper86_copies824 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_408_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row408 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_408_10
  simp only [← c26376, ← c26377, ← c26378] at e_408_10
  have hr := e_408_10
  linear_combination hr

theorem publicBatchWrapper86_f4418 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 408 47) = a (.wire 11 39) * a (.virt 1864) := by
  have c26379 := (publicBatchWrapper86_copies824 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c26380 := (publicBatchWrapper86_copies824 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26381 := (publicBatchWrapper86_copies824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_408_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row408 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_408_11
  simp only [← c26379, ← c26380, ← c26381] at e_408_11
  have hr := e_408_11
  linear_combination hr

theorem publicBatchWrapper86_f4419 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 408 51) = a (.wire 11 39) * a (.virt 1865) := by
  have c26382 := (publicBatchWrapper86_copies824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26383 := (publicBatchWrapper86_copies824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26384 := (publicBatchWrapper86_copies824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_408_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row408 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_408_12
  simp only [← c26382, ← c26383, ← c26384] at e_408_12
  have hr := e_408_12
  linear_combination hr

theorem publicBatchWrapper86_f4420 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 408 55) = a (.wire 11 39) * a (.virt 1866) := by
  have c26385 := (publicBatchWrapper86_copies824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26386 := (publicBatchWrapper86_copies824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26387 := (publicBatchWrapper86_copies824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_408_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row408 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_408_13
  simp only [← c26385, ← c26386, ← c26387] at e_408_13
  have hr := e_408_13
  linear_combination hr

theorem publicBatchWrapper86_f4421 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 408 59) = a (.wire 11 39) * a (.virt 1867) := by
  have c26388 := (publicBatchWrapper86_copies824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26389 := (publicBatchWrapper86_copies824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26390 := (publicBatchWrapper86_copies824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_408_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row408 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_408_14
  simp only [← c26388, ← c26389, ← c26390] at e_408_14
  have hr := e_408_14
  linear_combination hr

theorem publicBatchWrapper86_f4422 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 408 63) = a (.wire 11 39) * a (.virt 1868) := by
  have c26391 := (publicBatchWrapper86_copies824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26392 := (publicBatchWrapper86_copies824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26393 := (publicBatchWrapper86_copies824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_408_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row408 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_408_15
  simp only [← c26391, ← c26392, ← c26393] at e_408_15
  have hr := e_408_15
  linear_combination hr

theorem publicBatchWrapper86_f4423 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 408 67) = a (.wire 11 39) * a (.virt 1869) := by
  have c26394 := (publicBatchWrapper86_copies824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26395 := (publicBatchWrapper86_copies824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26396 := (publicBatchWrapper86_copies824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_408_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row408 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_408_16
  simp only [← c26394, ← c26395, ← c26396] at e_408_16
  have hr := e_408_16
  linear_combination hr

theorem publicBatchWrapper86_f4424 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 408 71) = a (.wire 11 39) * a (.virt 1870) := by
  have c26397 := (publicBatchWrapper86_copies824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26398 := (publicBatchWrapper86_copies824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26399 := (publicBatchWrapper86_copies824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_408_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row408 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_408_17
  simp only [← c26397, ← c26398, ← c26399] at e_408_17
  have hr := e_408_17
  linear_combination hr

theorem publicBatchWrapper86_f4425 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 408 75) = a (.wire 11 39) * a (.virt 1871) := by
  have c26400 := (publicBatchWrapper86_copies825 a h).1
  have c26401 := (publicBatchWrapper86_copies825 a h).2.1
  have c26402 := (publicBatchWrapper86_copies825 a h).2.2.1
  have e_408_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row408 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_408_18
  simp only [← c26400, ← c26401, ← c26402] at e_408_18
  have hr := e_408_18
  linear_combination hr

theorem publicBatchWrapper86_f4426 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 408 79) = a (.wire 11 39) * a (.virt 1872) := by
  have c26403 := (publicBatchWrapper86_copies825 a h).2.2.2.1
  have c26404 := (publicBatchWrapper86_copies825 a h).2.2.2.2.1
  have c26405 := (publicBatchWrapper86_copies825 a h).2.2.2.2.2.1
  have e_408_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row408 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_408_19
  simp only [← c26403, ← c26404, ← c26405] at e_408_19
  have hr := e_408_19
  linear_combination hr

theorem publicBatchWrapper86_f4427 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 409 3) = a (.wire 11 39) * a (.virt 1873) := by
  have c26406 := (publicBatchWrapper86_copies825 a h).2.2.2.2.2.2.1
  have c26407 := (publicBatchWrapper86_copies825 a h).2.2.2.2.2.2.2.1
  have c26408 := (publicBatchWrapper86_copies825 a h).2.2.2.2.2.2.2.2.1
  have e_409_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row409 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_409_0
  simp only [← c26406, ← c26407, ← c26408] at e_409_0
  have hr := e_409_0
  linear_combination hr

theorem publicBatchWrapper86_f4428 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 409 7) = a (.wire 11 39) * a (.virt 1874) := by
  have c26409 := (publicBatchWrapper86_copies825 a h).2.2.2.2.2.2.2.2.2.1
  have c26410 := (publicBatchWrapper86_copies825 a h).2.2.2.2.2.2.2.2.2.2.1
  have c26411 := (publicBatchWrapper86_copies825 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_409_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row409 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_409_1
  simp only [← c26409, ← c26410, ← c26411] at e_409_1
  have hr := e_409_1
  linear_combination hr

theorem publicBatchWrapper86_f4429 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 409 11) = a (.wire 11 39) * a (.virt 1875) := by
  have c26412 := (publicBatchWrapper86_copies825 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26413 := (publicBatchWrapper86_copies825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26414 := (publicBatchWrapper86_copies825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_409_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row409 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_409_2
  simp only [← c26412, ← c26413, ← c26414] at e_409_2
  have hr := e_409_2
  linear_combination hr

theorem publicBatchWrapper86_f4430 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 409 15) = a (.wire 11 39) * a (.virt 1876) := by
  have c26415 := (publicBatchWrapper86_copies825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26416 := (publicBatchWrapper86_copies825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26417 := (publicBatchWrapper86_copies825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_409_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row409 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_409_3
  simp only [← c26415, ← c26416, ← c26417] at e_409_3
  have hr := e_409_3
  linear_combination hr

theorem publicBatchWrapper86_f4431 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 409 19) = a (.wire 11 39) * a (.virt 1877) := by
  have c26418 := (publicBatchWrapper86_copies825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26419 := (publicBatchWrapper86_copies825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26420 := (publicBatchWrapper86_copies825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_409_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row409 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_409_4
  simp only [← c26418, ← c26419, ← c26420] at e_409_4
  have hr := e_409_4
  linear_combination hr

theorem publicBatchWrapper86_f4432 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 409 23) = a (.wire 11 39) * a (.virt 1878) := by
  have c26421 := (publicBatchWrapper86_copies825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26422 := (publicBatchWrapper86_copies825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26423 := (publicBatchWrapper86_copies825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_409_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row409 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_409_5
  simp only [← c26421, ← c26422, ← c26423] at e_409_5
  have hr := e_409_5
  linear_combination hr

theorem publicBatchWrapper86_f4433 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 409 27) = a (.wire 11 39) * a (.virt 1879) := by
  have c26424 := (publicBatchWrapper86_copies825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26425 := (publicBatchWrapper86_copies825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26426 := (publicBatchWrapper86_copies825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_409_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row409 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_409_6
  simp only [← c26424, ← c26425, ← c26426] at e_409_6
  have hr := e_409_6
  linear_combination hr

theorem publicBatchWrapper86_f4434 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 409 31) = a (.wire 11 39) * a (.virt 1880) := by
  have c26427 := (publicBatchWrapper86_copies825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26428 := (publicBatchWrapper86_copies825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26429 := (publicBatchWrapper86_copies825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_409_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row409 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_409_7
  simp only [← c26427, ← c26428, ← c26429] at e_409_7
  have hr := e_409_7
  linear_combination hr

theorem publicBatchWrapper86_f4435 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 409 35) = a (.wire 11 39) * a (.virt 1881) := by
  have c26430 := (publicBatchWrapper86_copies825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26431 := (publicBatchWrapper86_copies825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c26432 := (publicBatchWrapper86_copies826 a h).1
  have e_409_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row409 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_409_8
  simp only [← c26430, ← c26431, ← c26432] at e_409_8
  have hr := e_409_8
  linear_combination hr

theorem publicBatchWrapper86_f4436 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 409 39) = a (.wire 11 39) * a (.virt 1882) := by
  have c26433 := (publicBatchWrapper86_copies826 a h).2.1
  have c26434 := (publicBatchWrapper86_copies826 a h).2.2.1
  have c26435 := (publicBatchWrapper86_copies826 a h).2.2.2.1
  have e_409_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row409 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_409_9
  simp only [← c26433, ← c26434, ← c26435] at e_409_9
  have hr := e_409_9
  linear_combination hr

theorem publicBatchWrapper86_f4437 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 409 43) = a (.wire 11 39) * a (.virt 1883) := by
  have c26436 := (publicBatchWrapper86_copies826 a h).2.2.2.2.1
  have c26437 := (publicBatchWrapper86_copies826 a h).2.2.2.2.2.1
  have c26438 := (publicBatchWrapper86_copies826 a h).2.2.2.2.2.2.1
  have e_409_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row409 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_409_10
  simp only [← c26436, ← c26437, ← c26438] at e_409_10
  have hr := e_409_10
  linear_combination hr

theorem publicBatchWrapper86_f4438 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 409 47) = a (.wire 11 39) * a (.virt 1884) := by
  have c26439 := (publicBatchWrapper86_copies826 a h).2.2.2.2.2.2.2.1
  have c26440 := (publicBatchWrapper86_copies826 a h).2.2.2.2.2.2.2.2.1
  have c26441 := (publicBatchWrapper86_copies826 a h).2.2.2.2.2.2.2.2.2.1
  have e_409_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row409 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_409_11
  simp only [← c26439, ← c26440, ← c26441] at e_409_11
  have hr := e_409_11
  linear_combination hr

theorem publicBatchWrapper86_f4439 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 409 51) = a (.wire 11 39) * a (.virt 1885) := by
  have c26442 := (publicBatchWrapper86_copies826 a h).2.2.2.2.2.2.2.2.2.2.1
  have c26443 := (publicBatchWrapper86_copies826 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c26444 := (publicBatchWrapper86_copies826 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_409_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row409 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_409_12
  simp only [← c26442, ← c26443, ← c26444] at e_409_12
  have hr := e_409_12
  linear_combination hr

theorem publicBatchWrapper86_f4440 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 409 55) = a (.wire 11 39) * a (.virt 1886) := by
  have c26445 := (publicBatchWrapper86_copies826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26446 := (publicBatchWrapper86_copies826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26447 := (publicBatchWrapper86_copies826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_409_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row409 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_409_13
  simp only [← c26445, ← c26446, ← c26447] at e_409_13
  have hr := e_409_13
  linear_combination hr

theorem publicBatchWrapper86_f4441 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 409 59) = a (.wire 11 39) * a (.virt 1887) := by
  have c26448 := (publicBatchWrapper86_copies826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26449 := (publicBatchWrapper86_copies826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26450 := (publicBatchWrapper86_copies826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_409_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row409 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_409_14
  simp only [← c26448, ← c26449, ← c26450] at e_409_14
  have hr := e_409_14
  linear_combination hr

theorem publicBatchWrapper86_f4442 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 409 63) = a (.wire 11 39) * a (.virt 1888) := by
  have c26451 := (publicBatchWrapper86_copies826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26452 := (publicBatchWrapper86_copies826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26453 := (publicBatchWrapper86_copies826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_409_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row409 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_409_15
  simp only [← c26451, ← c26452, ← c26453] at e_409_15
  have hr := e_409_15
  linear_combination hr

theorem publicBatchWrapper86_f4443 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 409 67) = a (.wire 11 39) * a (.virt 1889) := by
  have c26454 := (publicBatchWrapper86_copies826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26455 := (publicBatchWrapper86_copies826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26456 := (publicBatchWrapper86_copies826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_409_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row409 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_409_16
  simp only [← c26454, ← c26455, ← c26456] at e_409_16
  have hr := e_409_16
  linear_combination hr

theorem publicBatchWrapper86_f4444 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 409 71) = a (.wire 11 39) * a (.virt 1890) := by
  have c26457 := (publicBatchWrapper86_copies826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26458 := (publicBatchWrapper86_copies826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26459 := (publicBatchWrapper86_copies826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_409_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row409 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_409_17
  simp only [← c26457, ← c26458, ← c26459] at e_409_17
  have hr := e_409_17
  linear_combination hr

theorem publicBatchWrapper86_f4445 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 409 75) = a (.wire 11 39) * a (.virt 1891) := by
  have c26460 := (publicBatchWrapper86_copies826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26461 := (publicBatchWrapper86_copies826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26462 := (publicBatchWrapper86_copies826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_409_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row409 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_409_18
  simp only [← c26460, ← c26461, ← c26462] at e_409_18
  have hr := e_409_18
  linear_combination hr

theorem publicBatchWrapper86_f4446 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 409 79) = a (.wire 11 39) * a (.virt 1892) := by
  have c26463 := (publicBatchWrapper86_copies826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c26464 := (publicBatchWrapper86_copies827 a h).1
  have c26465 := (publicBatchWrapper86_copies827 a h).2.1
  have e_409_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row409 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_409_19
  simp only [← c26463, ← c26464, ← c26465] at e_409_19
  have hr := e_409_19
  linear_combination hr

theorem publicBatchWrapper86_f4447 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 410 3) = a (.wire 11 39) * a (.virt 1893) := by
  have c26466 := (publicBatchWrapper86_copies827 a h).2.2.1
  have c26467 := (publicBatchWrapper86_copies827 a h).2.2.2.1
  have c26468 := (publicBatchWrapper86_copies827 a h).2.2.2.2.1
  have e_410_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row410 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_410_0
  simp only [← c26466, ← c26467, ← c26468] at e_410_0
  have hr := e_410_0
  linear_combination hr

theorem publicBatchWrapper86_f4448 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 410 7) = a (.wire 11 39) * a (.virt 1894) := by
  have c26469 := (publicBatchWrapper86_copies827 a h).2.2.2.2.2.1
  have c26470 := (publicBatchWrapper86_copies827 a h).2.2.2.2.2.2.1
  have c26471 := (publicBatchWrapper86_copies827 a h).2.2.2.2.2.2.2.1
  have e_410_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row410 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_410_1
  simp only [← c26469, ← c26470, ← c26471] at e_410_1
  have hr := e_410_1
  linear_combination hr

theorem publicBatchWrapper86_f4449 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 410 11) = a (.wire 11 39) * a (.virt 1895) := by
  have c26472 := (publicBatchWrapper86_copies827 a h).2.2.2.2.2.2.2.2.1
  have c26473 := (publicBatchWrapper86_copies827 a h).2.2.2.2.2.2.2.2.2.1
  have c26474 := (publicBatchWrapper86_copies827 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_410_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row410 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_410_2
  simp only [← c26472, ← c26473, ← c26474] at e_410_2
  have hr := e_410_2
  linear_combination hr

theorem publicBatchWrapper86_f4450 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 410 15) = a (.wire 11 39) * a (.virt 1896) := by
  have c26475 := (publicBatchWrapper86_copies827 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c26476 := (publicBatchWrapper86_copies827 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26477 := (publicBatchWrapper86_copies827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_410_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row410 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_410_3
  simp only [← c26475, ← c26476, ← c26477] at e_410_3
  have hr := e_410_3
  linear_combination hr

theorem publicBatchWrapper86_f4451 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 410 19) = a (.wire 11 39) * a (.virt 1897) := by
  have c26478 := (publicBatchWrapper86_copies827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26479 := (publicBatchWrapper86_copies827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26480 := (publicBatchWrapper86_copies827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_410_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row410 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_410_4
  simp only [← c26478, ← c26479, ← c26480] at e_410_4
  have hr := e_410_4
  linear_combination hr

theorem publicBatchWrapper86_f4452 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 410 23) = a (.wire 11 39) * a (.virt 1898) := by
  have c26481 := (publicBatchWrapper86_copies827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26482 := (publicBatchWrapper86_copies827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26483 := (publicBatchWrapper86_copies827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_410_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row410 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_410_5
  simp only [← c26481, ← c26482, ← c26483] at e_410_5
  have hr := e_410_5
  linear_combination hr

theorem publicBatchWrapper86_f4453 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 410 27) = a (.wire 11 39) * a (.virt 1899) := by
  have c26484 := (publicBatchWrapper86_copies827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26485 := (publicBatchWrapper86_copies827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26486 := (publicBatchWrapper86_copies827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_410_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row410 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_410_6
  simp only [← c26484, ← c26485, ← c26486] at e_410_6
  have hr := e_410_6
  linear_combination hr

theorem publicBatchWrapper86_f4454 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 410 31) = a (.wire 11 39) * a (.virt 1900) := by
  have c26487 := (publicBatchWrapper86_copies827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26488 := (publicBatchWrapper86_copies827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26489 := (publicBatchWrapper86_copies827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_410_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row410 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_410_7
  simp only [← c26487, ← c26488, ← c26489] at e_410_7
  have hr := e_410_7
  linear_combination hr

theorem publicBatchWrapper86_f4455 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 410 35) = a (.wire 11 39) * a (.virt 1901) := by
  have c26490 := (publicBatchWrapper86_copies827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26491 := (publicBatchWrapper86_copies827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26492 := (publicBatchWrapper86_copies827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_410_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row410 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_410_8
  simp only [← c26490, ← c26491, ← c26492] at e_410_8
  have hr := e_410_8
  linear_combination hr

theorem publicBatchWrapper86_f4456 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 410 39) = a (.wire 11 39) * a (.virt 1902) := by
  have c26493 := (publicBatchWrapper86_copies827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26494 := (publicBatchWrapper86_copies827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26495 := (publicBatchWrapper86_copies827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_410_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row410 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_410_9
  simp only [← c26493, ← c26494, ← c26495] at e_410_9
  have hr := e_410_9
  linear_combination hr

theorem publicBatchWrapper86_f4457 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 410 43) = a (.wire 11 39) * a (.virt 1903) := by
  have c26496 := (publicBatchWrapper86_copies828 a h).1
  have c26497 := (publicBatchWrapper86_copies828 a h).2.1
  have c26498 := (publicBatchWrapper86_copies828 a h).2.2.1
  have e_410_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row410 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_410_10
  simp only [← c26496, ← c26497, ← c26498] at e_410_10
  have hr := e_410_10
  linear_combination hr

theorem publicBatchWrapper86_f4458 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 410 47) = a (.wire 11 39) * a (.virt 1904) := by
  have c26499 := (publicBatchWrapper86_copies828 a h).2.2.2.1
  have c26500 := (publicBatchWrapper86_copies828 a h).2.2.2.2.1
  have c26501 := (publicBatchWrapper86_copies828 a h).2.2.2.2.2.1
  have e_410_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row410 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_410_11
  simp only [← c26499, ← c26500, ← c26501] at e_410_11
  have hr := e_410_11
  linear_combination hr

theorem publicBatchWrapper86_f4459 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 410 51) = a (.wire 11 39) * a (.virt 1905) := by
  have c26502 := (publicBatchWrapper86_copies828 a h).2.2.2.2.2.2.1
  have c26503 := (publicBatchWrapper86_copies828 a h).2.2.2.2.2.2.2.1
  have c26504 := (publicBatchWrapper86_copies828 a h).2.2.2.2.2.2.2.2.1
  have e_410_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row410 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_410_12
  simp only [← c26502, ← c26503, ← c26504] at e_410_12
  have hr := e_410_12
  linear_combination hr

theorem publicBatchWrapper86_f4460 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 410 55) = a (.wire 11 39) * a (.virt 1906) := by
  have c26505 := (publicBatchWrapper86_copies828 a h).2.2.2.2.2.2.2.2.2.1
  have c26506 := (publicBatchWrapper86_copies828 a h).2.2.2.2.2.2.2.2.2.2.1
  have c26507 := (publicBatchWrapper86_copies828 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_410_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row410 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_410_13
  simp only [← c26505, ← c26506, ← c26507] at e_410_13
  have hr := e_410_13
  linear_combination hr

theorem publicBatchWrapper86_f4461 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 410 59) = a (.wire 11 39) * a (.virt 1907) := by
  have c26508 := (publicBatchWrapper86_copies828 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26509 := (publicBatchWrapper86_copies828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26510 := (publicBatchWrapper86_copies828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_410_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row410 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_410_14
  simp only [← c26508, ← c26509, ← c26510] at e_410_14
  have hr := e_410_14
  linear_combination hr

theorem publicBatchWrapper86_f4462 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 410 63) = a (.wire 11 39) * a (.virt 1908) := by
  have c26511 := (publicBatchWrapper86_copies828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26512 := (publicBatchWrapper86_copies828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26513 := (publicBatchWrapper86_copies828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_410_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row410 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_410_15
  simp only [← c26511, ← c26512, ← c26513] at e_410_15
  have hr := e_410_15
  linear_combination hr

theorem publicBatchWrapper86_f4463 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 410 67) = a (.wire 11 39) * a (.virt 1909) := by
  have c26514 := (publicBatchWrapper86_copies828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26515 := (publicBatchWrapper86_copies828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26516 := (publicBatchWrapper86_copies828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_410_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row410 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_410_16
  simp only [← c26514, ← c26515, ← c26516] at e_410_16
  have hr := e_410_16
  linear_combination hr

theorem publicBatchWrapper86_f4464 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 410 71) = a (.wire 11 39) * a (.virt 1910) := by
  have c26517 := (publicBatchWrapper86_copies828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26518 := (publicBatchWrapper86_copies828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26519 := (publicBatchWrapper86_copies828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_410_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row410 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_410_17
  simp only [← c26517, ← c26518, ← c26519] at e_410_17
  have hr := e_410_17
  linear_combination hr

theorem publicBatchWrapper86_f4465 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 410 75) = a (.wire 11 39) * a (.virt 1911) := by
  have c26520 := (publicBatchWrapper86_copies828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26521 := (publicBatchWrapper86_copies828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26522 := (publicBatchWrapper86_copies828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_410_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row410 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_410_18
  simp only [← c26520, ← c26521, ← c26522] at e_410_18
  have hr := e_410_18
  linear_combination hr

theorem publicBatchWrapper86_f4466 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 410 79) = a (.wire 11 39) * a (.virt 1912) := by
  have c26523 := (publicBatchWrapper86_copies828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26524 := (publicBatchWrapper86_copies828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26525 := (publicBatchWrapper86_copies828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_410_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row410 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_410_19
  simp only [← c26523, ← c26524, ← c26525] at e_410_19
  have hr := e_410_19
  linear_combination hr

theorem publicBatchWrapper86_f4467 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 411 3) = a (.wire 11 39) * a (.virt 1913) := by
  have c26526 := (publicBatchWrapper86_copies828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26527 := (publicBatchWrapper86_copies828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c26528 := (publicBatchWrapper86_copies829 a h).1
  have e_411_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row411 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_411_0
  simp only [← c26526, ← c26527, ← c26528] at e_411_0
  have hr := e_411_0
  linear_combination hr

theorem publicBatchWrapper86_f4468 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 411 7) = a (.wire 11 39) * a (.virt 1914) := by
  have c26529 := (publicBatchWrapper86_copies829 a h).2.1
  have c26530 := (publicBatchWrapper86_copies829 a h).2.2.1
  have c26531 := (publicBatchWrapper86_copies829 a h).2.2.2.1
  have e_411_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row411 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_411_1
  simp only [← c26529, ← c26530, ← c26531] at e_411_1
  have hr := e_411_1
  linear_combination hr

theorem publicBatchWrapper86_f4469 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 411 11) = a (.wire 11 39) * a (.virt 1915) := by
  have c26532 := (publicBatchWrapper86_copies829 a h).2.2.2.2.1
  have c26533 := (publicBatchWrapper86_copies829 a h).2.2.2.2.2.1
  have c26534 := (publicBatchWrapper86_copies829 a h).2.2.2.2.2.2.1
  have e_411_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row411 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_411_2
  simp only [← c26532, ← c26533, ← c26534] at e_411_2
  have hr := e_411_2
  linear_combination hr

theorem publicBatchWrapper86_f4470 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 411 15) = a (.wire 11 39) * a (.virt 1916) := by
  have c26535 := (publicBatchWrapper86_copies829 a h).2.2.2.2.2.2.2.1
  have c26536 := (publicBatchWrapper86_copies829 a h).2.2.2.2.2.2.2.2.1
  have c26537 := (publicBatchWrapper86_copies829 a h).2.2.2.2.2.2.2.2.2.1
  have e_411_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row411 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_411_3
  simp only [← c26535, ← c26536, ← c26537] at e_411_3
  have hr := e_411_3
  linear_combination hr

theorem publicBatchWrapper86_f4471 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 411 19) = a (.wire 11 39) * a (.virt 1917) := by
  have c26538 := (publicBatchWrapper86_copies829 a h).2.2.2.2.2.2.2.2.2.2.1
  have c26539 := (publicBatchWrapper86_copies829 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c26540 := (publicBatchWrapper86_copies829 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_411_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row411 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_411_4
  simp only [← c26538, ← c26539, ← c26540] at e_411_4
  have hr := e_411_4
  linear_combination hr

theorem publicBatchWrapper86_f4472 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 411 23) = a (.wire 11 39) * a (.virt 1918) := by
  have c26541 := (publicBatchWrapper86_copies829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26542 := (publicBatchWrapper86_copies829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26543 := (publicBatchWrapper86_copies829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_411_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row411 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_411_5
  simp only [← c26541, ← c26542, ← c26543] at e_411_5
  have hr := e_411_5
  linear_combination hr

theorem publicBatchWrapper86_f4473 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 411 27) = a (.wire 11 39) * a (.virt 1919) := by
  have c26544 := (publicBatchWrapper86_copies829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26545 := (publicBatchWrapper86_copies829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26546 := (publicBatchWrapper86_copies829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_411_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row411 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_411_6
  simp only [← c26544, ← c26545, ← c26546] at e_411_6
  have hr := e_411_6
  linear_combination hr

theorem publicBatchWrapper86_f4474 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 411 31) = a (.wire 11 39) * a (.virt 1920) := by
  have c26547 := (publicBatchWrapper86_copies829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26548 := (publicBatchWrapper86_copies829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26549 := (publicBatchWrapper86_copies829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_411_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row411 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_411_7
  simp only [← c26547, ← c26548, ← c26549] at e_411_7
  have hr := e_411_7
  linear_combination hr

theorem publicBatchWrapper86_f4475 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 411 35) = a (.wire 11 39) * a (.virt 1921) := by
  have c26550 := (publicBatchWrapper86_copies829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26551 := (publicBatchWrapper86_copies829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26552 := (publicBatchWrapper86_copies829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_411_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row411 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_411_8
  simp only [← c26550, ← c26551, ← c26552] at e_411_8
  have hr := e_411_8
  linear_combination hr

theorem publicBatchWrapper86_f4476 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 411 39) = a (.wire 11 39) * a (.virt 1922) := by
  have c26553 := (publicBatchWrapper86_copies829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26554 := (publicBatchWrapper86_copies829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26555 := (publicBatchWrapper86_copies829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_411_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row411 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_411_9
  simp only [← c26553, ← c26554, ← c26555] at e_411_9
  have hr := e_411_9
  linear_combination hr

theorem publicBatchWrapper86_f4477 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 411 43) = a (.wire 11 39) * a (.virt 1923) := by
  have c26556 := (publicBatchWrapper86_copies829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26557 := (publicBatchWrapper86_copies829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26558 := (publicBatchWrapper86_copies829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_411_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row411 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_411_10
  simp only [← c26556, ← c26557, ← c26558] at e_411_10
  have hr := e_411_10
  linear_combination hr

theorem publicBatchWrapper86_f4478 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 411 47) = a (.wire 11 39) * a (.virt 1924) := by
  have c26559 := (publicBatchWrapper86_copies829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c26560 := (publicBatchWrapper86_copies830 a h).1
  have c26561 := (publicBatchWrapper86_copies830 a h).2.1
  have e_411_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row411 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_411_11
  simp only [← c26559, ← c26560, ← c26561] at e_411_11
  have hr := e_411_11
  linear_combination hr

theorem publicBatchWrapper86_f4479 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 411 51) = a (.wire 11 39) * a (.virt 1925) := by
  have c26562 := (publicBatchWrapper86_copies830 a h).2.2.1
  have c26563 := (publicBatchWrapper86_copies830 a h).2.2.2.1
  have c26564 := (publicBatchWrapper86_copies830 a h).2.2.2.2.1
  have e_411_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row411 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_411_12
  simp only [← c26562, ← c26563, ← c26564] at e_411_12
  have hr := e_411_12
  linear_combination hr

theorem publicBatchWrapper86_f4480 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 411 55) = a (.wire 11 39) * a (.virt 1926) := by
  have c26565 := (publicBatchWrapper86_copies830 a h).2.2.2.2.2.1
  have c26566 := (publicBatchWrapper86_copies830 a h).2.2.2.2.2.2.1
  have c26567 := (publicBatchWrapper86_copies830 a h).2.2.2.2.2.2.2.1
  have e_411_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row411 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_411_13
  simp only [← c26565, ← c26566, ← c26567] at e_411_13
  have hr := e_411_13
  linear_combination hr

theorem publicBatchWrapper86_f4481 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 411 59) = a (.wire 11 39) * a (.virt 1927) := by
  have c26568 := (publicBatchWrapper86_copies830 a h).2.2.2.2.2.2.2.2.1
  have c26569 := (publicBatchWrapper86_copies830 a h).2.2.2.2.2.2.2.2.2.1
  have c26570 := (publicBatchWrapper86_copies830 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_411_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row411 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_411_14
  simp only [← c26568, ← c26569, ← c26570] at e_411_14
  have hr := e_411_14
  linear_combination hr

theorem publicBatchWrapper86_f4482 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 411 63) = a (.wire 11 39) * a (.virt 1928) := by
  have c26571 := (publicBatchWrapper86_copies830 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c26572 := (publicBatchWrapper86_copies830 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26573 := (publicBatchWrapper86_copies830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_411_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row411 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_411_15
  simp only [← c26571, ← c26572, ← c26573] at e_411_15
  have hr := e_411_15
  linear_combination hr

theorem publicBatchWrapper86_f4483 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 411 67) = a (.wire 11 39) * a (.virt 1929) := by
  have c26574 := (publicBatchWrapper86_copies830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26575 := (publicBatchWrapper86_copies830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26576 := (publicBatchWrapper86_copies830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_411_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row411 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_411_16
  simp only [← c26574, ← c26575, ← c26576] at e_411_16
  have hr := e_411_16
  linear_combination hr

theorem publicBatchWrapper86_f4484 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 411 71) = a (.wire 11 39) * a (.virt 1930) := by
  have c26577 := (publicBatchWrapper86_copies830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26578 := (publicBatchWrapper86_copies830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26579 := (publicBatchWrapper86_copies830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_411_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row411 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_411_17
  simp only [← c26577, ← c26578, ← c26579] at e_411_17
  have hr := e_411_17
  linear_combination hr

theorem publicBatchWrapper86_f4485 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 411 75) = a (.wire 11 39) * a (.virt 1931) := by
  have c26580 := (publicBatchWrapper86_copies830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26581 := (publicBatchWrapper86_copies830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26582 := (publicBatchWrapper86_copies830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_411_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row411 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_411_18
  simp only [← c26580, ← c26581, ← c26582] at e_411_18
  have hr := e_411_18
  linear_combination hr

theorem publicBatchWrapper86_f4486 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 411 79) = a (.wire 11 39) * a (.virt 1932) := by
  have c26583 := (publicBatchWrapper86_copies830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26584 := (publicBatchWrapper86_copies830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26585 := (publicBatchWrapper86_copies830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_411_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row411 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_411_19
  simp only [← c26583, ← c26584, ← c26585] at e_411_19
  have hr := e_411_19
  linear_combination hr

theorem publicBatchWrapper86_f4487 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 412 3) = a (.wire 11 39) * a (.virt 1933) := by
  have c26586 := (publicBatchWrapper86_copies830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26587 := (publicBatchWrapper86_copies830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26588 := (publicBatchWrapper86_copies830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_412_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row412 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_412_0
  simp only [← c26586, ← c26587, ← c26588] at e_412_0
  have hr := e_412_0
  linear_combination hr

theorem publicBatchWrapper86_f4488 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 412 7) = a (.wire 11 39) * a (.virt 1934) := by
  have c26589 := (publicBatchWrapper86_copies830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26590 := (publicBatchWrapper86_copies830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26591 := (publicBatchWrapper86_copies830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_412_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row412 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_412_1
  simp only [← c26589, ← c26590, ← c26591] at e_412_1
  have hr := e_412_1
  linear_combination hr

theorem publicBatchWrapper86_f4489 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 412 11) = a (.wire 11 39) * a (.virt 1935) := by
  have c26592 := (publicBatchWrapper86_copies831 a h).1
  have c26593 := (publicBatchWrapper86_copies831 a h).2.1
  have c26594 := (publicBatchWrapper86_copies831 a h).2.2.1
  have e_412_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row412 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_412_2
  simp only [← c26592, ← c26593, ← c26594] at e_412_2
  have hr := e_412_2
  linear_combination hr

theorem publicBatchWrapper86_f4490 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 412 15) = a (.wire 11 39) * a (.virt 1936) := by
  have c26595 := (publicBatchWrapper86_copies831 a h).2.2.2.1
  have c26596 := (publicBatchWrapper86_copies831 a h).2.2.2.2.1
  have c26597 := (publicBatchWrapper86_copies831 a h).2.2.2.2.2.1
  have e_412_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row412 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_412_3
  simp only [← c26595, ← c26596, ← c26597] at e_412_3
  have hr := e_412_3
  linear_combination hr

theorem publicBatchWrapper86_f4491 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 412 19) = a (.wire 11 39) * a (.virt 1937) := by
  have c26598 := (publicBatchWrapper86_copies831 a h).2.2.2.2.2.2.1
  have c26599 := (publicBatchWrapper86_copies831 a h).2.2.2.2.2.2.2.1
  have c26600 := (publicBatchWrapper86_copies831 a h).2.2.2.2.2.2.2.2.1
  have e_412_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row412 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_412_4
  simp only [← c26598, ← c26599, ← c26600] at e_412_4
  have hr := e_412_4
  linear_combination hr

theorem publicBatchWrapper86_f4492 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 412 23) = a (.wire 11 39) * a (.virt 1938) := by
  have c26601 := (publicBatchWrapper86_copies831 a h).2.2.2.2.2.2.2.2.2.1
  have c26602 := (publicBatchWrapper86_copies831 a h).2.2.2.2.2.2.2.2.2.2.1
  have c26603 := (publicBatchWrapper86_copies831 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_412_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row412 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_412_5
  simp only [← c26601, ← c26602, ← c26603] at e_412_5
  have hr := e_412_5
  linear_combination hr

theorem publicBatchWrapper86_f4493 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 412 27) = a (.wire 11 39) * a (.virt 1939) := by
  have c26604 := (publicBatchWrapper86_copies831 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26605 := (publicBatchWrapper86_copies831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26606 := (publicBatchWrapper86_copies831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_412_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row412 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_412_6
  simp only [← c26604, ← c26605, ← c26606] at e_412_6
  have hr := e_412_6
  linear_combination hr

theorem publicBatchWrapper86_f4494 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 412 31) = a (.wire 11 39) * a (.virt 1940) := by
  have c26607 := (publicBatchWrapper86_copies831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26608 := (publicBatchWrapper86_copies831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26609 := (publicBatchWrapper86_copies831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_412_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row412 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_412_7
  simp only [← c26607, ← c26608, ← c26609] at e_412_7
  have hr := e_412_7
  linear_combination hr

theorem publicBatchWrapper86_f4495 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 412 35) = a (.wire 11 39) * a (.virt 1941) := by
  have c26610 := (publicBatchWrapper86_copies831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26611 := (publicBatchWrapper86_copies831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26612 := (publicBatchWrapper86_copies831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_412_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row412 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_412_8
  simp only [← c26610, ← c26611, ← c26612] at e_412_8
  have hr := e_412_8
  linear_combination hr

theorem publicBatchWrapper86_f4496 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 412 39) = a (.wire 11 39) * a (.virt 1942) := by
  have c26613 := (publicBatchWrapper86_copies831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26614 := (publicBatchWrapper86_copies831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26615 := (publicBatchWrapper86_copies831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_412_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row412 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_412_9
  simp only [← c26613, ← c26614, ← c26615] at e_412_9
  have hr := e_412_9
  linear_combination hr

theorem publicBatchWrapper86_f4497 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 412 43) = a (.wire 11 39) * a (.virt 1943) := by
  have c26616 := (publicBatchWrapper86_copies831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26617 := (publicBatchWrapper86_copies831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26618 := (publicBatchWrapper86_copies831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_412_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row412 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_412_10
  simp only [← c26616, ← c26617, ← c26618] at e_412_10
  have hr := e_412_10
  linear_combination hr

theorem publicBatchWrapper86_f4498 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 412 47) = a (.wire 11 39) * a (.virt 1944) := by
  have c26619 := (publicBatchWrapper86_copies831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26620 := (publicBatchWrapper86_copies831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26621 := (publicBatchWrapper86_copies831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_412_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row412 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_412_11
  simp only [← c26619, ← c26620, ← c26621] at e_412_11
  have hr := e_412_11
  linear_combination hr

theorem publicBatchWrapper86_f4499 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 412 51) = a (.wire 11 39) * a (.virt 1945) := by
  have c26622 := (publicBatchWrapper86_copies831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26623 := (publicBatchWrapper86_copies831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c26624 := (publicBatchWrapper86_copies832 a h).1
  have e_412_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row412 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_412_12
  simp only [← c26622, ← c26623, ← c26624] at e_412_12
  have hr := e_412_12
  linear_combination hr

theorem publicBatchWrapper86_f4500 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 412 55) = a (.wire 11 39) * a (.virt 1946) := by
  have c26625 := (publicBatchWrapper86_copies832 a h).2.1
  have c26626 := (publicBatchWrapper86_copies832 a h).2.2.1
  have c26627 := (publicBatchWrapper86_copies832 a h).2.2.2.1
  have e_412_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row412 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_412_13
  simp only [← c26625, ← c26626, ← c26627] at e_412_13
  have hr := e_412_13
  linear_combination hr

theorem publicBatchWrapper86_f4501 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 412 59) = a (.wire 11 39) * a (.virt 1947) := by
  have c26628 := (publicBatchWrapper86_copies832 a h).2.2.2.2.1
  have c26629 := (publicBatchWrapper86_copies832 a h).2.2.2.2.2.1
  have c26630 := (publicBatchWrapper86_copies832 a h).2.2.2.2.2.2.1
  have e_412_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row412 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_412_14
  simp only [← c26628, ← c26629, ← c26630] at e_412_14
  have hr := e_412_14
  linear_combination hr

theorem publicBatchWrapper86_f4502 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 412 63) = a (.wire 11 39) * a (.virt 1948) := by
  have c26631 := (publicBatchWrapper86_copies832 a h).2.2.2.2.2.2.2.1
  have c26632 := (publicBatchWrapper86_copies832 a h).2.2.2.2.2.2.2.2.1
  have c26633 := (publicBatchWrapper86_copies832 a h).2.2.2.2.2.2.2.2.2.1
  have e_412_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row412 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_412_15
  simp only [← c26631, ← c26632, ← c26633] at e_412_15
  have hr := e_412_15
  linear_combination hr

theorem publicBatchWrapper86_f4503 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 412 67) = a (.wire 11 39) * a (.virt 1949) := by
  have c26634 := (publicBatchWrapper86_copies832 a h).2.2.2.2.2.2.2.2.2.2.1
  have c26635 := (publicBatchWrapper86_copies832 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c26636 := (publicBatchWrapper86_copies832 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_412_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row412 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_412_16
  simp only [← c26634, ← c26635, ← c26636] at e_412_16
  have hr := e_412_16
  linear_combination hr

theorem publicBatchWrapper86_f4504 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 412 71) = a (.wire 11 39) * a (.virt 1950) := by
  have c26637 := (publicBatchWrapper86_copies832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26638 := (publicBatchWrapper86_copies832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26639 := (publicBatchWrapper86_copies832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_412_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row412 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_412_17
  simp only [← c26637, ← c26638, ← c26639] at e_412_17
  have hr := e_412_17
  linear_combination hr

theorem publicBatchWrapper86_f4505 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 412 75) = a (.wire 11 39) * a (.virt 1951) := by
  have c26640 := (publicBatchWrapper86_copies832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26641 := (publicBatchWrapper86_copies832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26642 := (publicBatchWrapper86_copies832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_412_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row412 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_412_18
  simp only [← c26640, ← c26641, ← c26642] at e_412_18
  have hr := e_412_18
  linear_combination hr

theorem publicBatchWrapper86_f4506 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 412 79) = a (.wire 11 39) * a (.virt 1952) := by
  have c26643 := (publicBatchWrapper86_copies832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26644 := (publicBatchWrapper86_copies832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26645 := (publicBatchWrapper86_copies832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_412_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row412 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_412_19
  simp only [← c26643, ← c26644, ← c26645] at e_412_19
  have hr := e_412_19
  linear_combination hr

theorem publicBatchWrapper86_f4507 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 413 3) = a (.wire 11 39) * a (.virt 1953) := by
  have c26646 := (publicBatchWrapper86_copies832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26647 := (publicBatchWrapper86_copies832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26648 := (publicBatchWrapper86_copies832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_413_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row413 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_413_0
  simp only [← c26646, ← c26647, ← c26648] at e_413_0
  have hr := e_413_0
  linear_combination hr

theorem publicBatchWrapper86_f4508 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 413 7) = a (.wire 11 39) * a (.virt 1954) := by
  have c26649 := (publicBatchWrapper86_copies832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26650 := (publicBatchWrapper86_copies832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26651 := (publicBatchWrapper86_copies832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_413_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row413 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_413_1
  simp only [← c26649, ← c26650, ← c26651] at e_413_1
  have hr := e_413_1
  linear_combination hr

theorem publicBatchWrapper86_f4509 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 413 11) = a (.wire 11 39) * a (.virt 1955) := by
  have c26652 := (publicBatchWrapper86_copies832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26653 := (publicBatchWrapper86_copies832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26654 := (publicBatchWrapper86_copies832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_413_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row413 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_413_2
  simp only [← c26652, ← c26653, ← c26654] at e_413_2
  have hr := e_413_2
  linear_combination hr

theorem publicBatchWrapper86_f4510 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 413 15) = a (.wire 11 39) * a (.virt 1956) := by
  have c26655 := (publicBatchWrapper86_copies832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c26656 := (publicBatchWrapper86_copies833 a h).1
  have c26657 := (publicBatchWrapper86_copies833 a h).2.1
  have e_413_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row413 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_413_3
  simp only [← c26655, ← c26656, ← c26657] at e_413_3
  have hr := e_413_3
  linear_combination hr

theorem publicBatchWrapper86_f4511 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 413 19) = a (.wire 11 39) * a (.virt 1957) := by
  have c26658 := (publicBatchWrapper86_copies833 a h).2.2.1
  have c26659 := (publicBatchWrapper86_copies833 a h).2.2.2.1
  have c26660 := (publicBatchWrapper86_copies833 a h).2.2.2.2.1
  have e_413_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row413 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_413_4
  simp only [← c26658, ← c26659, ← c26660] at e_413_4
  have hr := e_413_4
  linear_combination hr

theorem publicBatchWrapper86_f4512 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 413 23) = a (.wire 11 39) * a (.virt 1958) := by
  have c26661 := (publicBatchWrapper86_copies833 a h).2.2.2.2.2.1
  have c26662 := (publicBatchWrapper86_copies833 a h).2.2.2.2.2.2.1
  have c26663 := (publicBatchWrapper86_copies833 a h).2.2.2.2.2.2.2.1
  have e_413_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row413 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_413_5
  simp only [← c26661, ← c26662, ← c26663] at e_413_5
  have hr := e_413_5
  linear_combination hr

theorem publicBatchWrapper86_f4513 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 413 27) = a (.wire 11 39) * a (.virt 1959) := by
  have c26664 := (publicBatchWrapper86_copies833 a h).2.2.2.2.2.2.2.2.1
  have c26665 := (publicBatchWrapper86_copies833 a h).2.2.2.2.2.2.2.2.2.1
  have c26666 := (publicBatchWrapper86_copies833 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_413_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row413 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_413_6
  simp only [← c26664, ← c26665, ← c26666] at e_413_6
  have hr := e_413_6
  linear_combination hr

theorem publicBatchWrapper86_f4514 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 413 31) = a (.wire 11 39) * a (.virt 1960) := by
  have c26667 := (publicBatchWrapper86_copies833 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c26668 := (publicBatchWrapper86_copies833 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26669 := (publicBatchWrapper86_copies833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_413_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row413 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_413_7
  simp only [← c26667, ← c26668, ← c26669] at e_413_7
  have hr := e_413_7
  linear_combination hr

theorem publicBatchWrapper86_f4515 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 413 35) = a (.wire 11 39) * a (.virt 1961) := by
  have c26670 := (publicBatchWrapper86_copies833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26671 := (publicBatchWrapper86_copies833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26672 := (publicBatchWrapper86_copies833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_413_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row413 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_413_8
  simp only [← c26670, ← c26671, ← c26672] at e_413_8
  have hr := e_413_8
  linear_combination hr

theorem publicBatchWrapper86_f4516 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 413 39) = a (.wire 11 39) * a (.virt 1962) := by
  have c26673 := (publicBatchWrapper86_copies833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26674 := (publicBatchWrapper86_copies833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26675 := (publicBatchWrapper86_copies833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_413_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row413 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_413_9
  simp only [← c26673, ← c26674, ← c26675] at e_413_9
  have hr := e_413_9
  linear_combination hr

theorem publicBatchWrapper86_f4517 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 413 43) = a (.wire 11 39) * a (.virt 1963) := by
  have c26676 := (publicBatchWrapper86_copies833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26677 := (publicBatchWrapper86_copies833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26678 := (publicBatchWrapper86_copies833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_413_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row413 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_413_10
  simp only [← c26676, ← c26677, ← c26678] at e_413_10
  have hr := e_413_10
  linear_combination hr

theorem publicBatchWrapper86_f4518 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 413 47) = a (.wire 11 39) * a (.virt 1964) := by
  have c26679 := (publicBatchWrapper86_copies833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26680 := (publicBatchWrapper86_copies833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26681 := (publicBatchWrapper86_copies833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_413_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row413 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_413_11
  simp only [← c26679, ← c26680, ← c26681] at e_413_11
  have hr := e_413_11
  linear_combination hr

theorem publicBatchWrapper86_f4519 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 413 51) = a (.wire 11 39) * a (.virt 1965) := by
  have c26682 := (publicBatchWrapper86_copies833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26683 := (publicBatchWrapper86_copies833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26684 := (publicBatchWrapper86_copies833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_413_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row413 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_413_12
  simp only [← c26682, ← c26683, ← c26684] at e_413_12
  have hr := e_413_12
  linear_combination hr

theorem publicBatchWrapper86_f4520 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 413 55) = a (.wire 11 39) * a (.virt 1966) := by
  have c26685 := (publicBatchWrapper86_copies833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26686 := (publicBatchWrapper86_copies833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26687 := (publicBatchWrapper86_copies833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_413_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row413 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_413_13
  simp only [← c26685, ← c26686, ← c26687] at e_413_13
  have hr := e_413_13
  linear_combination hr

theorem publicBatchWrapper86_f4521 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 413 59) = a (.wire 11 39) * a (.virt 1967) := by
  have c26688 := (publicBatchWrapper86_copies834 a h).1
  have c26689 := (publicBatchWrapper86_copies834 a h).2.1
  have c26690 := (publicBatchWrapper86_copies834 a h).2.2.1
  have e_413_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row413 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_413_14
  simp only [← c26688, ← c26689, ← c26690] at e_413_14
  have hr := e_413_14
  linear_combination hr

theorem publicBatchWrapper86_f4522 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 413 63) = a (.wire 11 39) * a (.virt 1968) := by
  have c26691 := (publicBatchWrapper86_copies834 a h).2.2.2.1
  have c26692 := (publicBatchWrapper86_copies834 a h).2.2.2.2.1
  have c26693 := (publicBatchWrapper86_copies834 a h).2.2.2.2.2.1
  have e_413_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row413 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_413_15
  simp only [← c26691, ← c26692, ← c26693] at e_413_15
  have hr := e_413_15
  linear_combination hr

theorem publicBatchWrapper86_f4523 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 413 67) = a (.wire 11 39) * a (.virt 1969) := by
  have c26694 := (publicBatchWrapper86_copies834 a h).2.2.2.2.2.2.1
  have c26695 := (publicBatchWrapper86_copies834 a h).2.2.2.2.2.2.2.1
  have c26696 := (publicBatchWrapper86_copies834 a h).2.2.2.2.2.2.2.2.1
  have e_413_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row413 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_413_16
  simp only [← c26694, ← c26695, ← c26696] at e_413_16
  have hr := e_413_16
  linear_combination hr

theorem publicBatchWrapper86_f4524 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 413 71) = a (.wire 11 75) * a (.virt 2010) := by
  have c26697 := (publicBatchWrapper86_copies834 a h).2.2.2.2.2.2.2.2.2.1
  have c26698 := (publicBatchWrapper86_copies834 a h).2.2.2.2.2.2.2.2.2.2.1
  have c26699 := (publicBatchWrapper86_copies834 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_413_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row413 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_413_17
  simp only [← c26697, ← c26698, ← c26699] at e_413_17
  have hr := e_413_17
  linear_combination hr

theorem publicBatchWrapper86_f4525 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 413 75) = a (.wire 11 75) * a (.virt 2011) := by
  have c26700 := (publicBatchWrapper86_copies834 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26701 := (publicBatchWrapper86_copies834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26702 := (publicBatchWrapper86_copies834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_413_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row413 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_413_18
  simp only [← c26700, ← c26701, ← c26702] at e_413_18
  have hr := e_413_18
  linear_combination hr

theorem publicBatchWrapper86_f4526 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 413 79) = a (.wire 11 75) * a (.virt 2012) := by
  have c26703 := (publicBatchWrapper86_copies834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26704 := (publicBatchWrapper86_copies834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26705 := (publicBatchWrapper86_copies834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_413_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row413 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_413_19
  simp only [← c26703, ← c26704, ← c26705] at e_413_19
  have hr := e_413_19
  linear_combination hr

theorem publicBatchWrapper86_f4527 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 414 3) = a (.wire 11 75) * a (.virt 2013) := by
  have c26706 := (publicBatchWrapper86_copies834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26707 := (publicBatchWrapper86_copies834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26708 := (publicBatchWrapper86_copies834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_414_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row414 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_414_0
  simp only [← c26706, ← c26707, ← c26708] at e_414_0
  have hr := e_414_0
  linear_combination hr

theorem publicBatchWrapper86_f4528 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 414 7) = a (.wire 11 75) * a (.virt 2014) := by
  have c26709 := (publicBatchWrapper86_copies834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26710 := (publicBatchWrapper86_copies834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26711 := (publicBatchWrapper86_copies834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_414_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row414 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_414_1
  simp only [← c26709, ← c26710, ← c26711] at e_414_1
  have hr := e_414_1
  linear_combination hr

theorem publicBatchWrapper86_f4529 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 414 11) = a (.wire 11 75) * a (.virt 2015) := by
  have c26712 := (publicBatchWrapper86_copies834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26713 := (publicBatchWrapper86_copies834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26714 := (publicBatchWrapper86_copies834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_414_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row414 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_414_2
  simp only [← c26712, ← c26713, ← c26714] at e_414_2
  have hr := e_414_2
  linear_combination hr

theorem publicBatchWrapper86_f4530 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 414 15) = a (.wire 11 75) * a (.virt 2016) := by
  have c26715 := (publicBatchWrapper86_copies834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26716 := (publicBatchWrapper86_copies834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26717 := (publicBatchWrapper86_copies834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_414_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row414 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_414_3
  simp only [← c26715, ← c26716, ← c26717] at e_414_3
  have hr := e_414_3
  linear_combination hr

theorem publicBatchWrapper86_f4531 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 414 19) = a (.wire 11 75) * a (.virt 2017) := by
  have c26718 := (publicBatchWrapper86_copies834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26719 := (publicBatchWrapper86_copies834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c26720 := (publicBatchWrapper86_copies835 a h).1
  have e_414_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row414 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_414_4
  simp only [← c26718, ← c26719, ← c26720] at e_414_4
  have hr := e_414_4
  linear_combination hr

theorem publicBatchWrapper86_f4532 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 414 23) = a (.wire 11 75) * a (.virt 2018) := by
  have c26721 := (publicBatchWrapper86_copies835 a h).2.1
  have c26722 := (publicBatchWrapper86_copies835 a h).2.2.1
  have c26723 := (publicBatchWrapper86_copies835 a h).2.2.2.1
  have e_414_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row414 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_414_5
  simp only [← c26721, ← c26722, ← c26723] at e_414_5
  have hr := e_414_5
  linear_combination hr

theorem publicBatchWrapper86_f4533 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 414 27) = a (.wire 11 75) * a (.virt 2019) := by
  have c26724 := (publicBatchWrapper86_copies835 a h).2.2.2.2.1
  have c26725 := (publicBatchWrapper86_copies835 a h).2.2.2.2.2.1
  have c26726 := (publicBatchWrapper86_copies835 a h).2.2.2.2.2.2.1
  have e_414_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row414 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_414_6
  simp only [← c26724, ← c26725, ← c26726] at e_414_6
  have hr := e_414_6
  linear_combination hr

theorem publicBatchWrapper86_f4534 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 414 31) = a (.wire 11 75) * a (.virt 2020) := by
  have c26727 := (publicBatchWrapper86_copies835 a h).2.2.2.2.2.2.2.1
  have c26728 := (publicBatchWrapper86_copies835 a h).2.2.2.2.2.2.2.2.1
  have c26729 := (publicBatchWrapper86_copies835 a h).2.2.2.2.2.2.2.2.2.1
  have e_414_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row414 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_414_7
  simp only [← c26727, ← c26728, ← c26729] at e_414_7
  have hr := e_414_7
  linear_combination hr

theorem publicBatchWrapper86_f4535 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 414 35) = a (.wire 11 75) * a (.virt 2021) := by
  have c26730 := (publicBatchWrapper86_copies835 a h).2.2.2.2.2.2.2.2.2.2.1
  have c26731 := (publicBatchWrapper86_copies835 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c26732 := (publicBatchWrapper86_copies835 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_414_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row414 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_414_8
  simp only [← c26730, ← c26731, ← c26732] at e_414_8
  have hr := e_414_8
  linear_combination hr

theorem publicBatchWrapper86_f4536 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 414 39) = a (.wire 11 75) * a (.virt 2022) := by
  have c26733 := (publicBatchWrapper86_copies835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26734 := (publicBatchWrapper86_copies835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26735 := (publicBatchWrapper86_copies835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_414_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row414 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_414_9
  simp only [← c26733, ← c26734, ← c26735] at e_414_9
  have hr := e_414_9
  linear_combination hr

theorem publicBatchWrapper86_f4537 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 414 43) = a (.wire 11 75) * a (.virt 2023) := by
  have c26736 := (publicBatchWrapper86_copies835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26737 := (publicBatchWrapper86_copies835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26738 := (publicBatchWrapper86_copies835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_414_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row414 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_414_10
  simp only [← c26736, ← c26737, ← c26738] at e_414_10
  have hr := e_414_10
  linear_combination hr

theorem publicBatchWrapper86_f4538 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 414 47) = a (.wire 11 75) * a (.virt 2024) := by
  have c26739 := (publicBatchWrapper86_copies835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26740 := (publicBatchWrapper86_copies835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26741 := (publicBatchWrapper86_copies835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_414_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row414 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_414_11
  simp only [← c26739, ← c26740, ← c26741] at e_414_11
  have hr := e_414_11
  linear_combination hr

theorem publicBatchWrapper86_f4539 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 414 51) = a (.wire 11 75) * a (.virt 2025) := by
  have c26742 := (publicBatchWrapper86_copies835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26743 := (publicBatchWrapper86_copies835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26744 := (publicBatchWrapper86_copies835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_414_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row414 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_414_12
  simp only [← c26742, ← c26743, ← c26744] at e_414_12
  have hr := e_414_12
  linear_combination hr

theorem publicBatchWrapper86_f4540 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 414 55) = a (.wire 11 75) * a (.virt 2026) := by
  have c26745 := (publicBatchWrapper86_copies835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26746 := (publicBatchWrapper86_copies835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26747 := (publicBatchWrapper86_copies835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_414_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row414 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_414_13
  simp only [← c26745, ← c26746, ← c26747] at e_414_13
  have hr := e_414_13
  linear_combination hr

theorem publicBatchWrapper86_f4541 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 414 59) = a (.wire 11 75) * a (.virt 2027) := by
  have c26748 := (publicBatchWrapper86_copies835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26749 := (publicBatchWrapper86_copies835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26750 := (publicBatchWrapper86_copies835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_414_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row414 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_414_14
  simp only [← c26748, ← c26749, ← c26750] at e_414_14
  have hr := e_414_14
  linear_combination hr

theorem publicBatchWrapper86_f4542 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 414 63) = a (.wire 11 75) * a (.virt 2028) := by
  have c26751 := (publicBatchWrapper86_copies835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c26752 := (publicBatchWrapper86_copies836 a h).1
  have c26753 := (publicBatchWrapper86_copies836 a h).2.1
  have e_414_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row414 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_414_15
  simp only [← c26751, ← c26752, ← c26753] at e_414_15
  have hr := e_414_15
  linear_combination hr

theorem publicBatchWrapper86_f4543 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 414 67) = a (.wire 11 75) * a (.virt 2029) := by
  have c26754 := (publicBatchWrapper86_copies836 a h).2.2.1
  have c26755 := (publicBatchWrapper86_copies836 a h).2.2.2.1
  have c26756 := (publicBatchWrapper86_copies836 a h).2.2.2.2.1
  have e_414_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row414 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_414_16
  simp only [← c26754, ← c26755, ← c26756] at e_414_16
  have hr := e_414_16
  linear_combination hr

theorem publicBatchWrapper86_f4544 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 414 71) = a (.wire 11 75) * a (.virt 2030) := by
  have c26757 := (publicBatchWrapper86_copies836 a h).2.2.2.2.2.1
  have c26758 := (publicBatchWrapper86_copies836 a h).2.2.2.2.2.2.1
  have c26759 := (publicBatchWrapper86_copies836 a h).2.2.2.2.2.2.2.1
  have e_414_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row414 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_414_17
  simp only [← c26757, ← c26758, ← c26759] at e_414_17
  have hr := e_414_17
  linear_combination hr

theorem publicBatchWrapper86_f4545 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 414 75) = a (.wire 11 75) * a (.virt 2031) := by
  have c26760 := (publicBatchWrapper86_copies836 a h).2.2.2.2.2.2.2.2.1
  have c26761 := (publicBatchWrapper86_copies836 a h).2.2.2.2.2.2.2.2.2.1
  have c26762 := (publicBatchWrapper86_copies836 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_414_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row414 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_414_18
  simp only [← c26760, ← c26761, ← c26762] at e_414_18
  have hr := e_414_18
  linear_combination hr

theorem publicBatchWrapper86_f4546 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 414 79) = a (.wire 11 75) * a (.virt 2032) := by
  have c26763 := (publicBatchWrapper86_copies836 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c26764 := (publicBatchWrapper86_copies836 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26765 := (publicBatchWrapper86_copies836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_414_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row414 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_414_19
  simp only [← c26763, ← c26764, ← c26765] at e_414_19
  have hr := e_414_19
  linear_combination hr

theorem publicBatchWrapper86_f4547 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 415 3) = a (.wire 11 75) * a (.virt 2033) := by
  have c26766 := (publicBatchWrapper86_copies836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26767 := (publicBatchWrapper86_copies836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26768 := (publicBatchWrapper86_copies836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_415_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row415 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_415_0
  simp only [← c26766, ← c26767, ← c26768] at e_415_0
  have hr := e_415_0
  linear_combination hr

theorem publicBatchWrapper86_f4548 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 415 7) = a (.wire 11 75) * a (.virt 2034) := by
  have c26769 := (publicBatchWrapper86_copies836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26770 := (publicBatchWrapper86_copies836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26771 := (publicBatchWrapper86_copies836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_415_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row415 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_415_1
  simp only [← c26769, ← c26770, ← c26771] at e_415_1
  have hr := e_415_1
  linear_combination hr

theorem publicBatchWrapper86_f4549 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 415 11) = a (.wire 11 75) * a (.virt 2035) := by
  have c26772 := (publicBatchWrapper86_copies836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26773 := (publicBatchWrapper86_copies836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26774 := (publicBatchWrapper86_copies836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_415_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row415 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_415_2
  simp only [← c26772, ← c26773, ← c26774] at e_415_2
  have hr := e_415_2
  linear_combination hr

theorem publicBatchWrapper86_f4550 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 415 15) = a (.wire 11 75) * a (.virt 2036) := by
  have c26775 := (publicBatchWrapper86_copies836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26776 := (publicBatchWrapper86_copies836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26777 := (publicBatchWrapper86_copies836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_415_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row415 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_415_3
  simp only [← c26775, ← c26776, ← c26777] at e_415_3
  have hr := e_415_3
  linear_combination hr

theorem publicBatchWrapper86_f4551 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 415 19) = a (.wire 11 75) * a (.virt 2037) := by
  have c26778 := (publicBatchWrapper86_copies836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26779 := (publicBatchWrapper86_copies836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26780 := (publicBatchWrapper86_copies836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_415_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row415 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_415_4
  simp only [← c26778, ← c26779, ← c26780] at e_415_4
  have hr := e_415_4
  linear_combination hr

theorem publicBatchWrapper86_f4552 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 415 23) = a (.wire 11 75) * a (.virt 2038) := by
  have c26781 := (publicBatchWrapper86_copies836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26782 := (publicBatchWrapper86_copies836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26783 := (publicBatchWrapper86_copies836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_415_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row415 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_415_5
  simp only [← c26781, ← c26782, ← c26783] at e_415_5
  have hr := e_415_5
  linear_combination hr

theorem publicBatchWrapper86_f4553 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 415 27) = a (.wire 11 75) * a (.virt 2039) := by
  have c26784 := (publicBatchWrapper86_copies837 a h).1
  have c26785 := (publicBatchWrapper86_copies837 a h).2.1
  have c26786 := (publicBatchWrapper86_copies837 a h).2.2.1
  have e_415_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row415 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_415_6
  simp only [← c26784, ← c26785, ← c26786] at e_415_6
  have hr := e_415_6
  linear_combination hr

theorem publicBatchWrapper86_f4554 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 415 31) = a (.wire 11 75) * a (.virt 2040) := by
  have c26787 := (publicBatchWrapper86_copies837 a h).2.2.2.1
  have c26788 := (publicBatchWrapper86_copies837 a h).2.2.2.2.1
  have c26789 := (publicBatchWrapper86_copies837 a h).2.2.2.2.2.1
  have e_415_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row415 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_415_7
  simp only [← c26787, ← c26788, ← c26789] at e_415_7
  have hr := e_415_7
  linear_combination hr

theorem publicBatchWrapper86_f4555 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 415 35) = a (.wire 11 75) * a (.virt 2041) := by
  have c26790 := (publicBatchWrapper86_copies837 a h).2.2.2.2.2.2.1
  have c26791 := (publicBatchWrapper86_copies837 a h).2.2.2.2.2.2.2.1
  have c26792 := (publicBatchWrapper86_copies837 a h).2.2.2.2.2.2.2.2.1
  have e_415_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row415 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_415_8
  simp only [← c26790, ← c26791, ← c26792] at e_415_8
  have hr := e_415_8
  linear_combination hr

theorem publicBatchWrapper86_f4556 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 415 39) = a (.wire 11 75) * a (.virt 2042) := by
  have c26793 := (publicBatchWrapper86_copies837 a h).2.2.2.2.2.2.2.2.2.1
  have c26794 := (publicBatchWrapper86_copies837 a h).2.2.2.2.2.2.2.2.2.2.1
  have c26795 := (publicBatchWrapper86_copies837 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_415_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row415 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_415_9
  simp only [← c26793, ← c26794, ← c26795] at e_415_9
  have hr := e_415_9
  linear_combination hr

theorem publicBatchWrapper86_f4557 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 415 43) = a (.wire 11 75) * a (.virt 2043) := by
  have c26796 := (publicBatchWrapper86_copies837 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26797 := (publicBatchWrapper86_copies837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26798 := (publicBatchWrapper86_copies837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_415_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row415 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_415_10
  simp only [← c26796, ← c26797, ← c26798] at e_415_10
  have hr := e_415_10
  linear_combination hr

theorem publicBatchWrapper86_f4558 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 415 47) = a (.wire 11 75) * a (.virt 2044) := by
  have c26799 := (publicBatchWrapper86_copies837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26800 := (publicBatchWrapper86_copies837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26801 := (publicBatchWrapper86_copies837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_415_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row415 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_415_11
  simp only [← c26799, ← c26800, ← c26801] at e_415_11
  have hr := e_415_11
  linear_combination hr

theorem publicBatchWrapper86_f4559 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 415 51) = a (.wire 11 75) * a (.virt 2045) := by
  have c26802 := (publicBatchWrapper86_copies837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26803 := (publicBatchWrapper86_copies837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26804 := (publicBatchWrapper86_copies837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_415_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row415 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_415_12
  simp only [← c26802, ← c26803, ← c26804] at e_415_12
  have hr := e_415_12
  linear_combination hr

theorem publicBatchWrapper86_f4560 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 415 55) = a (.wire 11 75) * a (.virt 2046) := by
  have c26805 := (publicBatchWrapper86_copies837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26806 := (publicBatchWrapper86_copies837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26807 := (publicBatchWrapper86_copies837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_415_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row415 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_415_13
  simp only [← c26805, ← c26806, ← c26807] at e_415_13
  have hr := e_415_13
  linear_combination hr

theorem publicBatchWrapper86_f4561 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 415 59) = a (.wire 11 75) * a (.virt 2047) := by
  have c26808 := (publicBatchWrapper86_copies837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26809 := (publicBatchWrapper86_copies837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26810 := (publicBatchWrapper86_copies837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_415_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row415 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_415_14
  simp only [← c26808, ← c26809, ← c26810] at e_415_14
  have hr := e_415_14
  linear_combination hr

theorem publicBatchWrapper86_f4562 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 415 63) = a (.wire 11 75) * a (.virt 2048) := by
  have c26811 := (publicBatchWrapper86_copies837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26812 := (publicBatchWrapper86_copies837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26813 := (publicBatchWrapper86_copies837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_415_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row415 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_415_15
  simp only [← c26811, ← c26812, ← c26813] at e_415_15
  have hr := e_415_15
  linear_combination hr

theorem publicBatchWrapper86_f4563 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 415 67) = a (.wire 11 75) * a (.virt 2049) := by
  have c26814 := (publicBatchWrapper86_copies837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26815 := (publicBatchWrapper86_copies837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c26816 := (publicBatchWrapper86_copies838 a h).1
  have e_415_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row415 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_415_16
  simp only [← c26814, ← c26815, ← c26816] at e_415_16
  have hr := e_415_16
  linear_combination hr

theorem publicBatchWrapper86_f4564 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 415 71) = a (.wire 11 75) * a (.virt 2050) := by
  have c26817 := (publicBatchWrapper86_copies838 a h).2.1
  have c26818 := (publicBatchWrapper86_copies838 a h).2.2.1
  have c26819 := (publicBatchWrapper86_copies838 a h).2.2.2.1
  have e_415_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row415 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_415_17
  simp only [← c26817, ← c26818, ← c26819] at e_415_17
  have hr := e_415_17
  linear_combination hr

theorem publicBatchWrapper86_f4565 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 415 75) = a (.wire 11 75) * a (.virt 2051) := by
  have c26820 := (publicBatchWrapper86_copies838 a h).2.2.2.2.1
  have c26821 := (publicBatchWrapper86_copies838 a h).2.2.2.2.2.1
  have c26822 := (publicBatchWrapper86_copies838 a h).2.2.2.2.2.2.1
  have e_415_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row415 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_415_18
  simp only [← c26820, ← c26821, ← c26822] at e_415_18
  have hr := e_415_18
  linear_combination hr

theorem publicBatchWrapper86_f4566 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 415 79) = a (.wire 11 75) * a (.virt 2052) := by
  have c26823 := (publicBatchWrapper86_copies838 a h).2.2.2.2.2.2.2.1
  have c26824 := (publicBatchWrapper86_copies838 a h).2.2.2.2.2.2.2.2.1
  have c26825 := (publicBatchWrapper86_copies838 a h).2.2.2.2.2.2.2.2.2.1
  have e_415_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row415 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_415_19
  simp only [← c26823, ← c26824, ← c26825] at e_415_19
  have hr := e_415_19
  linear_combination hr

theorem publicBatchWrapper86_f4567 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 416 3) = a (.wire 11 75) * a (.virt 2053) := by
  have c26826 := (publicBatchWrapper86_copies838 a h).2.2.2.2.2.2.2.2.2.2.1
  have c26827 := (publicBatchWrapper86_copies838 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c26828 := (publicBatchWrapper86_copies838 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_416_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row416 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_416_0
  simp only [← c26826, ← c26827, ← c26828] at e_416_0
  have hr := e_416_0
  linear_combination hr

theorem publicBatchWrapper86_f4568 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 416 7) = a (.wire 11 75) * a (.virt 2054) := by
  have c26829 := (publicBatchWrapper86_copies838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26830 := (publicBatchWrapper86_copies838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26831 := (publicBatchWrapper86_copies838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_416_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row416 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_416_1
  simp only [← c26829, ← c26830, ← c26831] at e_416_1
  have hr := e_416_1
  linear_combination hr

theorem publicBatchWrapper86_f4569 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 416 11) = a (.wire 11 75) * a (.virt 2055) := by
  have c26832 := (publicBatchWrapper86_copies838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26833 := (publicBatchWrapper86_copies838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26834 := (publicBatchWrapper86_copies838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_416_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row416 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_416_2
  simp only [← c26832, ← c26833, ← c26834] at e_416_2
  have hr := e_416_2
  linear_combination hr

theorem publicBatchWrapper86_f4570 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 416 15) = a (.wire 11 75) * a (.virt 2056) := by
  have c26835 := (publicBatchWrapper86_copies838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26836 := (publicBatchWrapper86_copies838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26837 := (publicBatchWrapper86_copies838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_416_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row416 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_416_3
  simp only [← c26835, ← c26836, ← c26837] at e_416_3
  have hr := e_416_3
  linear_combination hr

theorem publicBatchWrapper86_f4571 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 416 19) = a (.wire 11 75) * a (.virt 2057) := by
  have c26838 := (publicBatchWrapper86_copies838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26839 := (publicBatchWrapper86_copies838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26840 := (publicBatchWrapper86_copies838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_416_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row416 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_416_4
  simp only [← c26838, ← c26839, ← c26840] at e_416_4
  have hr := e_416_4
  linear_combination hr

theorem publicBatchWrapper86_f4572 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 416 23) = a (.wire 11 75) * a (.virt 2058) := by
  have c26841 := (publicBatchWrapper86_copies838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26842 := (publicBatchWrapper86_copies838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26843 := (publicBatchWrapper86_copies838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_416_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row416 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_416_5
  simp only [← c26841, ← c26842, ← c26843] at e_416_5
  have hr := e_416_5
  linear_combination hr

theorem publicBatchWrapper86_f4573 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 416 27) = a (.wire 11 75) * a (.virt 2059) := by
  have c26844 := (publicBatchWrapper86_copies838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26845 := (publicBatchWrapper86_copies838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26846 := (publicBatchWrapper86_copies838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_416_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row416 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_416_6
  simp only [← c26844, ← c26845, ← c26846] at e_416_6
  have hr := e_416_6
  linear_combination hr

theorem publicBatchWrapper86_f4574 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 416 31) = a (.wire 11 75) * a (.virt 2060) := by
  have c26847 := (publicBatchWrapper86_copies838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c26848 := (publicBatchWrapper86_copies839 a h).1
  have c26849 := (publicBatchWrapper86_copies839 a h).2.1
  have e_416_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row416 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_416_7
  simp only [← c26847, ← c26848, ← c26849] at e_416_7
  have hr := e_416_7
  linear_combination hr

theorem publicBatchWrapper86_f4575 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 416 35) = a (.wire 11 75) * a (.virt 2061) := by
  have c26850 := (publicBatchWrapper86_copies839 a h).2.2.1
  have c26851 := (publicBatchWrapper86_copies839 a h).2.2.2.1
  have c26852 := (publicBatchWrapper86_copies839 a h).2.2.2.2.1
  have e_416_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row416 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_416_8
  simp only [← c26850, ← c26851, ← c26852] at e_416_8
  have hr := e_416_8
  linear_combination hr

theorem publicBatchWrapper86_f4576 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 416 39) = a (.wire 11 75) * a (.virt 2062) := by
  have c26853 := (publicBatchWrapper86_copies839 a h).2.2.2.2.2.1
  have c26854 := (publicBatchWrapper86_copies839 a h).2.2.2.2.2.2.1
  have c26855 := (publicBatchWrapper86_copies839 a h).2.2.2.2.2.2.2.1
  have e_416_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row416 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_416_9
  simp only [← c26853, ← c26854, ← c26855] at e_416_9
  have hr := e_416_9
  linear_combination hr

theorem publicBatchWrapper86_f4577 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 416 43) = a (.wire 11 75) * a (.virt 2063) := by
  have c26856 := (publicBatchWrapper86_copies839 a h).2.2.2.2.2.2.2.2.1
  have c26857 := (publicBatchWrapper86_copies839 a h).2.2.2.2.2.2.2.2.2.1
  have c26858 := (publicBatchWrapper86_copies839 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_416_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row416 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_416_10
  simp only [← c26856, ← c26857, ← c26858] at e_416_10
  have hr := e_416_10
  linear_combination hr

theorem publicBatchWrapper86_f4578 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 416 47) = a (.wire 11 75) * a (.virt 2064) := by
  have c26859 := (publicBatchWrapper86_copies839 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c26860 := (publicBatchWrapper86_copies839 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26861 := (publicBatchWrapper86_copies839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_416_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row416 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_416_11
  simp only [← c26859, ← c26860, ← c26861] at e_416_11
  have hr := e_416_11
  linear_combination hr

theorem publicBatchWrapper86_f4579 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 416 51) = a (.wire 11 75) * a (.virt 2065) := by
  have c26862 := (publicBatchWrapper86_copies839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26863 := (publicBatchWrapper86_copies839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26864 := (publicBatchWrapper86_copies839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_416_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row416 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_416_12
  simp only [← c26862, ← c26863, ← c26864] at e_416_12
  have hr := e_416_12
  linear_combination hr

theorem publicBatchWrapper86_f4580 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 416 55) = a (.wire 11 75) * a (.virt 2066) := by
  have c26865 := (publicBatchWrapper86_copies839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26866 := (publicBatchWrapper86_copies839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26867 := (publicBatchWrapper86_copies839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_416_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row416 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_416_13
  simp only [← c26865, ← c26866, ← c26867] at e_416_13
  have hr := e_416_13
  linear_combination hr

theorem publicBatchWrapper86_f4581 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 416 59) = a (.wire 11 75) * a (.virt 2067) := by
  have c26868 := (publicBatchWrapper86_copies839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26869 := (publicBatchWrapper86_copies839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26870 := (publicBatchWrapper86_copies839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_416_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row416 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_416_14
  simp only [← c26868, ← c26869, ← c26870] at e_416_14
  have hr := e_416_14
  linear_combination hr

theorem publicBatchWrapper86_f4582 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 416 63) = a (.wire 11 75) * a (.virt 2068) := by
  have c26871 := (publicBatchWrapper86_copies839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26872 := (publicBatchWrapper86_copies839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26873 := (publicBatchWrapper86_copies839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_416_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row416 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_416_15
  simp only [← c26871, ← c26872, ← c26873] at e_416_15
  have hr := e_416_15
  linear_combination hr

theorem publicBatchWrapper86_f4583 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 416 67) = a (.wire 11 75) * a (.virt 2069) := by
  have c26874 := (publicBatchWrapper86_copies839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26875 := (publicBatchWrapper86_copies839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26876 := (publicBatchWrapper86_copies839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_416_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row416 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_416_16
  simp only [← c26874, ← c26875, ← c26876] at e_416_16
  have hr := e_416_16
  linear_combination hr

theorem publicBatchWrapper86_f4584 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 416 71) = a (.wire 11 75) * a (.virt 2070) := by
  have c26877 := (publicBatchWrapper86_copies839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26878 := (publicBatchWrapper86_copies839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26879 := (publicBatchWrapper86_copies839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_416_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row416 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_416_17
  simp only [← c26877, ← c26878, ← c26879] at e_416_17
  have hr := e_416_17
  linear_combination hr

theorem publicBatchWrapper86_f4585 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 416 75) = a (.wire 11 75) * a (.virt 2071) := by
  have c26880 := (publicBatchWrapper86_copies840 a h).1
  have c26881 := (publicBatchWrapper86_copies840 a h).2.1
  have c26882 := (publicBatchWrapper86_copies840 a h).2.2.1
  have e_416_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row416 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_416_18
  simp only [← c26880, ← c26881, ← c26882] at e_416_18
  have hr := e_416_18
  linear_combination hr

theorem publicBatchWrapper86_f4586 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 416 79) = a (.wire 11 75) * a (.virt 2072) := by
  have c26883 := (publicBatchWrapper86_copies840 a h).2.2.2.1
  have c26884 := (publicBatchWrapper86_copies840 a h).2.2.2.2.1
  have c26885 := (publicBatchWrapper86_copies840 a h).2.2.2.2.2.1
  have e_416_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row416 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_416_19
  simp only [← c26883, ← c26884, ← c26885] at e_416_19
  have hr := e_416_19
  linear_combination hr

theorem publicBatchWrapper86_f4587 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 417 3) = a (.wire 11 75) * a (.virt 2073) := by
  have c26886 := (publicBatchWrapper86_copies840 a h).2.2.2.2.2.2.1
  have c26887 := (publicBatchWrapper86_copies840 a h).2.2.2.2.2.2.2.1
  have c26888 := (publicBatchWrapper86_copies840 a h).2.2.2.2.2.2.2.2.1
  have e_417_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row417 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_417_0
  simp only [← c26886, ← c26887, ← c26888] at e_417_0
  have hr := e_417_0
  linear_combination hr

theorem publicBatchWrapper86_f4588 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 417 7) = a (.wire 11 75) * a (.virt 2074) := by
  have c26889 := (publicBatchWrapper86_copies840 a h).2.2.2.2.2.2.2.2.2.1
  have c26890 := (publicBatchWrapper86_copies840 a h).2.2.2.2.2.2.2.2.2.2.1
  have c26891 := (publicBatchWrapper86_copies840 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_417_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row417 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_417_1
  simp only [← c26889, ← c26890, ← c26891] at e_417_1
  have hr := e_417_1
  linear_combination hr

theorem publicBatchWrapper86_f4589 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 417 11) = a (.wire 11 75) * a (.virt 2075) := by
  have c26892 := (publicBatchWrapper86_copies840 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26893 := (publicBatchWrapper86_copies840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26894 := (publicBatchWrapper86_copies840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_417_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row417 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_417_2
  simp only [← c26892, ← c26893, ← c26894] at e_417_2
  have hr := e_417_2
  linear_combination hr

theorem publicBatchWrapper86_f4590 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 417 15) = a (.wire 11 75) * a (.virt 2076) := by
  have c26895 := (publicBatchWrapper86_copies840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26896 := (publicBatchWrapper86_copies840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26897 := (publicBatchWrapper86_copies840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_417_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row417 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_417_3
  simp only [← c26895, ← c26896, ← c26897] at e_417_3
  have hr := e_417_3
  linear_combination hr

theorem publicBatchWrapper86_f4591 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 417 19) = a (.wire 11 75) * a (.virt 2077) := by
  have c26898 := (publicBatchWrapper86_copies840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26899 := (publicBatchWrapper86_copies840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26900 := (publicBatchWrapper86_copies840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_417_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row417 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_417_4
  simp only [← c26898, ← c26899, ← c26900] at e_417_4
  have hr := e_417_4
  linear_combination hr

theorem publicBatchWrapper86_f4592 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 417 23) = a (.wire 11 75) * a (.virt 2078) := by
  have c26901 := (publicBatchWrapper86_copies840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26902 := (publicBatchWrapper86_copies840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26903 := (publicBatchWrapper86_copies840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_417_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row417 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_417_5
  simp only [← c26901, ← c26902, ← c26903] at e_417_5
  have hr := e_417_5
  linear_combination hr

theorem publicBatchWrapper86_f4593 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 417 27) = a (.wire 11 75) * a (.virt 2079) := by
  have c26904 := (publicBatchWrapper86_copies840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26905 := (publicBatchWrapper86_copies840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26906 := (publicBatchWrapper86_copies840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_417_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row417 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_417_6
  simp only [← c26904, ← c26905, ← c26906] at e_417_6
  have hr := e_417_6
  linear_combination hr

theorem publicBatchWrapper86_f4594 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 417 31) = a (.wire 11 75) * a (.virt 2080) := by
  have c26907 := (publicBatchWrapper86_copies840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26908 := (publicBatchWrapper86_copies840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26909 := (publicBatchWrapper86_copies840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_417_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row417 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_417_7
  simp only [← c26907, ← c26908, ← c26909] at e_417_7
  have hr := e_417_7
  linear_combination hr

theorem publicBatchWrapper86_f4595 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 417 35) = a (.wire 11 75) * a (.virt 2081) := by
  have c26910 := (publicBatchWrapper86_copies840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26911 := (publicBatchWrapper86_copies840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c26912 := (publicBatchWrapper86_copies841 a h).1
  have e_417_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row417 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_417_8
  simp only [← c26910, ← c26911, ← c26912] at e_417_8
  have hr := e_417_8
  linear_combination hr

theorem publicBatchWrapper86_f4596 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 417 39) = a (.wire 11 75) * a (.virt 2082) := by
  have c26913 := (publicBatchWrapper86_copies841 a h).2.1
  have c26914 := (publicBatchWrapper86_copies841 a h).2.2.1
  have c26915 := (publicBatchWrapper86_copies841 a h).2.2.2.1
  have e_417_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row417 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_417_9
  simp only [← c26913, ← c26914, ← c26915] at e_417_9
  have hr := e_417_9
  linear_combination hr

theorem publicBatchWrapper86_f4597 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 417 43) = a (.wire 11 75) * a (.virt 2083) := by
  have c26916 := (publicBatchWrapper86_copies841 a h).2.2.2.2.1
  have c26917 := (publicBatchWrapper86_copies841 a h).2.2.2.2.2.1
  have c26918 := (publicBatchWrapper86_copies841 a h).2.2.2.2.2.2.1
  have e_417_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row417 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_417_10
  simp only [← c26916, ← c26917, ← c26918] at e_417_10
  have hr := e_417_10
  linear_combination hr

theorem publicBatchWrapper86_f4598 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 417 47) = a (.wire 11 75) * a (.virt 2084) := by
  have c26919 := (publicBatchWrapper86_copies841 a h).2.2.2.2.2.2.2.1
  have c26920 := (publicBatchWrapper86_copies841 a h).2.2.2.2.2.2.2.2.1
  have c26921 := (publicBatchWrapper86_copies841 a h).2.2.2.2.2.2.2.2.2.1
  have e_417_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row417 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_417_11
  simp only [← c26919, ← c26920, ← c26921] at e_417_11
  have hr := e_417_11
  linear_combination hr

theorem publicBatchWrapper86_f4599 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 417 51) = a (.wire 11 75) * a (.virt 2085) := by
  have c26922 := (publicBatchWrapper86_copies841 a h).2.2.2.2.2.2.2.2.2.2.1
  have c26923 := (publicBatchWrapper86_copies841 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c26924 := (publicBatchWrapper86_copies841 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_417_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row417 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_417_12
  simp only [← c26922, ← c26923, ← c26924] at e_417_12
  have hr := e_417_12
  linear_combination hr

theorem publicBatchWrapper86_f4600 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 417 55) = a (.wire 11 75) * a (.virt 2086) := by
  have c26925 := (publicBatchWrapper86_copies841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26926 := (publicBatchWrapper86_copies841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26927 := (publicBatchWrapper86_copies841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_417_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row417 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_417_13
  simp only [← c26925, ← c26926, ← c26927] at e_417_13
  have hr := e_417_13
  linear_combination hr

theorem publicBatchWrapper86_f4601 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 417 59) = a (.wire 11 75) * a (.virt 2087) := by
  have c26928 := (publicBatchWrapper86_copies841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26929 := (publicBatchWrapper86_copies841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26930 := (publicBatchWrapper86_copies841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_417_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row417 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_417_14
  simp only [← c26928, ← c26929, ← c26930] at e_417_14
  have hr := e_417_14
  linear_combination hr

theorem publicBatchWrapper86_f4602 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 417 63) = a (.wire 11 75) * a (.virt 2088) := by
  have c26931 := (publicBatchWrapper86_copies841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26932 := (publicBatchWrapper86_copies841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26933 := (publicBatchWrapper86_copies841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_417_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row417 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_417_15
  simp only [← c26931, ← c26932, ← c26933] at e_417_15
  have hr := e_417_15
  linear_combination hr

theorem publicBatchWrapper86_f4603 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 417 67) = a (.wire 11 75) * a (.virt 2089) := by
  have c26934 := (publicBatchWrapper86_copies841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26935 := (publicBatchWrapper86_copies841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26936 := (publicBatchWrapper86_copies841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_417_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row417 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_417_16
  simp only [← c26934, ← c26935, ← c26936] at e_417_16
  have hr := e_417_16
  linear_combination hr

theorem publicBatchWrapper86_f4604 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 417 71) = a (.wire 11 75) * a (.virt 2090) := by
  have c26937 := (publicBatchWrapper86_copies841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26938 := (publicBatchWrapper86_copies841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26939 := (publicBatchWrapper86_copies841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_417_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row417 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_417_17
  simp only [← c26937, ← c26938, ← c26939] at e_417_17
  have hr := e_417_17
  linear_combination hr

theorem publicBatchWrapper86_f4605 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 417 75) = a (.wire 11 75) * a (.virt 2091) := by
  have c26940 := (publicBatchWrapper86_copies841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26941 := (publicBatchWrapper86_copies841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26942 := (publicBatchWrapper86_copies841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_417_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row417 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_417_18
  simp only [← c26940, ← c26941, ← c26942] at e_417_18
  have hr := e_417_18
  linear_combination hr

theorem publicBatchWrapper86_f4606 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 417 79) = a (.wire 11 75) * a (.virt 2092) := by
  have c26943 := (publicBatchWrapper86_copies841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c26944 := (publicBatchWrapper86_copies842 a h).1
  have c26945 := (publicBatchWrapper86_copies842 a h).2.1
  have e_417_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row417 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_417_19
  simp only [← c26943, ← c26944, ← c26945] at e_417_19
  have hr := e_417_19
  linear_combination hr

theorem publicBatchWrapper86_f4607 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 418 3) = a (.wire 11 75) * a (.virt 2093) := by
  have c26946 := (publicBatchWrapper86_copies842 a h).2.2.1
  have c26947 := (publicBatchWrapper86_copies842 a h).2.2.2.1
  have c26948 := (publicBatchWrapper86_copies842 a h).2.2.2.2.1
  have e_418_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row418 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_418_0
  simp only [← c26946, ← c26947, ← c26948] at e_418_0
  have hr := e_418_0
  linear_combination hr

theorem publicBatchWrapper86_f4608 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 418 7) = a (.wire 11 75) * a (.virt 2094) := by
  have c26949 := (publicBatchWrapper86_copies842 a h).2.2.2.2.2.1
  have c26950 := (publicBatchWrapper86_copies842 a h).2.2.2.2.2.2.1
  have c26951 := (publicBatchWrapper86_copies842 a h).2.2.2.2.2.2.2.1
  have e_418_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row418 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_418_1
  simp only [← c26949, ← c26950, ← c26951] at e_418_1
  have hr := e_418_1
  linear_combination hr

theorem publicBatchWrapper86_f4609 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 418 11) = a (.wire 11 75) * a (.virt 2095) := by
  have c26952 := (publicBatchWrapper86_copies842 a h).2.2.2.2.2.2.2.2.1
  have c26953 := (publicBatchWrapper86_copies842 a h).2.2.2.2.2.2.2.2.2.1
  have c26954 := (publicBatchWrapper86_copies842 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_418_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row418 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_418_2
  simp only [← c26952, ← c26953, ← c26954] at e_418_2
  have hr := e_418_2
  linear_combination hr

theorem publicBatchWrapper86_f4610 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 418 15) = a (.wire 11 75) * a (.virt 2096) := by
  have c26955 := (publicBatchWrapper86_copies842 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c26956 := (publicBatchWrapper86_copies842 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26957 := (publicBatchWrapper86_copies842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_418_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row418 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_418_3
  simp only [← c26955, ← c26956, ← c26957] at e_418_3
  have hr := e_418_3
  linear_combination hr

theorem publicBatchWrapper86_f4611 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 418 19) = a (.wire 11 75) * a (.virt 2097) := by
  have c26958 := (publicBatchWrapper86_copies842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26959 := (publicBatchWrapper86_copies842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26960 := (publicBatchWrapper86_copies842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_418_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row418 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_418_4
  simp only [← c26958, ← c26959, ← c26960] at e_418_4
  have hr := e_418_4
  linear_combination hr

theorem publicBatchWrapper86_f4612 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 418 23) = a (.wire 11 75) * a (.virt 2098) := by
  have c26961 := (publicBatchWrapper86_copies842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26962 := (publicBatchWrapper86_copies842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26963 := (publicBatchWrapper86_copies842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_418_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row418 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_418_5
  simp only [← c26961, ← c26962, ← c26963] at e_418_5
  have hr := e_418_5
  linear_combination hr

theorem publicBatchWrapper86_f4613 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 418 27) = a (.wire 11 75) * a (.virt 2099) := by
  have c26964 := (publicBatchWrapper86_copies842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26965 := (publicBatchWrapper86_copies842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26966 := (publicBatchWrapper86_copies842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_418_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row418 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_418_6
  simp only [← c26964, ← c26965, ← c26966] at e_418_6
  have hr := e_418_6
  linear_combination hr

theorem publicBatchWrapper86_f4614 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 418 31) = a (.wire 11 75) * a (.virt 2100) := by
  have c26967 := (publicBatchWrapper86_copies842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26968 := (publicBatchWrapper86_copies842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26969 := (publicBatchWrapper86_copies842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_418_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row418 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_418_7
  simp only [← c26967, ← c26968, ← c26969] at e_418_7
  have hr := e_418_7
  linear_combination hr

theorem publicBatchWrapper86_f4615 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 418 35) = a (.wire 11 75) * a (.virt 2101) := by
  have c26970 := (publicBatchWrapper86_copies842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26971 := (publicBatchWrapper86_copies842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26972 := (publicBatchWrapper86_copies842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_418_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row418 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_418_8
  simp only [← c26970, ← c26971, ← c26972] at e_418_8
  have hr := e_418_8
  linear_combination hr

theorem publicBatchWrapper86_f4616 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 418 39) = a (.wire 11 75) * a (.virt 2102) := by
  have c26973 := (publicBatchWrapper86_copies842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26974 := (publicBatchWrapper86_copies842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26975 := (publicBatchWrapper86_copies842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_418_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row418 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_418_9
  simp only [← c26973, ← c26974, ← c26975] at e_418_9
  have hr := e_418_9
  linear_combination hr

theorem publicBatchWrapper86_f4617 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 418 43) = a (.wire 11 75) * a (.virt 2103) := by
  have c26976 := (publicBatchWrapper86_copies843 a h).1
  have c26977 := (publicBatchWrapper86_copies843 a h).2.1
  have c26978 := (publicBatchWrapper86_copies843 a h).2.2.1
  have e_418_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row418 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_418_10
  simp only [← c26976, ← c26977, ← c26978] at e_418_10
  have hr := e_418_10
  linear_combination hr

theorem publicBatchWrapper86_f4618 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 418 47) = a (.wire 11 75) * a (.virt 2104) := by
  have c26979 := (publicBatchWrapper86_copies843 a h).2.2.2.1
  have c26980 := (publicBatchWrapper86_copies843 a h).2.2.2.2.1
  have c26981 := (publicBatchWrapper86_copies843 a h).2.2.2.2.2.1
  have e_418_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row418 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_418_11
  simp only [← c26979, ← c26980, ← c26981] at e_418_11
  have hr := e_418_11
  linear_combination hr

theorem publicBatchWrapper86_f4619 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 418 51) = a (.wire 11 75) * a (.virt 2105) := by
  have c26982 := (publicBatchWrapper86_copies843 a h).2.2.2.2.2.2.1
  have c26983 := (publicBatchWrapper86_copies843 a h).2.2.2.2.2.2.2.1
  have c26984 := (publicBatchWrapper86_copies843 a h).2.2.2.2.2.2.2.2.1
  have e_418_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row418 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_418_12
  simp only [← c26982, ← c26983, ← c26984] at e_418_12
  have hr := e_418_12
  linear_combination hr

theorem publicBatchWrapper86_f4620 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 418 55) = a (.wire 11 75) * a (.virt 2106) := by
  have c26985 := (publicBatchWrapper86_copies843 a h).2.2.2.2.2.2.2.2.2.1
  have c26986 := (publicBatchWrapper86_copies843 a h).2.2.2.2.2.2.2.2.2.2.1
  have c26987 := (publicBatchWrapper86_copies843 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_418_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row418 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_418_13
  simp only [← c26985, ← c26986, ← c26987] at e_418_13
  have hr := e_418_13
  linear_combination hr

theorem publicBatchWrapper86_f4621 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 418 59) = a (.wire 11 75) * a (.virt 2107) := by
  have c26988 := (publicBatchWrapper86_copies843 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26989 := (publicBatchWrapper86_copies843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26990 := (publicBatchWrapper86_copies843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_418_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row418 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_418_14
  simp only [← c26988, ← c26989, ← c26990] at e_418_14
  have hr := e_418_14
  linear_combination hr

theorem publicBatchWrapper86_f4622 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 418 63) = a (.wire 11 75) * a (.virt 2108) := by
  have c26991 := (publicBatchWrapper86_copies843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26992 := (publicBatchWrapper86_copies843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26993 := (publicBatchWrapper86_copies843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_418_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row418 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_418_15
  simp only [← c26991, ← c26992, ← c26993] at e_418_15
  have hr := e_418_15
  linear_combination hr

theorem publicBatchWrapper86_f4623 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 418 67) = a (.wire 11 75) * a (.virt 2109) := by
  have c26994 := (publicBatchWrapper86_copies843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26995 := (publicBatchWrapper86_copies843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26996 := (publicBatchWrapper86_copies843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_418_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row418 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_418_16
  simp only [← c26994, ← c26995, ← c26996] at e_418_16
  have hr := e_418_16
  linear_combination hr

theorem publicBatchWrapper86_f4624 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 418 71) = a (.wire 11 75) * a (.virt 2110) := by
  have c26997 := (publicBatchWrapper86_copies843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26998 := (publicBatchWrapper86_copies843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c26999 := (publicBatchWrapper86_copies843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_418_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row418 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_418_17
  simp only [← c26997, ← c26998, ← c26999] at e_418_17
  have hr := e_418_17
  linear_combination hr

theorem publicBatchWrapper86_f4625 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 418 75) = a (.wire 11 75) * a (.virt 2111) := by
  have c27000 := (publicBatchWrapper86_copies843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27001 := (publicBatchWrapper86_copies843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27002 := (publicBatchWrapper86_copies843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_418_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row418 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_418_18
  simp only [← c27000, ← c27001, ← c27002] at e_418_18
  have hr := e_418_18
  linear_combination hr

theorem publicBatchWrapper86_f4626 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 418 79) = a (.wire 11 75) * a (.virt 2112) := by
  have c27003 := (publicBatchWrapper86_copies843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27004 := (publicBatchWrapper86_copies843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27005 := (publicBatchWrapper86_copies843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_418_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row418 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_418_19
  simp only [← c27003, ← c27004, ← c27005] at e_418_19
  have hr := e_418_19
  linear_combination hr

theorem publicBatchWrapper86_f4627 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 419 3) = a (.wire 11 75) * a (.virt 2113) := by
  have c27006 := (publicBatchWrapper86_copies843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27007 := (publicBatchWrapper86_copies843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c27008 := (publicBatchWrapper86_copies844 a h).1
  have e_419_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row419 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_419_0
  simp only [← c27006, ← c27007, ← c27008] at e_419_0
  have hr := e_419_0
  linear_combination hr

theorem publicBatchWrapper86_f4628 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 419 7) = a (.wire 11 75) * a (.virt 2114) := by
  have c27009 := (publicBatchWrapper86_copies844 a h).2.1
  have c27010 := (publicBatchWrapper86_copies844 a h).2.2.1
  have c27011 := (publicBatchWrapper86_copies844 a h).2.2.2.1
  have e_419_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row419 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_419_1
  simp only [← c27009, ← c27010, ← c27011] at e_419_1
  have hr := e_419_1
  linear_combination hr

theorem publicBatchWrapper86_f4629 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 419 11) = a (.wire 11 75) * a (.virt 2115) := by
  have c27012 := (publicBatchWrapper86_copies844 a h).2.2.2.2.1
  have c27013 := (publicBatchWrapper86_copies844 a h).2.2.2.2.2.1
  have c27014 := (publicBatchWrapper86_copies844 a h).2.2.2.2.2.2.1
  have e_419_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row419 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_419_2
  simp only [← c27012, ← c27013, ← c27014] at e_419_2
  have hr := e_419_2
  linear_combination hr

theorem publicBatchWrapper86_f4630 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 419 15) = a (.wire 11 75) * a (.virt 2116) := by
  have c27015 := (publicBatchWrapper86_copies844 a h).2.2.2.2.2.2.2.1
  have c27016 := (publicBatchWrapper86_copies844 a h).2.2.2.2.2.2.2.2.1
  have c27017 := (publicBatchWrapper86_copies844 a h).2.2.2.2.2.2.2.2.2.1
  have e_419_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row419 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_419_3
  simp only [← c27015, ← c27016, ← c27017] at e_419_3
  have hr := e_419_3
  linear_combination hr

theorem publicBatchWrapper86_f4631 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 419 19) = a (.wire 11 75) * a (.virt 2117) := by
  have c27018 := (publicBatchWrapper86_copies844 a h).2.2.2.2.2.2.2.2.2.2.1
  have c27019 := (publicBatchWrapper86_copies844 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c27020 := (publicBatchWrapper86_copies844 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_419_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row419 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_419_4
  simp only [← c27018, ← c27019, ← c27020] at e_419_4
  have hr := e_419_4
  linear_combination hr

theorem publicBatchWrapper86_f4632 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 419 23) = a (.wire 11 75) * a (.virt 2118) := by
  have c27021 := (publicBatchWrapper86_copies844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27022 := (publicBatchWrapper86_copies844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27023 := (publicBatchWrapper86_copies844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_419_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row419 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_419_5
  simp only [← c27021, ← c27022, ← c27023] at e_419_5
  have hr := e_419_5
  linear_combination hr

theorem publicBatchWrapper86_f4633 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 419 27) = a (.wire 11 75) * a (.virt 2119) := by
  have c27024 := (publicBatchWrapper86_copies844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27025 := (publicBatchWrapper86_copies844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27026 := (publicBatchWrapper86_copies844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_419_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row419 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_419_6
  simp only [← c27024, ← c27025, ← c27026] at e_419_6
  have hr := e_419_6
  linear_combination hr

theorem publicBatchWrapper86_f4634 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 419 31) = a (.wire 11 75) * a (.virt 2120) := by
  have c27027 := (publicBatchWrapper86_copies844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27028 := (publicBatchWrapper86_copies844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27029 := (publicBatchWrapper86_copies844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_419_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row419 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_419_7
  simp only [← c27027, ← c27028, ← c27029] at e_419_7
  have hr := e_419_7
  linear_combination hr

theorem publicBatchWrapper86_f4635 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 419 35) = a (.wire 11 75) * a (.virt 2121) := by
  have c27030 := (publicBatchWrapper86_copies844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27031 := (publicBatchWrapper86_copies844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27032 := (publicBatchWrapper86_copies844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_419_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row419 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_419_8
  simp only [← c27030, ← c27031, ← c27032] at e_419_8
  have hr := e_419_8
  linear_combination hr

theorem publicBatchWrapper86_f4636 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 419 39) = a (.wire 11 75) * a (.virt 2122) := by
  have c27033 := (publicBatchWrapper86_copies844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27034 := (publicBatchWrapper86_copies844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27035 := (publicBatchWrapper86_copies844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_419_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row419 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_419_9
  simp only [← c27033, ← c27034, ← c27035] at e_419_9
  have hr := e_419_9
  linear_combination hr

theorem publicBatchWrapper86_f4637 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 419 43) = a (.wire 11 75) * a (.virt 2123) := by
  have c27036 := (publicBatchWrapper86_copies844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27037 := (publicBatchWrapper86_copies844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27038 := (publicBatchWrapper86_copies844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_419_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row419 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_419_10
  simp only [← c27036, ← c27037, ← c27038] at e_419_10
  have hr := e_419_10
  linear_combination hr

theorem publicBatchWrapper86_f4638 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 419 47) = a (.wire 11 75) * a (.virt 2124) := by
  have c27039 := (publicBatchWrapper86_copies844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c27040 := (publicBatchWrapper86_copies845 a h).1
  have c27041 := (publicBatchWrapper86_copies845 a h).2.1
  have e_419_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row419 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_419_11
  simp only [← c27039, ← c27040, ← c27041] at e_419_11
  have hr := e_419_11
  linear_combination hr

theorem publicBatchWrapper86_f4639 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 419 51) = a (.wire 11 75) * a (.virt 2125) := by
  have c27042 := (publicBatchWrapper86_copies845 a h).2.2.1
  have c27043 := (publicBatchWrapper86_copies845 a h).2.2.2.1
  have c27044 := (publicBatchWrapper86_copies845 a h).2.2.2.2.1
  have e_419_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row419 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_419_12
  simp only [← c27042, ← c27043, ← c27044] at e_419_12
  have hr := e_419_12
  linear_combination hr

theorem publicBatchWrapper86_f4640 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 419 55) = a (.wire 11 75) * a (.virt 2126) := by
  have c27045 := (publicBatchWrapper86_copies845 a h).2.2.2.2.2.1
  have c27046 := (publicBatchWrapper86_copies845 a h).2.2.2.2.2.2.1
  have c27047 := (publicBatchWrapper86_copies845 a h).2.2.2.2.2.2.2.1
  have e_419_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row419 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_419_13
  simp only [← c27045, ← c27046, ← c27047] at e_419_13
  have hr := e_419_13
  linear_combination hr

theorem publicBatchWrapper86_f4641 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 419 59) = a (.wire 11 75) * a (.virt 2127) := by
  have c27048 := (publicBatchWrapper86_copies845 a h).2.2.2.2.2.2.2.2.1
  have c27049 := (publicBatchWrapper86_copies845 a h).2.2.2.2.2.2.2.2.2.1
  have c27050 := (publicBatchWrapper86_copies845 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_419_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row419 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_419_14
  simp only [← c27048, ← c27049, ← c27050] at e_419_14
  have hr := e_419_14
  linear_combination hr

theorem publicBatchWrapper86_f4642 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 419 63) = a (.wire 11 75) * a (.virt 2128) := by
  have c27051 := (publicBatchWrapper86_copies845 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c27052 := (publicBatchWrapper86_copies845 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27053 := (publicBatchWrapper86_copies845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_419_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row419 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_419_15
  simp only [← c27051, ← c27052, ← c27053] at e_419_15
  have hr := e_419_15
  linear_combination hr

theorem publicBatchWrapper86_f4643 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 419 67) = a (.wire 11 75) * a (.virt 2129) := by
  have c27054 := (publicBatchWrapper86_copies845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27055 := (publicBatchWrapper86_copies845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27056 := (publicBatchWrapper86_copies845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_419_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row419 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_419_16
  simp only [← c27054, ← c27055, ← c27056] at e_419_16
  have hr := e_419_16
  linear_combination hr

theorem publicBatchWrapper86_f4644 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 419 71) = a (.wire 11 75) * a (.virt 2130) := by
  have c27057 := (publicBatchWrapper86_copies845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27058 := (publicBatchWrapper86_copies845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27059 := (publicBatchWrapper86_copies845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_419_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row419 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_419_17
  simp only [← c27057, ← c27058, ← c27059] at e_419_17
  have hr := e_419_17
  linear_combination hr

theorem publicBatchWrapper86_f4645 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 419 75) = a (.wire 11 75) * a (.virt 2131) := by
  have c27060 := (publicBatchWrapper86_copies845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27061 := (publicBatchWrapper86_copies845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27062 := (publicBatchWrapper86_copies845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_419_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row419 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_419_18
  simp only [← c27060, ← c27061, ← c27062] at e_419_18
  have hr := e_419_18
  linear_combination hr

theorem publicBatchWrapper86_f4646 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 419 79) = a (.wire 11 75) * a (.virt 2132) := by
  have c27063 := (publicBatchWrapper86_copies845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27064 := (publicBatchWrapper86_copies845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27065 := (publicBatchWrapper86_copies845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_419_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row419 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_419_19
  simp only [← c27063, ← c27064, ← c27065] at e_419_19
  have hr := e_419_19
  linear_combination hr

theorem publicBatchWrapper86_f4647 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 420 3) = a (.wire 11 75) * a (.virt 2133) := by
  have c27066 := (publicBatchWrapper86_copies845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27067 := (publicBatchWrapper86_copies845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27068 := (publicBatchWrapper86_copies845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_420_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row420 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_420_0
  simp only [← c27066, ← c27067, ← c27068] at e_420_0
  have hr := e_420_0
  linear_combination hr

theorem publicBatchWrapper86_f4648 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 420 7) = a (.wire 11 75) * a (.virt 2134) := by
  have c27069 := (publicBatchWrapper86_copies845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27070 := (publicBatchWrapper86_copies845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27071 := (publicBatchWrapper86_copies845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_420_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row420 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_420_1
  simp only [← c27069, ← c27070, ← c27071] at e_420_1
  have hr := e_420_1
  linear_combination hr

theorem publicBatchWrapper86_f4649 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 420 11) = a (.wire 11 75) * a (.virt 2135) := by
  have c27072 := (publicBatchWrapper86_copies846 a h).1
  have c27073 := (publicBatchWrapper86_copies846 a h).2.1
  have c27074 := (publicBatchWrapper86_copies846 a h).2.2.1
  have e_420_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row420 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_420_2
  simp only [← c27072, ← c27073, ← c27074] at e_420_2
  have hr := e_420_2
  linear_combination hr

theorem publicBatchWrapper86_f4650 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 420 15) = a (.wire 11 75) * a (.virt 2136) := by
  have c27075 := (publicBatchWrapper86_copies846 a h).2.2.2.1
  have c27076 := (publicBatchWrapper86_copies846 a h).2.2.2.2.1
  have c27077 := (publicBatchWrapper86_copies846 a h).2.2.2.2.2.1
  have e_420_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row420 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_420_3
  simp only [← c27075, ← c27076, ← c27077] at e_420_3
  have hr := e_420_3
  linear_combination hr

theorem publicBatchWrapper86_f4651 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 420 19) = a (.wire 11 75) * a (.virt 2137) := by
  have c27078 := (publicBatchWrapper86_copies846 a h).2.2.2.2.2.2.1
  have c27079 := (publicBatchWrapper86_copies846 a h).2.2.2.2.2.2.2.1
  have c27080 := (publicBatchWrapper86_copies846 a h).2.2.2.2.2.2.2.2.1
  have e_420_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row420 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_420_4
  simp only [← c27078, ← c27079, ← c27080] at e_420_4
  have hr := e_420_4
  linear_combination hr

theorem publicBatchWrapper86_f4652 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 420 23) = a (.wire 11 75) * a (.virt 2138) := by
  have c27081 := (publicBatchWrapper86_copies846 a h).2.2.2.2.2.2.2.2.2.1
  have c27082 := (publicBatchWrapper86_copies846 a h).2.2.2.2.2.2.2.2.2.2.1
  have c27083 := (publicBatchWrapper86_copies846 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_420_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row420 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_420_5
  simp only [← c27081, ← c27082, ← c27083] at e_420_5
  have hr := e_420_5
  linear_combination hr

theorem publicBatchWrapper86_f4653 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 420 27) = a (.wire 11 75) * a (.virt 2139) := by
  have c27084 := (publicBatchWrapper86_copies846 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27085 := (publicBatchWrapper86_copies846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27086 := (publicBatchWrapper86_copies846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_420_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row420 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_420_6
  simp only [← c27084, ← c27085, ← c27086] at e_420_6
  have hr := e_420_6
  linear_combination hr

theorem publicBatchWrapper86_f4654 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 420 31) = a (.wire 11 75) * a (.virt 2140) := by
  have c27087 := (publicBatchWrapper86_copies846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27088 := (publicBatchWrapper86_copies846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27089 := (publicBatchWrapper86_copies846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_420_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row420 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_420_7
  simp only [← c27087, ← c27088, ← c27089] at e_420_7
  have hr := e_420_7
  linear_combination hr

theorem publicBatchWrapper86_f4655 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 420 35) = a (.wire 11 75) * a (.virt 2141) := by
  have c27090 := (publicBatchWrapper86_copies846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27091 := (publicBatchWrapper86_copies846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27092 := (publicBatchWrapper86_copies846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_420_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row420 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_420_8
  simp only [← c27090, ← c27091, ← c27092] at e_420_8
  have hr := e_420_8
  linear_combination hr

theorem publicBatchWrapper86_f4656 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 420 39) = a (.wire 11 75) * a (.virt 2142) := by
  have c27093 := (publicBatchWrapper86_copies846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27094 := (publicBatchWrapper86_copies846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27095 := (publicBatchWrapper86_copies846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_420_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row420 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_420_9
  simp only [← c27093, ← c27094, ← c27095] at e_420_9
  have hr := e_420_9
  linear_combination hr

theorem publicBatchWrapper86_f4657 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 420 43) = a (.wire 11 75) * a (.virt 2143) := by
  have c27096 := (publicBatchWrapper86_copies846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27097 := (publicBatchWrapper86_copies846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27098 := (publicBatchWrapper86_copies846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_420_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row420 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_420_10
  simp only [← c27096, ← c27097, ← c27098] at e_420_10
  have hr := e_420_10
  linear_combination hr

theorem publicBatchWrapper86_f4658 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 420 47) = a (.wire 11 75) * a (.virt 2144) := by
  have c27099 := (publicBatchWrapper86_copies846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27100 := (publicBatchWrapper86_copies846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27101 := (publicBatchWrapper86_copies846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_420_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row420 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_420_11
  simp only [← c27099, ← c27100, ← c27101] at e_420_11
  have hr := e_420_11
  linear_combination hr

theorem publicBatchWrapper86_f4659 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 420 51) = a (.wire 11 75) * a (.virt 2145) := by
  have c27102 := (publicBatchWrapper86_copies846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27103 := (publicBatchWrapper86_copies846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c27104 := (publicBatchWrapper86_copies847 a h).1
  have e_420_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row420 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_420_12
  simp only [← c27102, ← c27103, ← c27104] at e_420_12
  have hr := e_420_12
  linear_combination hr

theorem publicBatchWrapper86_f4660 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 420 55) = a (.wire 11 75) * a (.virt 2146) := by
  have c27105 := (publicBatchWrapper86_copies847 a h).2.1
  have c27106 := (publicBatchWrapper86_copies847 a h).2.2.1
  have c27107 := (publicBatchWrapper86_copies847 a h).2.2.2.1
  have e_420_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row420 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_420_13
  simp only [← c27105, ← c27106, ← c27107] at e_420_13
  have hr := e_420_13
  linear_combination hr

theorem publicBatchWrapper86_f4661 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 420 59) = a (.wire 11 75) * a (.virt 2147) := by
  have c27108 := (publicBatchWrapper86_copies847 a h).2.2.2.2.1
  have c27109 := (publicBatchWrapper86_copies847 a h).2.2.2.2.2.1
  have c27110 := (publicBatchWrapper86_copies847 a h).2.2.2.2.2.2.1
  have e_420_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row420 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_420_14
  simp only [← c27108, ← c27109, ← c27110] at e_420_14
  have hr := e_420_14
  linear_combination hr

theorem publicBatchWrapper86_f4662 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 420 63) = a (.wire 11 75) * a (.virt 2148) := by
  have c27111 := (publicBatchWrapper86_copies847 a h).2.2.2.2.2.2.2.1
  have c27112 := (publicBatchWrapper86_copies847 a h).2.2.2.2.2.2.2.2.1
  have c27113 := (publicBatchWrapper86_copies847 a h).2.2.2.2.2.2.2.2.2.1
  have e_420_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row420 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_420_15
  simp only [← c27111, ← c27112, ← c27113] at e_420_15
  have hr := e_420_15
  linear_combination hr

theorem publicBatchWrapper86_f4663 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 420 67) = a (.wire 11 75) * a (.virt 2149) := by
  have c27114 := (publicBatchWrapper86_copies847 a h).2.2.2.2.2.2.2.2.2.2.1
  have c27115 := (publicBatchWrapper86_copies847 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c27116 := (publicBatchWrapper86_copies847 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_420_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row420 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_420_16
  simp only [← c27114, ← c27115, ← c27116] at e_420_16
  have hr := e_420_16
  linear_combination hr

theorem publicBatchWrapper86_f4664 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 420 71) = a (.wire 11 75) * a (.virt 2150) := by
  have c27117 := (publicBatchWrapper86_copies847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27118 := (publicBatchWrapper86_copies847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27119 := (publicBatchWrapper86_copies847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_420_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row420 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_420_17
  simp only [← c27117, ← c27118, ← c27119] at e_420_17
  have hr := e_420_17
  linear_combination hr

theorem publicBatchWrapper86_f4665 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 420 75) = a (.wire 11 75) * a (.virt 2151) := by
  have c27120 := (publicBatchWrapper86_copies847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27121 := (publicBatchWrapper86_copies847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27122 := (publicBatchWrapper86_copies847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_420_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row420 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_420_18
  simp only [← c27120, ← c27121, ← c27122] at e_420_18
  have hr := e_420_18
  linear_combination hr

theorem publicBatchWrapper86_f4666 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 420 79) = a (.wire 11 75) * a (.virt 2152) := by
  have c27123 := (publicBatchWrapper86_copies847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27124 := (publicBatchWrapper86_copies847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27125 := (publicBatchWrapper86_copies847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_420_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row420 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_420_19
  simp only [← c27123, ← c27124, ← c27125] at e_420_19
  have hr := e_420_19
  linear_combination hr

theorem publicBatchWrapper86_f4667 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 421 3) = a (.wire 11 75) * a (.virt 2153) := by
  have c27126 := (publicBatchWrapper86_copies847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27127 := (publicBatchWrapper86_copies847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27128 := (publicBatchWrapper86_copies847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_421_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row421 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_421_0
  simp only [← c27126, ← c27127, ← c27128] at e_421_0
  have hr := e_421_0
  linear_combination hr

theorem publicBatchWrapper86_f4668 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 421 7) = a (.wire 11 75) * a (.virt 2154) := by
  have c27129 := (publicBatchWrapper86_copies847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27130 := (publicBatchWrapper86_copies847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27131 := (publicBatchWrapper86_copies847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_421_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row421 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_421_1
  simp only [← c27129, ← c27130, ← c27131] at e_421_1
  have hr := e_421_1
  linear_combination hr

theorem publicBatchWrapper86_f4669 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 421 11) = a (.wire 11 75) * a (.virt 2155) := by
  have c27132 := (publicBatchWrapper86_copies847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27133 := (publicBatchWrapper86_copies847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27134 := (publicBatchWrapper86_copies847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_421_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row421 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_421_2
  simp only [← c27132, ← c27133, ← c27134] at e_421_2
  have hr := e_421_2
  linear_combination hr

theorem publicBatchWrapper86_f4670 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 421 15) = a (.wire 11 75) * a (.virt 2156) := by
  have c27135 := (publicBatchWrapper86_copies847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c27136 := (publicBatchWrapper86_copies848 a h).1
  have c27137 := (publicBatchWrapper86_copies848 a h).2.1
  have e_421_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row421 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_421_3
  simp only [← c27135, ← c27136, ← c27137] at e_421_3
  have hr := e_421_3
  linear_combination hr

theorem publicBatchWrapper86_f4671 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 421 19) = a (.wire 11 75) * a (.virt 2157) := by
  have c27138 := (publicBatchWrapper86_copies848 a h).2.2.1
  have c27139 := (publicBatchWrapper86_copies848 a h).2.2.2.1
  have c27140 := (publicBatchWrapper86_copies848 a h).2.2.2.2.1
  have e_421_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row421 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_421_4
  simp only [← c27138, ← c27139, ← c27140] at e_421_4
  have hr := e_421_4
  linear_combination hr

theorem publicBatchWrapper86_f4672 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 421 23) = a (.wire 11 75) * a (.virt 2158) := by
  have c27141 := (publicBatchWrapper86_copies848 a h).2.2.2.2.2.1
  have c27142 := (publicBatchWrapper86_copies848 a h).2.2.2.2.2.2.1
  have c27143 := (publicBatchWrapper86_copies848 a h).2.2.2.2.2.2.2.1
  have e_421_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row421 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_421_5
  simp only [← c27141, ← c27142, ← c27143] at e_421_5
  have hr := e_421_5
  linear_combination hr

theorem publicBatchWrapper86_f4673 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 421 27) = a (.wire 11 75) * a (.virt 2159) := by
  have c27144 := (publicBatchWrapper86_copies848 a h).2.2.2.2.2.2.2.2.1
  have c27145 := (publicBatchWrapper86_copies848 a h).2.2.2.2.2.2.2.2.2.1
  have c27146 := (publicBatchWrapper86_copies848 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_421_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row421 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_421_6
  simp only [← c27144, ← c27145, ← c27146] at e_421_6
  have hr := e_421_6
  linear_combination hr

theorem publicBatchWrapper86_f4674 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 421 31) = a (.wire 11 75) * a (.virt 2160) := by
  have c27147 := (publicBatchWrapper86_copies848 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c27148 := (publicBatchWrapper86_copies848 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27149 := (publicBatchWrapper86_copies848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_421_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row421 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_421_7
  simp only [← c27147, ← c27148, ← c27149] at e_421_7
  have hr := e_421_7
  linear_combination hr

theorem publicBatchWrapper86_f4675 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 421 35) = a (.wire 11 75) * a (.virt 2161) := by
  have c27150 := (publicBatchWrapper86_copies848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27151 := (publicBatchWrapper86_copies848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27152 := (publicBatchWrapper86_copies848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_421_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row421 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_421_8
  simp only [← c27150, ← c27151, ← c27152] at e_421_8
  have hr := e_421_8
  linear_combination hr

theorem publicBatchWrapper86_f4676 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 421 39) = a (.wire 11 75) * a (.virt 2162) := by
  have c27153 := (publicBatchWrapper86_copies848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27154 := (publicBatchWrapper86_copies848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27155 := (publicBatchWrapper86_copies848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_421_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row421 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_421_9
  simp only [← c27153, ← c27154, ← c27155] at e_421_9
  have hr := e_421_9
  linear_combination hr

theorem publicBatchWrapper86_f4677 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 421 43) = a (.wire 11 75) * a (.virt 2163) := by
  have c27156 := (publicBatchWrapper86_copies848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27157 := (publicBatchWrapper86_copies848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27158 := (publicBatchWrapper86_copies848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_421_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row421 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_421_10
  simp only [← c27156, ← c27157, ← c27158] at e_421_10
  have hr := e_421_10
  linear_combination hr

theorem publicBatchWrapper86_f4678 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 421 47) = a (.wire 11 75) * a (.virt 2164) := by
  have c27159 := (publicBatchWrapper86_copies848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27160 := (publicBatchWrapper86_copies848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27161 := (publicBatchWrapper86_copies848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_421_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row421 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_421_11
  simp only [← c27159, ← c27160, ← c27161] at e_421_11
  have hr := e_421_11
  linear_combination hr

theorem publicBatchWrapper86_f4679 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 421 51) = a (.wire 11 75) * a (.virt 2165) := by
  have c27162 := (publicBatchWrapper86_copies848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27163 := (publicBatchWrapper86_copies848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27164 := (publicBatchWrapper86_copies848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_421_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row421 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_421_12
  simp only [← c27162, ← c27163, ← c27164] at e_421_12
  have hr := e_421_12
  linear_combination hr

theorem publicBatchWrapper86_f4680 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 421 55) = a (.wire 11 75) * a (.virt 2166) := by
  have c27165 := (publicBatchWrapper86_copies848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27166 := (publicBatchWrapper86_copies848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27167 := (publicBatchWrapper86_copies848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_421_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row421 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_421_13
  simp only [← c27165, ← c27166, ← c27167] at e_421_13
  have hr := e_421_13
  linear_combination hr

theorem publicBatchWrapper86_f4681 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 421 59) = a (.wire 11 75) * a (.virt 2167) := by
  have c27168 := (publicBatchWrapper86_copies849 a h).1
  have c27169 := (publicBatchWrapper86_copies849 a h).2.1
  have c27170 := (publicBatchWrapper86_copies849 a h).2.2.1
  have e_421_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row421 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_421_14
  simp only [← c27168, ← c27169, ← c27170] at e_421_14
  have hr := e_421_14
  linear_combination hr

theorem publicBatchWrapper86_f4682 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 421 63) = a (.wire 11 75) * a (.virt 2168) := by
  have c27171 := (publicBatchWrapper86_copies849 a h).2.2.2.1
  have c27172 := (publicBatchWrapper86_copies849 a h).2.2.2.2.1
  have c27173 := (publicBatchWrapper86_copies849 a h).2.2.2.2.2.1
  have e_421_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row421 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_421_15
  simp only [← c27171, ← c27172, ← c27173] at e_421_15
  have hr := e_421_15
  linear_combination hr

theorem publicBatchWrapper86_f4683 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 421 67) = a (.wire 11 75) * a (.virt 2169) := by
  have c27174 := (publicBatchWrapper86_copies849 a h).2.2.2.2.2.2.1
  have c27175 := (publicBatchWrapper86_copies849 a h).2.2.2.2.2.2.2.1
  have c27176 := (publicBatchWrapper86_copies849 a h).2.2.2.2.2.2.2.2.1
  have e_421_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row421 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_421_16
  simp only [← c27174, ← c27175, ← c27176] at e_421_16
  have hr := e_421_16
  linear_combination hr

theorem publicBatchWrapper86_f4684 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 421 71) = a (.wire 13 31) * a (.virt 2210) := by
  have c27177 := (publicBatchWrapper86_copies849 a h).2.2.2.2.2.2.2.2.2.1
  have c27178 := (publicBatchWrapper86_copies849 a h).2.2.2.2.2.2.2.2.2.2.1
  have c27179 := (publicBatchWrapper86_copies849 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_421_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row421 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_421_17
  simp only [← c27177, ← c27178, ← c27179] at e_421_17
  have hr := e_421_17
  linear_combination hr

theorem publicBatchWrapper86_f4685 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 421 75) = a (.wire 13 31) * a (.virt 2211) := by
  have c27180 := (publicBatchWrapper86_copies849 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27181 := (publicBatchWrapper86_copies849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27182 := (publicBatchWrapper86_copies849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_421_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row421 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_421_18
  simp only [← c27180, ← c27181, ← c27182] at e_421_18
  have hr := e_421_18
  linear_combination hr

theorem publicBatchWrapper86_f4686 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 421 79) = a (.wire 13 31) * a (.virt 2212) := by
  have c27183 := (publicBatchWrapper86_copies849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27184 := (publicBatchWrapper86_copies849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27185 := (publicBatchWrapper86_copies849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_421_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row421 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_421_19
  simp only [← c27183, ← c27184, ← c27185] at e_421_19
  have hr := e_421_19
  linear_combination hr

theorem publicBatchWrapper86_f4687 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 422 3) = a (.wire 13 31) * a (.virt 2213) := by
  have c27186 := (publicBatchWrapper86_copies849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27187 := (publicBatchWrapper86_copies849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27188 := (publicBatchWrapper86_copies849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_422_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row422 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_422_0
  simp only [← c27186, ← c27187, ← c27188] at e_422_0
  have hr := e_422_0
  linear_combination hr

theorem publicBatchWrapper86_f4688 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 422 7) = a (.wire 13 31) * a (.virt 2214) := by
  have c27189 := (publicBatchWrapper86_copies849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27190 := (publicBatchWrapper86_copies849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27191 := (publicBatchWrapper86_copies849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_422_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row422 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_422_1
  simp only [← c27189, ← c27190, ← c27191] at e_422_1
  have hr := e_422_1
  linear_combination hr

theorem publicBatchWrapper86_f4689 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 422 11) = a (.wire 13 31) * a (.virt 2215) := by
  have c27192 := (publicBatchWrapper86_copies849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27193 := (publicBatchWrapper86_copies849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27194 := (publicBatchWrapper86_copies849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_422_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row422 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_422_2
  simp only [← c27192, ← c27193, ← c27194] at e_422_2
  have hr := e_422_2
  linear_combination hr

theorem publicBatchWrapper86_f4690 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 422 15) = a (.wire 13 31) * a (.virt 2216) := by
  have c27195 := (publicBatchWrapper86_copies849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27196 := (publicBatchWrapper86_copies849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27197 := (publicBatchWrapper86_copies849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_422_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row422 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_422_3
  simp only [← c27195, ← c27196, ← c27197] at e_422_3
  have hr := e_422_3
  linear_combination hr

theorem publicBatchWrapper86_f4691 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 422 19) = a (.wire 13 31) * a (.virt 2217) := by
  have c27198 := (publicBatchWrapper86_copies849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27199 := (publicBatchWrapper86_copies849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c27200 := (publicBatchWrapper86_copies850 a h).1
  have e_422_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row422 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_422_4
  simp only [← c27198, ← c27199, ← c27200] at e_422_4
  have hr := e_422_4
  linear_combination hr

theorem publicBatchWrapper86_f4692 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 422 23) = a (.wire 13 31) * a (.virt 2218) := by
  have c27201 := (publicBatchWrapper86_copies850 a h).2.1
  have c27202 := (publicBatchWrapper86_copies850 a h).2.2.1
  have c27203 := (publicBatchWrapper86_copies850 a h).2.2.2.1
  have e_422_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row422 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_422_5
  simp only [← c27201, ← c27202, ← c27203] at e_422_5
  have hr := e_422_5
  linear_combination hr

theorem publicBatchWrapper86_f4693 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 422 27) = a (.wire 13 31) * a (.virt 2219) := by
  have c27204 := (publicBatchWrapper86_copies850 a h).2.2.2.2.1
  have c27205 := (publicBatchWrapper86_copies850 a h).2.2.2.2.2.1
  have c27206 := (publicBatchWrapper86_copies850 a h).2.2.2.2.2.2.1
  have e_422_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row422 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_422_6
  simp only [← c27204, ← c27205, ← c27206] at e_422_6
  have hr := e_422_6
  linear_combination hr

theorem publicBatchWrapper86_f4694 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 422 31) = a (.wire 13 31) * a (.virt 2220) := by
  have c27207 := (publicBatchWrapper86_copies850 a h).2.2.2.2.2.2.2.1
  have c27208 := (publicBatchWrapper86_copies850 a h).2.2.2.2.2.2.2.2.1
  have c27209 := (publicBatchWrapper86_copies850 a h).2.2.2.2.2.2.2.2.2.1
  have e_422_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row422 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_422_7
  simp only [← c27207, ← c27208, ← c27209] at e_422_7
  have hr := e_422_7
  linear_combination hr

theorem publicBatchWrapper86_f4695 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 422 35) = a (.wire 13 31) * a (.virt 2221) := by
  have c27210 := (publicBatchWrapper86_copies850 a h).2.2.2.2.2.2.2.2.2.2.1
  have c27211 := (publicBatchWrapper86_copies850 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c27212 := (publicBatchWrapper86_copies850 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_422_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row422 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_422_8
  simp only [← c27210, ← c27211, ← c27212] at e_422_8
  have hr := e_422_8
  linear_combination hr

theorem publicBatchWrapper86_f4696 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 422 39) = a (.wire 13 31) * a (.virt 2222) := by
  have c27213 := (publicBatchWrapper86_copies850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27214 := (publicBatchWrapper86_copies850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27215 := (publicBatchWrapper86_copies850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_422_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row422 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_422_9
  simp only [← c27213, ← c27214, ← c27215] at e_422_9
  have hr := e_422_9
  linear_combination hr

theorem publicBatchWrapper86_f4697 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 422 43) = a (.wire 13 31) * a (.virt 2223) := by
  have c27216 := (publicBatchWrapper86_copies850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27217 := (publicBatchWrapper86_copies850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27218 := (publicBatchWrapper86_copies850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_422_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row422 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_422_10
  simp only [← c27216, ← c27217, ← c27218] at e_422_10
  have hr := e_422_10
  linear_combination hr

theorem publicBatchWrapper86_f4698 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 422 47) = a (.wire 13 31) * a (.virt 2224) := by
  have c27219 := (publicBatchWrapper86_copies850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27220 := (publicBatchWrapper86_copies850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27221 := (publicBatchWrapper86_copies850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_422_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row422 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_422_11
  simp only [← c27219, ← c27220, ← c27221] at e_422_11
  have hr := e_422_11
  linear_combination hr

theorem publicBatchWrapper86_f4699 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 422 51) = a (.wire 13 31) * a (.virt 2225) := by
  have c27222 := (publicBatchWrapper86_copies850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27223 := (publicBatchWrapper86_copies850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27224 := (publicBatchWrapper86_copies850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_422_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row422 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_422_12
  simp only [← c27222, ← c27223, ← c27224] at e_422_12
  have hr := e_422_12
  linear_combination hr

theorem publicBatchWrapper86_f4700 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 422 55) = a (.wire 13 31) * a (.virt 2226) := by
  have c27225 := (publicBatchWrapper86_copies850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27226 := (publicBatchWrapper86_copies850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27227 := (publicBatchWrapper86_copies850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_422_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row422 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_422_13
  simp only [← c27225, ← c27226, ← c27227] at e_422_13
  have hr := e_422_13
  linear_combination hr

theorem publicBatchWrapper86_f4701 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 422 59) = a (.wire 13 31) * a (.virt 2227) := by
  have c27228 := (publicBatchWrapper86_copies850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27229 := (publicBatchWrapper86_copies850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27230 := (publicBatchWrapper86_copies850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_422_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row422 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_422_14
  simp only [← c27228, ← c27229, ← c27230] at e_422_14
  have hr := e_422_14
  linear_combination hr

theorem publicBatchWrapper86_f4702 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 422 63) = a (.wire 13 31) * a (.virt 2228) := by
  have c27231 := (publicBatchWrapper86_copies850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c27232 := (publicBatchWrapper86_copies851 a h).1
  have c27233 := (publicBatchWrapper86_copies851 a h).2.1
  have e_422_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row422 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_422_15
  simp only [← c27231, ← c27232, ← c27233] at e_422_15
  have hr := e_422_15
  linear_combination hr

theorem publicBatchWrapper86_f4703 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 422 67) = a (.wire 13 31) * a (.virt 2229) := by
  have c27234 := (publicBatchWrapper86_copies851 a h).2.2.1
  have c27235 := (publicBatchWrapper86_copies851 a h).2.2.2.1
  have c27236 := (publicBatchWrapper86_copies851 a h).2.2.2.2.1
  have e_422_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row422 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_422_16
  simp only [← c27234, ← c27235, ← c27236] at e_422_16
  have hr := e_422_16
  linear_combination hr

theorem publicBatchWrapper86_f4704 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 422 71) = a (.wire 13 31) * a (.virt 2230) := by
  have c27237 := (publicBatchWrapper86_copies851 a h).2.2.2.2.2.1
  have c27238 := (publicBatchWrapper86_copies851 a h).2.2.2.2.2.2.1
  have c27239 := (publicBatchWrapper86_copies851 a h).2.2.2.2.2.2.2.1
  have e_422_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row422 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_422_17
  simp only [← c27237, ← c27238, ← c27239] at e_422_17
  have hr := e_422_17
  linear_combination hr

theorem publicBatchWrapper86_f4705 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 422 75) = a (.wire 13 31) * a (.virt 2231) := by
  have c27240 := (publicBatchWrapper86_copies851 a h).2.2.2.2.2.2.2.2.1
  have c27241 := (publicBatchWrapper86_copies851 a h).2.2.2.2.2.2.2.2.2.1
  have c27242 := (publicBatchWrapper86_copies851 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_422_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row422 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_422_18
  simp only [← c27240, ← c27241, ← c27242] at e_422_18
  have hr := e_422_18
  linear_combination hr

theorem publicBatchWrapper86_f4706 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 422 79) = a (.wire 13 31) * a (.virt 2232) := by
  have c27243 := (publicBatchWrapper86_copies851 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c27244 := (publicBatchWrapper86_copies851 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27245 := (publicBatchWrapper86_copies851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_422_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row422 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_422_19
  simp only [← c27243, ← c27244, ← c27245] at e_422_19
  have hr := e_422_19
  linear_combination hr

theorem publicBatchWrapper86_f4707 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 423 3) = a (.wire 13 31) * a (.virt 2233) := by
  have c27246 := (publicBatchWrapper86_copies851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27247 := (publicBatchWrapper86_copies851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27248 := (publicBatchWrapper86_copies851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_423_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row423 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_423_0
  simp only [← c27246, ← c27247, ← c27248] at e_423_0
  have hr := e_423_0
  linear_combination hr

theorem publicBatchWrapper86_f4708 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 423 7) = a (.wire 13 31) * a (.virt 2234) := by
  have c27249 := (publicBatchWrapper86_copies851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27250 := (publicBatchWrapper86_copies851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27251 := (publicBatchWrapper86_copies851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_423_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row423 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_423_1
  simp only [← c27249, ← c27250, ← c27251] at e_423_1
  have hr := e_423_1
  linear_combination hr

theorem publicBatchWrapper86_f4709 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 423 11) = a (.wire 13 31) * a (.virt 2235) := by
  have c27252 := (publicBatchWrapper86_copies851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27253 := (publicBatchWrapper86_copies851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27254 := (publicBatchWrapper86_copies851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_423_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row423 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_423_2
  simp only [← c27252, ← c27253, ← c27254] at e_423_2
  have hr := e_423_2
  linear_combination hr

theorem publicBatchWrapper86_f4710 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 423 15) = a (.wire 13 31) * a (.virt 2236) := by
  have c27255 := (publicBatchWrapper86_copies851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27256 := (publicBatchWrapper86_copies851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27257 := (publicBatchWrapper86_copies851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_423_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row423 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_423_3
  simp only [← c27255, ← c27256, ← c27257] at e_423_3
  have hr := e_423_3
  linear_combination hr

theorem publicBatchWrapper86_f4711 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 423 19) = a (.wire 13 31) * a (.virt 2237) := by
  have c27258 := (publicBatchWrapper86_copies851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27259 := (publicBatchWrapper86_copies851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27260 := (publicBatchWrapper86_copies851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_423_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row423 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_423_4
  simp only [← c27258, ← c27259, ← c27260] at e_423_4
  have hr := e_423_4
  linear_combination hr

theorem publicBatchWrapper86_f4712 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 423 23) = a (.wire 13 31) * a (.virt 2238) := by
  have c27261 := (publicBatchWrapper86_copies851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27262 := (publicBatchWrapper86_copies851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27263 := (publicBatchWrapper86_copies851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_423_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row423 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_423_5
  simp only [← c27261, ← c27262, ← c27263] at e_423_5
  have hr := e_423_5
  linear_combination hr

theorem publicBatchWrapper86_f4713 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 423 27) = a (.wire 13 31) * a (.virt 2239) := by
  have c27264 := (publicBatchWrapper86_copies852 a h).1
  have c27265 := (publicBatchWrapper86_copies852 a h).2.1
  have c27266 := (publicBatchWrapper86_copies852 a h).2.2.1
  have e_423_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row423 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_423_6
  simp only [← c27264, ← c27265, ← c27266] at e_423_6
  have hr := e_423_6
  linear_combination hr

theorem publicBatchWrapper86_f4714 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 423 31) = a (.wire 13 31) * a (.virt 2240) := by
  have c27267 := (publicBatchWrapper86_copies852 a h).2.2.2.1
  have c27268 := (publicBatchWrapper86_copies852 a h).2.2.2.2.1
  have c27269 := (publicBatchWrapper86_copies852 a h).2.2.2.2.2.1
  have e_423_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row423 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_423_7
  simp only [← c27267, ← c27268, ← c27269] at e_423_7
  have hr := e_423_7
  linear_combination hr

theorem publicBatchWrapper86_f4715 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 423 35) = a (.wire 13 31) * a (.virt 2241) := by
  have c27270 := (publicBatchWrapper86_copies852 a h).2.2.2.2.2.2.1
  have c27271 := (publicBatchWrapper86_copies852 a h).2.2.2.2.2.2.2.1
  have c27272 := (publicBatchWrapper86_copies852 a h).2.2.2.2.2.2.2.2.1
  have e_423_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row423 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_423_8
  simp only [← c27270, ← c27271, ← c27272] at e_423_8
  have hr := e_423_8
  linear_combination hr

theorem publicBatchWrapper86_f4716 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 423 39) = a (.wire 13 31) * a (.virt 2242) := by
  have c27273 := (publicBatchWrapper86_copies852 a h).2.2.2.2.2.2.2.2.2.1
  have c27274 := (publicBatchWrapper86_copies852 a h).2.2.2.2.2.2.2.2.2.2.1
  have c27275 := (publicBatchWrapper86_copies852 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_423_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row423 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_423_9
  simp only [← c27273, ← c27274, ← c27275] at e_423_9
  have hr := e_423_9
  linear_combination hr

theorem publicBatchWrapper86_f4717 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 423 43) = a (.wire 13 31) * a (.virt 2243) := by
  have c27276 := (publicBatchWrapper86_copies852 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27277 := (publicBatchWrapper86_copies852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27278 := (publicBatchWrapper86_copies852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_423_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row423 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_423_10
  simp only [← c27276, ← c27277, ← c27278] at e_423_10
  have hr := e_423_10
  linear_combination hr

theorem publicBatchWrapper86_f4718 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 423 47) = a (.wire 13 31) * a (.virt 2244) := by
  have c27279 := (publicBatchWrapper86_copies852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27280 := (publicBatchWrapper86_copies852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27281 := (publicBatchWrapper86_copies852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_423_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row423 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_423_11
  simp only [← c27279, ← c27280, ← c27281] at e_423_11
  have hr := e_423_11
  linear_combination hr

theorem publicBatchWrapper86_f4719 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 423 51) = a (.wire 13 31) * a (.virt 2245) := by
  have c27282 := (publicBatchWrapper86_copies852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27283 := (publicBatchWrapper86_copies852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27284 := (publicBatchWrapper86_copies852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_423_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row423 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_423_12
  simp only [← c27282, ← c27283, ← c27284] at e_423_12
  have hr := e_423_12
  linear_combination hr

theorem publicBatchWrapper86_f4720 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 423 55) = a (.wire 13 31) * a (.virt 2246) := by
  have c27285 := (publicBatchWrapper86_copies852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27286 := (publicBatchWrapper86_copies852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27287 := (publicBatchWrapper86_copies852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_423_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row423 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_423_13
  simp only [← c27285, ← c27286, ← c27287] at e_423_13
  have hr := e_423_13
  linear_combination hr

theorem publicBatchWrapper86_f4721 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 423 59) = a (.wire 13 31) * a (.virt 2247) := by
  have c27288 := (publicBatchWrapper86_copies852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27289 := (publicBatchWrapper86_copies852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27290 := (publicBatchWrapper86_copies852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_423_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row423 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_423_14
  simp only [← c27288, ← c27289, ← c27290] at e_423_14
  have hr := e_423_14
  linear_combination hr

theorem publicBatchWrapper86_f4722 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 423 63) = a (.wire 13 31) * a (.virt 2248) := by
  have c27291 := (publicBatchWrapper86_copies852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27292 := (publicBatchWrapper86_copies852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27293 := (publicBatchWrapper86_copies852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_423_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row423 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_423_15
  simp only [← c27291, ← c27292, ← c27293] at e_423_15
  have hr := e_423_15
  linear_combination hr

theorem publicBatchWrapper86_f4723 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 423 67) = a (.wire 13 31) * a (.virt 2249) := by
  have c27294 := (publicBatchWrapper86_copies852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27295 := (publicBatchWrapper86_copies852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c27296 := (publicBatchWrapper86_copies853 a h).1
  have e_423_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row423 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_423_16
  simp only [← c27294, ← c27295, ← c27296] at e_423_16
  have hr := e_423_16
  linear_combination hr

theorem publicBatchWrapper86_f4724 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 423 71) = a (.wire 13 31) * a (.virt 2250) := by
  have c27297 := (publicBatchWrapper86_copies853 a h).2.1
  have c27298 := (publicBatchWrapper86_copies853 a h).2.2.1
  have c27299 := (publicBatchWrapper86_copies853 a h).2.2.2.1
  have e_423_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row423 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_423_17
  simp only [← c27297, ← c27298, ← c27299] at e_423_17
  have hr := e_423_17
  linear_combination hr

theorem publicBatchWrapper86_f4725 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 423 75) = a (.wire 13 31) * a (.virt 2251) := by
  have c27300 := (publicBatchWrapper86_copies853 a h).2.2.2.2.1
  have c27301 := (publicBatchWrapper86_copies853 a h).2.2.2.2.2.1
  have c27302 := (publicBatchWrapper86_copies853 a h).2.2.2.2.2.2.1
  have e_423_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row423 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_423_18
  simp only [← c27300, ← c27301, ← c27302] at e_423_18
  have hr := e_423_18
  linear_combination hr

theorem publicBatchWrapper86_f4726 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 423 79) = a (.wire 13 31) * a (.virt 2252) := by
  have c27303 := (publicBatchWrapper86_copies853 a h).2.2.2.2.2.2.2.1
  have c27304 := (publicBatchWrapper86_copies853 a h).2.2.2.2.2.2.2.2.1
  have c27305 := (publicBatchWrapper86_copies853 a h).2.2.2.2.2.2.2.2.2.1
  have e_423_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row423 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_423_19
  simp only [← c27303, ← c27304, ← c27305] at e_423_19
  have hr := e_423_19
  linear_combination hr

theorem publicBatchWrapper86_f4727 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 424 3) = a (.wire 13 31) * a (.virt 2253) := by
  have c27306 := (publicBatchWrapper86_copies853 a h).2.2.2.2.2.2.2.2.2.2.1
  have c27307 := (publicBatchWrapper86_copies853 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c27308 := (publicBatchWrapper86_copies853 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_424_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row424 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_424_0
  simp only [← c27306, ← c27307, ← c27308] at e_424_0
  have hr := e_424_0
  linear_combination hr

theorem publicBatchWrapper86_f4728 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 424 7) = a (.wire 13 31) * a (.virt 2254) := by
  have c27309 := (publicBatchWrapper86_copies853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27310 := (publicBatchWrapper86_copies853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27311 := (publicBatchWrapper86_copies853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_424_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row424 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_424_1
  simp only [← c27309, ← c27310, ← c27311] at e_424_1
  have hr := e_424_1
  linear_combination hr

theorem publicBatchWrapper86_f4729 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 424 11) = a (.wire 13 31) * a (.virt 2255) := by
  have c27312 := (publicBatchWrapper86_copies853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27313 := (publicBatchWrapper86_copies853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27314 := (publicBatchWrapper86_copies853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_424_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row424 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_424_2
  simp only [← c27312, ← c27313, ← c27314] at e_424_2
  have hr := e_424_2
  linear_combination hr

theorem publicBatchWrapper86_f4730 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 424 15) = a (.wire 13 31) * a (.virt 2256) := by
  have c27315 := (publicBatchWrapper86_copies853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27316 := (publicBatchWrapper86_copies853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27317 := (publicBatchWrapper86_copies853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_424_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row424 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_424_3
  simp only [← c27315, ← c27316, ← c27317] at e_424_3
  have hr := e_424_3
  linear_combination hr

theorem publicBatchWrapper86_f4731 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 424 19) = a (.wire 13 31) * a (.virt 2257) := by
  have c27318 := (publicBatchWrapper86_copies853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27319 := (publicBatchWrapper86_copies853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27320 := (publicBatchWrapper86_copies853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_424_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row424 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_424_4
  simp only [← c27318, ← c27319, ← c27320] at e_424_4
  have hr := e_424_4
  linear_combination hr

theorem publicBatchWrapper86_f4732 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 424 23) = a (.wire 13 31) * a (.virt 2258) := by
  have c27321 := (publicBatchWrapper86_copies853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27322 := (publicBatchWrapper86_copies853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27323 := (publicBatchWrapper86_copies853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_424_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row424 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_424_5
  simp only [← c27321, ← c27322, ← c27323] at e_424_5
  have hr := e_424_5
  linear_combination hr

theorem publicBatchWrapper86_f4733 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 424 27) = a (.wire 13 31) * a (.virt 2259) := by
  have c27324 := (publicBatchWrapper86_copies853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27325 := (publicBatchWrapper86_copies853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27326 := (publicBatchWrapper86_copies853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_424_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row424 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_424_6
  simp only [← c27324, ← c27325, ← c27326] at e_424_6
  have hr := e_424_6
  linear_combination hr

theorem publicBatchWrapper86_f4734 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 424 31) = a (.wire 13 31) * a (.virt 2260) := by
  have c27327 := (publicBatchWrapper86_copies853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c27328 := (publicBatchWrapper86_copies854 a h).1
  have c27329 := (publicBatchWrapper86_copies854 a h).2.1
  have e_424_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row424 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_424_7
  simp only [← c27327, ← c27328, ← c27329] at e_424_7
  have hr := e_424_7
  linear_combination hr

theorem publicBatchWrapper86_f4735 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 424 35) = a (.wire 13 31) * a (.virt 2261) := by
  have c27330 := (publicBatchWrapper86_copies854 a h).2.2.1
  have c27331 := (publicBatchWrapper86_copies854 a h).2.2.2.1
  have c27332 := (publicBatchWrapper86_copies854 a h).2.2.2.2.1
  have e_424_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row424 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_424_8
  simp only [← c27330, ← c27331, ← c27332] at e_424_8
  have hr := e_424_8
  linear_combination hr

theorem publicBatchWrapper86_f4736 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 424 39) = a (.wire 13 31) * a (.virt 2262) := by
  have c27333 := (publicBatchWrapper86_copies854 a h).2.2.2.2.2.1
  have c27334 := (publicBatchWrapper86_copies854 a h).2.2.2.2.2.2.1
  have c27335 := (publicBatchWrapper86_copies854 a h).2.2.2.2.2.2.2.1
  have e_424_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row424 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_424_9
  simp only [← c27333, ← c27334, ← c27335] at e_424_9
  have hr := e_424_9
  linear_combination hr

theorem publicBatchWrapper86_f4737 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 424 43) = a (.wire 13 31) * a (.virt 2263) := by
  have c27336 := (publicBatchWrapper86_copies854 a h).2.2.2.2.2.2.2.2.1
  have c27337 := (publicBatchWrapper86_copies854 a h).2.2.2.2.2.2.2.2.2.1
  have c27338 := (publicBatchWrapper86_copies854 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_424_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row424 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_424_10
  simp only [← c27336, ← c27337, ← c27338] at e_424_10
  have hr := e_424_10
  linear_combination hr

theorem publicBatchWrapper86_f4738 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 424 47) = a (.wire 13 31) * a (.virt 2264) := by
  have c27339 := (publicBatchWrapper86_copies854 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c27340 := (publicBatchWrapper86_copies854 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27341 := (publicBatchWrapper86_copies854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_424_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row424 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_424_11
  simp only [← c27339, ← c27340, ← c27341] at e_424_11
  have hr := e_424_11
  linear_combination hr

theorem publicBatchWrapper86_f4739 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 424 51) = a (.wire 13 31) * a (.virt 2265) := by
  have c27342 := (publicBatchWrapper86_copies854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27343 := (publicBatchWrapper86_copies854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27344 := (publicBatchWrapper86_copies854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_424_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row424 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_424_12
  simp only [← c27342, ← c27343, ← c27344] at e_424_12
  have hr := e_424_12
  linear_combination hr

theorem publicBatchWrapper86_f4740 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 424 55) = a (.wire 13 31) * a (.virt 2266) := by
  have c27345 := (publicBatchWrapper86_copies854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27346 := (publicBatchWrapper86_copies854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27347 := (publicBatchWrapper86_copies854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_424_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row424 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_424_13
  simp only [← c27345, ← c27346, ← c27347] at e_424_13
  have hr := e_424_13
  linear_combination hr

theorem publicBatchWrapper86_f4741 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 424 59) = a (.wire 13 31) * a (.virt 2267) := by
  have c27348 := (publicBatchWrapper86_copies854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27349 := (publicBatchWrapper86_copies854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27350 := (publicBatchWrapper86_copies854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_424_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row424 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_424_14
  simp only [← c27348, ← c27349, ← c27350] at e_424_14
  have hr := e_424_14
  linear_combination hr

theorem publicBatchWrapper86_f4742 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 424 63) = a (.wire 13 31) * a (.virt 2268) := by
  have c27351 := (publicBatchWrapper86_copies854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27352 := (publicBatchWrapper86_copies854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27353 := (publicBatchWrapper86_copies854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_424_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row424 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_424_15
  simp only [← c27351, ← c27352, ← c27353] at e_424_15
  have hr := e_424_15
  linear_combination hr

theorem publicBatchWrapper86_f4743 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 424 67) = a (.wire 13 31) * a (.virt 2269) := by
  have c27354 := (publicBatchWrapper86_copies854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27355 := (publicBatchWrapper86_copies854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27356 := (publicBatchWrapper86_copies854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_424_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row424 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_424_16
  simp only [← c27354, ← c27355, ← c27356] at e_424_16
  have hr := e_424_16
  linear_combination hr

theorem publicBatchWrapper86_f4744 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 424 71) = a (.wire 13 31) * a (.virt 2270) := by
  have c27357 := (publicBatchWrapper86_copies854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27358 := (publicBatchWrapper86_copies854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27359 := (publicBatchWrapper86_copies854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_424_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row424 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_424_17
  simp only [← c27357, ← c27358, ← c27359] at e_424_17
  have hr := e_424_17
  linear_combination hr

theorem publicBatchWrapper86_f4745 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 424 75) = a (.wire 13 31) * a (.virt 2271) := by
  have c27360 := (publicBatchWrapper86_copies855 a h).1
  have c27361 := (publicBatchWrapper86_copies855 a h).2.1
  have c27362 := (publicBatchWrapper86_copies855 a h).2.2.1
  have e_424_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row424 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_424_18
  simp only [← c27360, ← c27361, ← c27362] at e_424_18
  have hr := e_424_18
  linear_combination hr

theorem publicBatchWrapper86_f4746 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 424 79) = a (.wire 13 31) * a (.virt 2272) := by
  have c27363 := (publicBatchWrapper86_copies855 a h).2.2.2.1
  have c27364 := (publicBatchWrapper86_copies855 a h).2.2.2.2.1
  have c27365 := (publicBatchWrapper86_copies855 a h).2.2.2.2.2.1
  have e_424_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row424 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_424_19
  simp only [← c27363, ← c27364, ← c27365] at e_424_19
  have hr := e_424_19
  linear_combination hr

theorem publicBatchWrapper86_f4747 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 425 3) = a (.wire 13 31) * a (.virt 2273) := by
  have c27366 := (publicBatchWrapper86_copies855 a h).2.2.2.2.2.2.1
  have c27367 := (publicBatchWrapper86_copies855 a h).2.2.2.2.2.2.2.1
  have c27368 := (publicBatchWrapper86_copies855 a h).2.2.2.2.2.2.2.2.1
  have e_425_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row425 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_425_0
  simp only [← c27366, ← c27367, ← c27368] at e_425_0
  have hr := e_425_0
  linear_combination hr

theorem publicBatchWrapper86_f4748 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 425 7) = a (.wire 13 31) * a (.virt 2274) := by
  have c27369 := (publicBatchWrapper86_copies855 a h).2.2.2.2.2.2.2.2.2.1
  have c27370 := (publicBatchWrapper86_copies855 a h).2.2.2.2.2.2.2.2.2.2.1
  have c27371 := (publicBatchWrapper86_copies855 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_425_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row425 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_425_1
  simp only [← c27369, ← c27370, ← c27371] at e_425_1
  have hr := e_425_1
  linear_combination hr

theorem publicBatchWrapper86_f4749 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 425 11) = a (.wire 13 31) * a (.virt 2275) := by
  have c27372 := (publicBatchWrapper86_copies855 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27373 := (publicBatchWrapper86_copies855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27374 := (publicBatchWrapper86_copies855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_425_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row425 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_425_2
  simp only [← c27372, ← c27373, ← c27374] at e_425_2
  have hr := e_425_2
  linear_combination hr

theorem publicBatchWrapper86_f4750 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 425 15) = a (.wire 13 31) * a (.virt 2276) := by
  have c27375 := (publicBatchWrapper86_copies855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27376 := (publicBatchWrapper86_copies855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27377 := (publicBatchWrapper86_copies855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_425_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row425 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_425_3
  simp only [← c27375, ← c27376, ← c27377] at e_425_3
  have hr := e_425_3
  linear_combination hr

theorem publicBatchWrapper86_f4751 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 425 19) = a (.wire 13 31) * a (.virt 2277) := by
  have c27378 := (publicBatchWrapper86_copies855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27379 := (publicBatchWrapper86_copies855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27380 := (publicBatchWrapper86_copies855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_425_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row425 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_425_4
  simp only [← c27378, ← c27379, ← c27380] at e_425_4
  have hr := e_425_4
  linear_combination hr

theorem publicBatchWrapper86_f4752 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 425 23) = a (.wire 13 31) * a (.virt 2278) := by
  have c27381 := (publicBatchWrapper86_copies855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27382 := (publicBatchWrapper86_copies855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27383 := (publicBatchWrapper86_copies855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_425_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row425 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_425_5
  simp only [← c27381, ← c27382, ← c27383] at e_425_5
  have hr := e_425_5
  linear_combination hr

theorem publicBatchWrapper86_f4753 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 425 27) = a (.wire 13 31) * a (.virt 2279) := by
  have c27384 := (publicBatchWrapper86_copies855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27385 := (publicBatchWrapper86_copies855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27386 := (publicBatchWrapper86_copies855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_425_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row425 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_425_6
  simp only [← c27384, ← c27385, ← c27386] at e_425_6
  have hr := e_425_6
  linear_combination hr

theorem publicBatchWrapper86_f4754 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 425 31) = a (.wire 13 31) * a (.virt 2280) := by
  have c27387 := (publicBatchWrapper86_copies855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27388 := (publicBatchWrapper86_copies855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27389 := (publicBatchWrapper86_copies855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_425_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row425 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_425_7
  simp only [← c27387, ← c27388, ← c27389] at e_425_7
  have hr := e_425_7
  linear_combination hr

theorem publicBatchWrapper86_f4755 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 425 35) = a (.wire 13 31) * a (.virt 2281) := by
  have c27390 := (publicBatchWrapper86_copies855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27391 := (publicBatchWrapper86_copies855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c27392 := (publicBatchWrapper86_copies856 a h).1
  have e_425_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row425 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_425_8
  simp only [← c27390, ← c27391, ← c27392] at e_425_8
  have hr := e_425_8
  linear_combination hr

theorem publicBatchWrapper86_f4756 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 425 39) = a (.wire 13 31) * a (.virt 2282) := by
  have c27393 := (publicBatchWrapper86_copies856 a h).2.1
  have c27394 := (publicBatchWrapper86_copies856 a h).2.2.1
  have c27395 := (publicBatchWrapper86_copies856 a h).2.2.2.1
  have e_425_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row425 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_425_9
  simp only [← c27393, ← c27394, ← c27395] at e_425_9
  have hr := e_425_9
  linear_combination hr

theorem publicBatchWrapper86_f4757 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 425 43) = a (.wire 13 31) * a (.virt 2283) := by
  have c27396 := (publicBatchWrapper86_copies856 a h).2.2.2.2.1
  have c27397 := (publicBatchWrapper86_copies856 a h).2.2.2.2.2.1
  have c27398 := (publicBatchWrapper86_copies856 a h).2.2.2.2.2.2.1
  have e_425_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row425 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_425_10
  simp only [← c27396, ← c27397, ← c27398] at e_425_10
  have hr := e_425_10
  linear_combination hr

theorem publicBatchWrapper86_f4758 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 425 47) = a (.wire 13 31) * a (.virt 2284) := by
  have c27399 := (publicBatchWrapper86_copies856 a h).2.2.2.2.2.2.2.1
  have c27400 := (publicBatchWrapper86_copies856 a h).2.2.2.2.2.2.2.2.1
  have c27401 := (publicBatchWrapper86_copies856 a h).2.2.2.2.2.2.2.2.2.1
  have e_425_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row425 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_425_11
  simp only [← c27399, ← c27400, ← c27401] at e_425_11
  have hr := e_425_11
  linear_combination hr

theorem publicBatchWrapper86_f4759 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 425 51) = a (.wire 13 31) * a (.virt 2285) := by
  have c27402 := (publicBatchWrapper86_copies856 a h).2.2.2.2.2.2.2.2.2.2.1
  have c27403 := (publicBatchWrapper86_copies856 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c27404 := (publicBatchWrapper86_copies856 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_425_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row425 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_425_12
  simp only [← c27402, ← c27403, ← c27404] at e_425_12
  have hr := e_425_12
  linear_combination hr

theorem publicBatchWrapper86_f4760 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 425 55) = a (.wire 13 31) * a (.virt 2286) := by
  have c27405 := (publicBatchWrapper86_copies856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27406 := (publicBatchWrapper86_copies856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27407 := (publicBatchWrapper86_copies856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_425_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row425 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_425_13
  simp only [← c27405, ← c27406, ← c27407] at e_425_13
  have hr := e_425_13
  linear_combination hr

theorem publicBatchWrapper86_f4761 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 425 59) = a (.wire 13 31) * a (.virt 2287) := by
  have c27408 := (publicBatchWrapper86_copies856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27409 := (publicBatchWrapper86_copies856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27410 := (publicBatchWrapper86_copies856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_425_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row425 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_425_14
  simp only [← c27408, ← c27409, ← c27410] at e_425_14
  have hr := e_425_14
  linear_combination hr

theorem publicBatchWrapper86_f4762 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 425 63) = a (.wire 13 31) * a (.virt 2288) := by
  have c27411 := (publicBatchWrapper86_copies856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27412 := (publicBatchWrapper86_copies856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27413 := (publicBatchWrapper86_copies856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_425_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row425 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_425_15
  simp only [← c27411, ← c27412, ← c27413] at e_425_15
  have hr := e_425_15
  linear_combination hr

theorem publicBatchWrapper86_f4763 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 425 67) = a (.wire 13 31) * a (.virt 2289) := by
  have c27414 := (publicBatchWrapper86_copies856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27415 := (publicBatchWrapper86_copies856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27416 := (publicBatchWrapper86_copies856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_425_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row425 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_425_16
  simp only [← c27414, ← c27415, ← c27416] at e_425_16
  have hr := e_425_16
  linear_combination hr

theorem publicBatchWrapper86_f4764 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 425 71) = a (.wire 13 31) * a (.virt 2290) := by
  have c27417 := (publicBatchWrapper86_copies856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27418 := (publicBatchWrapper86_copies856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27419 := (publicBatchWrapper86_copies856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_425_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row425 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_425_17
  simp only [← c27417, ← c27418, ← c27419] at e_425_17
  have hr := e_425_17
  linear_combination hr

theorem publicBatchWrapper86_f4765 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 425 75) = a (.wire 13 31) * a (.virt 2291) := by
  have c27420 := (publicBatchWrapper86_copies856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27421 := (publicBatchWrapper86_copies856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27422 := (publicBatchWrapper86_copies856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_425_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row425 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_425_18
  simp only [← c27420, ← c27421, ← c27422] at e_425_18
  have hr := e_425_18
  linear_combination hr

theorem publicBatchWrapper86_f4766 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 425 79) = a (.wire 13 31) * a (.virt 2292) := by
  have c27423 := (publicBatchWrapper86_copies856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c27424 := (publicBatchWrapper86_copies857 a h).1
  have c27425 := (publicBatchWrapper86_copies857 a h).2.1
  have e_425_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row425 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_425_19
  simp only [← c27423, ← c27424, ← c27425] at e_425_19
  have hr := e_425_19
  linear_combination hr

theorem publicBatchWrapper86_f4767 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 426 3) = a (.wire 13 31) * a (.virt 2293) := by
  have c27426 := (publicBatchWrapper86_copies857 a h).2.2.1
  have c27427 := (publicBatchWrapper86_copies857 a h).2.2.2.1
  have c27428 := (publicBatchWrapper86_copies857 a h).2.2.2.2.1
  have e_426_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row426 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_426_0
  simp only [← c27426, ← c27427, ← c27428] at e_426_0
  have hr := e_426_0
  linear_combination hr

theorem publicBatchWrapper86_f4768 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 426 7) = a (.wire 13 31) * a (.virt 2294) := by
  have c27429 := (publicBatchWrapper86_copies857 a h).2.2.2.2.2.1
  have c27430 := (publicBatchWrapper86_copies857 a h).2.2.2.2.2.2.1
  have c27431 := (publicBatchWrapper86_copies857 a h).2.2.2.2.2.2.2.1
  have e_426_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row426 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_426_1
  simp only [← c27429, ← c27430, ← c27431] at e_426_1
  have hr := e_426_1
  linear_combination hr

theorem publicBatchWrapper86_f4769 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 426 11) = a (.wire 13 31) * a (.virt 2295) := by
  have c27432 := (publicBatchWrapper86_copies857 a h).2.2.2.2.2.2.2.2.1
  have c27433 := (publicBatchWrapper86_copies857 a h).2.2.2.2.2.2.2.2.2.1
  have c27434 := (publicBatchWrapper86_copies857 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_426_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row426 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_426_2
  simp only [← c27432, ← c27433, ← c27434] at e_426_2
  have hr := e_426_2
  linear_combination hr

theorem publicBatchWrapper86_f4770 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 426 15) = a (.wire 13 31) * a (.virt 2296) := by
  have c27435 := (publicBatchWrapper86_copies857 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c27436 := (publicBatchWrapper86_copies857 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27437 := (publicBatchWrapper86_copies857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_426_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row426 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_426_3
  simp only [← c27435, ← c27436, ← c27437] at e_426_3
  have hr := e_426_3
  linear_combination hr

theorem publicBatchWrapper86_f4771 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 426 19) = a (.wire 13 31) * a (.virt 2297) := by
  have c27438 := (publicBatchWrapper86_copies857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27439 := (publicBatchWrapper86_copies857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27440 := (publicBatchWrapper86_copies857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_426_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row426 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_426_4
  simp only [← c27438, ← c27439, ← c27440] at e_426_4
  have hr := e_426_4
  linear_combination hr

theorem publicBatchWrapper86_f4772 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 426 23) = a (.wire 13 31) * a (.virt 2298) := by
  have c27441 := (publicBatchWrapper86_copies857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27442 := (publicBatchWrapper86_copies857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27443 := (publicBatchWrapper86_copies857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_426_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row426 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_426_5
  simp only [← c27441, ← c27442, ← c27443] at e_426_5
  have hr := e_426_5
  linear_combination hr

theorem publicBatchWrapper86_f4773 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 426 27) = a (.wire 13 31) * a (.virt 2299) := by
  have c27444 := (publicBatchWrapper86_copies857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27445 := (publicBatchWrapper86_copies857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27446 := (publicBatchWrapper86_copies857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_426_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row426 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_426_6
  simp only [← c27444, ← c27445, ← c27446] at e_426_6
  have hr := e_426_6
  linear_combination hr

theorem publicBatchWrapper86_f4774 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 426 31) = a (.wire 13 31) * a (.virt 2300) := by
  have c27447 := (publicBatchWrapper86_copies857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27448 := (publicBatchWrapper86_copies857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27449 := (publicBatchWrapper86_copies857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_426_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row426 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_426_7
  simp only [← c27447, ← c27448, ← c27449] at e_426_7
  have hr := e_426_7
  linear_combination hr

theorem publicBatchWrapper86_f4775 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 426 35) = a (.wire 13 31) * a (.virt 2301) := by
  have c27450 := (publicBatchWrapper86_copies857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27451 := (publicBatchWrapper86_copies857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27452 := (publicBatchWrapper86_copies857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_426_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row426 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_426_8
  simp only [← c27450, ← c27451, ← c27452] at e_426_8
  have hr := e_426_8
  linear_combination hr

theorem publicBatchWrapper86_f4776 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 426 39) = a (.wire 13 31) * a (.virt 2302) := by
  have c27453 := (publicBatchWrapper86_copies857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27454 := (publicBatchWrapper86_copies857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27455 := (publicBatchWrapper86_copies857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_426_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row426 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_426_9
  simp only [← c27453, ← c27454, ← c27455] at e_426_9
  have hr := e_426_9
  linear_combination hr

theorem publicBatchWrapper86_f4777 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 426 43) = a (.wire 13 31) * a (.virt 2303) := by
  have c27456 := (publicBatchWrapper86_copies858 a h).1
  have c27457 := (publicBatchWrapper86_copies858 a h).2.1
  have c27458 := (publicBatchWrapper86_copies858 a h).2.2.1
  have e_426_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row426 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_426_10
  simp only [← c27456, ← c27457, ← c27458] at e_426_10
  have hr := e_426_10
  linear_combination hr

theorem publicBatchWrapper86_f4778 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 426 47) = a (.wire 13 31) * a (.virt 2304) := by
  have c27459 := (publicBatchWrapper86_copies858 a h).2.2.2.1
  have c27460 := (publicBatchWrapper86_copies858 a h).2.2.2.2.1
  have c27461 := (publicBatchWrapper86_copies858 a h).2.2.2.2.2.1
  have e_426_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row426 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_426_11
  simp only [← c27459, ← c27460, ← c27461] at e_426_11
  have hr := e_426_11
  linear_combination hr

theorem publicBatchWrapper86_f4779 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 426 51) = a (.wire 13 31) * a (.virt 2305) := by
  have c27462 := (publicBatchWrapper86_copies858 a h).2.2.2.2.2.2.1
  have c27463 := (publicBatchWrapper86_copies858 a h).2.2.2.2.2.2.2.1
  have c27464 := (publicBatchWrapper86_copies858 a h).2.2.2.2.2.2.2.2.1
  have e_426_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row426 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_426_12
  simp only [← c27462, ← c27463, ← c27464] at e_426_12
  have hr := e_426_12
  linear_combination hr

theorem publicBatchWrapper86_f4780 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 426 55) = a (.wire 13 31) * a (.virt 2306) := by
  have c27465 := (publicBatchWrapper86_copies858 a h).2.2.2.2.2.2.2.2.2.1
  have c27466 := (publicBatchWrapper86_copies858 a h).2.2.2.2.2.2.2.2.2.2.1
  have c27467 := (publicBatchWrapper86_copies858 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_426_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row426 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_426_13
  simp only [← c27465, ← c27466, ← c27467] at e_426_13
  have hr := e_426_13
  linear_combination hr

theorem publicBatchWrapper86_f4781 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 426 59) = a (.wire 13 31) * a (.virt 2307) := by
  have c27468 := (publicBatchWrapper86_copies858 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27469 := (publicBatchWrapper86_copies858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27470 := (publicBatchWrapper86_copies858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_426_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row426 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_426_14
  simp only [← c27468, ← c27469, ← c27470] at e_426_14
  have hr := e_426_14
  linear_combination hr

theorem publicBatchWrapper86_f4782 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 426 63) = a (.wire 13 31) * a (.virt 2308) := by
  have c27471 := (publicBatchWrapper86_copies858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27472 := (publicBatchWrapper86_copies858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27473 := (publicBatchWrapper86_copies858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_426_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row426 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_426_15
  simp only [← c27471, ← c27472, ← c27473] at e_426_15
  have hr := e_426_15
  linear_combination hr

theorem publicBatchWrapper86_f4783 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 426 67) = a (.wire 13 31) * a (.virt 2309) := by
  have c27474 := (publicBatchWrapper86_copies858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27475 := (publicBatchWrapper86_copies858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27476 := (publicBatchWrapper86_copies858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_426_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row426 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_426_16
  simp only [← c27474, ← c27475, ← c27476] at e_426_16
  have hr := e_426_16
  linear_combination hr

theorem publicBatchWrapper86_f4784 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 426 71) = a (.wire 13 31) * a (.virt 2310) := by
  have c27477 := (publicBatchWrapper86_copies858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27478 := (publicBatchWrapper86_copies858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27479 := (publicBatchWrapper86_copies858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_426_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row426 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_426_17
  simp only [← c27477, ← c27478, ← c27479] at e_426_17
  have hr := e_426_17
  linear_combination hr

theorem publicBatchWrapper86_f4785 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 426 75) = a (.wire 13 31) * a (.virt 2311) := by
  have c27480 := (publicBatchWrapper86_copies858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27481 := (publicBatchWrapper86_copies858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27482 := (publicBatchWrapper86_copies858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_426_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row426 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_426_18
  simp only [← c27480, ← c27481, ← c27482] at e_426_18
  have hr := e_426_18
  linear_combination hr

theorem publicBatchWrapper86_f4786 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 426 79) = a (.wire 13 31) * a (.virt 2312) := by
  have c27483 := (publicBatchWrapper86_copies858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27484 := (publicBatchWrapper86_copies858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27485 := (publicBatchWrapper86_copies858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_426_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row426 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_426_19
  simp only [← c27483, ← c27484, ← c27485] at e_426_19
  have hr := e_426_19
  linear_combination hr

theorem publicBatchWrapper86_f4787 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 427 3) = a (.wire 13 31) * a (.virt 2313) := by
  have c27486 := (publicBatchWrapper86_copies858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27487 := (publicBatchWrapper86_copies858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c27488 := (publicBatchWrapper86_copies859 a h).1
  have e_427_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row427 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_427_0
  simp only [← c27486, ← c27487, ← c27488] at e_427_0
  have hr := e_427_0
  linear_combination hr

theorem publicBatchWrapper86_f4788 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 427 7) = a (.wire 13 31) * a (.virt 2314) := by
  have c27489 := (publicBatchWrapper86_copies859 a h).2.1
  have c27490 := (publicBatchWrapper86_copies859 a h).2.2.1
  have c27491 := (publicBatchWrapper86_copies859 a h).2.2.2.1
  have e_427_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row427 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_427_1
  simp only [← c27489, ← c27490, ← c27491] at e_427_1
  have hr := e_427_1
  linear_combination hr

theorem publicBatchWrapper86_f4789 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 427 11) = a (.wire 13 31) * a (.virt 2315) := by
  have c27492 := (publicBatchWrapper86_copies859 a h).2.2.2.2.1
  have c27493 := (publicBatchWrapper86_copies859 a h).2.2.2.2.2.1
  have c27494 := (publicBatchWrapper86_copies859 a h).2.2.2.2.2.2.1
  have e_427_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row427 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_427_2
  simp only [← c27492, ← c27493, ← c27494] at e_427_2
  have hr := e_427_2
  linear_combination hr

theorem publicBatchWrapper86_f4790 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 427 15) = a (.wire 13 31) * a (.virt 2316) := by
  have c27495 := (publicBatchWrapper86_copies859 a h).2.2.2.2.2.2.2.1
  have c27496 := (publicBatchWrapper86_copies859 a h).2.2.2.2.2.2.2.2.1
  have c27497 := (publicBatchWrapper86_copies859 a h).2.2.2.2.2.2.2.2.2.1
  have e_427_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row427 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_427_3
  simp only [← c27495, ← c27496, ← c27497] at e_427_3
  have hr := e_427_3
  linear_combination hr

theorem publicBatchWrapper86_f4791 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 427 19) = a (.wire 13 31) * a (.virt 2317) := by
  have c27498 := (publicBatchWrapper86_copies859 a h).2.2.2.2.2.2.2.2.2.2.1
  have c27499 := (publicBatchWrapper86_copies859 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c27500 := (publicBatchWrapper86_copies859 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_427_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row427 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_427_4
  simp only [← c27498, ← c27499, ← c27500] at e_427_4
  have hr := e_427_4
  linear_combination hr

theorem publicBatchWrapper86_f4792 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 427 23) = a (.wire 13 31) * a (.virt 2318) := by
  have c27501 := (publicBatchWrapper86_copies859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27502 := (publicBatchWrapper86_copies859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27503 := (publicBatchWrapper86_copies859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_427_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row427 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_427_5
  simp only [← c27501, ← c27502, ← c27503] at e_427_5
  have hr := e_427_5
  linear_combination hr

theorem publicBatchWrapper86_f4793 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 427 27) = a (.wire 13 31) * a (.virt 2319) := by
  have c27504 := (publicBatchWrapper86_copies859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27505 := (publicBatchWrapper86_copies859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27506 := (publicBatchWrapper86_copies859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_427_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row427 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_427_6
  simp only [← c27504, ← c27505, ← c27506] at e_427_6
  have hr := e_427_6
  linear_combination hr

theorem publicBatchWrapper86_f4794 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 427 31) = a (.wire 13 31) * a (.virt 2320) := by
  have c27507 := (publicBatchWrapper86_copies859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27508 := (publicBatchWrapper86_copies859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27509 := (publicBatchWrapper86_copies859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_427_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row427 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_427_7
  simp only [← c27507, ← c27508, ← c27509] at e_427_7
  have hr := e_427_7
  linear_combination hr

theorem publicBatchWrapper86_f4795 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 427 35) = a (.wire 13 31) * a (.virt 2321) := by
  have c27510 := (publicBatchWrapper86_copies859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27511 := (publicBatchWrapper86_copies859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27512 := (publicBatchWrapper86_copies859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_427_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row427 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_427_8
  simp only [← c27510, ← c27511, ← c27512] at e_427_8
  have hr := e_427_8
  linear_combination hr

theorem publicBatchWrapper86_f4796 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 427 39) = a (.wire 13 31) * a (.virt 2322) := by
  have c27513 := (publicBatchWrapper86_copies859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27514 := (publicBatchWrapper86_copies859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27515 := (publicBatchWrapper86_copies859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_427_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row427 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_427_9
  simp only [← c27513, ← c27514, ← c27515] at e_427_9
  have hr := e_427_9
  linear_combination hr

theorem publicBatchWrapper86_f4797 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 427 43) = a (.wire 13 31) * a (.virt 2323) := by
  have c27516 := (publicBatchWrapper86_copies859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27517 := (publicBatchWrapper86_copies859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27518 := (publicBatchWrapper86_copies859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_427_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row427 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_427_10
  simp only [← c27516, ← c27517, ← c27518] at e_427_10
  have hr := e_427_10
  linear_combination hr

theorem publicBatchWrapper86_f4798 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 427 47) = a (.wire 13 31) * a (.virt 2324) := by
  have c27519 := (publicBatchWrapper86_copies859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c27520 := (publicBatchWrapper86_copies860 a h).1
  have c27521 := (publicBatchWrapper86_copies860 a h).2.1
  have e_427_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row427 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_427_11
  simp only [← c27519, ← c27520, ← c27521] at e_427_11
  have hr := e_427_11
  linear_combination hr

theorem publicBatchWrapper86_f4799 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 427 51) = a (.wire 13 31) * a (.virt 2325) := by
  have c27522 := (publicBatchWrapper86_copies860 a h).2.2.1
  have c27523 := (publicBatchWrapper86_copies860 a h).2.2.2.1
  have c27524 := (publicBatchWrapper86_copies860 a h).2.2.2.2.1
  have e_427_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row427 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_427_12
  simp only [← c27522, ← c27523, ← c27524] at e_427_12
  have hr := e_427_12
  linear_combination hr

theorem publicBatchWrapper86_f4800 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 427 55) = a (.wire 13 31) * a (.virt 2326) := by
  have c27525 := (publicBatchWrapper86_copies860 a h).2.2.2.2.2.1
  have c27526 := (publicBatchWrapper86_copies860 a h).2.2.2.2.2.2.1
  have c27527 := (publicBatchWrapper86_copies860 a h).2.2.2.2.2.2.2.1
  have e_427_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row427 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_427_13
  simp only [← c27525, ← c27526, ← c27527] at e_427_13
  have hr := e_427_13
  linear_combination hr

theorem publicBatchWrapper86_f4801 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 427 59) = a (.wire 13 31) * a (.virt 2327) := by
  have c27528 := (publicBatchWrapper86_copies860 a h).2.2.2.2.2.2.2.2.1
  have c27529 := (publicBatchWrapper86_copies860 a h).2.2.2.2.2.2.2.2.2.1
  have c27530 := (publicBatchWrapper86_copies860 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_427_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row427 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_427_14
  simp only [← c27528, ← c27529, ← c27530] at e_427_14
  have hr := e_427_14
  linear_combination hr

theorem publicBatchWrapper86_f4802 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 427 63) = a (.wire 13 31) * a (.virt 2328) := by
  have c27531 := (publicBatchWrapper86_copies860 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c27532 := (publicBatchWrapper86_copies860 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27533 := (publicBatchWrapper86_copies860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_427_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row427 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_427_15
  simp only [← c27531, ← c27532, ← c27533] at e_427_15
  have hr := e_427_15
  linear_combination hr

theorem publicBatchWrapper86_f4803 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 427 67) = a (.wire 13 31) * a (.virt 2329) := by
  have c27534 := (publicBatchWrapper86_copies860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27535 := (publicBatchWrapper86_copies860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27536 := (publicBatchWrapper86_copies860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_427_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row427 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_427_16
  simp only [← c27534, ← c27535, ← c27536] at e_427_16
  have hr := e_427_16
  linear_combination hr

theorem publicBatchWrapper86_f4804 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 427 71) = a (.wire 13 31) * a (.virt 2330) := by
  have c27537 := (publicBatchWrapper86_copies860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27538 := (publicBatchWrapper86_copies860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27539 := (publicBatchWrapper86_copies860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_427_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row427 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_427_17
  simp only [← c27537, ← c27538, ← c27539] at e_427_17
  have hr := e_427_17
  linear_combination hr

theorem publicBatchWrapper86_f4805 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 427 75) = a (.wire 13 31) * a (.virt 2331) := by
  have c27540 := (publicBatchWrapper86_copies860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27541 := (publicBatchWrapper86_copies860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27542 := (publicBatchWrapper86_copies860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_427_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row427 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_427_18
  simp only [← c27540, ← c27541, ← c27542] at e_427_18
  have hr := e_427_18
  linear_combination hr

theorem publicBatchWrapper86_f4806 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 427 79) = a (.wire 13 31) * a (.virt 2332) := by
  have c27543 := (publicBatchWrapper86_copies860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27544 := (publicBatchWrapper86_copies860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27545 := (publicBatchWrapper86_copies860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_427_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row427 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_427_19
  simp only [← c27543, ← c27544, ← c27545] at e_427_19
  have hr := e_427_19
  linear_combination hr

theorem publicBatchWrapper86_f4807 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 428 3) = a (.wire 13 31) * a (.virt 2333) := by
  have c27546 := (publicBatchWrapper86_copies860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27547 := (publicBatchWrapper86_copies860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27548 := (publicBatchWrapper86_copies860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_428_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row428 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_428_0
  simp only [← c27546, ← c27547, ← c27548] at e_428_0
  have hr := e_428_0
  linear_combination hr

theorem publicBatchWrapper86_f4808 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 428 7) = a (.wire 13 31) * a (.virt 2334) := by
  have c27549 := (publicBatchWrapper86_copies860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27550 := (publicBatchWrapper86_copies860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27551 := (publicBatchWrapper86_copies860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_428_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row428 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_428_1
  simp only [← c27549, ← c27550, ← c27551] at e_428_1
  have hr := e_428_1
  linear_combination hr

theorem publicBatchWrapper86_f4809 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 428 11) = a (.wire 13 31) * a (.virt 2335) := by
  have c27552 := (publicBatchWrapper86_copies861 a h).1
  have c27553 := (publicBatchWrapper86_copies861 a h).2.1
  have c27554 := (publicBatchWrapper86_copies861 a h).2.2.1
  have e_428_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row428 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_428_2
  simp only [← c27552, ← c27553, ← c27554] at e_428_2
  have hr := e_428_2
  linear_combination hr

theorem publicBatchWrapper86_f4810 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 428 15) = a (.wire 13 31) * a (.virt 2336) := by
  have c27555 := (publicBatchWrapper86_copies861 a h).2.2.2.1
  have c27556 := (publicBatchWrapper86_copies861 a h).2.2.2.2.1
  have c27557 := (publicBatchWrapper86_copies861 a h).2.2.2.2.2.1
  have e_428_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row428 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_428_3
  simp only [← c27555, ← c27556, ← c27557] at e_428_3
  have hr := e_428_3
  linear_combination hr

theorem publicBatchWrapper86_f4811 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 428 19) = a (.wire 13 31) * a (.virt 2337) := by
  have c27558 := (publicBatchWrapper86_copies861 a h).2.2.2.2.2.2.1
  have c27559 := (publicBatchWrapper86_copies861 a h).2.2.2.2.2.2.2.1
  have c27560 := (publicBatchWrapper86_copies861 a h).2.2.2.2.2.2.2.2.1
  have e_428_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row428 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_428_4
  simp only [← c27558, ← c27559, ← c27560] at e_428_4
  have hr := e_428_4
  linear_combination hr

theorem publicBatchWrapper86_f4812 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 428 23) = a (.wire 13 31) * a (.virt 2338) := by
  have c27561 := (publicBatchWrapper86_copies861 a h).2.2.2.2.2.2.2.2.2.1
  have c27562 := (publicBatchWrapper86_copies861 a h).2.2.2.2.2.2.2.2.2.2.1
  have c27563 := (publicBatchWrapper86_copies861 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_428_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row428 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_428_5
  simp only [← c27561, ← c27562, ← c27563] at e_428_5
  have hr := e_428_5
  linear_combination hr

theorem publicBatchWrapper86_f4813 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 428 27) = a (.wire 13 31) * a (.virt 2339) := by
  have c27564 := (publicBatchWrapper86_copies861 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27565 := (publicBatchWrapper86_copies861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27566 := (publicBatchWrapper86_copies861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_428_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row428 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_428_6
  simp only [← c27564, ← c27565, ← c27566] at e_428_6
  have hr := e_428_6
  linear_combination hr

theorem publicBatchWrapper86_f4814 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 428 31) = a (.wire 13 31) * a (.virt 2340) := by
  have c27567 := (publicBatchWrapper86_copies861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27568 := (publicBatchWrapper86_copies861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27569 := (publicBatchWrapper86_copies861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_428_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row428 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_428_7
  simp only [← c27567, ← c27568, ← c27569] at e_428_7
  have hr := e_428_7
  linear_combination hr

theorem publicBatchWrapper86_f4815 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 428 35) = a (.wire 13 31) * a (.virt 2341) := by
  have c27570 := (publicBatchWrapper86_copies861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27571 := (publicBatchWrapper86_copies861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27572 := (publicBatchWrapper86_copies861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_428_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row428 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_428_8
  simp only [← c27570, ← c27571, ← c27572] at e_428_8
  have hr := e_428_8
  linear_combination hr

theorem publicBatchWrapper86_f4816 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 428 39) = a (.wire 13 31) * a (.virt 2342) := by
  have c27573 := (publicBatchWrapper86_copies861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27574 := (publicBatchWrapper86_copies861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27575 := (publicBatchWrapper86_copies861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_428_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row428 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_428_9
  simp only [← c27573, ← c27574, ← c27575] at e_428_9
  have hr := e_428_9
  linear_combination hr

theorem publicBatchWrapper86_f4817 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 428 43) = a (.wire 13 31) * a (.virt 2343) := by
  have c27576 := (publicBatchWrapper86_copies861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27577 := (publicBatchWrapper86_copies861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27578 := (publicBatchWrapper86_copies861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_428_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row428 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_428_10
  simp only [← c27576, ← c27577, ← c27578] at e_428_10
  have hr := e_428_10
  linear_combination hr

theorem publicBatchWrapper86_f4818 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 428 47) = a (.wire 13 31) * a (.virt 2344) := by
  have c27579 := (publicBatchWrapper86_copies861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27580 := (publicBatchWrapper86_copies861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27581 := (publicBatchWrapper86_copies861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_428_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row428 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_428_11
  simp only [← c27579, ← c27580, ← c27581] at e_428_11
  have hr := e_428_11
  linear_combination hr

theorem publicBatchWrapper86_f4819 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 428 51) = a (.wire 13 31) * a (.virt 2345) := by
  have c27582 := (publicBatchWrapper86_copies861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27583 := (publicBatchWrapper86_copies861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c27584 := (publicBatchWrapper86_copies862 a h).1
  have e_428_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row428 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_428_12
  simp only [← c27582, ← c27583, ← c27584] at e_428_12
  have hr := e_428_12
  linear_combination hr

theorem publicBatchWrapper86_f4820 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 428 55) = a (.wire 13 31) * a (.virt 2346) := by
  have c27585 := (publicBatchWrapper86_copies862 a h).2.1
  have c27586 := (publicBatchWrapper86_copies862 a h).2.2.1
  have c27587 := (publicBatchWrapper86_copies862 a h).2.2.2.1
  have e_428_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row428 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_428_13
  simp only [← c27585, ← c27586, ← c27587] at e_428_13
  have hr := e_428_13
  linear_combination hr

theorem publicBatchWrapper86_f4821 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 428 59) = a (.wire 13 31) * a (.virt 2347) := by
  have c27588 := (publicBatchWrapper86_copies862 a h).2.2.2.2.1
  have c27589 := (publicBatchWrapper86_copies862 a h).2.2.2.2.2.1
  have c27590 := (publicBatchWrapper86_copies862 a h).2.2.2.2.2.2.1
  have e_428_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row428 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_428_14
  simp only [← c27588, ← c27589, ← c27590] at e_428_14
  have hr := e_428_14
  linear_combination hr

theorem publicBatchWrapper86_f4822 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 428 63) = a (.wire 13 31) * a (.virt 2348) := by
  have c27591 := (publicBatchWrapper86_copies862 a h).2.2.2.2.2.2.2.1
  have c27592 := (publicBatchWrapper86_copies862 a h).2.2.2.2.2.2.2.2.1
  have c27593 := (publicBatchWrapper86_copies862 a h).2.2.2.2.2.2.2.2.2.1
  have e_428_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row428 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_428_15
  simp only [← c27591, ← c27592, ← c27593] at e_428_15
  have hr := e_428_15
  linear_combination hr

theorem publicBatchWrapper86_f4823 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 428 67) = a (.wire 13 31) * a (.virt 2349) := by
  have c27594 := (publicBatchWrapper86_copies862 a h).2.2.2.2.2.2.2.2.2.2.1
  have c27595 := (publicBatchWrapper86_copies862 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c27596 := (publicBatchWrapper86_copies862 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_428_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row428 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_428_16
  simp only [← c27594, ← c27595, ← c27596] at e_428_16
  have hr := e_428_16
  linear_combination hr

theorem publicBatchWrapper86_f4824 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 428 71) = a (.wire 13 31) * a (.virt 2350) := by
  have c27597 := (publicBatchWrapper86_copies862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27598 := (publicBatchWrapper86_copies862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27599 := (publicBatchWrapper86_copies862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_428_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row428 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_428_17
  simp only [← c27597, ← c27598, ← c27599] at e_428_17
  have hr := e_428_17
  linear_combination hr

theorem publicBatchWrapper86_f4825 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 428 75) = a (.wire 13 31) * a (.virt 2351) := by
  have c27600 := (publicBatchWrapper86_copies862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27601 := (publicBatchWrapper86_copies862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c27602 := (publicBatchWrapper86_copies862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_428_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row428 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_428_18
  simp only [← c27600, ← c27601, ← c27602] at e_428_18
  have hr := e_428_18
  linear_combination hr

end Plonky2Spec.Generated
