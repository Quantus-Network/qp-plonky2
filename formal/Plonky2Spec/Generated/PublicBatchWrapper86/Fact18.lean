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

theorem publicBatchWrapper86_f16826 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1028 79) = a (.wire 7 19) * a (.virt 984) := by
  have c63603 := (publicBatchWrapper86_copies1987 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63604 := (publicBatchWrapper86_copies1987 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63605 := (publicBatchWrapper86_copies1987 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1028_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1028 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1028_19
  simp only [← c63603, ← c63604, ← c63605] at e_1028_19
  have hr := e_1028_19
  linear_combination hr

theorem publicBatchWrapper86_f16827 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1029 3) = a (.wire 7 19) * a (.virt 985) := by
  have c63606 := (publicBatchWrapper86_copies1987 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63607 := (publicBatchWrapper86_copies1987 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63608 := (publicBatchWrapper86_copies1987 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1029_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1029 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1029_0
  simp only [← c63606, ← c63607, ← c63608] at e_1029_0
  have hr := e_1029_0
  linear_combination hr

theorem publicBatchWrapper86_f16828 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1029 7) = a (.wire 7 19) * a (.virt 986) := by
  have c63609 := (publicBatchWrapper86_copies1987 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63610 := (publicBatchWrapper86_copies1987 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63611 := (publicBatchWrapper86_copies1987 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1029_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1029 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1029_1
  simp only [← c63609, ← c63610, ← c63611] at e_1029_1
  have hr := e_1029_1
  linear_combination hr

theorem publicBatchWrapper86_f16829 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1029 11) = a (.wire 7 19) * a (.virt 987) := by
  have c63612 := (publicBatchWrapper86_copies1987 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63613 := (publicBatchWrapper86_copies1987 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63614 := (publicBatchWrapper86_copies1987 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1029_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1029 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1029_2
  simp only [← c63612, ← c63613, ← c63614] at e_1029_2
  have hr := e_1029_2
  linear_combination hr

theorem publicBatchWrapper86_f16830 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1029 15) = a (.wire 7 19) * a (.virt 988) := by
  have c63615 := (publicBatchWrapper86_copies1987 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c63616 := (publicBatchWrapper86_copies1988 a h).1
  have c63617 := (publicBatchWrapper86_copies1988 a h).2.1
  have e_1029_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1029 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1029_3
  simp only [← c63615, ← c63616, ← c63617] at e_1029_3
  have hr := e_1029_3
  linear_combination hr

theorem publicBatchWrapper86_f16831 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1029 19) = a (.wire 7 19) * a (.virt 989) := by
  have c63618 := (publicBatchWrapper86_copies1988 a h).2.2.1
  have c63619 := (publicBatchWrapper86_copies1988 a h).2.2.2.1
  have c63620 := (publicBatchWrapper86_copies1988 a h).2.2.2.2.1
  have e_1029_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1029 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1029_4
  simp only [← c63618, ← c63619, ← c63620] at e_1029_4
  have hr := e_1029_4
  linear_combination hr

theorem publicBatchWrapper86_f16832 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1029 23) = a (.wire 7 19) * a (.virt 990) := by
  have c63621 := (publicBatchWrapper86_copies1988 a h).2.2.2.2.2.1
  have c63622 := (publicBatchWrapper86_copies1988 a h).2.2.2.2.2.2.1
  have c63623 := (publicBatchWrapper86_copies1988 a h).2.2.2.2.2.2.2.1
  have e_1029_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1029 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1029_5
  simp only [← c63621, ← c63622, ← c63623] at e_1029_5
  have hr := e_1029_5
  linear_combination hr

theorem publicBatchWrapper86_f16833 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1029 27) = a (.wire 7 19) * a (.virt 991) := by
  have c63624 := (publicBatchWrapper86_copies1988 a h).2.2.2.2.2.2.2.2.1
  have c63625 := (publicBatchWrapper86_copies1988 a h).2.2.2.2.2.2.2.2.2.1
  have c63626 := (publicBatchWrapper86_copies1988 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1029_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1029 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1029_6
  simp only [← c63624, ← c63625, ← c63626] at e_1029_6
  have hr := e_1029_6
  linear_combination hr

theorem publicBatchWrapper86_f16834 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1029 31) = a (.wire 7 19) * a (.virt 992) := by
  have c63627 := (publicBatchWrapper86_copies1988 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c63628 := (publicBatchWrapper86_copies1988 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63629 := (publicBatchWrapper86_copies1988 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1029_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1029 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1029_7
  simp only [← c63627, ← c63628, ← c63629] at e_1029_7
  have hr := e_1029_7
  linear_combination hr

theorem publicBatchWrapper86_f16835 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1029 35) = a (.wire 7 19) * a (.virt 993) := by
  have c63630 := (publicBatchWrapper86_copies1988 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63631 := (publicBatchWrapper86_copies1988 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63632 := (publicBatchWrapper86_copies1988 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1029_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1029 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1029_8
  simp only [← c63630, ← c63631, ← c63632] at e_1029_8
  have hr := e_1029_8
  linear_combination hr

theorem publicBatchWrapper86_f16836 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1029 39) = a (.wire 7 19) * a (.virt 994) := by
  have c63633 := (publicBatchWrapper86_copies1988 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63634 := (publicBatchWrapper86_copies1988 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63635 := (publicBatchWrapper86_copies1988 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1029_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1029 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1029_9
  simp only [← c63633, ← c63634, ← c63635] at e_1029_9
  have hr := e_1029_9
  linear_combination hr

theorem publicBatchWrapper86_f16837 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1029 43) = a (.wire 7 19) * a (.virt 995) := by
  have c63636 := (publicBatchWrapper86_copies1988 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63637 := (publicBatchWrapper86_copies1988 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63638 := (publicBatchWrapper86_copies1988 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1029_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1029 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1029_10
  simp only [← c63636, ← c63637, ← c63638] at e_1029_10
  have hr := e_1029_10
  linear_combination hr

theorem publicBatchWrapper86_f16838 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1029 47) = a (.wire 7 19) * a (.virt 996) := by
  have c63639 := (publicBatchWrapper86_copies1988 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63640 := (publicBatchWrapper86_copies1988 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63641 := (publicBatchWrapper86_copies1988 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1029_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1029 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1029_11
  simp only [← c63639, ← c63640, ← c63641] at e_1029_11
  have hr := e_1029_11
  linear_combination hr

theorem publicBatchWrapper86_f16839 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1029 51) = a (.wire 7 19) * a (.virt 997) := by
  have c63642 := (publicBatchWrapper86_copies1988 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63643 := (publicBatchWrapper86_copies1988 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63644 := (publicBatchWrapper86_copies1988 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1029_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1029 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1029_12
  simp only [← c63642, ← c63643, ← c63644] at e_1029_12
  have hr := e_1029_12
  linear_combination hr

theorem publicBatchWrapper86_f16840 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1029 55) = a (.wire 7 19) * a (.virt 998) := by
  have c63645 := (publicBatchWrapper86_copies1988 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63646 := (publicBatchWrapper86_copies1988 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63647 := (publicBatchWrapper86_copies1988 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1029_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1029 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1029_13
  simp only [← c63645, ← c63646, ← c63647] at e_1029_13
  have hr := e_1029_13
  linear_combination hr

theorem publicBatchWrapper86_f16841 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1029 59) = a (.wire 7 19) * a (.virt 999) := by
  have c63648 := (publicBatchWrapper86_copies1989 a h).1
  have c63649 := (publicBatchWrapper86_copies1989 a h).2.1
  have c63650 := (publicBatchWrapper86_copies1989 a h).2.2.1
  have e_1029_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1029 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1029_14
  simp only [← c63648, ← c63649, ← c63650] at e_1029_14
  have hr := e_1029_14
  linear_combination hr

theorem publicBatchWrapper86_f16842 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1029 63) = a (.wire 7 19) * a (.virt 1000) := by
  have c63651 := (publicBatchWrapper86_copies1989 a h).2.2.2.1
  have c63652 := (publicBatchWrapper86_copies1989 a h).2.2.2.2.1
  have c63653 := (publicBatchWrapper86_copies1989 a h).2.2.2.2.2.1
  have e_1029_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1029 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1029_15
  simp only [← c63651, ← c63652, ← c63653] at e_1029_15
  have hr := e_1029_15
  linear_combination hr

theorem publicBatchWrapper86_f16843 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1029 67) = a (.wire 7 19) * a (.virt 1001) := by
  have c63654 := (publicBatchWrapper86_copies1989 a h).2.2.2.2.2.2.1
  have c63655 := (publicBatchWrapper86_copies1989 a h).2.2.2.2.2.2.2.1
  have c63656 := (publicBatchWrapper86_copies1989 a h).2.2.2.2.2.2.2.2.1
  have e_1029_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1029 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1029_16
  simp only [← c63654, ← c63655, ← c63656] at e_1029_16
  have hr := e_1029_16
  linear_combination hr

theorem publicBatchWrapper86_f16844 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1029 71) = a (.wire 7 55) * a (.virt 1170) := by
  have c63657 := (publicBatchWrapper86_copies1989 a h).2.2.2.2.2.2.2.2.2.1
  have c63658 := (publicBatchWrapper86_copies1989 a h).2.2.2.2.2.2.2.2.2.2.1
  have c63659 := (publicBatchWrapper86_copies1989 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1029_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1029 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1029_17
  simp only [← c63657, ← c63658, ← c63659] at e_1029_17
  have hr := e_1029_17
  linear_combination hr

theorem publicBatchWrapper86_f16845 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1029 75) = a (.wire 7 55) * a (.virt 1171) := by
  have c63660 := (publicBatchWrapper86_copies1989 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63661 := (publicBatchWrapper86_copies1989 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63662 := (publicBatchWrapper86_copies1989 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1029_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1029 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1029_18
  simp only [← c63660, ← c63661, ← c63662] at e_1029_18
  have hr := e_1029_18
  linear_combination hr

theorem publicBatchWrapper86_f16846 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1029 79) = a (.wire 7 55) * a (.virt 1172) := by
  have c63663 := (publicBatchWrapper86_copies1989 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63664 := (publicBatchWrapper86_copies1989 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63665 := (publicBatchWrapper86_copies1989 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1029_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1029 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1029_19
  simp only [← c63663, ← c63664, ← c63665] at e_1029_19
  have hr := e_1029_19
  linear_combination hr

theorem publicBatchWrapper86_f16847 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1030 3) = a (.wire 7 55) * a (.virt 1173) := by
  have c63666 := (publicBatchWrapper86_copies1989 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63667 := (publicBatchWrapper86_copies1989 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63668 := (publicBatchWrapper86_copies1989 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1030_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1030 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1030_0
  simp only [← c63666, ← c63667, ← c63668] at e_1030_0
  have hr := e_1030_0
  linear_combination hr

theorem publicBatchWrapper86_f16848 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1030 7) = a (.wire 7 55) * a (.virt 1174) := by
  have c63669 := (publicBatchWrapper86_copies1989 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63670 := (publicBatchWrapper86_copies1989 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63671 := (publicBatchWrapper86_copies1989 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1030_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1030 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1030_1
  simp only [← c63669, ← c63670, ← c63671] at e_1030_1
  have hr := e_1030_1
  linear_combination hr

theorem publicBatchWrapper86_f16849 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1030 11) = a (.wire 7 55) * a (.virt 1175) := by
  have c63672 := (publicBatchWrapper86_copies1989 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63673 := (publicBatchWrapper86_copies1989 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63674 := (publicBatchWrapper86_copies1989 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1030_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1030 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1030_2
  simp only [← c63672, ← c63673, ← c63674] at e_1030_2
  have hr := e_1030_2
  linear_combination hr

theorem publicBatchWrapper86_f16850 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1030 15) = a (.wire 7 55) * a (.virt 1176) := by
  have c63675 := (publicBatchWrapper86_copies1989 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63676 := (publicBatchWrapper86_copies1989 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63677 := (publicBatchWrapper86_copies1989 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1030_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1030 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1030_3
  simp only [← c63675, ← c63676, ← c63677] at e_1030_3
  have hr := e_1030_3
  linear_combination hr

theorem publicBatchWrapper86_f16851 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1030 19) = a (.wire 7 55) * a (.virt 1177) := by
  have c63678 := (publicBatchWrapper86_copies1989 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63679 := (publicBatchWrapper86_copies1989 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c63680 := (publicBatchWrapper86_copies1990 a h).1
  have e_1030_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1030 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1030_4
  simp only [← c63678, ← c63679, ← c63680] at e_1030_4
  have hr := e_1030_4
  linear_combination hr

theorem publicBatchWrapper86_f16852 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1030 23) = a (.wire 7 55) * a (.virt 1178) := by
  have c63681 := (publicBatchWrapper86_copies1990 a h).2.1
  have c63682 := (publicBatchWrapper86_copies1990 a h).2.2.1
  have c63683 := (publicBatchWrapper86_copies1990 a h).2.2.2.1
  have e_1030_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1030 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1030_5
  simp only [← c63681, ← c63682, ← c63683] at e_1030_5
  have hr := e_1030_5
  linear_combination hr

theorem publicBatchWrapper86_f16853 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1030 27) = a (.wire 7 55) * a (.virt 1179) := by
  have c63684 := (publicBatchWrapper86_copies1990 a h).2.2.2.2.1
  have c63685 := (publicBatchWrapper86_copies1990 a h).2.2.2.2.2.1
  have c63686 := (publicBatchWrapper86_copies1990 a h).2.2.2.2.2.2.1
  have e_1030_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1030 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1030_6
  simp only [← c63684, ← c63685, ← c63686] at e_1030_6
  have hr := e_1030_6
  linear_combination hr

theorem publicBatchWrapper86_f16854 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1030 31) = a (.wire 7 55) * a (.virt 1180) := by
  have c63687 := (publicBatchWrapper86_copies1990 a h).2.2.2.2.2.2.2.1
  have c63688 := (publicBatchWrapper86_copies1990 a h).2.2.2.2.2.2.2.2.1
  have c63689 := (publicBatchWrapper86_copies1990 a h).2.2.2.2.2.2.2.2.2.1
  have e_1030_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1030 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1030_7
  simp only [← c63687, ← c63688, ← c63689] at e_1030_7
  have hr := e_1030_7
  linear_combination hr

theorem publicBatchWrapper86_f16855 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1030 35) = a (.wire 7 55) * a (.virt 1181) := by
  have c63690 := (publicBatchWrapper86_copies1990 a h).2.2.2.2.2.2.2.2.2.2.1
  have c63691 := (publicBatchWrapper86_copies1990 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c63692 := (publicBatchWrapper86_copies1990 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1030_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1030 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1030_8
  simp only [← c63690, ← c63691, ← c63692] at e_1030_8
  have hr := e_1030_8
  linear_combination hr

theorem publicBatchWrapper86_f16856 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1030 39) = a (.wire 7 55) * a (.virt 1182) := by
  have c63693 := (publicBatchWrapper86_copies1990 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63694 := (publicBatchWrapper86_copies1990 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63695 := (publicBatchWrapper86_copies1990 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1030_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1030 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1030_9
  simp only [← c63693, ← c63694, ← c63695] at e_1030_9
  have hr := e_1030_9
  linear_combination hr

theorem publicBatchWrapper86_f16857 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1030 43) = a (.wire 7 55) * a (.virt 1183) := by
  have c63696 := (publicBatchWrapper86_copies1990 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63697 := (publicBatchWrapper86_copies1990 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63698 := (publicBatchWrapper86_copies1990 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1030_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1030 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1030_10
  simp only [← c63696, ← c63697, ← c63698] at e_1030_10
  have hr := e_1030_10
  linear_combination hr

theorem publicBatchWrapper86_f16858 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1030 47) = a (.wire 7 55) * a (.virt 1184) := by
  have c63699 := (publicBatchWrapper86_copies1990 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63700 := (publicBatchWrapper86_copies1990 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63701 := (publicBatchWrapper86_copies1990 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1030_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1030 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1030_11
  simp only [← c63699, ← c63700, ← c63701] at e_1030_11
  have hr := e_1030_11
  linear_combination hr

theorem publicBatchWrapper86_f16859 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1030 51) = a (.wire 7 55) * a (.virt 1185) := by
  have c63702 := (publicBatchWrapper86_copies1990 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63703 := (publicBatchWrapper86_copies1990 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63704 := (publicBatchWrapper86_copies1990 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1030_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1030 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1030_12
  simp only [← c63702, ← c63703, ← c63704] at e_1030_12
  have hr := e_1030_12
  linear_combination hr

theorem publicBatchWrapper86_f16860 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1030 55) = a (.wire 7 55) * a (.virt 1186) := by
  have c63705 := (publicBatchWrapper86_copies1990 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63706 := (publicBatchWrapper86_copies1990 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63707 := (publicBatchWrapper86_copies1990 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1030_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1030 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1030_13
  simp only [← c63705, ← c63706, ← c63707] at e_1030_13
  have hr := e_1030_13
  linear_combination hr

theorem publicBatchWrapper86_f16861 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1030 59) = a (.wire 7 55) * a (.virt 1187) := by
  have c63708 := (publicBatchWrapper86_copies1990 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63709 := (publicBatchWrapper86_copies1990 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63710 := (publicBatchWrapper86_copies1990 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1030_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1030 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1030_14
  simp only [← c63708, ← c63709, ← c63710] at e_1030_14
  have hr := e_1030_14
  linear_combination hr

theorem publicBatchWrapper86_f16862 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1030 63) = a (.wire 7 55) * a (.virt 1188) := by
  have c63711 := (publicBatchWrapper86_copies1990 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c63712 := (publicBatchWrapper86_copies1991 a h).1
  have c63713 := (publicBatchWrapper86_copies1991 a h).2.1
  have e_1030_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1030 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1030_15
  simp only [← c63711, ← c63712, ← c63713] at e_1030_15
  have hr := e_1030_15
  linear_combination hr

theorem publicBatchWrapper86_f16863 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1030 67) = a (.wire 7 55) * a (.virt 1189) := by
  have c63714 := (publicBatchWrapper86_copies1991 a h).2.2.1
  have c63715 := (publicBatchWrapper86_copies1991 a h).2.2.2.1
  have c63716 := (publicBatchWrapper86_copies1991 a h).2.2.2.2.1
  have e_1030_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1030 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1030_16
  simp only [← c63714, ← c63715, ← c63716] at e_1030_16
  have hr := e_1030_16
  linear_combination hr

theorem publicBatchWrapper86_f16864 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1030 71) = a (.wire 7 55) * a (.virt 1190) := by
  have c63717 := (publicBatchWrapper86_copies1991 a h).2.2.2.2.2.1
  have c63718 := (publicBatchWrapper86_copies1991 a h).2.2.2.2.2.2.1
  have c63719 := (publicBatchWrapper86_copies1991 a h).2.2.2.2.2.2.2.1
  have e_1030_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1030 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1030_17
  simp only [← c63717, ← c63718, ← c63719] at e_1030_17
  have hr := e_1030_17
  linear_combination hr

theorem publicBatchWrapper86_f16865 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1030 75) = a (.wire 7 55) * a (.virt 1191) := by
  have c63720 := (publicBatchWrapper86_copies1991 a h).2.2.2.2.2.2.2.2.1
  have c63721 := (publicBatchWrapper86_copies1991 a h).2.2.2.2.2.2.2.2.2.1
  have c63722 := (publicBatchWrapper86_copies1991 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1030_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1030 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1030_18
  simp only [← c63720, ← c63721, ← c63722] at e_1030_18
  have hr := e_1030_18
  linear_combination hr

theorem publicBatchWrapper86_f16866 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1030 79) = a (.wire 7 55) * a (.virt 1192) := by
  have c63723 := (publicBatchWrapper86_copies1991 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c63724 := (publicBatchWrapper86_copies1991 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63725 := (publicBatchWrapper86_copies1991 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1030_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1030 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1030_19
  simp only [← c63723, ← c63724, ← c63725] at e_1030_19
  have hr := e_1030_19
  linear_combination hr

theorem publicBatchWrapper86_f16867 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1031 3) = a (.wire 7 55) * a (.virt 1193) := by
  have c63726 := (publicBatchWrapper86_copies1991 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63727 := (publicBatchWrapper86_copies1991 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63728 := (publicBatchWrapper86_copies1991 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1031_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1031 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1031_0
  simp only [← c63726, ← c63727, ← c63728] at e_1031_0
  have hr := e_1031_0
  linear_combination hr

theorem publicBatchWrapper86_f16868 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1031 7) = a (.wire 7 55) * a (.virt 1194) := by
  have c63729 := (publicBatchWrapper86_copies1991 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63730 := (publicBatchWrapper86_copies1991 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63731 := (publicBatchWrapper86_copies1991 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1031_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1031 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1031_1
  simp only [← c63729, ← c63730, ← c63731] at e_1031_1
  have hr := e_1031_1
  linear_combination hr

theorem publicBatchWrapper86_f16869 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1031 11) = a (.wire 7 55) * a (.virt 1195) := by
  have c63732 := (publicBatchWrapper86_copies1991 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63733 := (publicBatchWrapper86_copies1991 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63734 := (publicBatchWrapper86_copies1991 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1031_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1031 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1031_2
  simp only [← c63732, ← c63733, ← c63734] at e_1031_2
  have hr := e_1031_2
  linear_combination hr

theorem publicBatchWrapper86_f16870 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1031 15) = a (.wire 7 55) * a (.virt 1196) := by
  have c63735 := (publicBatchWrapper86_copies1991 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63736 := (publicBatchWrapper86_copies1991 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63737 := (publicBatchWrapper86_copies1991 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1031_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1031 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1031_3
  simp only [← c63735, ← c63736, ← c63737] at e_1031_3
  have hr := e_1031_3
  linear_combination hr

theorem publicBatchWrapper86_f16871 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1031 19) = a (.wire 7 55) * a (.virt 1197) := by
  have c63738 := (publicBatchWrapper86_copies1991 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63739 := (publicBatchWrapper86_copies1991 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63740 := (publicBatchWrapper86_copies1991 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1031_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1031 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1031_4
  simp only [← c63738, ← c63739, ← c63740] at e_1031_4
  have hr := e_1031_4
  linear_combination hr

theorem publicBatchWrapper86_f16872 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1031 23) = a (.wire 7 55) * a (.virt 1198) := by
  have c63741 := (publicBatchWrapper86_copies1991 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63742 := (publicBatchWrapper86_copies1991 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63743 := (publicBatchWrapper86_copies1991 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1031_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1031 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1031_5
  simp only [← c63741, ← c63742, ← c63743] at e_1031_5
  have hr := e_1031_5
  linear_combination hr

theorem publicBatchWrapper86_f16873 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1031 27) = a (.wire 7 55) * a (.virt 1199) := by
  have c63744 := (publicBatchWrapper86_copies1992 a h).1
  have c63745 := (publicBatchWrapper86_copies1992 a h).2.1
  have c63746 := (publicBatchWrapper86_copies1992 a h).2.2.1
  have e_1031_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1031 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1031_6
  simp only [← c63744, ← c63745, ← c63746] at e_1031_6
  have hr := e_1031_6
  linear_combination hr

theorem publicBatchWrapper86_f16874 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1031 31) = a (.wire 7 55) * a (.virt 1200) := by
  have c63747 := (publicBatchWrapper86_copies1992 a h).2.2.2.1
  have c63748 := (publicBatchWrapper86_copies1992 a h).2.2.2.2.1
  have c63749 := (publicBatchWrapper86_copies1992 a h).2.2.2.2.2.1
  have e_1031_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1031 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1031_7
  simp only [← c63747, ← c63748, ← c63749] at e_1031_7
  have hr := e_1031_7
  linear_combination hr

theorem publicBatchWrapper86_f16875 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1031 35) = a (.wire 7 55) * a (.virt 1201) := by
  have c63750 := (publicBatchWrapper86_copies1992 a h).2.2.2.2.2.2.1
  have c63751 := (publicBatchWrapper86_copies1992 a h).2.2.2.2.2.2.2.1
  have c63752 := (publicBatchWrapper86_copies1992 a h).2.2.2.2.2.2.2.2.1
  have e_1031_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1031 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1031_8
  simp only [← c63750, ← c63751, ← c63752] at e_1031_8
  have hr := e_1031_8
  linear_combination hr

theorem publicBatchWrapper86_f16876 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1031 39) = a (.wire 9 11) * a (.virt 1370) := by
  have c63753 := (publicBatchWrapper86_copies1992 a h).2.2.2.2.2.2.2.2.2.1
  have c63754 := (publicBatchWrapper86_copies1992 a h).2.2.2.2.2.2.2.2.2.2.1
  have c63755 := (publicBatchWrapper86_copies1992 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1031_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1031 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1031_9
  simp only [← c63753, ← c63754, ← c63755] at e_1031_9
  have hr := e_1031_9
  linear_combination hr

theorem publicBatchWrapper86_f16877 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1031 43) = a (.wire 9 11) * a (.virt 1371) := by
  have c63756 := (publicBatchWrapper86_copies1992 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63757 := (publicBatchWrapper86_copies1992 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63758 := (publicBatchWrapper86_copies1992 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1031_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1031 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1031_10
  simp only [← c63756, ← c63757, ← c63758] at e_1031_10
  have hr := e_1031_10
  linear_combination hr

theorem publicBatchWrapper86_f16878 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1031 47) = a (.wire 9 11) * a (.virt 1372) := by
  have c63759 := (publicBatchWrapper86_copies1992 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63760 := (publicBatchWrapper86_copies1992 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63761 := (publicBatchWrapper86_copies1992 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1031_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1031 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1031_11
  simp only [← c63759, ← c63760, ← c63761] at e_1031_11
  have hr := e_1031_11
  linear_combination hr

theorem publicBatchWrapper86_f16879 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1031 51) = a (.wire 9 11) * a (.virt 1373) := by
  have c63762 := (publicBatchWrapper86_copies1992 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63763 := (publicBatchWrapper86_copies1992 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63764 := (publicBatchWrapper86_copies1992 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1031_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1031 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1031_12
  simp only [← c63762, ← c63763, ← c63764] at e_1031_12
  have hr := e_1031_12
  linear_combination hr

theorem publicBatchWrapper86_f16880 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1031 55) = a (.wire 9 11) * a (.virt 1374) := by
  have c63765 := (publicBatchWrapper86_copies1992 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63766 := (publicBatchWrapper86_copies1992 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63767 := (publicBatchWrapper86_copies1992 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1031_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1031 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1031_13
  simp only [← c63765, ← c63766, ← c63767] at e_1031_13
  have hr := e_1031_13
  linear_combination hr

theorem publicBatchWrapper86_f16881 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1031 59) = a (.wire 9 11) * a (.virt 1375) := by
  have c63768 := (publicBatchWrapper86_copies1992 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63769 := (publicBatchWrapper86_copies1992 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63770 := (publicBatchWrapper86_copies1992 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1031_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1031 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1031_14
  simp only [← c63768, ← c63769, ← c63770] at e_1031_14
  have hr := e_1031_14
  linear_combination hr

theorem publicBatchWrapper86_f16882 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1031 63) = a (.wire 9 11) * a (.virt 1376) := by
  have c63771 := (publicBatchWrapper86_copies1992 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63772 := (publicBatchWrapper86_copies1992 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63773 := (publicBatchWrapper86_copies1992 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1031_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1031 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1031_15
  simp only [← c63771, ← c63772, ← c63773] at e_1031_15
  have hr := e_1031_15
  linear_combination hr

theorem publicBatchWrapper86_f16883 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1031 67) = a (.wire 9 11) * a (.virt 1377) := by
  have c63774 := (publicBatchWrapper86_copies1992 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63775 := (publicBatchWrapper86_copies1992 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c63776 := (publicBatchWrapper86_copies1993 a h).1
  have e_1031_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1031 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1031_16
  simp only [← c63774, ← c63775, ← c63776] at e_1031_16
  have hr := e_1031_16
  linear_combination hr

theorem publicBatchWrapper86_f16884 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1031 71) = a (.wire 9 11) * a (.virt 1378) := by
  have c63777 := (publicBatchWrapper86_copies1993 a h).2.1
  have c63778 := (publicBatchWrapper86_copies1993 a h).2.2.1
  have c63779 := (publicBatchWrapper86_copies1993 a h).2.2.2.1
  have e_1031_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1031 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1031_17
  simp only [← c63777, ← c63778, ← c63779] at e_1031_17
  have hr := e_1031_17
  linear_combination hr

theorem publicBatchWrapper86_f16885 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1031 75) = a (.wire 9 11) * a (.virt 1379) := by
  have c63780 := (publicBatchWrapper86_copies1993 a h).2.2.2.2.1
  have c63781 := (publicBatchWrapper86_copies1993 a h).2.2.2.2.2.1
  have c63782 := (publicBatchWrapper86_copies1993 a h).2.2.2.2.2.2.1
  have e_1031_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1031 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1031_18
  simp only [← c63780, ← c63781, ← c63782] at e_1031_18
  have hr := e_1031_18
  linear_combination hr

theorem publicBatchWrapper86_f16886 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1031 79) = a (.wire 9 11) * a (.virt 1380) := by
  have c63783 := (publicBatchWrapper86_copies1993 a h).2.2.2.2.2.2.2.1
  have c63784 := (publicBatchWrapper86_copies1993 a h).2.2.2.2.2.2.2.2.1
  have c63785 := (publicBatchWrapper86_copies1993 a h).2.2.2.2.2.2.2.2.2.1
  have e_1031_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1031 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1031_19
  simp only [← c63783, ← c63784, ← c63785] at e_1031_19
  have hr := e_1031_19
  linear_combination hr

theorem publicBatchWrapper86_f16887 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1032 3) = a (.wire 9 11) * a (.virt 1381) := by
  have c63786 := (publicBatchWrapper86_copies1993 a h).2.2.2.2.2.2.2.2.2.2.1
  have c63787 := (publicBatchWrapper86_copies1993 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c63788 := (publicBatchWrapper86_copies1993 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1032_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1032 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1032_0
  simp only [← c63786, ← c63787, ← c63788] at e_1032_0
  have hr := e_1032_0
  linear_combination hr

theorem publicBatchWrapper86_f16888 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1032 7) = a (.wire 9 11) * a (.virt 1382) := by
  have c63789 := (publicBatchWrapper86_copies1993 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63790 := (publicBatchWrapper86_copies1993 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63791 := (publicBatchWrapper86_copies1993 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1032_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1032 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1032_1
  simp only [← c63789, ← c63790, ← c63791] at e_1032_1
  have hr := e_1032_1
  linear_combination hr

theorem publicBatchWrapper86_f16889 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1032 11) = a (.wire 9 11) * a (.virt 1383) := by
  have c63792 := (publicBatchWrapper86_copies1993 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63793 := (publicBatchWrapper86_copies1993 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63794 := (publicBatchWrapper86_copies1993 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1032_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1032 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1032_2
  simp only [← c63792, ← c63793, ← c63794] at e_1032_2
  have hr := e_1032_2
  linear_combination hr

theorem publicBatchWrapper86_f16890 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1032 15) = a (.wire 9 11) * a (.virt 1384) := by
  have c63795 := (publicBatchWrapper86_copies1993 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63796 := (publicBatchWrapper86_copies1993 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63797 := (publicBatchWrapper86_copies1993 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1032_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1032 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1032_3
  simp only [← c63795, ← c63796, ← c63797] at e_1032_3
  have hr := e_1032_3
  linear_combination hr

theorem publicBatchWrapper86_f16891 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1032 19) = a (.wire 9 11) * a (.virt 1385) := by
  have c63798 := (publicBatchWrapper86_copies1993 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63799 := (publicBatchWrapper86_copies1993 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63800 := (publicBatchWrapper86_copies1993 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1032_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1032 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1032_4
  simp only [← c63798, ← c63799, ← c63800] at e_1032_4
  have hr := e_1032_4
  linear_combination hr

theorem publicBatchWrapper86_f16892 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1032 23) = a (.wire 9 11) * a (.virt 1386) := by
  have c63801 := (publicBatchWrapper86_copies1993 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63802 := (publicBatchWrapper86_copies1993 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63803 := (publicBatchWrapper86_copies1993 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1032_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1032 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1032_5
  simp only [← c63801, ← c63802, ← c63803] at e_1032_5
  have hr := e_1032_5
  linear_combination hr

theorem publicBatchWrapper86_f16893 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1032 27) = a (.wire 9 11) * a (.virt 1387) := by
  have c63804 := (publicBatchWrapper86_copies1993 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63805 := (publicBatchWrapper86_copies1993 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63806 := (publicBatchWrapper86_copies1993 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1032_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1032 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1032_6
  simp only [← c63804, ← c63805, ← c63806] at e_1032_6
  have hr := e_1032_6
  linear_combination hr

theorem publicBatchWrapper86_f16894 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1032 31) = a (.wire 9 11) * a (.virt 1388) := by
  have c63807 := (publicBatchWrapper86_copies1993 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c63808 := (publicBatchWrapper86_copies1994 a h).1
  have c63809 := (publicBatchWrapper86_copies1994 a h).2.1
  have e_1032_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1032 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1032_7
  simp only [← c63807, ← c63808, ← c63809] at e_1032_7
  have hr := e_1032_7
  linear_combination hr

theorem publicBatchWrapper86_f16895 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1032 35) = a (.wire 9 11) * a (.virt 1389) := by
  have c63810 := (publicBatchWrapper86_copies1994 a h).2.2.1
  have c63811 := (publicBatchWrapper86_copies1994 a h).2.2.2.1
  have c63812 := (publicBatchWrapper86_copies1994 a h).2.2.2.2.1
  have e_1032_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1032 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1032_8
  simp only [← c63810, ← c63811, ← c63812] at e_1032_8
  have hr := e_1032_8
  linear_combination hr

theorem publicBatchWrapper86_f16896 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1032 39) = a (.wire 9 11) * a (.virt 1390) := by
  have c63813 := (publicBatchWrapper86_copies1994 a h).2.2.2.2.2.1
  have c63814 := (publicBatchWrapper86_copies1994 a h).2.2.2.2.2.2.1
  have c63815 := (publicBatchWrapper86_copies1994 a h).2.2.2.2.2.2.2.1
  have e_1032_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1032 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1032_9
  simp only [← c63813, ← c63814, ← c63815] at e_1032_9
  have hr := e_1032_9
  linear_combination hr

theorem publicBatchWrapper86_f16897 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1032 43) = a (.wire 9 11) * a (.virt 1391) := by
  have c63816 := (publicBatchWrapper86_copies1994 a h).2.2.2.2.2.2.2.2.1
  have c63817 := (publicBatchWrapper86_copies1994 a h).2.2.2.2.2.2.2.2.2.1
  have c63818 := (publicBatchWrapper86_copies1994 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1032_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1032 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1032_10
  simp only [← c63816, ← c63817, ← c63818] at e_1032_10
  have hr := e_1032_10
  linear_combination hr

theorem publicBatchWrapper86_f16898 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1032 47) = a (.wire 9 11) * a (.virt 1392) := by
  have c63819 := (publicBatchWrapper86_copies1994 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c63820 := (publicBatchWrapper86_copies1994 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63821 := (publicBatchWrapper86_copies1994 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1032_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1032 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1032_11
  simp only [← c63819, ← c63820, ← c63821] at e_1032_11
  have hr := e_1032_11
  linear_combination hr

theorem publicBatchWrapper86_f16899 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1032 51) = a (.wire 9 11) * a (.virt 1393) := by
  have c63822 := (publicBatchWrapper86_copies1994 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63823 := (publicBatchWrapper86_copies1994 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63824 := (publicBatchWrapper86_copies1994 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1032_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1032 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1032_12
  simp only [← c63822, ← c63823, ← c63824] at e_1032_12
  have hr := e_1032_12
  linear_combination hr

theorem publicBatchWrapper86_f16900 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1032 55) = a (.wire 9 11) * a (.virt 1394) := by
  have c63825 := (publicBatchWrapper86_copies1994 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63826 := (publicBatchWrapper86_copies1994 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63827 := (publicBatchWrapper86_copies1994 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1032_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1032 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1032_13
  simp only [← c63825, ← c63826, ← c63827] at e_1032_13
  have hr := e_1032_13
  linear_combination hr

theorem publicBatchWrapper86_f16901 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1032 59) = a (.wire 9 11) * a (.virt 1395) := by
  have c63828 := (publicBatchWrapper86_copies1994 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63829 := (publicBatchWrapper86_copies1994 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63830 := (publicBatchWrapper86_copies1994 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1032_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1032 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1032_14
  simp only [← c63828, ← c63829, ← c63830] at e_1032_14
  have hr := e_1032_14
  linear_combination hr

theorem publicBatchWrapper86_f16902 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1032 63) = a (.wire 9 11) * a (.virt 1396) := by
  have c63831 := (publicBatchWrapper86_copies1994 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63832 := (publicBatchWrapper86_copies1994 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63833 := (publicBatchWrapper86_copies1994 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1032_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1032 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1032_15
  simp only [← c63831, ← c63832, ← c63833] at e_1032_15
  have hr := e_1032_15
  linear_combination hr

theorem publicBatchWrapper86_f16903 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1032 67) = a (.wire 9 11) * a (.virt 1397) := by
  have c63834 := (publicBatchWrapper86_copies1994 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63835 := (publicBatchWrapper86_copies1994 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63836 := (publicBatchWrapper86_copies1994 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1032_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1032 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1032_16
  simp only [← c63834, ← c63835, ← c63836] at e_1032_16
  have hr := e_1032_16
  linear_combination hr

theorem publicBatchWrapper86_f16904 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1032 71) = a (.wire 9 11) * a (.virt 1398) := by
  have c63837 := (publicBatchWrapper86_copies1994 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63838 := (publicBatchWrapper86_copies1994 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63839 := (publicBatchWrapper86_copies1994 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1032_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1032 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1032_17
  simp only [← c63837, ← c63838, ← c63839] at e_1032_17
  have hr := e_1032_17
  linear_combination hr

theorem publicBatchWrapper86_f16905 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1032 75) = a (.wire 9 11) * a (.virt 1399) := by
  have c63840 := (publicBatchWrapper86_copies1995 a h).1
  have c63841 := (publicBatchWrapper86_copies1995 a h).2.1
  have c63842 := (publicBatchWrapper86_copies1995 a h).2.2.1
  have e_1032_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1032 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1032_18
  simp only [← c63840, ← c63841, ← c63842] at e_1032_18
  have hr := e_1032_18
  linear_combination hr

theorem publicBatchWrapper86_f16906 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1032 79) = a (.wire 9 11) * a (.virt 1400) := by
  have c63843 := (publicBatchWrapper86_copies1995 a h).2.2.2.1
  have c63844 := (publicBatchWrapper86_copies1995 a h).2.2.2.2.1
  have c63845 := (publicBatchWrapper86_copies1995 a h).2.2.2.2.2.1
  have e_1032_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1032 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1032_19
  simp only [← c63843, ← c63844, ← c63845] at e_1032_19
  have hr := e_1032_19
  linear_combination hr

theorem publicBatchWrapper86_f16907 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1033 3) = a (.wire 9 11) * a (.virt 1401) := by
  have c63846 := (publicBatchWrapper86_copies1995 a h).2.2.2.2.2.2.1
  have c63847 := (publicBatchWrapper86_copies1995 a h).2.2.2.2.2.2.2.1
  have c63848 := (publicBatchWrapper86_copies1995 a h).2.2.2.2.2.2.2.2.1
  have e_1033_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1033 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1033_0
  simp only [← c63846, ← c63847, ← c63848] at e_1033_0
  have hr := e_1033_0
  linear_combination hr

theorem publicBatchWrapper86_f16908 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1033 7) = a (.wire 9 47) * a (.virt 1570) := by
  have c63849 := (publicBatchWrapper86_copies1995 a h).2.2.2.2.2.2.2.2.2.1
  have c63850 := (publicBatchWrapper86_copies1995 a h).2.2.2.2.2.2.2.2.2.2.1
  have c63851 := (publicBatchWrapper86_copies1995 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1033_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1033 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1033_1
  simp only [← c63849, ← c63850, ← c63851] at e_1033_1
  have hr := e_1033_1
  linear_combination hr

theorem publicBatchWrapper86_f16909 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1033 11) = a (.wire 9 47) * a (.virt 1571) := by
  have c63852 := (publicBatchWrapper86_copies1995 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63853 := (publicBatchWrapper86_copies1995 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63854 := (publicBatchWrapper86_copies1995 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1033_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1033 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1033_2
  simp only [← c63852, ← c63853, ← c63854] at e_1033_2
  have hr := e_1033_2
  linear_combination hr

theorem publicBatchWrapper86_f16910 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1033 15) = a (.wire 9 47) * a (.virt 1572) := by
  have c63855 := (publicBatchWrapper86_copies1995 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63856 := (publicBatchWrapper86_copies1995 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63857 := (publicBatchWrapper86_copies1995 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1033_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1033 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1033_3
  simp only [← c63855, ← c63856, ← c63857] at e_1033_3
  have hr := e_1033_3
  linear_combination hr

theorem publicBatchWrapper86_f16911 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1033 19) = a (.wire 9 47) * a (.virt 1573) := by
  have c63858 := (publicBatchWrapper86_copies1995 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63859 := (publicBatchWrapper86_copies1995 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63860 := (publicBatchWrapper86_copies1995 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1033_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1033 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1033_4
  simp only [← c63858, ← c63859, ← c63860] at e_1033_4
  have hr := e_1033_4
  linear_combination hr

theorem publicBatchWrapper86_f16912 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1033 23) = a (.wire 9 47) * a (.virt 1574) := by
  have c63861 := (publicBatchWrapper86_copies1995 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63862 := (publicBatchWrapper86_copies1995 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63863 := (publicBatchWrapper86_copies1995 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1033_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1033 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1033_5
  simp only [← c63861, ← c63862, ← c63863] at e_1033_5
  have hr := e_1033_5
  linear_combination hr

theorem publicBatchWrapper86_f16913 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1033 27) = a (.wire 9 47) * a (.virt 1575) := by
  have c63864 := (publicBatchWrapper86_copies1995 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63865 := (publicBatchWrapper86_copies1995 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63866 := (publicBatchWrapper86_copies1995 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1033_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1033 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1033_6
  simp only [← c63864, ← c63865, ← c63866] at e_1033_6
  have hr := e_1033_6
  linear_combination hr

theorem publicBatchWrapper86_f16914 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1033 31) = a (.wire 9 47) * a (.virt 1576) := by
  have c63867 := (publicBatchWrapper86_copies1995 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63868 := (publicBatchWrapper86_copies1995 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63869 := (publicBatchWrapper86_copies1995 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1033_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1033 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1033_7
  simp only [← c63867, ← c63868, ← c63869] at e_1033_7
  have hr := e_1033_7
  linear_combination hr

theorem publicBatchWrapper86_f16915 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1033 35) = a (.wire 9 47) * a (.virt 1577) := by
  have c63870 := (publicBatchWrapper86_copies1995 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63871 := (publicBatchWrapper86_copies1995 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c63872 := (publicBatchWrapper86_copies1996 a h).1
  have e_1033_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1033 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1033_8
  simp only [← c63870, ← c63871, ← c63872] at e_1033_8
  have hr := e_1033_8
  linear_combination hr

theorem publicBatchWrapper86_f16916 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1033 39) = a (.wire 9 47) * a (.virt 1578) := by
  have c63873 := (publicBatchWrapper86_copies1996 a h).2.1
  have c63874 := (publicBatchWrapper86_copies1996 a h).2.2.1
  have c63875 := (publicBatchWrapper86_copies1996 a h).2.2.2.1
  have e_1033_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1033 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1033_9
  simp only [← c63873, ← c63874, ← c63875] at e_1033_9
  have hr := e_1033_9
  linear_combination hr

theorem publicBatchWrapper86_f16917 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1033 43) = a (.wire 9 47) * a (.virt 1579) := by
  have c63876 := (publicBatchWrapper86_copies1996 a h).2.2.2.2.1
  have c63877 := (publicBatchWrapper86_copies1996 a h).2.2.2.2.2.1
  have c63878 := (publicBatchWrapper86_copies1996 a h).2.2.2.2.2.2.1
  have e_1033_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1033 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1033_10
  simp only [← c63876, ← c63877, ← c63878] at e_1033_10
  have hr := e_1033_10
  linear_combination hr

theorem publicBatchWrapper86_f16918 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1033 47) = a (.wire 9 47) * a (.virt 1580) := by
  have c63879 := (publicBatchWrapper86_copies1996 a h).2.2.2.2.2.2.2.1
  have c63880 := (publicBatchWrapper86_copies1996 a h).2.2.2.2.2.2.2.2.1
  have c63881 := (publicBatchWrapper86_copies1996 a h).2.2.2.2.2.2.2.2.2.1
  have e_1033_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1033 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1033_11
  simp only [← c63879, ← c63880, ← c63881] at e_1033_11
  have hr := e_1033_11
  linear_combination hr

theorem publicBatchWrapper86_f16919 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1033 51) = a (.wire 9 47) * a (.virt 1581) := by
  have c63882 := (publicBatchWrapper86_copies1996 a h).2.2.2.2.2.2.2.2.2.2.1
  have c63883 := (publicBatchWrapper86_copies1996 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c63884 := (publicBatchWrapper86_copies1996 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1033_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1033 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1033_12
  simp only [← c63882, ← c63883, ← c63884] at e_1033_12
  have hr := e_1033_12
  linear_combination hr

theorem publicBatchWrapper86_f16920 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1033 55) = a (.wire 9 47) * a (.virt 1582) := by
  have c63885 := (publicBatchWrapper86_copies1996 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63886 := (publicBatchWrapper86_copies1996 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63887 := (publicBatchWrapper86_copies1996 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1033_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1033 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1033_13
  simp only [← c63885, ← c63886, ← c63887] at e_1033_13
  have hr := e_1033_13
  linear_combination hr

theorem publicBatchWrapper86_f16921 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1033 59) = a (.wire 9 47) * a (.virt 1583) := by
  have c63888 := (publicBatchWrapper86_copies1996 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63889 := (publicBatchWrapper86_copies1996 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63890 := (publicBatchWrapper86_copies1996 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1033_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1033 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1033_14
  simp only [← c63888, ← c63889, ← c63890] at e_1033_14
  have hr := e_1033_14
  linear_combination hr

theorem publicBatchWrapper86_f16922 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1033 63) = a (.wire 9 47) * a (.virt 1584) := by
  have c63891 := (publicBatchWrapper86_copies1996 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63892 := (publicBatchWrapper86_copies1996 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63893 := (publicBatchWrapper86_copies1996 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1033_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1033 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1033_15
  simp only [← c63891, ← c63892, ← c63893] at e_1033_15
  have hr := e_1033_15
  linear_combination hr

theorem publicBatchWrapper86_f16923 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1033 67) = a (.wire 9 47) * a (.virt 1585) := by
  have c63894 := (publicBatchWrapper86_copies1996 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63895 := (publicBatchWrapper86_copies1996 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63896 := (publicBatchWrapper86_copies1996 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1033_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1033 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1033_16
  simp only [← c63894, ← c63895, ← c63896] at e_1033_16
  have hr := e_1033_16
  linear_combination hr

theorem publicBatchWrapper86_f16924 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1033 71) = a (.wire 9 47) * a (.virt 1586) := by
  have c63897 := (publicBatchWrapper86_copies1996 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63898 := (publicBatchWrapper86_copies1996 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63899 := (publicBatchWrapper86_copies1996 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1033_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1033 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1033_17
  simp only [← c63897, ← c63898, ← c63899] at e_1033_17
  have hr := e_1033_17
  linear_combination hr

theorem publicBatchWrapper86_f16925 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1033 75) = a (.wire 9 47) * a (.virt 1587) := by
  have c63900 := (publicBatchWrapper86_copies1996 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63901 := (publicBatchWrapper86_copies1996 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63902 := (publicBatchWrapper86_copies1996 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1033_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1033 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1033_18
  simp only [← c63900, ← c63901, ← c63902] at e_1033_18
  have hr := e_1033_18
  linear_combination hr

theorem publicBatchWrapper86_f16926 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1033 79) = a (.wire 9 47) * a (.virt 1588) := by
  have c63903 := (publicBatchWrapper86_copies1996 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c63904 := (publicBatchWrapper86_copies1997 a h).1
  have c63905 := (publicBatchWrapper86_copies1997 a h).2.1
  have e_1033_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1033 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1033_19
  simp only [← c63903, ← c63904, ← c63905] at e_1033_19
  have hr := e_1033_19
  linear_combination hr

theorem publicBatchWrapper86_f16927 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1034 3) = a (.wire 9 47) * a (.virt 1589) := by
  have c63906 := (publicBatchWrapper86_copies1997 a h).2.2.1
  have c63907 := (publicBatchWrapper86_copies1997 a h).2.2.2.1
  have c63908 := (publicBatchWrapper86_copies1997 a h).2.2.2.2.1
  have e_1034_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1034 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1034_0
  simp only [← c63906, ← c63907, ← c63908] at e_1034_0
  have hr := e_1034_0
  linear_combination hr

theorem publicBatchWrapper86_f16928 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1034 7) = a (.wire 9 47) * a (.virt 1590) := by
  have c63909 := (publicBatchWrapper86_copies1997 a h).2.2.2.2.2.1
  have c63910 := (publicBatchWrapper86_copies1997 a h).2.2.2.2.2.2.1
  have c63911 := (publicBatchWrapper86_copies1997 a h).2.2.2.2.2.2.2.1
  have e_1034_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1034 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1034_1
  simp only [← c63909, ← c63910, ← c63911] at e_1034_1
  have hr := e_1034_1
  linear_combination hr

theorem publicBatchWrapper86_f16929 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1034 11) = a (.wire 9 47) * a (.virt 1591) := by
  have c63912 := (publicBatchWrapper86_copies1997 a h).2.2.2.2.2.2.2.2.1
  have c63913 := (publicBatchWrapper86_copies1997 a h).2.2.2.2.2.2.2.2.2.1
  have c63914 := (publicBatchWrapper86_copies1997 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1034_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1034 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1034_2
  simp only [← c63912, ← c63913, ← c63914] at e_1034_2
  have hr := e_1034_2
  linear_combination hr

theorem publicBatchWrapper86_f16930 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1034 15) = a (.wire 9 47) * a (.virt 1592) := by
  have c63915 := (publicBatchWrapper86_copies1997 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c63916 := (publicBatchWrapper86_copies1997 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63917 := (publicBatchWrapper86_copies1997 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1034_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1034 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1034_3
  simp only [← c63915, ← c63916, ← c63917] at e_1034_3
  have hr := e_1034_3
  linear_combination hr

theorem publicBatchWrapper86_f16931 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1034 19) = a (.wire 9 47) * a (.virt 1593) := by
  have c63918 := (publicBatchWrapper86_copies1997 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63919 := (publicBatchWrapper86_copies1997 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63920 := (publicBatchWrapper86_copies1997 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1034_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1034 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1034_4
  simp only [← c63918, ← c63919, ← c63920] at e_1034_4
  have hr := e_1034_4
  linear_combination hr

theorem publicBatchWrapper86_f16932 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1034 23) = a (.wire 9 47) * a (.virt 1594) := by
  have c63921 := (publicBatchWrapper86_copies1997 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63922 := (publicBatchWrapper86_copies1997 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63923 := (publicBatchWrapper86_copies1997 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1034_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1034 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1034_5
  simp only [← c63921, ← c63922, ← c63923] at e_1034_5
  have hr := e_1034_5
  linear_combination hr

theorem publicBatchWrapper86_f16933 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1034 27) = a (.wire 9 47) * a (.virt 1595) := by
  have c63924 := (publicBatchWrapper86_copies1997 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63925 := (publicBatchWrapper86_copies1997 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63926 := (publicBatchWrapper86_copies1997 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1034_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1034 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1034_6
  simp only [← c63924, ← c63925, ← c63926] at e_1034_6
  have hr := e_1034_6
  linear_combination hr

theorem publicBatchWrapper86_f16934 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1034 31) = a (.wire 9 47) * a (.virt 1596) := by
  have c63927 := (publicBatchWrapper86_copies1997 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63928 := (publicBatchWrapper86_copies1997 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63929 := (publicBatchWrapper86_copies1997 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1034_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1034 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1034_7
  simp only [← c63927, ← c63928, ← c63929] at e_1034_7
  have hr := e_1034_7
  linear_combination hr

theorem publicBatchWrapper86_f16935 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1034 35) = a (.wire 9 47) * a (.virt 1597) := by
  have c63930 := (publicBatchWrapper86_copies1997 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63931 := (publicBatchWrapper86_copies1997 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63932 := (publicBatchWrapper86_copies1997 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1034_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1034 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1034_8
  simp only [← c63930, ← c63931, ← c63932] at e_1034_8
  have hr := e_1034_8
  linear_combination hr

theorem publicBatchWrapper86_f16936 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1034 39) = a (.wire 9 47) * a (.virt 1598) := by
  have c63933 := (publicBatchWrapper86_copies1997 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63934 := (publicBatchWrapper86_copies1997 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63935 := (publicBatchWrapper86_copies1997 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1034_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1034 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1034_9
  simp only [← c63933, ← c63934, ← c63935] at e_1034_9
  have hr := e_1034_9
  linear_combination hr

theorem publicBatchWrapper86_f16937 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1034 43) = a (.wire 9 47) * a (.virt 1599) := by
  have c63936 := (publicBatchWrapper86_copies1998 a h).1
  have c63937 := (publicBatchWrapper86_copies1998 a h).2.1
  have c63938 := (publicBatchWrapper86_copies1998 a h).2.2.1
  have e_1034_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1034 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1034_10
  simp only [← c63936, ← c63937, ← c63938] at e_1034_10
  have hr := e_1034_10
  linear_combination hr

theorem publicBatchWrapper86_f16938 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1034 47) = a (.wire 9 47) * a (.virt 1600) := by
  have c63939 := (publicBatchWrapper86_copies1998 a h).2.2.2.1
  have c63940 := (publicBatchWrapper86_copies1998 a h).2.2.2.2.1
  have c63941 := (publicBatchWrapper86_copies1998 a h).2.2.2.2.2.1
  have e_1034_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1034 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1034_11
  simp only [← c63939, ← c63940, ← c63941] at e_1034_11
  have hr := e_1034_11
  linear_combination hr

theorem publicBatchWrapper86_f16939 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1034 51) = a (.wire 9 47) * a (.virt 1601) := by
  have c63942 := (publicBatchWrapper86_copies1998 a h).2.2.2.2.2.2.1
  have c63943 := (publicBatchWrapper86_copies1998 a h).2.2.2.2.2.2.2.1
  have c63944 := (publicBatchWrapper86_copies1998 a h).2.2.2.2.2.2.2.2.1
  have e_1034_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1034 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1034_12
  simp only [← c63942, ← c63943, ← c63944] at e_1034_12
  have hr := e_1034_12
  linear_combination hr

theorem publicBatchWrapper86_f16940 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1034 55) = a (.wire 11 3) * a (.virt 1770) := by
  have c63945 := (publicBatchWrapper86_copies1998 a h).2.2.2.2.2.2.2.2.2.1
  have c63946 := (publicBatchWrapper86_copies1998 a h).2.2.2.2.2.2.2.2.2.2.1
  have c63947 := (publicBatchWrapper86_copies1998 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1034_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1034 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1034_13
  simp only [← c63945, ← c63946, ← c63947] at e_1034_13
  have hr := e_1034_13
  linear_combination hr

theorem publicBatchWrapper86_f16941 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1034 59) = a (.wire 11 3) * a (.virt 1771) := by
  have c63948 := (publicBatchWrapper86_copies1998 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63949 := (publicBatchWrapper86_copies1998 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63950 := (publicBatchWrapper86_copies1998 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1034_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1034 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1034_14
  simp only [← c63948, ← c63949, ← c63950] at e_1034_14
  have hr := e_1034_14
  linear_combination hr

theorem publicBatchWrapper86_f16942 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1034 63) = a (.wire 11 3) * a (.virt 1772) := by
  have c63951 := (publicBatchWrapper86_copies1998 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63952 := (publicBatchWrapper86_copies1998 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63953 := (publicBatchWrapper86_copies1998 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1034_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1034 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1034_15
  simp only [← c63951, ← c63952, ← c63953] at e_1034_15
  have hr := e_1034_15
  linear_combination hr

theorem publicBatchWrapper86_f16943 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1034 67) = a (.wire 11 3) * a (.virt 1773) := by
  have c63954 := (publicBatchWrapper86_copies1998 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63955 := (publicBatchWrapper86_copies1998 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63956 := (publicBatchWrapper86_copies1998 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1034_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1034 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1034_16
  simp only [← c63954, ← c63955, ← c63956] at e_1034_16
  have hr := e_1034_16
  linear_combination hr

theorem publicBatchWrapper86_f16944 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1034 71) = a (.wire 11 3) * a (.virt 1774) := by
  have c63957 := (publicBatchWrapper86_copies1998 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63958 := (publicBatchWrapper86_copies1998 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63959 := (publicBatchWrapper86_copies1998 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1034_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1034 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1034_17
  simp only [← c63957, ← c63958, ← c63959] at e_1034_17
  have hr := e_1034_17
  linear_combination hr

theorem publicBatchWrapper86_f16945 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1034 75) = a (.wire 11 3) * a (.virt 1775) := by
  have c63960 := (publicBatchWrapper86_copies1998 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63961 := (publicBatchWrapper86_copies1998 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63962 := (publicBatchWrapper86_copies1998 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1034_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1034 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1034_18
  simp only [← c63960, ← c63961, ← c63962] at e_1034_18
  have hr := e_1034_18
  linear_combination hr

theorem publicBatchWrapper86_f16946 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1034 79) = a (.wire 11 3) * a (.virt 1776) := by
  have c63963 := (publicBatchWrapper86_copies1998 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63964 := (publicBatchWrapper86_copies1998 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63965 := (publicBatchWrapper86_copies1998 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1034_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1034 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1034_19
  simp only [← c63963, ← c63964, ← c63965] at e_1034_19
  have hr := e_1034_19
  linear_combination hr

theorem publicBatchWrapper86_f16947 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1035 3) = a (.wire 11 3) * a (.virt 1777) := by
  have c63966 := (publicBatchWrapper86_copies1998 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63967 := (publicBatchWrapper86_copies1998 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c63968 := (publicBatchWrapper86_copies1999 a h).1
  have e_1035_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1035 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1035_0
  simp only [← c63966, ← c63967, ← c63968] at e_1035_0
  have hr := e_1035_0
  linear_combination hr

theorem publicBatchWrapper86_f16948 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1035 7) = a (.wire 11 3) * a (.virt 1778) := by
  have c63969 := (publicBatchWrapper86_copies1999 a h).2.1
  have c63970 := (publicBatchWrapper86_copies1999 a h).2.2.1
  have c63971 := (publicBatchWrapper86_copies1999 a h).2.2.2.1
  have e_1035_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1035 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1035_1
  simp only [← c63969, ← c63970, ← c63971] at e_1035_1
  have hr := e_1035_1
  linear_combination hr

theorem publicBatchWrapper86_f16949 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1035 11) = a (.wire 11 3) * a (.virt 1779) := by
  have c63972 := (publicBatchWrapper86_copies1999 a h).2.2.2.2.1
  have c63973 := (publicBatchWrapper86_copies1999 a h).2.2.2.2.2.1
  have c63974 := (publicBatchWrapper86_copies1999 a h).2.2.2.2.2.2.1
  have e_1035_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1035 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1035_2
  simp only [← c63972, ← c63973, ← c63974] at e_1035_2
  have hr := e_1035_2
  linear_combination hr

theorem publicBatchWrapper86_f16950 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1035 15) = a (.wire 11 3) * a (.virt 1780) := by
  have c63975 := (publicBatchWrapper86_copies1999 a h).2.2.2.2.2.2.2.1
  have c63976 := (publicBatchWrapper86_copies1999 a h).2.2.2.2.2.2.2.2.1
  have c63977 := (publicBatchWrapper86_copies1999 a h).2.2.2.2.2.2.2.2.2.1
  have e_1035_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1035 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1035_3
  simp only [← c63975, ← c63976, ← c63977] at e_1035_3
  have hr := e_1035_3
  linear_combination hr

theorem publicBatchWrapper86_f16951 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1035 19) = a (.wire 11 3) * a (.virt 1781) := by
  have c63978 := (publicBatchWrapper86_copies1999 a h).2.2.2.2.2.2.2.2.2.2.1
  have c63979 := (publicBatchWrapper86_copies1999 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c63980 := (publicBatchWrapper86_copies1999 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1035_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1035 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1035_4
  simp only [← c63978, ← c63979, ← c63980] at e_1035_4
  have hr := e_1035_4
  linear_combination hr

theorem publicBatchWrapper86_f16952 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1035 23) = a (.wire 11 3) * a (.virt 1782) := by
  have c63981 := (publicBatchWrapper86_copies1999 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63982 := (publicBatchWrapper86_copies1999 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63983 := (publicBatchWrapper86_copies1999 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1035_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1035 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1035_5
  simp only [← c63981, ← c63982, ← c63983] at e_1035_5
  have hr := e_1035_5
  linear_combination hr

theorem publicBatchWrapper86_f16953 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1035 27) = a (.wire 11 3) * a (.virt 1783) := by
  have c63984 := (publicBatchWrapper86_copies1999 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63985 := (publicBatchWrapper86_copies1999 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63986 := (publicBatchWrapper86_copies1999 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1035_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1035 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1035_6
  simp only [← c63984, ← c63985, ← c63986] at e_1035_6
  have hr := e_1035_6
  linear_combination hr

theorem publicBatchWrapper86_f16954 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1035 31) = a (.wire 11 3) * a (.virt 1784) := by
  have c63987 := (publicBatchWrapper86_copies1999 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63988 := (publicBatchWrapper86_copies1999 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63989 := (publicBatchWrapper86_copies1999 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1035_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1035 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1035_7
  simp only [← c63987, ← c63988, ← c63989] at e_1035_7
  have hr := e_1035_7
  linear_combination hr

theorem publicBatchWrapper86_f16955 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1035 35) = a (.wire 11 3) * a (.virt 1785) := by
  have c63990 := (publicBatchWrapper86_copies1999 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63991 := (publicBatchWrapper86_copies1999 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63992 := (publicBatchWrapper86_copies1999 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1035_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1035 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1035_8
  simp only [← c63990, ← c63991, ← c63992] at e_1035_8
  have hr := e_1035_8
  linear_combination hr

theorem publicBatchWrapper86_f16956 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1035 39) = a (.wire 11 3) * a (.virt 1786) := by
  have c63993 := (publicBatchWrapper86_copies1999 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63994 := (publicBatchWrapper86_copies1999 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63995 := (publicBatchWrapper86_copies1999 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1035_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1035 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1035_9
  simp only [← c63993, ← c63994, ← c63995] at e_1035_9
  have hr := e_1035_9
  linear_combination hr

theorem publicBatchWrapper86_f16957 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1035 43) = a (.wire 11 3) * a (.virt 1787) := by
  have c63996 := (publicBatchWrapper86_copies1999 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63997 := (publicBatchWrapper86_copies1999 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63998 := (publicBatchWrapper86_copies1999 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1035_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1035 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1035_10
  simp only [← c63996, ← c63997, ← c63998] at e_1035_10
  have hr := e_1035_10
  linear_combination hr

theorem publicBatchWrapper86_f16958 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1035 47) = a (.wire 11 3) * a (.virt 1788) := by
  have c63999 := (publicBatchWrapper86_copies1999 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c64000 := (publicBatchWrapper86_copies2000 a h).1
  have c64001 := (publicBatchWrapper86_copies2000 a h).2.1
  have e_1035_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1035 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1035_11
  simp only [← c63999, ← c64000, ← c64001] at e_1035_11
  have hr := e_1035_11
  linear_combination hr

theorem publicBatchWrapper86_f16959 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1035 51) = a (.wire 11 3) * a (.virt 1789) := by
  have c64002 := (publicBatchWrapper86_copies2000 a h).2.2.1
  have c64003 := (publicBatchWrapper86_copies2000 a h).2.2.2.1
  have c64004 := (publicBatchWrapper86_copies2000 a h).2.2.2.2.1
  have e_1035_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1035 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1035_12
  simp only [← c64002, ← c64003, ← c64004] at e_1035_12
  have hr := e_1035_12
  linear_combination hr

theorem publicBatchWrapper86_f16960 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1035 55) = a (.wire 11 3) * a (.virt 1790) := by
  have c64005 := (publicBatchWrapper86_copies2000 a h).2.2.2.2.2.1
  have c64006 := (publicBatchWrapper86_copies2000 a h).2.2.2.2.2.2.1
  have c64007 := (publicBatchWrapper86_copies2000 a h).2.2.2.2.2.2.2.1
  have e_1035_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1035 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1035_13
  simp only [← c64005, ← c64006, ← c64007] at e_1035_13
  have hr := e_1035_13
  linear_combination hr

theorem publicBatchWrapper86_f16961 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1035 59) = a (.wire 11 3) * a (.virt 1791) := by
  have c64008 := (publicBatchWrapper86_copies2000 a h).2.2.2.2.2.2.2.2.1
  have c64009 := (publicBatchWrapper86_copies2000 a h).2.2.2.2.2.2.2.2.2.1
  have c64010 := (publicBatchWrapper86_copies2000 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1035_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1035 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1035_14
  simp only [← c64008, ← c64009, ← c64010] at e_1035_14
  have hr := e_1035_14
  linear_combination hr

theorem publicBatchWrapper86_f16962 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1035 63) = a (.wire 11 3) * a (.virt 1792) := by
  have c64011 := (publicBatchWrapper86_copies2000 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c64012 := (publicBatchWrapper86_copies2000 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64013 := (publicBatchWrapper86_copies2000 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1035_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1035 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1035_15
  simp only [← c64011, ← c64012, ← c64013] at e_1035_15
  have hr := e_1035_15
  linear_combination hr

theorem publicBatchWrapper86_f16963 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1035 67) = a (.wire 11 3) * a (.virt 1793) := by
  have c64014 := (publicBatchWrapper86_copies2000 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64015 := (publicBatchWrapper86_copies2000 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64016 := (publicBatchWrapper86_copies2000 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1035_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1035 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1035_16
  simp only [← c64014, ← c64015, ← c64016] at e_1035_16
  have hr := e_1035_16
  linear_combination hr

theorem publicBatchWrapper86_f16964 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1035 71) = a (.wire 11 3) * a (.virt 1794) := by
  have c64017 := (publicBatchWrapper86_copies2000 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64018 := (publicBatchWrapper86_copies2000 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64019 := (publicBatchWrapper86_copies2000 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1035_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1035 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1035_17
  simp only [← c64017, ← c64018, ← c64019] at e_1035_17
  have hr := e_1035_17
  linear_combination hr

theorem publicBatchWrapper86_f16965 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1035 75) = a (.wire 11 3) * a (.virt 1795) := by
  have c64020 := (publicBatchWrapper86_copies2000 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64021 := (publicBatchWrapper86_copies2000 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64022 := (publicBatchWrapper86_copies2000 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1035_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1035 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1035_18
  simp only [← c64020, ← c64021, ← c64022] at e_1035_18
  have hr := e_1035_18
  linear_combination hr

theorem publicBatchWrapper86_f16966 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1035 79) = a (.wire 11 3) * a (.virt 1796) := by
  have c64023 := (publicBatchWrapper86_copies2000 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64024 := (publicBatchWrapper86_copies2000 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64025 := (publicBatchWrapper86_copies2000 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1035_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1035 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1035_19
  simp only [← c64023, ← c64024, ← c64025] at e_1035_19
  have hr := e_1035_19
  linear_combination hr

theorem publicBatchWrapper86_f16967 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1036 3) = a (.wire 11 3) * a (.virt 1797) := by
  have c64026 := (publicBatchWrapper86_copies2000 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64027 := (publicBatchWrapper86_copies2000 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64028 := (publicBatchWrapper86_copies2000 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1036_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1036 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1036_0
  simp only [← c64026, ← c64027, ← c64028] at e_1036_0
  have hr := e_1036_0
  linear_combination hr

theorem publicBatchWrapper86_f16968 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1036 7) = a (.wire 11 3) * a (.virt 1798) := by
  have c64029 := (publicBatchWrapper86_copies2000 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64030 := (publicBatchWrapper86_copies2000 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64031 := (publicBatchWrapper86_copies2000 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1036_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1036 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1036_1
  simp only [← c64029, ← c64030, ← c64031] at e_1036_1
  have hr := e_1036_1
  linear_combination hr

theorem publicBatchWrapper86_f16969 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1036 11) = a (.wire 11 3) * a (.virt 1799) := by
  have c64032 := (publicBatchWrapper86_copies2001 a h).1
  have c64033 := (publicBatchWrapper86_copies2001 a h).2.1
  have c64034 := (publicBatchWrapper86_copies2001 a h).2.2.1
  have e_1036_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1036 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1036_2
  simp only [← c64032, ← c64033, ← c64034] at e_1036_2
  have hr := e_1036_2
  linear_combination hr

theorem publicBatchWrapper86_f16970 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1036 15) = a (.wire 11 3) * a (.virt 1800) := by
  have c64035 := (publicBatchWrapper86_copies2001 a h).2.2.2.1
  have c64036 := (publicBatchWrapper86_copies2001 a h).2.2.2.2.1
  have c64037 := (publicBatchWrapper86_copies2001 a h).2.2.2.2.2.1
  have e_1036_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1036 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1036_3
  simp only [← c64035, ← c64036, ← c64037] at e_1036_3
  have hr := e_1036_3
  linear_combination hr

theorem publicBatchWrapper86_f16971 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1036 19) = a (.wire 11 3) * a (.virt 1801) := by
  have c64038 := (publicBatchWrapper86_copies2001 a h).2.2.2.2.2.2.1
  have c64039 := (publicBatchWrapper86_copies2001 a h).2.2.2.2.2.2.2.1
  have c64040 := (publicBatchWrapper86_copies2001 a h).2.2.2.2.2.2.2.2.1
  have e_1036_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1036 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1036_4
  simp only [← c64038, ← c64039, ← c64040] at e_1036_4
  have hr := e_1036_4
  linear_combination hr

theorem publicBatchWrapper86_f16972 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1036 23) = a (.wire 11 39) * a (.virt 1970) := by
  have c64041 := (publicBatchWrapper86_copies2001 a h).2.2.2.2.2.2.2.2.2.1
  have c64042 := (publicBatchWrapper86_copies2001 a h).2.2.2.2.2.2.2.2.2.2.1
  have c64043 := (publicBatchWrapper86_copies2001 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1036_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1036 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1036_5
  simp only [← c64041, ← c64042, ← c64043] at e_1036_5
  have hr := e_1036_5
  linear_combination hr

theorem publicBatchWrapper86_f16973 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1036 27) = a (.wire 11 39) * a (.virt 1971) := by
  have c64044 := (publicBatchWrapper86_copies2001 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64045 := (publicBatchWrapper86_copies2001 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64046 := (publicBatchWrapper86_copies2001 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1036_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1036 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1036_6
  simp only [← c64044, ← c64045, ← c64046] at e_1036_6
  have hr := e_1036_6
  linear_combination hr

theorem publicBatchWrapper86_f16974 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1036 31) = a (.wire 11 39) * a (.virt 1972) := by
  have c64047 := (publicBatchWrapper86_copies2001 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64048 := (publicBatchWrapper86_copies2001 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64049 := (publicBatchWrapper86_copies2001 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1036_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1036 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1036_7
  simp only [← c64047, ← c64048, ← c64049] at e_1036_7
  have hr := e_1036_7
  linear_combination hr

theorem publicBatchWrapper86_f16975 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1036 35) = a (.wire 11 39) * a (.virt 1973) := by
  have c64050 := (publicBatchWrapper86_copies2001 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64051 := (publicBatchWrapper86_copies2001 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64052 := (publicBatchWrapper86_copies2001 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1036_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1036 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1036_8
  simp only [← c64050, ← c64051, ← c64052] at e_1036_8
  have hr := e_1036_8
  linear_combination hr

theorem publicBatchWrapper86_f16976 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1036 39) = a (.wire 11 39) * a (.virt 1974) := by
  have c64053 := (publicBatchWrapper86_copies2001 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64054 := (publicBatchWrapper86_copies2001 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64055 := (publicBatchWrapper86_copies2001 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1036_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1036 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1036_9
  simp only [← c64053, ← c64054, ← c64055] at e_1036_9
  have hr := e_1036_9
  linear_combination hr

theorem publicBatchWrapper86_f16977 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1036 43) = a (.wire 11 39) * a (.virt 1975) := by
  have c64056 := (publicBatchWrapper86_copies2001 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64057 := (publicBatchWrapper86_copies2001 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64058 := (publicBatchWrapper86_copies2001 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1036_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1036 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1036_10
  simp only [← c64056, ← c64057, ← c64058] at e_1036_10
  have hr := e_1036_10
  linear_combination hr

theorem publicBatchWrapper86_f16978 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1036 47) = a (.wire 11 39) * a (.virt 1976) := by
  have c64059 := (publicBatchWrapper86_copies2001 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64060 := (publicBatchWrapper86_copies2001 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64061 := (publicBatchWrapper86_copies2001 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1036_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1036 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1036_11
  simp only [← c64059, ← c64060, ← c64061] at e_1036_11
  have hr := e_1036_11
  linear_combination hr

theorem publicBatchWrapper86_f16979 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1036 51) = a (.wire 11 39) * a (.virt 1977) := by
  have c64062 := (publicBatchWrapper86_copies2001 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64063 := (publicBatchWrapper86_copies2001 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c64064 := (publicBatchWrapper86_copies2002 a h).1
  have e_1036_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1036 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1036_12
  simp only [← c64062, ← c64063, ← c64064] at e_1036_12
  have hr := e_1036_12
  linear_combination hr

theorem publicBatchWrapper86_f16980 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1036 55) = a (.wire 11 39) * a (.virt 1978) := by
  have c64065 := (publicBatchWrapper86_copies2002 a h).2.1
  have c64066 := (publicBatchWrapper86_copies2002 a h).2.2.1
  have c64067 := (publicBatchWrapper86_copies2002 a h).2.2.2.1
  have e_1036_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1036 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1036_13
  simp only [← c64065, ← c64066, ← c64067] at e_1036_13
  have hr := e_1036_13
  linear_combination hr

theorem publicBatchWrapper86_f16981 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1036 59) = a (.wire 11 39) * a (.virt 1979) := by
  have c64068 := (publicBatchWrapper86_copies2002 a h).2.2.2.2.1
  have c64069 := (publicBatchWrapper86_copies2002 a h).2.2.2.2.2.1
  have c64070 := (publicBatchWrapper86_copies2002 a h).2.2.2.2.2.2.1
  have e_1036_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1036 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1036_14
  simp only [← c64068, ← c64069, ← c64070] at e_1036_14
  have hr := e_1036_14
  linear_combination hr

theorem publicBatchWrapper86_f16982 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1036 63) = a (.wire 11 39) * a (.virt 1980) := by
  have c64071 := (publicBatchWrapper86_copies2002 a h).2.2.2.2.2.2.2.1
  have c64072 := (publicBatchWrapper86_copies2002 a h).2.2.2.2.2.2.2.2.1
  have c64073 := (publicBatchWrapper86_copies2002 a h).2.2.2.2.2.2.2.2.2.1
  have e_1036_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1036 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1036_15
  simp only [← c64071, ← c64072, ← c64073] at e_1036_15
  have hr := e_1036_15
  linear_combination hr

theorem publicBatchWrapper86_f16983 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1036 67) = a (.wire 11 39) * a (.virt 1981) := by
  have c64074 := (publicBatchWrapper86_copies2002 a h).2.2.2.2.2.2.2.2.2.2.1
  have c64075 := (publicBatchWrapper86_copies2002 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c64076 := (publicBatchWrapper86_copies2002 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1036_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1036 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1036_16
  simp only [← c64074, ← c64075, ← c64076] at e_1036_16
  have hr := e_1036_16
  linear_combination hr

theorem publicBatchWrapper86_f16984 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1036 71) = a (.wire 11 39) * a (.virt 1982) := by
  have c64077 := (publicBatchWrapper86_copies2002 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64078 := (publicBatchWrapper86_copies2002 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64079 := (publicBatchWrapper86_copies2002 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1036_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1036 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1036_17
  simp only [← c64077, ← c64078, ← c64079] at e_1036_17
  have hr := e_1036_17
  linear_combination hr

theorem publicBatchWrapper86_f16985 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1036 75) = a (.wire 11 39) * a (.virt 1983) := by
  have c64080 := (publicBatchWrapper86_copies2002 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64081 := (publicBatchWrapper86_copies2002 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64082 := (publicBatchWrapper86_copies2002 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1036_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1036 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1036_18
  simp only [← c64080, ← c64081, ← c64082] at e_1036_18
  have hr := e_1036_18
  linear_combination hr

theorem publicBatchWrapper86_f16986 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1036 79) = a (.wire 11 39) * a (.virt 1984) := by
  have c64083 := (publicBatchWrapper86_copies2002 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64084 := (publicBatchWrapper86_copies2002 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64085 := (publicBatchWrapper86_copies2002 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1036_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1036 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1036_19
  simp only [← c64083, ← c64084, ← c64085] at e_1036_19
  have hr := e_1036_19
  linear_combination hr

theorem publicBatchWrapper86_f16987 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1037 3) = a (.wire 11 39) * a (.virt 1985) := by
  have c64086 := (publicBatchWrapper86_copies2002 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64087 := (publicBatchWrapper86_copies2002 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64088 := (publicBatchWrapper86_copies2002 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1037_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1037 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1037_0
  simp only [← c64086, ← c64087, ← c64088] at e_1037_0
  have hr := e_1037_0
  linear_combination hr

theorem publicBatchWrapper86_f16988 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1037 7) = a (.wire 11 39) * a (.virt 1986) := by
  have c64089 := (publicBatchWrapper86_copies2002 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64090 := (publicBatchWrapper86_copies2002 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64091 := (publicBatchWrapper86_copies2002 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1037_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1037 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1037_1
  simp only [← c64089, ← c64090, ← c64091] at e_1037_1
  have hr := e_1037_1
  linear_combination hr

theorem publicBatchWrapper86_f16989 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1037 11) = a (.wire 11 39) * a (.virt 1987) := by
  have c64092 := (publicBatchWrapper86_copies2002 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64093 := (publicBatchWrapper86_copies2002 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64094 := (publicBatchWrapper86_copies2002 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1037_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1037 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1037_2
  simp only [← c64092, ← c64093, ← c64094] at e_1037_2
  have hr := e_1037_2
  linear_combination hr

theorem publicBatchWrapper86_f16990 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1037 15) = a (.wire 11 39) * a (.virt 1988) := by
  have c64095 := (publicBatchWrapper86_copies2002 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c64096 := (publicBatchWrapper86_copies2003 a h).1
  have c64097 := (publicBatchWrapper86_copies2003 a h).2.1
  have e_1037_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1037 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1037_3
  simp only [← c64095, ← c64096, ← c64097] at e_1037_3
  have hr := e_1037_3
  linear_combination hr

theorem publicBatchWrapper86_f16991 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1037 19) = a (.wire 11 39) * a (.virt 1989) := by
  have c64098 := (publicBatchWrapper86_copies2003 a h).2.2.1
  have c64099 := (publicBatchWrapper86_copies2003 a h).2.2.2.1
  have c64100 := (publicBatchWrapper86_copies2003 a h).2.2.2.2.1
  have e_1037_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1037 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1037_4
  simp only [← c64098, ← c64099, ← c64100] at e_1037_4
  have hr := e_1037_4
  linear_combination hr

theorem publicBatchWrapper86_f16992 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1037 23) = a (.wire 11 39) * a (.virt 1990) := by
  have c64101 := (publicBatchWrapper86_copies2003 a h).2.2.2.2.2.1
  have c64102 := (publicBatchWrapper86_copies2003 a h).2.2.2.2.2.2.1
  have c64103 := (publicBatchWrapper86_copies2003 a h).2.2.2.2.2.2.2.1
  have e_1037_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1037 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1037_5
  simp only [← c64101, ← c64102, ← c64103] at e_1037_5
  have hr := e_1037_5
  linear_combination hr

theorem publicBatchWrapper86_f16993 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1037 27) = a (.wire 11 39) * a (.virt 1991) := by
  have c64104 := (publicBatchWrapper86_copies2003 a h).2.2.2.2.2.2.2.2.1
  have c64105 := (publicBatchWrapper86_copies2003 a h).2.2.2.2.2.2.2.2.2.1
  have c64106 := (publicBatchWrapper86_copies2003 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1037_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1037 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1037_6
  simp only [← c64104, ← c64105, ← c64106] at e_1037_6
  have hr := e_1037_6
  linear_combination hr

theorem publicBatchWrapper86_f16994 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1037 31) = a (.wire 11 39) * a (.virt 1992) := by
  have c64107 := (publicBatchWrapper86_copies2003 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c64108 := (publicBatchWrapper86_copies2003 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64109 := (publicBatchWrapper86_copies2003 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1037_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1037 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1037_7
  simp only [← c64107, ← c64108, ← c64109] at e_1037_7
  have hr := e_1037_7
  linear_combination hr

theorem publicBatchWrapper86_f16995 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1037 35) = a (.wire 11 39) * a (.virt 1993) := by
  have c64110 := (publicBatchWrapper86_copies2003 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64111 := (publicBatchWrapper86_copies2003 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64112 := (publicBatchWrapper86_copies2003 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1037_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1037 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1037_8
  simp only [← c64110, ← c64111, ← c64112] at e_1037_8
  have hr := e_1037_8
  linear_combination hr

theorem publicBatchWrapper86_f16996 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1037 39) = a (.wire 11 39) * a (.virt 1994) := by
  have c64113 := (publicBatchWrapper86_copies2003 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64114 := (publicBatchWrapper86_copies2003 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64115 := (publicBatchWrapper86_copies2003 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1037_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1037 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1037_9
  simp only [← c64113, ← c64114, ← c64115] at e_1037_9
  have hr := e_1037_9
  linear_combination hr

theorem publicBatchWrapper86_f16997 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1037 43) = a (.wire 11 39) * a (.virt 1995) := by
  have c64116 := (publicBatchWrapper86_copies2003 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64117 := (publicBatchWrapper86_copies2003 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64118 := (publicBatchWrapper86_copies2003 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1037_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1037 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1037_10
  simp only [← c64116, ← c64117, ← c64118] at e_1037_10
  have hr := e_1037_10
  linear_combination hr

theorem publicBatchWrapper86_f16998 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1037 47) = a (.wire 11 39) * a (.virt 1996) := by
  have c64119 := (publicBatchWrapper86_copies2003 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64120 := (publicBatchWrapper86_copies2003 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64121 := (publicBatchWrapper86_copies2003 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1037_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1037 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1037_11
  simp only [← c64119, ← c64120, ← c64121] at e_1037_11
  have hr := e_1037_11
  linear_combination hr

theorem publicBatchWrapper86_f16999 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1037 51) = a (.wire 11 39) * a (.virt 1997) := by
  have c64122 := (publicBatchWrapper86_copies2003 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64123 := (publicBatchWrapper86_copies2003 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64124 := (publicBatchWrapper86_copies2003 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1037_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1037 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1037_12
  simp only [← c64122, ← c64123, ← c64124] at e_1037_12
  have hr := e_1037_12
  linear_combination hr

theorem publicBatchWrapper86_f17000 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1037 55) = a (.wire 11 39) * a (.virt 1998) := by
  have c64125 := (publicBatchWrapper86_copies2003 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64126 := (publicBatchWrapper86_copies2003 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64127 := (publicBatchWrapper86_copies2003 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1037_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1037 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1037_13
  simp only [← c64125, ← c64126, ← c64127] at e_1037_13
  have hr := e_1037_13
  linear_combination hr

theorem publicBatchWrapper86_f17001 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1037 59) = a (.wire 11 39) * a (.virt 1999) := by
  have c64128 := (publicBatchWrapper86_copies2004 a h).1
  have c64129 := (publicBatchWrapper86_copies2004 a h).2.1
  have c64130 := (publicBatchWrapper86_copies2004 a h).2.2.1
  have e_1037_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1037 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1037_14
  simp only [← c64128, ← c64129, ← c64130] at e_1037_14
  have hr := e_1037_14
  linear_combination hr

theorem publicBatchWrapper86_f17002 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1037 63) = a (.wire 11 39) * a (.virt 2000) := by
  have c64131 := (publicBatchWrapper86_copies2004 a h).2.2.2.1
  have c64132 := (publicBatchWrapper86_copies2004 a h).2.2.2.2.1
  have c64133 := (publicBatchWrapper86_copies2004 a h).2.2.2.2.2.1
  have e_1037_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1037 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1037_15
  simp only [← c64131, ← c64132, ← c64133] at e_1037_15
  have hr := e_1037_15
  linear_combination hr

theorem publicBatchWrapper86_f17003 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1037 67) = a (.wire 11 39) * a (.virt 2001) := by
  have c64134 := (publicBatchWrapper86_copies2004 a h).2.2.2.2.2.2.1
  have c64135 := (publicBatchWrapper86_copies2004 a h).2.2.2.2.2.2.2.1
  have c64136 := (publicBatchWrapper86_copies2004 a h).2.2.2.2.2.2.2.2.1
  have e_1037_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1037 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1037_16
  simp only [← c64134, ← c64135, ← c64136] at e_1037_16
  have hr := e_1037_16
  linear_combination hr

theorem publicBatchWrapper86_f17004 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1037 71) = a (.wire 11 75) * a (.virt 2170) := by
  have c64137 := (publicBatchWrapper86_copies2004 a h).2.2.2.2.2.2.2.2.2.1
  have c64138 := (publicBatchWrapper86_copies2004 a h).2.2.2.2.2.2.2.2.2.2.1
  have c64139 := (publicBatchWrapper86_copies2004 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1037_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1037 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1037_17
  simp only [← c64137, ← c64138, ← c64139] at e_1037_17
  have hr := e_1037_17
  linear_combination hr

theorem publicBatchWrapper86_f17005 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1037 75) = a (.wire 11 75) * a (.virt 2171) := by
  have c64140 := (publicBatchWrapper86_copies2004 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64141 := (publicBatchWrapper86_copies2004 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64142 := (publicBatchWrapper86_copies2004 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1037_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1037 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1037_18
  simp only [← c64140, ← c64141, ← c64142] at e_1037_18
  have hr := e_1037_18
  linear_combination hr

theorem publicBatchWrapper86_f17006 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1037 79) = a (.wire 11 75) * a (.virt 2172) := by
  have c64143 := (publicBatchWrapper86_copies2004 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64144 := (publicBatchWrapper86_copies2004 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64145 := (publicBatchWrapper86_copies2004 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1037_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1037 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1037_19
  simp only [← c64143, ← c64144, ← c64145] at e_1037_19
  have hr := e_1037_19
  linear_combination hr

theorem publicBatchWrapper86_f17007 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1038 3) = a (.wire 11 75) * a (.virt 2173) := by
  have c64146 := (publicBatchWrapper86_copies2004 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64147 := (publicBatchWrapper86_copies2004 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64148 := (publicBatchWrapper86_copies2004 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1038_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1038 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1038_0
  simp only [← c64146, ← c64147, ← c64148] at e_1038_0
  have hr := e_1038_0
  linear_combination hr

theorem publicBatchWrapper86_f17008 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1038 7) = a (.wire 11 75) * a (.virt 2174) := by
  have c64149 := (publicBatchWrapper86_copies2004 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64150 := (publicBatchWrapper86_copies2004 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64151 := (publicBatchWrapper86_copies2004 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1038_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1038 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1038_1
  simp only [← c64149, ← c64150, ← c64151] at e_1038_1
  have hr := e_1038_1
  linear_combination hr

theorem publicBatchWrapper86_f17009 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1038 11) = a (.wire 11 75) * a (.virt 2175) := by
  have c64152 := (publicBatchWrapper86_copies2004 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64153 := (publicBatchWrapper86_copies2004 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64154 := (publicBatchWrapper86_copies2004 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1038_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1038 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1038_2
  simp only [← c64152, ← c64153, ← c64154] at e_1038_2
  have hr := e_1038_2
  linear_combination hr

theorem publicBatchWrapper86_f17010 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1038 15) = a (.wire 11 75) * a (.virt 2176) := by
  have c64155 := (publicBatchWrapper86_copies2004 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64156 := (publicBatchWrapper86_copies2004 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64157 := (publicBatchWrapper86_copies2004 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1038_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1038 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1038_3
  simp only [← c64155, ← c64156, ← c64157] at e_1038_3
  have hr := e_1038_3
  linear_combination hr

theorem publicBatchWrapper86_f17011 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1038 19) = a (.wire 11 75) * a (.virt 2177) := by
  have c64158 := (publicBatchWrapper86_copies2004 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64159 := (publicBatchWrapper86_copies2004 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c64160 := (publicBatchWrapper86_copies2005 a h).1
  have e_1038_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1038 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1038_4
  simp only [← c64158, ← c64159, ← c64160] at e_1038_4
  have hr := e_1038_4
  linear_combination hr

theorem publicBatchWrapper86_f17012 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1038 23) = a (.wire 11 75) * a (.virt 2178) := by
  have c64161 := (publicBatchWrapper86_copies2005 a h).2.1
  have c64162 := (publicBatchWrapper86_copies2005 a h).2.2.1
  have c64163 := (publicBatchWrapper86_copies2005 a h).2.2.2.1
  have e_1038_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1038 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1038_5
  simp only [← c64161, ← c64162, ← c64163] at e_1038_5
  have hr := e_1038_5
  linear_combination hr

theorem publicBatchWrapper86_f17013 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1038 27) = a (.wire 11 75) * a (.virt 2179) := by
  have c64164 := (publicBatchWrapper86_copies2005 a h).2.2.2.2.1
  have c64165 := (publicBatchWrapper86_copies2005 a h).2.2.2.2.2.1
  have c64166 := (publicBatchWrapper86_copies2005 a h).2.2.2.2.2.2.1
  have e_1038_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1038 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1038_6
  simp only [← c64164, ← c64165, ← c64166] at e_1038_6
  have hr := e_1038_6
  linear_combination hr

theorem publicBatchWrapper86_f17014 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1038 31) = a (.wire 11 75) * a (.virt 2180) := by
  have c64167 := (publicBatchWrapper86_copies2005 a h).2.2.2.2.2.2.2.1
  have c64168 := (publicBatchWrapper86_copies2005 a h).2.2.2.2.2.2.2.2.1
  have c64169 := (publicBatchWrapper86_copies2005 a h).2.2.2.2.2.2.2.2.2.1
  have e_1038_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1038 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1038_7
  simp only [← c64167, ← c64168, ← c64169] at e_1038_7
  have hr := e_1038_7
  linear_combination hr

theorem publicBatchWrapper86_f17015 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1038 35) = a (.wire 11 75) * a (.virt 2181) := by
  have c64170 := (publicBatchWrapper86_copies2005 a h).2.2.2.2.2.2.2.2.2.2.1
  have c64171 := (publicBatchWrapper86_copies2005 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c64172 := (publicBatchWrapper86_copies2005 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1038_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1038 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1038_8
  simp only [← c64170, ← c64171, ← c64172] at e_1038_8
  have hr := e_1038_8
  linear_combination hr

theorem publicBatchWrapper86_f17016 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1038 39) = a (.wire 11 75) * a (.virt 2182) := by
  have c64173 := (publicBatchWrapper86_copies2005 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64174 := (publicBatchWrapper86_copies2005 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64175 := (publicBatchWrapper86_copies2005 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1038_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1038 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1038_9
  simp only [← c64173, ← c64174, ← c64175] at e_1038_9
  have hr := e_1038_9
  linear_combination hr

theorem publicBatchWrapper86_f17017 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1038 43) = a (.wire 11 75) * a (.virt 2183) := by
  have c64176 := (publicBatchWrapper86_copies2005 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64177 := (publicBatchWrapper86_copies2005 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64178 := (publicBatchWrapper86_copies2005 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1038_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1038 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1038_10
  simp only [← c64176, ← c64177, ← c64178] at e_1038_10
  have hr := e_1038_10
  linear_combination hr

theorem publicBatchWrapper86_f17018 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1038 47) = a (.wire 11 75) * a (.virt 2184) := by
  have c64179 := (publicBatchWrapper86_copies2005 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64180 := (publicBatchWrapper86_copies2005 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64181 := (publicBatchWrapper86_copies2005 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1038_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1038 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1038_11
  simp only [← c64179, ← c64180, ← c64181] at e_1038_11
  have hr := e_1038_11
  linear_combination hr

theorem publicBatchWrapper86_f17019 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1038 51) = a (.wire 11 75) * a (.virt 2185) := by
  have c64182 := (publicBatchWrapper86_copies2005 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64183 := (publicBatchWrapper86_copies2005 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64184 := (publicBatchWrapper86_copies2005 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1038_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1038 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1038_12
  simp only [← c64182, ← c64183, ← c64184] at e_1038_12
  have hr := e_1038_12
  linear_combination hr

theorem publicBatchWrapper86_f17020 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1038 55) = a (.wire 11 75) * a (.virt 2186) := by
  have c64185 := (publicBatchWrapper86_copies2005 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64186 := (publicBatchWrapper86_copies2005 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64187 := (publicBatchWrapper86_copies2005 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1038_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1038 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1038_13
  simp only [← c64185, ← c64186, ← c64187] at e_1038_13
  have hr := e_1038_13
  linear_combination hr

theorem publicBatchWrapper86_f17021 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1038 59) = a (.wire 11 75) * a (.virt 2187) := by
  have c64188 := (publicBatchWrapper86_copies2005 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64189 := (publicBatchWrapper86_copies2005 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64190 := (publicBatchWrapper86_copies2005 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1038_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1038 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1038_14
  simp only [← c64188, ← c64189, ← c64190] at e_1038_14
  have hr := e_1038_14
  linear_combination hr

theorem publicBatchWrapper86_f17022 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1038 63) = a (.wire 11 75) * a (.virt 2188) := by
  have c64191 := (publicBatchWrapper86_copies2005 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c64192 := (publicBatchWrapper86_copies2006 a h).1
  have c64193 := (publicBatchWrapper86_copies2006 a h).2.1
  have e_1038_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1038 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1038_15
  simp only [← c64191, ← c64192, ← c64193] at e_1038_15
  have hr := e_1038_15
  linear_combination hr

theorem publicBatchWrapper86_f17023 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1038 67) = a (.wire 11 75) * a (.virt 2189) := by
  have c64194 := (publicBatchWrapper86_copies2006 a h).2.2.1
  have c64195 := (publicBatchWrapper86_copies2006 a h).2.2.2.1
  have c64196 := (publicBatchWrapper86_copies2006 a h).2.2.2.2.1
  have e_1038_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1038 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1038_16
  simp only [← c64194, ← c64195, ← c64196] at e_1038_16
  have hr := e_1038_16
  linear_combination hr

theorem publicBatchWrapper86_f17024 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1038 71) = a (.wire 11 75) * a (.virt 2190) := by
  have c64197 := (publicBatchWrapper86_copies2006 a h).2.2.2.2.2.1
  have c64198 := (publicBatchWrapper86_copies2006 a h).2.2.2.2.2.2.1
  have c64199 := (publicBatchWrapper86_copies2006 a h).2.2.2.2.2.2.2.1
  have e_1038_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1038 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1038_17
  simp only [← c64197, ← c64198, ← c64199] at e_1038_17
  have hr := e_1038_17
  linear_combination hr

theorem publicBatchWrapper86_f17025 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1038 75) = a (.wire 11 75) * a (.virt 2191) := by
  have c64200 := (publicBatchWrapper86_copies2006 a h).2.2.2.2.2.2.2.2.1
  have c64201 := (publicBatchWrapper86_copies2006 a h).2.2.2.2.2.2.2.2.2.1
  have c64202 := (publicBatchWrapper86_copies2006 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1038_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1038 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1038_18
  simp only [← c64200, ← c64201, ← c64202] at e_1038_18
  have hr := e_1038_18
  linear_combination hr

theorem publicBatchWrapper86_f17026 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1038 79) = a (.wire 11 75) * a (.virt 2192) := by
  have c64203 := (publicBatchWrapper86_copies2006 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c64204 := (publicBatchWrapper86_copies2006 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64205 := (publicBatchWrapper86_copies2006 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1038_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1038 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1038_19
  simp only [← c64203, ← c64204, ← c64205] at e_1038_19
  have hr := e_1038_19
  linear_combination hr

theorem publicBatchWrapper86_f17027 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1039 3) = a (.wire 11 75) * a (.virt 2193) := by
  have c64206 := (publicBatchWrapper86_copies2006 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64207 := (publicBatchWrapper86_copies2006 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64208 := (publicBatchWrapper86_copies2006 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1039_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1039 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1039_0
  simp only [← c64206, ← c64207, ← c64208] at e_1039_0
  have hr := e_1039_0
  linear_combination hr

theorem publicBatchWrapper86_f17028 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1039 7) = a (.wire 11 75) * a (.virt 2194) := by
  have c64209 := (publicBatchWrapper86_copies2006 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64210 := (publicBatchWrapper86_copies2006 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64211 := (publicBatchWrapper86_copies2006 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1039_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1039 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1039_1
  simp only [← c64209, ← c64210, ← c64211] at e_1039_1
  have hr := e_1039_1
  linear_combination hr

theorem publicBatchWrapper86_f17029 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1039 11) = a (.wire 11 75) * a (.virt 2195) := by
  have c64212 := (publicBatchWrapper86_copies2006 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64213 := (publicBatchWrapper86_copies2006 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64214 := (publicBatchWrapper86_copies2006 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1039_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1039 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1039_2
  simp only [← c64212, ← c64213, ← c64214] at e_1039_2
  have hr := e_1039_2
  linear_combination hr

theorem publicBatchWrapper86_f17030 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1039 15) = a (.wire 11 75) * a (.virt 2196) := by
  have c64215 := (publicBatchWrapper86_copies2006 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64216 := (publicBatchWrapper86_copies2006 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64217 := (publicBatchWrapper86_copies2006 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1039_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1039 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1039_3
  simp only [← c64215, ← c64216, ← c64217] at e_1039_3
  have hr := e_1039_3
  linear_combination hr

theorem publicBatchWrapper86_f17031 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1039 19) = a (.wire 11 75) * a (.virt 2197) := by
  have c64218 := (publicBatchWrapper86_copies2006 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64219 := (publicBatchWrapper86_copies2006 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64220 := (publicBatchWrapper86_copies2006 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1039_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1039 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1039_4
  simp only [← c64218, ← c64219, ← c64220] at e_1039_4
  have hr := e_1039_4
  linear_combination hr

theorem publicBatchWrapper86_f17032 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1039 23) = a (.wire 11 75) * a (.virt 2198) := by
  have c64221 := (publicBatchWrapper86_copies2006 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64222 := (publicBatchWrapper86_copies2006 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64223 := (publicBatchWrapper86_copies2006 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1039_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1039 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1039_5
  simp only [← c64221, ← c64222, ← c64223] at e_1039_5
  have hr := e_1039_5
  linear_combination hr

theorem publicBatchWrapper86_f17033 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1039 27) = a (.wire 11 75) * a (.virt 2199) := by
  have c64224 := (publicBatchWrapper86_copies2007 a h).1
  have c64225 := (publicBatchWrapper86_copies2007 a h).2.1
  have c64226 := (publicBatchWrapper86_copies2007 a h).2.2.1
  have e_1039_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1039 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1039_6
  simp only [← c64224, ← c64225, ← c64226] at e_1039_6
  have hr := e_1039_6
  linear_combination hr

theorem publicBatchWrapper86_f17034 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1039 31) = a (.wire 11 75) * a (.virt 2200) := by
  have c64227 := (publicBatchWrapper86_copies2007 a h).2.2.2.1
  have c64228 := (publicBatchWrapper86_copies2007 a h).2.2.2.2.1
  have c64229 := (publicBatchWrapper86_copies2007 a h).2.2.2.2.2.1
  have e_1039_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1039 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1039_7
  simp only [← c64227, ← c64228, ← c64229] at e_1039_7
  have hr := e_1039_7
  linear_combination hr

theorem publicBatchWrapper86_f17035 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1039 35) = a (.wire 11 75) * a (.virt 2201) := by
  have c64230 := (publicBatchWrapper86_copies2007 a h).2.2.2.2.2.2.1
  have c64231 := (publicBatchWrapper86_copies2007 a h).2.2.2.2.2.2.2.1
  have c64232 := (publicBatchWrapper86_copies2007 a h).2.2.2.2.2.2.2.2.1
  have e_1039_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1039 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1039_8
  simp only [← c64230, ← c64231, ← c64232] at e_1039_8
  have hr := e_1039_8
  linear_combination hr

theorem publicBatchWrapper86_f17036 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1039 39) = a (.wire 13 31) * a (.virt 2370) := by
  have c64233 := (publicBatchWrapper86_copies2007 a h).2.2.2.2.2.2.2.2.2.1
  have c64234 := (publicBatchWrapper86_copies2007 a h).2.2.2.2.2.2.2.2.2.2.1
  have c64235 := (publicBatchWrapper86_copies2007 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1039_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1039 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1039_9
  simp only [← c64233, ← c64234, ← c64235] at e_1039_9
  have hr := e_1039_9
  linear_combination hr

theorem publicBatchWrapper86_f17037 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1039 43) = a (.wire 13 31) * a (.virt 2371) := by
  have c64236 := (publicBatchWrapper86_copies2007 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64237 := (publicBatchWrapper86_copies2007 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64238 := (publicBatchWrapper86_copies2007 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1039_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1039 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1039_10
  simp only [← c64236, ← c64237, ← c64238] at e_1039_10
  have hr := e_1039_10
  linear_combination hr

theorem publicBatchWrapper86_f17038 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1039 47) = a (.wire 13 31) * a (.virt 2372) := by
  have c64239 := (publicBatchWrapper86_copies2007 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64240 := (publicBatchWrapper86_copies2007 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64241 := (publicBatchWrapper86_copies2007 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1039_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1039 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1039_11
  simp only [← c64239, ← c64240, ← c64241] at e_1039_11
  have hr := e_1039_11
  linear_combination hr

theorem publicBatchWrapper86_f17039 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1039 51) = a (.wire 13 31) * a (.virt 2373) := by
  have c64242 := (publicBatchWrapper86_copies2007 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64243 := (publicBatchWrapper86_copies2007 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64244 := (publicBatchWrapper86_copies2007 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1039_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1039 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1039_12
  simp only [← c64242, ← c64243, ← c64244] at e_1039_12
  have hr := e_1039_12
  linear_combination hr

theorem publicBatchWrapper86_f17040 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1039 55) = a (.wire 13 31) * a (.virt 2374) := by
  have c64245 := (publicBatchWrapper86_copies2007 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64246 := (publicBatchWrapper86_copies2007 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64247 := (publicBatchWrapper86_copies2007 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1039_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1039 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1039_13
  simp only [← c64245, ← c64246, ← c64247] at e_1039_13
  have hr := e_1039_13
  linear_combination hr

theorem publicBatchWrapper86_f17041 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1039 59) = a (.wire 13 31) * a (.virt 2375) := by
  have c64248 := (publicBatchWrapper86_copies2007 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64249 := (publicBatchWrapper86_copies2007 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64250 := (publicBatchWrapper86_copies2007 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1039_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1039 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1039_14
  simp only [← c64248, ← c64249, ← c64250] at e_1039_14
  have hr := e_1039_14
  linear_combination hr

theorem publicBatchWrapper86_f17042 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1039 63) = a (.wire 13 31) * a (.virt 2376) := by
  have c64251 := (publicBatchWrapper86_copies2007 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64252 := (publicBatchWrapper86_copies2007 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64253 := (publicBatchWrapper86_copies2007 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1039_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1039 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1039_15
  simp only [← c64251, ← c64252, ← c64253] at e_1039_15
  have hr := e_1039_15
  linear_combination hr

theorem publicBatchWrapper86_f17043 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1039 67) = a (.wire 13 31) * a (.virt 2377) := by
  have c64254 := (publicBatchWrapper86_copies2007 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64255 := (publicBatchWrapper86_copies2007 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c64256 := (publicBatchWrapper86_copies2008 a h).1
  have e_1039_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1039 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1039_16
  simp only [← c64254, ← c64255, ← c64256] at e_1039_16
  have hr := e_1039_16
  linear_combination hr

theorem publicBatchWrapper86_f17044 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1039 71) = a (.wire 13 31) * a (.virt 2378) := by
  have c64257 := (publicBatchWrapper86_copies2008 a h).2.1
  have c64258 := (publicBatchWrapper86_copies2008 a h).2.2.1
  have c64259 := (publicBatchWrapper86_copies2008 a h).2.2.2.1
  have e_1039_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1039 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1039_17
  simp only [← c64257, ← c64258, ← c64259] at e_1039_17
  have hr := e_1039_17
  linear_combination hr

theorem publicBatchWrapper86_f17045 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1039 75) = a (.wire 13 31) * a (.virt 2379) := by
  have c64260 := (publicBatchWrapper86_copies2008 a h).2.2.2.2.1
  have c64261 := (publicBatchWrapper86_copies2008 a h).2.2.2.2.2.1
  have c64262 := (publicBatchWrapper86_copies2008 a h).2.2.2.2.2.2.1
  have e_1039_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1039 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1039_18
  simp only [← c64260, ← c64261, ← c64262] at e_1039_18
  have hr := e_1039_18
  linear_combination hr

theorem publicBatchWrapper86_f17046 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1039 79) = a (.wire 13 31) * a (.virt 2380) := by
  have c64263 := (publicBatchWrapper86_copies2008 a h).2.2.2.2.2.2.2.1
  have c64264 := (publicBatchWrapper86_copies2008 a h).2.2.2.2.2.2.2.2.1
  have c64265 := (publicBatchWrapper86_copies2008 a h).2.2.2.2.2.2.2.2.2.1
  have e_1039_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1039 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1039_19
  simp only [← c64263, ← c64264, ← c64265] at e_1039_19
  have hr := e_1039_19
  linear_combination hr

theorem publicBatchWrapper86_f17047 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1040 3) = a (.wire 13 31) * a (.virt 2381) := by
  have c64266 := (publicBatchWrapper86_copies2008 a h).2.2.2.2.2.2.2.2.2.2.1
  have c64267 := (publicBatchWrapper86_copies2008 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c64268 := (publicBatchWrapper86_copies2008 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1040_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1040 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1040_0
  simp only [← c64266, ← c64267, ← c64268] at e_1040_0
  have hr := e_1040_0
  linear_combination hr

theorem publicBatchWrapper86_f17048 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1040 7) = a (.wire 13 31) * a (.virt 2382) := by
  have c64269 := (publicBatchWrapper86_copies2008 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64270 := (publicBatchWrapper86_copies2008 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64271 := (publicBatchWrapper86_copies2008 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1040_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1040 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1040_1
  simp only [← c64269, ← c64270, ← c64271] at e_1040_1
  have hr := e_1040_1
  linear_combination hr

theorem publicBatchWrapper86_f17049 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1040 11) = a (.wire 13 31) * a (.virt 2383) := by
  have c64272 := (publicBatchWrapper86_copies2008 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64273 := (publicBatchWrapper86_copies2008 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64274 := (publicBatchWrapper86_copies2008 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1040_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1040 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1040_2
  simp only [← c64272, ← c64273, ← c64274] at e_1040_2
  have hr := e_1040_2
  linear_combination hr

theorem publicBatchWrapper86_f17050 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1040 15) = a (.wire 13 31) * a (.virt 2384) := by
  have c64275 := (publicBatchWrapper86_copies2008 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64276 := (publicBatchWrapper86_copies2008 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64277 := (publicBatchWrapper86_copies2008 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1040_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1040 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1040_3
  simp only [← c64275, ← c64276, ← c64277] at e_1040_3
  have hr := e_1040_3
  linear_combination hr

theorem publicBatchWrapper86_f17051 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1040 19) = a (.wire 13 31) * a (.virt 2385) := by
  have c64278 := (publicBatchWrapper86_copies2008 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64279 := (publicBatchWrapper86_copies2008 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64280 := (publicBatchWrapper86_copies2008 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1040_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1040 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1040_4
  simp only [← c64278, ← c64279, ← c64280] at e_1040_4
  have hr := e_1040_4
  linear_combination hr

theorem publicBatchWrapper86_f17052 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1040 23) = a (.wire 13 31) * a (.virt 2386) := by
  have c64281 := (publicBatchWrapper86_copies2008 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64282 := (publicBatchWrapper86_copies2008 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64283 := (publicBatchWrapper86_copies2008 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1040_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1040 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1040_5
  simp only [← c64281, ← c64282, ← c64283] at e_1040_5
  have hr := e_1040_5
  linear_combination hr

theorem publicBatchWrapper86_f17053 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1040 27) = a (.wire 13 31) * a (.virt 2387) := by
  have c64284 := (publicBatchWrapper86_copies2008 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64285 := (publicBatchWrapper86_copies2008 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64286 := (publicBatchWrapper86_copies2008 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1040_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1040 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1040_6
  simp only [← c64284, ← c64285, ← c64286] at e_1040_6
  have hr := e_1040_6
  linear_combination hr

theorem publicBatchWrapper86_f17054 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1040 31) = a (.wire 13 31) * a (.virt 2388) := by
  have c64287 := (publicBatchWrapper86_copies2008 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c64288 := (publicBatchWrapper86_copies2009 a h).1
  have c64289 := (publicBatchWrapper86_copies2009 a h).2.1
  have e_1040_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1040 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1040_7
  simp only [← c64287, ← c64288, ← c64289] at e_1040_7
  have hr := e_1040_7
  linear_combination hr

theorem publicBatchWrapper86_f17055 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1040 35) = a (.wire 13 31) * a (.virt 2389) := by
  have c64290 := (publicBatchWrapper86_copies2009 a h).2.2.1
  have c64291 := (publicBatchWrapper86_copies2009 a h).2.2.2.1
  have c64292 := (publicBatchWrapper86_copies2009 a h).2.2.2.2.1
  have e_1040_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1040 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1040_8
  simp only [← c64290, ← c64291, ← c64292] at e_1040_8
  have hr := e_1040_8
  linear_combination hr

theorem publicBatchWrapper86_f17056 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1040 39) = a (.wire 13 31) * a (.virt 2390) := by
  have c64293 := (publicBatchWrapper86_copies2009 a h).2.2.2.2.2.1
  have c64294 := (publicBatchWrapper86_copies2009 a h).2.2.2.2.2.2.1
  have c64295 := (publicBatchWrapper86_copies2009 a h).2.2.2.2.2.2.2.1
  have e_1040_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1040 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1040_9
  simp only [← c64293, ← c64294, ← c64295] at e_1040_9
  have hr := e_1040_9
  linear_combination hr

theorem publicBatchWrapper86_f17057 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1040 43) = a (.wire 13 31) * a (.virt 2391) := by
  have c64296 := (publicBatchWrapper86_copies2009 a h).2.2.2.2.2.2.2.2.1
  have c64297 := (publicBatchWrapper86_copies2009 a h).2.2.2.2.2.2.2.2.2.1
  have c64298 := (publicBatchWrapper86_copies2009 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1040_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1040 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1040_10
  simp only [← c64296, ← c64297, ← c64298] at e_1040_10
  have hr := e_1040_10
  linear_combination hr

theorem publicBatchWrapper86_f17058 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1040 47) = a (.wire 13 31) * a (.virt 2392) := by
  have c64299 := (publicBatchWrapper86_copies2009 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c64300 := (publicBatchWrapper86_copies2009 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64301 := (publicBatchWrapper86_copies2009 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1040_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1040 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1040_11
  simp only [← c64299, ← c64300, ← c64301] at e_1040_11
  have hr := e_1040_11
  linear_combination hr

theorem publicBatchWrapper86_f17059 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1040 51) = a (.wire 13 31) * a (.virt 2393) := by
  have c64302 := (publicBatchWrapper86_copies2009 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64303 := (publicBatchWrapper86_copies2009 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64304 := (publicBatchWrapper86_copies2009 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1040_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1040 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1040_12
  simp only [← c64302, ← c64303, ← c64304] at e_1040_12
  have hr := e_1040_12
  linear_combination hr

theorem publicBatchWrapper86_f17060 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1040 55) = a (.wire 13 31) * a (.virt 2394) := by
  have c64305 := (publicBatchWrapper86_copies2009 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64306 := (publicBatchWrapper86_copies2009 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64307 := (publicBatchWrapper86_copies2009 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1040_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1040 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1040_13
  simp only [← c64305, ← c64306, ← c64307] at e_1040_13
  have hr := e_1040_13
  linear_combination hr

theorem publicBatchWrapper86_f17061 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1040 59) = a (.wire 13 31) * a (.virt 2395) := by
  have c64308 := (publicBatchWrapper86_copies2009 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64309 := (publicBatchWrapper86_copies2009 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64310 := (publicBatchWrapper86_copies2009 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1040_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1040 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1040_14
  simp only [← c64308, ← c64309, ← c64310] at e_1040_14
  have hr := e_1040_14
  linear_combination hr

theorem publicBatchWrapper86_f17062 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1040 63) = a (.wire 13 31) * a (.virt 2396) := by
  have c64311 := (publicBatchWrapper86_copies2009 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64312 := (publicBatchWrapper86_copies2009 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64313 := (publicBatchWrapper86_copies2009 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1040_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1040 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1040_15
  simp only [← c64311, ← c64312, ← c64313] at e_1040_15
  have hr := e_1040_15
  linear_combination hr

theorem publicBatchWrapper86_f17063 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1040 67) = a (.wire 13 31) * a (.virt 2397) := by
  have c64314 := (publicBatchWrapper86_copies2009 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64315 := (publicBatchWrapper86_copies2009 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64316 := (publicBatchWrapper86_copies2009 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1040_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1040 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1040_16
  simp only [← c64314, ← c64315, ← c64316] at e_1040_16
  have hr := e_1040_16
  linear_combination hr

theorem publicBatchWrapper86_f17064 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1040 71) = a (.wire 13 31) * a (.virt 2398) := by
  have c64317 := (publicBatchWrapper86_copies2009 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64318 := (publicBatchWrapper86_copies2009 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64319 := (publicBatchWrapper86_copies2009 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1040_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1040 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1040_17
  simp only [← c64317, ← c64318, ← c64319] at e_1040_17
  have hr := e_1040_17
  linear_combination hr

theorem publicBatchWrapper86_f17065 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1040 75) = a (.wire 13 31) * a (.virt 2399) := by
  have c64320 := (publicBatchWrapper86_copies2010 a h).1
  have c64321 := (publicBatchWrapper86_copies2010 a h).2.1
  have c64322 := (publicBatchWrapper86_copies2010 a h).2.2.1
  have e_1040_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1040 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1040_18
  simp only [← c64320, ← c64321, ← c64322] at e_1040_18
  have hr := e_1040_18
  linear_combination hr

theorem publicBatchWrapper86_f17066 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1040 79) = a (.wire 13 31) * a (.virt 2400) := by
  have c64323 := (publicBatchWrapper86_copies2010 a h).2.2.2.1
  have c64324 := (publicBatchWrapper86_copies2010 a h).2.2.2.2.1
  have c64325 := (publicBatchWrapper86_copies2010 a h).2.2.2.2.2.1
  have e_1040_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1040 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1040_19
  simp only [← c64323, ← c64324, ← c64325] at e_1040_19
  have hr := e_1040_19
  linear_combination hr

theorem publicBatchWrapper86_f17067 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1041 3) = a (.wire 13 31) * a (.virt 2401) := by
  have c64326 := (publicBatchWrapper86_copies2010 a h).2.2.2.2.2.2.1
  have c64327 := (publicBatchWrapper86_copies2010 a h).2.2.2.2.2.2.2.1
  have c64328 := (publicBatchWrapper86_copies2010 a h).2.2.2.2.2.2.2.2.1
  have e_1041_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1041 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1041_0
  simp only [← c64326, ← c64327, ← c64328] at e_1041_0
  have hr := e_1041_0
  linear_combination hr

theorem publicBatchWrapper86_f17068 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1041 7) = a (.wire 13 67) * a (.virt 2570) := by
  have c64329 := (publicBatchWrapper86_copies2010 a h).2.2.2.2.2.2.2.2.2.1
  have c64330 := (publicBatchWrapper86_copies2010 a h).2.2.2.2.2.2.2.2.2.2.1
  have c64331 := (publicBatchWrapper86_copies2010 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1041_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1041 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1041_1
  simp only [← c64329, ← c64330, ← c64331] at e_1041_1
  have hr := e_1041_1
  linear_combination hr

theorem publicBatchWrapper86_f17069 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1041 11) = a (.wire 13 67) * a (.virt 2571) := by
  have c64332 := (publicBatchWrapper86_copies2010 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64333 := (publicBatchWrapper86_copies2010 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64334 := (publicBatchWrapper86_copies2010 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1041_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1041 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1041_2
  simp only [← c64332, ← c64333, ← c64334] at e_1041_2
  have hr := e_1041_2
  linear_combination hr

theorem publicBatchWrapper86_f17070 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1041 15) = a (.wire 13 67) * a (.virt 2572) := by
  have c64335 := (publicBatchWrapper86_copies2010 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64336 := (publicBatchWrapper86_copies2010 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64337 := (publicBatchWrapper86_copies2010 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1041_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1041 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1041_3
  simp only [← c64335, ← c64336, ← c64337] at e_1041_3
  have hr := e_1041_3
  linear_combination hr

theorem publicBatchWrapper86_f17071 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1041 19) = a (.wire 13 67) * a (.virt 2573) := by
  have c64338 := (publicBatchWrapper86_copies2010 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64339 := (publicBatchWrapper86_copies2010 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64340 := (publicBatchWrapper86_copies2010 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1041_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1041 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1041_4
  simp only [← c64338, ← c64339, ← c64340] at e_1041_4
  have hr := e_1041_4
  linear_combination hr

theorem publicBatchWrapper86_f17072 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1041 23) = a (.wire 13 67) * a (.virt 2574) := by
  have c64341 := (publicBatchWrapper86_copies2010 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64342 := (publicBatchWrapper86_copies2010 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64343 := (publicBatchWrapper86_copies2010 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1041_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1041 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1041_5
  simp only [← c64341, ← c64342, ← c64343] at e_1041_5
  have hr := e_1041_5
  linear_combination hr

theorem publicBatchWrapper86_f17073 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1041 27) = a (.wire 13 67) * a (.virt 2575) := by
  have c64344 := (publicBatchWrapper86_copies2010 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64345 := (publicBatchWrapper86_copies2010 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64346 := (publicBatchWrapper86_copies2010 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1041_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1041 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1041_6
  simp only [← c64344, ← c64345, ← c64346] at e_1041_6
  have hr := e_1041_6
  linear_combination hr

theorem publicBatchWrapper86_f17074 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1041 31) = a (.wire 13 67) * a (.virt 2576) := by
  have c64347 := (publicBatchWrapper86_copies2010 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64348 := (publicBatchWrapper86_copies2010 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64349 := (publicBatchWrapper86_copies2010 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1041_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1041 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1041_7
  simp only [← c64347, ← c64348, ← c64349] at e_1041_7
  have hr := e_1041_7
  linear_combination hr

theorem publicBatchWrapper86_f17075 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1041 35) = a (.wire 13 67) * a (.virt 2577) := by
  have c64350 := (publicBatchWrapper86_copies2010 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64351 := (publicBatchWrapper86_copies2010 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c64352 := (publicBatchWrapper86_copies2011 a h).1
  have e_1041_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1041 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1041_8
  simp only [← c64350, ← c64351, ← c64352] at e_1041_8
  have hr := e_1041_8
  linear_combination hr

theorem publicBatchWrapper86_f17076 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1041 39) = a (.wire 13 67) * a (.virt 2578) := by
  have c64353 := (publicBatchWrapper86_copies2011 a h).2.1
  have c64354 := (publicBatchWrapper86_copies2011 a h).2.2.1
  have c64355 := (publicBatchWrapper86_copies2011 a h).2.2.2.1
  have e_1041_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1041 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1041_9
  simp only [← c64353, ← c64354, ← c64355] at e_1041_9
  have hr := e_1041_9
  linear_combination hr

theorem publicBatchWrapper86_f17077 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1041 43) = a (.wire 13 67) * a (.virt 2579) := by
  have c64356 := (publicBatchWrapper86_copies2011 a h).2.2.2.2.1
  have c64357 := (publicBatchWrapper86_copies2011 a h).2.2.2.2.2.1
  have c64358 := (publicBatchWrapper86_copies2011 a h).2.2.2.2.2.2.1
  have e_1041_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1041 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1041_10
  simp only [← c64356, ← c64357, ← c64358] at e_1041_10
  have hr := e_1041_10
  linear_combination hr

theorem publicBatchWrapper86_f17078 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1041 47) = a (.wire 13 67) * a (.virt 2580) := by
  have c64359 := (publicBatchWrapper86_copies2011 a h).2.2.2.2.2.2.2.1
  have c64360 := (publicBatchWrapper86_copies2011 a h).2.2.2.2.2.2.2.2.1
  have c64361 := (publicBatchWrapper86_copies2011 a h).2.2.2.2.2.2.2.2.2.1
  have e_1041_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1041 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1041_11
  simp only [← c64359, ← c64360, ← c64361] at e_1041_11
  have hr := e_1041_11
  linear_combination hr

theorem publicBatchWrapper86_f17079 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1041 51) = a (.wire 13 67) * a (.virt 2581) := by
  have c64362 := (publicBatchWrapper86_copies2011 a h).2.2.2.2.2.2.2.2.2.2.1
  have c64363 := (publicBatchWrapper86_copies2011 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c64364 := (publicBatchWrapper86_copies2011 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1041_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1041 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1041_12
  simp only [← c64362, ← c64363, ← c64364] at e_1041_12
  have hr := e_1041_12
  linear_combination hr

theorem publicBatchWrapper86_f17080 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1041 55) = a (.wire 13 67) * a (.virt 2582) := by
  have c64365 := (publicBatchWrapper86_copies2011 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64366 := (publicBatchWrapper86_copies2011 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64367 := (publicBatchWrapper86_copies2011 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1041_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1041 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1041_13
  simp only [← c64365, ← c64366, ← c64367] at e_1041_13
  have hr := e_1041_13
  linear_combination hr

theorem publicBatchWrapper86_f17081 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1041 59) = a (.wire 13 67) * a (.virt 2583) := by
  have c64368 := (publicBatchWrapper86_copies2011 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64369 := (publicBatchWrapper86_copies2011 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64370 := (publicBatchWrapper86_copies2011 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1041_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1041 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1041_14
  simp only [← c64368, ← c64369, ← c64370] at e_1041_14
  have hr := e_1041_14
  linear_combination hr

theorem publicBatchWrapper86_f17082 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1041 63) = a (.wire 13 67) * a (.virt 2584) := by
  have c64371 := (publicBatchWrapper86_copies2011 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64372 := (publicBatchWrapper86_copies2011 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64373 := (publicBatchWrapper86_copies2011 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1041_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1041 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1041_15
  simp only [← c64371, ← c64372, ← c64373] at e_1041_15
  have hr := e_1041_15
  linear_combination hr

theorem publicBatchWrapper86_f17083 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1041 67) = a (.wire 13 67) * a (.virt 2585) := by
  have c64374 := (publicBatchWrapper86_copies2011 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64375 := (publicBatchWrapper86_copies2011 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64376 := (publicBatchWrapper86_copies2011 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1041_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1041 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1041_16
  simp only [← c64374, ← c64375, ← c64376] at e_1041_16
  have hr := e_1041_16
  linear_combination hr

theorem publicBatchWrapper86_f17084 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1041 71) = a (.wire 13 67) * a (.virt 2586) := by
  have c64377 := (publicBatchWrapper86_copies2011 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64378 := (publicBatchWrapper86_copies2011 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64379 := (publicBatchWrapper86_copies2011 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1041_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1041 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1041_17
  simp only [← c64377, ← c64378, ← c64379] at e_1041_17
  have hr := e_1041_17
  linear_combination hr

theorem publicBatchWrapper86_f17085 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1041 75) = a (.wire 13 67) * a (.virt 2587) := by
  have c64380 := (publicBatchWrapper86_copies2011 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64381 := (publicBatchWrapper86_copies2011 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64382 := (publicBatchWrapper86_copies2011 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1041_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1041 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1041_18
  simp only [← c64380, ← c64381, ← c64382] at e_1041_18
  have hr := e_1041_18
  linear_combination hr

theorem publicBatchWrapper86_f17086 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1041 79) = a (.wire 13 67) * a (.virt 2588) := by
  have c64383 := (publicBatchWrapper86_copies2011 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c64384 := (publicBatchWrapper86_copies2012 a h).1
  have c64385 := (publicBatchWrapper86_copies2012 a h).2.1
  have e_1041_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1041 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1041_19
  simp only [← c64383, ← c64384, ← c64385] at e_1041_19
  have hr := e_1041_19
  linear_combination hr

theorem publicBatchWrapper86_f17087 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1042 3) = a (.wire 13 67) * a (.virt 2589) := by
  have c64386 := (publicBatchWrapper86_copies2012 a h).2.2.1
  have c64387 := (publicBatchWrapper86_copies2012 a h).2.2.2.1
  have c64388 := (publicBatchWrapper86_copies2012 a h).2.2.2.2.1
  have e_1042_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1042 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1042_0
  simp only [← c64386, ← c64387, ← c64388] at e_1042_0
  have hr := e_1042_0
  linear_combination hr

theorem publicBatchWrapper86_f17088 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1042 7) = a (.wire 13 67) * a (.virt 2590) := by
  have c64389 := (publicBatchWrapper86_copies2012 a h).2.2.2.2.2.1
  have c64390 := (publicBatchWrapper86_copies2012 a h).2.2.2.2.2.2.1
  have c64391 := (publicBatchWrapper86_copies2012 a h).2.2.2.2.2.2.2.1
  have e_1042_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1042 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1042_1
  simp only [← c64389, ← c64390, ← c64391] at e_1042_1
  have hr := e_1042_1
  linear_combination hr

theorem publicBatchWrapper86_f17089 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1042 11) = a (.wire 13 67) * a (.virt 2591) := by
  have c64392 := (publicBatchWrapper86_copies2012 a h).2.2.2.2.2.2.2.2.1
  have c64393 := (publicBatchWrapper86_copies2012 a h).2.2.2.2.2.2.2.2.2.1
  have c64394 := (publicBatchWrapper86_copies2012 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1042_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1042 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1042_2
  simp only [← c64392, ← c64393, ← c64394] at e_1042_2
  have hr := e_1042_2
  linear_combination hr

theorem publicBatchWrapper86_f17090 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1042 15) = a (.wire 13 67) * a (.virt 2592) := by
  have c64395 := (publicBatchWrapper86_copies2012 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c64396 := (publicBatchWrapper86_copies2012 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64397 := (publicBatchWrapper86_copies2012 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1042_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1042 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1042_3
  simp only [← c64395, ← c64396, ← c64397] at e_1042_3
  have hr := e_1042_3
  linear_combination hr

theorem publicBatchWrapper86_f17091 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1042 19) = a (.wire 13 67) * a (.virt 2593) := by
  have c64398 := (publicBatchWrapper86_copies2012 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64399 := (publicBatchWrapper86_copies2012 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64400 := (publicBatchWrapper86_copies2012 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1042_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1042 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1042_4
  simp only [← c64398, ← c64399, ← c64400] at e_1042_4
  have hr := e_1042_4
  linear_combination hr

theorem publicBatchWrapper86_f17092 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1042 23) = a (.wire 13 67) * a (.virt 2594) := by
  have c64401 := (publicBatchWrapper86_copies2012 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64402 := (publicBatchWrapper86_copies2012 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64403 := (publicBatchWrapper86_copies2012 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1042_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1042 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1042_5
  simp only [← c64401, ← c64402, ← c64403] at e_1042_5
  have hr := e_1042_5
  linear_combination hr

theorem publicBatchWrapper86_f17093 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1042 27) = a (.wire 13 67) * a (.virt 2595) := by
  have c64404 := (publicBatchWrapper86_copies2012 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64405 := (publicBatchWrapper86_copies2012 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64406 := (publicBatchWrapper86_copies2012 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1042_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1042 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1042_6
  simp only [← c64404, ← c64405, ← c64406] at e_1042_6
  have hr := e_1042_6
  linear_combination hr

theorem publicBatchWrapper86_f17094 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1042 31) = a (.wire 13 67) * a (.virt 2596) := by
  have c64407 := (publicBatchWrapper86_copies2012 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64408 := (publicBatchWrapper86_copies2012 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64409 := (publicBatchWrapper86_copies2012 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1042_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1042 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1042_7
  simp only [← c64407, ← c64408, ← c64409] at e_1042_7
  have hr := e_1042_7
  linear_combination hr

theorem publicBatchWrapper86_f17095 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1042 35) = a (.wire 13 67) * a (.virt 2597) := by
  have c64410 := (publicBatchWrapper86_copies2012 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64411 := (publicBatchWrapper86_copies2012 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64412 := (publicBatchWrapper86_copies2012 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1042_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1042 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1042_8
  simp only [← c64410, ← c64411, ← c64412] at e_1042_8
  have hr := e_1042_8
  linear_combination hr

theorem publicBatchWrapper86_f17096 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1042 39) = a (.wire 13 67) * a (.virt 2598) := by
  have c64413 := (publicBatchWrapper86_copies2012 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64414 := (publicBatchWrapper86_copies2012 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64415 := (publicBatchWrapper86_copies2012 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1042_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1042 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1042_9
  simp only [← c64413, ← c64414, ← c64415] at e_1042_9
  have hr := e_1042_9
  linear_combination hr

theorem publicBatchWrapper86_f17097 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1042 43) = a (.wire 13 67) * a (.virt 2599) := by
  have c64416 := (publicBatchWrapper86_copies2013 a h).1
  have c64417 := (publicBatchWrapper86_copies2013 a h).2.1
  have c64418 := (publicBatchWrapper86_copies2013 a h).2.2.1
  have e_1042_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1042 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1042_10
  simp only [← c64416, ← c64417, ← c64418] at e_1042_10
  have hr := e_1042_10
  linear_combination hr

theorem publicBatchWrapper86_f17098 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1042 47) = a (.wire 13 67) * a (.virt 2600) := by
  have c64419 := (publicBatchWrapper86_copies2013 a h).2.2.2.1
  have c64420 := (publicBatchWrapper86_copies2013 a h).2.2.2.2.1
  have c64421 := (publicBatchWrapper86_copies2013 a h).2.2.2.2.2.1
  have e_1042_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1042 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1042_11
  simp only [← c64419, ← c64420, ← c64421] at e_1042_11
  have hr := e_1042_11
  linear_combination hr

theorem publicBatchWrapper86_f17099 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1042 51) = a (.wire 13 67) * a (.virt 2601) := by
  have c64422 := (publicBatchWrapper86_copies2013 a h).2.2.2.2.2.2.1
  have c64423 := (publicBatchWrapper86_copies2013 a h).2.2.2.2.2.2.2.1
  have c64424 := (publicBatchWrapper86_copies2013 a h).2.2.2.2.2.2.2.2.1
  have e_1042_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1042 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1042_12
  simp only [← c64422, ← c64423, ← c64424] at e_1042_12
  have hr := e_1042_12
  linear_combination hr

theorem publicBatchWrapper86_f17100 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1042 55) = a (.wire 16 23) * a (.virt 2770) := by
  have c64425 := (publicBatchWrapper86_copies2013 a h).2.2.2.2.2.2.2.2.2.1
  have c64426 := (publicBatchWrapper86_copies2013 a h).2.2.2.2.2.2.2.2.2.2.1
  have c64427 := (publicBatchWrapper86_copies2013 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1042_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1042 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1042_13
  simp only [← c64425, ← c64426, ← c64427] at e_1042_13
  have hr := e_1042_13
  linear_combination hr

theorem publicBatchWrapper86_f17101 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1042 59) = a (.wire 16 23) * a (.virt 2771) := by
  have c64428 := (publicBatchWrapper86_copies2013 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64429 := (publicBatchWrapper86_copies2013 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64430 := (publicBatchWrapper86_copies2013 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1042_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1042 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1042_14
  simp only [← c64428, ← c64429, ← c64430] at e_1042_14
  have hr := e_1042_14
  linear_combination hr

theorem publicBatchWrapper86_f17102 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1042 63) = a (.wire 16 23) * a (.virt 2772) := by
  have c64431 := (publicBatchWrapper86_copies2013 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64432 := (publicBatchWrapper86_copies2013 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64433 := (publicBatchWrapper86_copies2013 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1042_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1042 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1042_15
  simp only [← c64431, ← c64432, ← c64433] at e_1042_15
  have hr := e_1042_15
  linear_combination hr

theorem publicBatchWrapper86_f17103 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1042 67) = a (.wire 16 23) * a (.virt 2773) := by
  have c64434 := (publicBatchWrapper86_copies2013 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64435 := (publicBatchWrapper86_copies2013 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64436 := (publicBatchWrapper86_copies2013 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1042_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1042 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1042_16
  simp only [← c64434, ← c64435, ← c64436] at e_1042_16
  have hr := e_1042_16
  linear_combination hr

theorem publicBatchWrapper86_f17104 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1042 71) = a (.wire 16 23) * a (.virt 2774) := by
  have c64437 := (publicBatchWrapper86_copies2013 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64438 := (publicBatchWrapper86_copies2013 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64439 := (publicBatchWrapper86_copies2013 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1042_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1042 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1042_17
  simp only [← c64437, ← c64438, ← c64439] at e_1042_17
  have hr := e_1042_17
  linear_combination hr

theorem publicBatchWrapper86_f17105 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1042 75) = a (.wire 16 23) * a (.virt 2775) := by
  have c64440 := (publicBatchWrapper86_copies2013 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64441 := (publicBatchWrapper86_copies2013 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64442 := (publicBatchWrapper86_copies2013 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1042_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1042 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1042_18
  simp only [← c64440, ← c64441, ← c64442] at e_1042_18
  have hr := e_1042_18
  linear_combination hr

theorem publicBatchWrapper86_f17106 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1042 79) = a (.wire 16 23) * a (.virt 2776) := by
  have c64443 := (publicBatchWrapper86_copies2013 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64444 := (publicBatchWrapper86_copies2013 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64445 := (publicBatchWrapper86_copies2013 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1042_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1042 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1042_19
  simp only [← c64443, ← c64444, ← c64445] at e_1042_19
  have hr := e_1042_19
  linear_combination hr

theorem publicBatchWrapper86_f17107 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1043 3) = a (.wire 16 23) * a (.virt 2777) := by
  have c64446 := (publicBatchWrapper86_copies2013 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64447 := (publicBatchWrapper86_copies2013 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c64448 := (publicBatchWrapper86_copies2014 a h).1
  have e_1043_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1043 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1043_0
  simp only [← c64446, ← c64447, ← c64448] at e_1043_0
  have hr := e_1043_0
  linear_combination hr

theorem publicBatchWrapper86_f17108 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1043 7) = a (.wire 16 23) * a (.virt 2778) := by
  have c64449 := (publicBatchWrapper86_copies2014 a h).2.1
  have c64450 := (publicBatchWrapper86_copies2014 a h).2.2.1
  have c64451 := (publicBatchWrapper86_copies2014 a h).2.2.2.1
  have e_1043_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1043 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1043_1
  simp only [← c64449, ← c64450, ← c64451] at e_1043_1
  have hr := e_1043_1
  linear_combination hr

theorem publicBatchWrapper86_f17109 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1043 11) = a (.wire 16 23) * a (.virt 2779) := by
  have c64452 := (publicBatchWrapper86_copies2014 a h).2.2.2.2.1
  have c64453 := (publicBatchWrapper86_copies2014 a h).2.2.2.2.2.1
  have c64454 := (publicBatchWrapper86_copies2014 a h).2.2.2.2.2.2.1
  have e_1043_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1043 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1043_2
  simp only [← c64452, ← c64453, ← c64454] at e_1043_2
  have hr := e_1043_2
  linear_combination hr

theorem publicBatchWrapper86_f17110 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1043 15) = a (.wire 16 23) * a (.virt 2780) := by
  have c64455 := (publicBatchWrapper86_copies2014 a h).2.2.2.2.2.2.2.1
  have c64456 := (publicBatchWrapper86_copies2014 a h).2.2.2.2.2.2.2.2.1
  have c64457 := (publicBatchWrapper86_copies2014 a h).2.2.2.2.2.2.2.2.2.1
  have e_1043_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1043 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1043_3
  simp only [← c64455, ← c64456, ← c64457] at e_1043_3
  have hr := e_1043_3
  linear_combination hr

theorem publicBatchWrapper86_f17111 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1043 19) = a (.wire 16 23) * a (.virt 2781) := by
  have c64458 := (publicBatchWrapper86_copies2014 a h).2.2.2.2.2.2.2.2.2.2.1
  have c64459 := (publicBatchWrapper86_copies2014 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c64460 := (publicBatchWrapper86_copies2014 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1043_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1043 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1043_4
  simp only [← c64458, ← c64459, ← c64460] at e_1043_4
  have hr := e_1043_4
  linear_combination hr

theorem publicBatchWrapper86_f17112 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1043 23) = a (.wire 16 23) * a (.virt 2782) := by
  have c64461 := (publicBatchWrapper86_copies2014 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64462 := (publicBatchWrapper86_copies2014 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64463 := (publicBatchWrapper86_copies2014 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1043_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1043 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1043_5
  simp only [← c64461, ← c64462, ← c64463] at e_1043_5
  have hr := e_1043_5
  linear_combination hr

theorem publicBatchWrapper86_f17113 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1043 27) = a (.wire 16 23) * a (.virt 2783) := by
  have c64464 := (publicBatchWrapper86_copies2014 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64465 := (publicBatchWrapper86_copies2014 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64466 := (publicBatchWrapper86_copies2014 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1043_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1043 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1043_6
  simp only [← c64464, ← c64465, ← c64466] at e_1043_6
  have hr := e_1043_6
  linear_combination hr

theorem publicBatchWrapper86_f17114 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1043 31) = a (.wire 16 23) * a (.virt 2784) := by
  have c64467 := (publicBatchWrapper86_copies2014 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64468 := (publicBatchWrapper86_copies2014 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64469 := (publicBatchWrapper86_copies2014 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1043_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1043 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1043_7
  simp only [← c64467, ← c64468, ← c64469] at e_1043_7
  have hr := e_1043_7
  linear_combination hr

theorem publicBatchWrapper86_f17115 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1043 35) = a (.wire 16 23) * a (.virt 2785) := by
  have c64470 := (publicBatchWrapper86_copies2014 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64471 := (publicBatchWrapper86_copies2014 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64472 := (publicBatchWrapper86_copies2014 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1043_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1043 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1043_8
  simp only [← c64470, ← c64471, ← c64472] at e_1043_8
  have hr := e_1043_8
  linear_combination hr

theorem publicBatchWrapper86_f17116 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1043 39) = a (.wire 16 23) * a (.virt 2786) := by
  have c64473 := (publicBatchWrapper86_copies2014 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64474 := (publicBatchWrapper86_copies2014 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64475 := (publicBatchWrapper86_copies2014 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1043_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1043 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1043_9
  simp only [← c64473, ← c64474, ← c64475] at e_1043_9
  have hr := e_1043_9
  linear_combination hr

theorem publicBatchWrapper86_f17117 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1043 43) = a (.wire 16 23) * a (.virt 2787) := by
  have c64476 := (publicBatchWrapper86_copies2014 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64477 := (publicBatchWrapper86_copies2014 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64478 := (publicBatchWrapper86_copies2014 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1043_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1043 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1043_10
  simp only [← c64476, ← c64477, ← c64478] at e_1043_10
  have hr := e_1043_10
  linear_combination hr

theorem publicBatchWrapper86_f17118 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1043 47) = a (.wire 16 23) * a (.virt 2788) := by
  have c64479 := (publicBatchWrapper86_copies2014 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c64480 := (publicBatchWrapper86_copies2015 a h).1
  have c64481 := (publicBatchWrapper86_copies2015 a h).2.1
  have e_1043_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1043 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1043_11
  simp only [← c64479, ← c64480, ← c64481] at e_1043_11
  have hr := e_1043_11
  linear_combination hr

theorem publicBatchWrapper86_f17119 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1043 51) = a (.wire 16 23) * a (.virt 2789) := by
  have c64482 := (publicBatchWrapper86_copies2015 a h).2.2.1
  have c64483 := (publicBatchWrapper86_copies2015 a h).2.2.2.1
  have c64484 := (publicBatchWrapper86_copies2015 a h).2.2.2.2.1
  have e_1043_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1043 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1043_12
  simp only [← c64482, ← c64483, ← c64484] at e_1043_12
  have hr := e_1043_12
  linear_combination hr

theorem publicBatchWrapper86_f17120 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1043 55) = a (.wire 16 23) * a (.virt 2790) := by
  have c64485 := (publicBatchWrapper86_copies2015 a h).2.2.2.2.2.1
  have c64486 := (publicBatchWrapper86_copies2015 a h).2.2.2.2.2.2.1
  have c64487 := (publicBatchWrapper86_copies2015 a h).2.2.2.2.2.2.2.1
  have e_1043_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1043 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1043_13
  simp only [← c64485, ← c64486, ← c64487] at e_1043_13
  have hr := e_1043_13
  linear_combination hr

theorem publicBatchWrapper86_f17121 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1043 59) = a (.wire 16 23) * a (.virt 2791) := by
  have c64488 := (publicBatchWrapper86_copies2015 a h).2.2.2.2.2.2.2.2.1
  have c64489 := (publicBatchWrapper86_copies2015 a h).2.2.2.2.2.2.2.2.2.1
  have c64490 := (publicBatchWrapper86_copies2015 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1043_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1043 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1043_14
  simp only [← c64488, ← c64489, ← c64490] at e_1043_14
  have hr := e_1043_14
  linear_combination hr

theorem publicBatchWrapper86_f17122 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1043 63) = a (.wire 16 23) * a (.virt 2792) := by
  have c64491 := (publicBatchWrapper86_copies2015 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c64492 := (publicBatchWrapper86_copies2015 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64493 := (publicBatchWrapper86_copies2015 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1043_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1043 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1043_15
  simp only [← c64491, ← c64492, ← c64493] at e_1043_15
  have hr := e_1043_15
  linear_combination hr

theorem publicBatchWrapper86_f17123 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1043 67) = a (.wire 16 23) * a (.virt 2793) := by
  have c64494 := (publicBatchWrapper86_copies2015 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64495 := (publicBatchWrapper86_copies2015 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64496 := (publicBatchWrapper86_copies2015 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1043_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1043 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1043_16
  simp only [← c64494, ← c64495, ← c64496] at e_1043_16
  have hr := e_1043_16
  linear_combination hr

theorem publicBatchWrapper86_f17124 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1043 71) = a (.wire 16 23) * a (.virt 2794) := by
  have c64497 := (publicBatchWrapper86_copies2015 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64498 := (publicBatchWrapper86_copies2015 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64499 := (publicBatchWrapper86_copies2015 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1043_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1043 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1043_17
  simp only [← c64497, ← c64498, ← c64499] at e_1043_17
  have hr := e_1043_17
  linear_combination hr

theorem publicBatchWrapper86_f17125 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1043 75) = a (.wire 16 23) * a (.virt 2795) := by
  have c64500 := (publicBatchWrapper86_copies2015 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64501 := (publicBatchWrapper86_copies2015 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64502 := (publicBatchWrapper86_copies2015 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1043_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1043 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1043_18
  simp only [← c64500, ← c64501, ← c64502] at e_1043_18
  have hr := e_1043_18
  linear_combination hr

theorem publicBatchWrapper86_f17126 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1043 79) = a (.wire 16 23) * a (.virt 2796) := by
  have c64503 := (publicBatchWrapper86_copies2015 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64504 := (publicBatchWrapper86_copies2015 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64505 := (publicBatchWrapper86_copies2015 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1043_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1043 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1043_19
  simp only [← c64503, ← c64504, ← c64505] at e_1043_19
  have hr := e_1043_19
  linear_combination hr

theorem publicBatchWrapper86_f17127 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1044 3) = a (.wire 16 23) * a (.virt 2797) := by
  have c64506 := (publicBatchWrapper86_copies2015 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64507 := (publicBatchWrapper86_copies2015 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64508 := (publicBatchWrapper86_copies2015 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1044_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1044 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1044_0
  simp only [← c64506, ← c64507, ← c64508] at e_1044_0
  have hr := e_1044_0
  linear_combination hr

theorem publicBatchWrapper86_f17128 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1044 7) = a (.wire 16 23) * a (.virt 2798) := by
  have c64509 := (publicBatchWrapper86_copies2015 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64510 := (publicBatchWrapper86_copies2015 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64511 := (publicBatchWrapper86_copies2015 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1044_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1044 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1044_1
  simp only [← c64509, ← c64510, ← c64511] at e_1044_1
  have hr := e_1044_1
  linear_combination hr

theorem publicBatchWrapper86_f17129 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1044 11) = a (.wire 16 23) * a (.virt 2799) := by
  have c64512 := (publicBatchWrapper86_copies2016 a h).1
  have c64513 := (publicBatchWrapper86_copies2016 a h).2.1
  have c64514 := (publicBatchWrapper86_copies2016 a h).2.2.1
  have e_1044_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1044 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1044_2
  simp only [← c64512, ← c64513, ← c64514] at e_1044_2
  have hr := e_1044_2
  linear_combination hr

theorem publicBatchWrapper86_f17130 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1044 15) = a (.wire 16 23) * a (.virt 2800) := by
  have c64515 := (publicBatchWrapper86_copies2016 a h).2.2.2.1
  have c64516 := (publicBatchWrapper86_copies2016 a h).2.2.2.2.1
  have c64517 := (publicBatchWrapper86_copies2016 a h).2.2.2.2.2.1
  have e_1044_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1044 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1044_3
  simp only [← c64515, ← c64516, ← c64517] at e_1044_3
  have hr := e_1044_3
  linear_combination hr

theorem publicBatchWrapper86_f17131 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1044 19) = a (.wire 16 23) * a (.virt 2801) := by
  have c64518 := (publicBatchWrapper86_copies2016 a h).2.2.2.2.2.2.1
  have c64519 := (publicBatchWrapper86_copies2016 a h).2.2.2.2.2.2.2.1
  have c64520 := (publicBatchWrapper86_copies2016 a h).2.2.2.2.2.2.2.2.1
  have e_1044_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1044 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1044_4
  simp only [← c64518, ← c64519, ← c64520] at e_1044_4
  have hr := e_1044_4
  linear_combination hr

theorem publicBatchWrapper86_f17132 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1044 23) = a (.wire 16 59) * a (.virt 2970) := by
  have c64521 := (publicBatchWrapper86_copies2016 a h).2.2.2.2.2.2.2.2.2.1
  have c64522 := (publicBatchWrapper86_copies2016 a h).2.2.2.2.2.2.2.2.2.2.1
  have c64523 := (publicBatchWrapper86_copies2016 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1044_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1044 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1044_5
  simp only [← c64521, ← c64522, ← c64523] at e_1044_5
  have hr := e_1044_5
  linear_combination hr

theorem publicBatchWrapper86_f17133 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1044 27) = a (.wire 16 59) * a (.virt 2971) := by
  have c64524 := (publicBatchWrapper86_copies2016 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64525 := (publicBatchWrapper86_copies2016 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64526 := (publicBatchWrapper86_copies2016 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1044_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1044 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1044_6
  simp only [← c64524, ← c64525, ← c64526] at e_1044_6
  have hr := e_1044_6
  linear_combination hr

theorem publicBatchWrapper86_f17134 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1044 31) = a (.wire 16 59) * a (.virt 2972) := by
  have c64527 := (publicBatchWrapper86_copies2016 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64528 := (publicBatchWrapper86_copies2016 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64529 := (publicBatchWrapper86_copies2016 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1044_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1044 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1044_7
  simp only [← c64527, ← c64528, ← c64529] at e_1044_7
  have hr := e_1044_7
  linear_combination hr

theorem publicBatchWrapper86_f17135 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1044 35) = a (.wire 16 59) * a (.virt 2973) := by
  have c64530 := (publicBatchWrapper86_copies2016 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64531 := (publicBatchWrapper86_copies2016 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64532 := (publicBatchWrapper86_copies2016 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1044_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1044 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1044_8
  simp only [← c64530, ← c64531, ← c64532] at e_1044_8
  have hr := e_1044_8
  linear_combination hr

theorem publicBatchWrapper86_f17136 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1044 39) = a (.wire 16 59) * a (.virt 2974) := by
  have c64533 := (publicBatchWrapper86_copies2016 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64534 := (publicBatchWrapper86_copies2016 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64535 := (publicBatchWrapper86_copies2016 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1044_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1044 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1044_9
  simp only [← c64533, ← c64534, ← c64535] at e_1044_9
  have hr := e_1044_9
  linear_combination hr

theorem publicBatchWrapper86_f17137 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1044 43) = a (.wire 16 59) * a (.virt 2975) := by
  have c64536 := (publicBatchWrapper86_copies2016 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64537 := (publicBatchWrapper86_copies2016 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64538 := (publicBatchWrapper86_copies2016 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1044_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1044 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1044_10
  simp only [← c64536, ← c64537, ← c64538] at e_1044_10
  have hr := e_1044_10
  linear_combination hr

theorem publicBatchWrapper86_f17138 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1044 47) = a (.wire 16 59) * a (.virt 2976) := by
  have c64539 := (publicBatchWrapper86_copies2016 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64540 := (publicBatchWrapper86_copies2016 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64541 := (publicBatchWrapper86_copies2016 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1044_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1044 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1044_11
  simp only [← c64539, ← c64540, ← c64541] at e_1044_11
  have hr := e_1044_11
  linear_combination hr

theorem publicBatchWrapper86_f17139 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1044 51) = a (.wire 16 59) * a (.virt 2977) := by
  have c64542 := (publicBatchWrapper86_copies2016 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64543 := (publicBatchWrapper86_copies2016 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c64544 := (publicBatchWrapper86_copies2017 a h).1
  have e_1044_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1044 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1044_12
  simp only [← c64542, ← c64543, ← c64544] at e_1044_12
  have hr := e_1044_12
  linear_combination hr

theorem publicBatchWrapper86_f17140 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1044 55) = a (.wire 16 59) * a (.virt 2978) := by
  have c64545 := (publicBatchWrapper86_copies2017 a h).2.1
  have c64546 := (publicBatchWrapper86_copies2017 a h).2.2.1
  have c64547 := (publicBatchWrapper86_copies2017 a h).2.2.2.1
  have e_1044_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1044 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1044_13
  simp only [← c64545, ← c64546, ← c64547] at e_1044_13
  have hr := e_1044_13
  linear_combination hr

theorem publicBatchWrapper86_f17141 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1044 59) = a (.wire 16 59) * a (.virt 2979) := by
  have c64548 := (publicBatchWrapper86_copies2017 a h).2.2.2.2.1
  have c64549 := (publicBatchWrapper86_copies2017 a h).2.2.2.2.2.1
  have c64550 := (publicBatchWrapper86_copies2017 a h).2.2.2.2.2.2.1
  have e_1044_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1044 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1044_14
  simp only [← c64548, ← c64549, ← c64550] at e_1044_14
  have hr := e_1044_14
  linear_combination hr

theorem publicBatchWrapper86_f17142 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1044 63) = a (.wire 16 59) * a (.virt 2980) := by
  have c64551 := (publicBatchWrapper86_copies2017 a h).2.2.2.2.2.2.2.1
  have c64552 := (publicBatchWrapper86_copies2017 a h).2.2.2.2.2.2.2.2.1
  have c64553 := (publicBatchWrapper86_copies2017 a h).2.2.2.2.2.2.2.2.2.1
  have e_1044_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1044 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1044_15
  simp only [← c64551, ← c64552, ← c64553] at e_1044_15
  have hr := e_1044_15
  linear_combination hr

theorem publicBatchWrapper86_f17143 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1044 67) = a (.wire 16 59) * a (.virt 2981) := by
  have c64554 := (publicBatchWrapper86_copies2017 a h).2.2.2.2.2.2.2.2.2.2.1
  have c64555 := (publicBatchWrapper86_copies2017 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c64556 := (publicBatchWrapper86_copies2017 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1044_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1044 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1044_16
  simp only [← c64554, ← c64555, ← c64556] at e_1044_16
  have hr := e_1044_16
  linear_combination hr

theorem publicBatchWrapper86_f17144 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1044 71) = a (.wire 16 59) * a (.virt 2982) := by
  have c64557 := (publicBatchWrapper86_copies2017 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64558 := (publicBatchWrapper86_copies2017 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64559 := (publicBatchWrapper86_copies2017 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1044_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1044 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1044_17
  simp only [← c64557, ← c64558, ← c64559] at e_1044_17
  have hr := e_1044_17
  linear_combination hr

theorem publicBatchWrapper86_f17145 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1044 75) = a (.wire 16 59) * a (.virt 2983) := by
  have c64560 := (publicBatchWrapper86_copies2017 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64561 := (publicBatchWrapper86_copies2017 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64562 := (publicBatchWrapper86_copies2017 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1044_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1044 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1044_18
  simp only [← c64560, ← c64561, ← c64562] at e_1044_18
  have hr := e_1044_18
  linear_combination hr

theorem publicBatchWrapper86_f17146 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1044 79) = a (.wire 16 59) * a (.virt 2984) := by
  have c64563 := (publicBatchWrapper86_copies2017 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64564 := (publicBatchWrapper86_copies2017 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64565 := (publicBatchWrapper86_copies2017 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1044_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1044 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1044_19
  simp only [← c64563, ← c64564, ← c64565] at e_1044_19
  have hr := e_1044_19
  linear_combination hr

theorem publicBatchWrapper86_f17147 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1045 3) = a (.wire 16 59) * a (.virt 2985) := by
  have c64566 := (publicBatchWrapper86_copies2017 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64567 := (publicBatchWrapper86_copies2017 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64568 := (publicBatchWrapper86_copies2017 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1045_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1045 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1045_0
  simp only [← c64566, ← c64567, ← c64568] at e_1045_0
  have hr := e_1045_0
  linear_combination hr

theorem publicBatchWrapper86_f17148 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1045 7) = a (.wire 16 59) * a (.virt 2986) := by
  have c64569 := (publicBatchWrapper86_copies2017 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64570 := (publicBatchWrapper86_copies2017 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64571 := (publicBatchWrapper86_copies2017 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1045_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1045 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1045_1
  simp only [← c64569, ← c64570, ← c64571] at e_1045_1
  have hr := e_1045_1
  linear_combination hr

theorem publicBatchWrapper86_f17149 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1045 11) = a (.wire 16 59) * a (.virt 2987) := by
  have c64572 := (publicBatchWrapper86_copies2017 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64573 := (publicBatchWrapper86_copies2017 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64574 := (publicBatchWrapper86_copies2017 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1045_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1045 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1045_2
  simp only [← c64572, ← c64573, ← c64574] at e_1045_2
  have hr := e_1045_2
  linear_combination hr

theorem publicBatchWrapper86_f17150 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1045 15) = a (.wire 16 59) * a (.virt 2988) := by
  have c64575 := (publicBatchWrapper86_copies2017 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c64576 := (publicBatchWrapper86_copies2018 a h).1
  have c64577 := (publicBatchWrapper86_copies2018 a h).2.1
  have e_1045_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1045 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1045_3
  simp only [← c64575, ← c64576, ← c64577] at e_1045_3
  have hr := e_1045_3
  linear_combination hr

theorem publicBatchWrapper86_f17151 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1045 19) = a (.wire 16 59) * a (.virt 2989) := by
  have c64578 := (publicBatchWrapper86_copies2018 a h).2.2.1
  have c64579 := (publicBatchWrapper86_copies2018 a h).2.2.2.1
  have c64580 := (publicBatchWrapper86_copies2018 a h).2.2.2.2.1
  have e_1045_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1045 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1045_4
  simp only [← c64578, ← c64579, ← c64580] at e_1045_4
  have hr := e_1045_4
  linear_combination hr

theorem publicBatchWrapper86_f17152 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1045 23) = a (.wire 16 59) * a (.virt 2990) := by
  have c64581 := (publicBatchWrapper86_copies2018 a h).2.2.2.2.2.1
  have c64582 := (publicBatchWrapper86_copies2018 a h).2.2.2.2.2.2.1
  have c64583 := (publicBatchWrapper86_copies2018 a h).2.2.2.2.2.2.2.1
  have e_1045_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1045 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1045_5
  simp only [← c64581, ← c64582, ← c64583] at e_1045_5
  have hr := e_1045_5
  linear_combination hr

theorem publicBatchWrapper86_f17153 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1045 27) = a (.wire 16 59) * a (.virt 2991) := by
  have c64584 := (publicBatchWrapper86_copies2018 a h).2.2.2.2.2.2.2.2.1
  have c64585 := (publicBatchWrapper86_copies2018 a h).2.2.2.2.2.2.2.2.2.1
  have c64586 := (publicBatchWrapper86_copies2018 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1045_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1045 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1045_6
  simp only [← c64584, ← c64585, ← c64586] at e_1045_6
  have hr := e_1045_6
  linear_combination hr

theorem publicBatchWrapper86_f17154 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1045 31) = a (.wire 16 59) * a (.virt 2992) := by
  have c64587 := (publicBatchWrapper86_copies2018 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c64588 := (publicBatchWrapper86_copies2018 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64589 := (publicBatchWrapper86_copies2018 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1045_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1045 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1045_7
  simp only [← c64587, ← c64588, ← c64589] at e_1045_7
  have hr := e_1045_7
  linear_combination hr

theorem publicBatchWrapper86_f17155 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1045 35) = a (.wire 16 59) * a (.virt 2993) := by
  have c64590 := (publicBatchWrapper86_copies2018 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64591 := (publicBatchWrapper86_copies2018 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64592 := (publicBatchWrapper86_copies2018 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1045_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1045 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1045_8
  simp only [← c64590, ← c64591, ← c64592] at e_1045_8
  have hr := e_1045_8
  linear_combination hr

theorem publicBatchWrapper86_f17156 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1045 39) = a (.wire 16 59) * a (.virt 2994) := by
  have c64593 := (publicBatchWrapper86_copies2018 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64594 := (publicBatchWrapper86_copies2018 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64595 := (publicBatchWrapper86_copies2018 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1045_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1045 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1045_9
  simp only [← c64593, ← c64594, ← c64595] at e_1045_9
  have hr := e_1045_9
  linear_combination hr

theorem publicBatchWrapper86_f17157 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1045 43) = a (.wire 16 59) * a (.virt 2995) := by
  have c64596 := (publicBatchWrapper86_copies2018 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64597 := (publicBatchWrapper86_copies2018 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64598 := (publicBatchWrapper86_copies2018 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1045_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1045 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1045_10
  simp only [← c64596, ← c64597, ← c64598] at e_1045_10
  have hr := e_1045_10
  linear_combination hr

theorem publicBatchWrapper86_f17158 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1045 47) = a (.wire 16 59) * a (.virt 2996) := by
  have c64599 := (publicBatchWrapper86_copies2018 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64600 := (publicBatchWrapper86_copies2018 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64601 := (publicBatchWrapper86_copies2018 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1045_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1045 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1045_11
  simp only [← c64599, ← c64600, ← c64601] at e_1045_11
  have hr := e_1045_11
  linear_combination hr

theorem publicBatchWrapper86_f17159 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1045 51) = a (.wire 16 59) * a (.virt 2997) := by
  have c64602 := (publicBatchWrapper86_copies2018 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64603 := (publicBatchWrapper86_copies2018 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64604 := (publicBatchWrapper86_copies2018 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1045_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1045 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1045_12
  simp only [← c64602, ← c64603, ← c64604] at e_1045_12
  have hr := e_1045_12
  linear_combination hr

theorem publicBatchWrapper86_f17160 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1045 55) = a (.wire 16 59) * a (.virt 2998) := by
  have c64605 := (publicBatchWrapper86_copies2018 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64606 := (publicBatchWrapper86_copies2018 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64607 := (publicBatchWrapper86_copies2018 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1045_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1045 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1045_13
  simp only [← c64605, ← c64606, ← c64607] at e_1045_13
  have hr := e_1045_13
  linear_combination hr

theorem publicBatchWrapper86_f17161 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1045 59) = a (.wire 16 59) * a (.virt 2999) := by
  have c64608 := (publicBatchWrapper86_copies2019 a h).1
  have c64609 := (publicBatchWrapper86_copies2019 a h).2.1
  have c64610 := (publicBatchWrapper86_copies2019 a h).2.2.1
  have e_1045_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1045 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1045_14
  simp only [← c64608, ← c64609, ← c64610] at e_1045_14
  have hr := e_1045_14
  linear_combination hr

theorem publicBatchWrapper86_f17162 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1045 63) = a (.wire 16 59) * a (.virt 3000) := by
  have c64611 := (publicBatchWrapper86_copies2019 a h).2.2.2.1
  have c64612 := (publicBatchWrapper86_copies2019 a h).2.2.2.2.1
  have c64613 := (publicBatchWrapper86_copies2019 a h).2.2.2.2.2.1
  have e_1045_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1045 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1045_15
  simp only [← c64611, ← c64612, ← c64613] at e_1045_15
  have hr := e_1045_15
  linear_combination hr

theorem publicBatchWrapper86_f17163 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1045 67) = a (.wire 16 59) * a (.virt 3001) := by
  have c64614 := (publicBatchWrapper86_copies2019 a h).2.2.2.2.2.2.1
  have c64615 := (publicBatchWrapper86_copies2019 a h).2.2.2.2.2.2.2.1
  have c64616 := (publicBatchWrapper86_copies2019 a h).2.2.2.2.2.2.2.2.1
  have e_1045_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1045 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1045_16
  simp only [← c64614, ← c64615, ← c64616] at e_1045_16
  have hr := e_1045_16
  linear_combination hr

theorem publicBatchWrapper86_f17164 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1045 71) = a (.wire 18 15) * a (.virt 3170) := by
  have c64617 := (publicBatchWrapper86_copies2019 a h).2.2.2.2.2.2.2.2.2.1
  have c64618 := (publicBatchWrapper86_copies2019 a h).2.2.2.2.2.2.2.2.2.2.1
  have c64619 := (publicBatchWrapper86_copies2019 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1045_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1045 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1045_17
  simp only [← c64617, ← c64618, ← c64619] at e_1045_17
  have hr := e_1045_17
  linear_combination hr

theorem publicBatchWrapper86_f17165 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1045 75) = a (.wire 18 15) * a (.virt 3171) := by
  have c64620 := (publicBatchWrapper86_copies2019 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64621 := (publicBatchWrapper86_copies2019 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64622 := (publicBatchWrapper86_copies2019 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1045_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1045 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1045_18
  simp only [← c64620, ← c64621, ← c64622] at e_1045_18
  have hr := e_1045_18
  linear_combination hr

theorem publicBatchWrapper86_f17166 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1045 79) = a (.wire 18 15) * a (.virt 3172) := by
  have c64623 := (publicBatchWrapper86_copies2019 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64624 := (publicBatchWrapper86_copies2019 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64625 := (publicBatchWrapper86_copies2019 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1045_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1045 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1045_19
  simp only [← c64623, ← c64624, ← c64625] at e_1045_19
  have hr := e_1045_19
  linear_combination hr

theorem publicBatchWrapper86_f17167 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1046 3) = a (.wire 18 15) * a (.virt 3173) := by
  have c64626 := (publicBatchWrapper86_copies2019 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64627 := (publicBatchWrapper86_copies2019 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64628 := (publicBatchWrapper86_copies2019 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1046_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1046 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1046_0
  simp only [← c64626, ← c64627, ← c64628] at e_1046_0
  have hr := e_1046_0
  linear_combination hr

theorem publicBatchWrapper86_f17168 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1046 7) = a (.wire 18 15) * a (.virt 3174) := by
  have c64629 := (publicBatchWrapper86_copies2019 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64630 := (publicBatchWrapper86_copies2019 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64631 := (publicBatchWrapper86_copies2019 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1046_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1046 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1046_1
  simp only [← c64629, ← c64630, ← c64631] at e_1046_1
  have hr := e_1046_1
  linear_combination hr

theorem publicBatchWrapper86_f17169 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1046 11) = a (.wire 18 15) * a (.virt 3175) := by
  have c64632 := (publicBatchWrapper86_copies2019 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64633 := (publicBatchWrapper86_copies2019 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64634 := (publicBatchWrapper86_copies2019 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1046_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1046 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1046_2
  simp only [← c64632, ← c64633, ← c64634] at e_1046_2
  have hr := e_1046_2
  linear_combination hr

theorem publicBatchWrapper86_f17170 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1046 15) = a (.wire 18 15) * a (.virt 3176) := by
  have c64635 := (publicBatchWrapper86_copies2019 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64636 := (publicBatchWrapper86_copies2019 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64637 := (publicBatchWrapper86_copies2019 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1046_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1046 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1046_3
  simp only [← c64635, ← c64636, ← c64637] at e_1046_3
  have hr := e_1046_3
  linear_combination hr

theorem publicBatchWrapper86_f17171 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1046 19) = a (.wire 18 15) * a (.virt 3177) := by
  have c64638 := (publicBatchWrapper86_copies2019 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64639 := (publicBatchWrapper86_copies2019 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c64640 := (publicBatchWrapper86_copies2020 a h).1
  have e_1046_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1046 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1046_4
  simp only [← c64638, ← c64639, ← c64640] at e_1046_4
  have hr := e_1046_4
  linear_combination hr

theorem publicBatchWrapper86_f17172 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1046 23) = a (.wire 18 15) * a (.virt 3178) := by
  have c64641 := (publicBatchWrapper86_copies2020 a h).2.1
  have c64642 := (publicBatchWrapper86_copies2020 a h).2.2.1
  have c64643 := (publicBatchWrapper86_copies2020 a h).2.2.2.1
  have e_1046_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1046 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1046_5
  simp only [← c64641, ← c64642, ← c64643] at e_1046_5
  have hr := e_1046_5
  linear_combination hr

theorem publicBatchWrapper86_f17173 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1046 27) = a (.wire 18 15) * a (.virt 3179) := by
  have c64644 := (publicBatchWrapper86_copies2020 a h).2.2.2.2.1
  have c64645 := (publicBatchWrapper86_copies2020 a h).2.2.2.2.2.1
  have c64646 := (publicBatchWrapper86_copies2020 a h).2.2.2.2.2.2.1
  have e_1046_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1046 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1046_6
  simp only [← c64644, ← c64645, ← c64646] at e_1046_6
  have hr := e_1046_6
  linear_combination hr

theorem publicBatchWrapper86_f17174 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1046 31) = a (.wire 18 15) * a (.virt 3180) := by
  have c64647 := (publicBatchWrapper86_copies2020 a h).2.2.2.2.2.2.2.1
  have c64648 := (publicBatchWrapper86_copies2020 a h).2.2.2.2.2.2.2.2.1
  have c64649 := (publicBatchWrapper86_copies2020 a h).2.2.2.2.2.2.2.2.2.1
  have e_1046_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1046 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1046_7
  simp only [← c64647, ← c64648, ← c64649] at e_1046_7
  have hr := e_1046_7
  linear_combination hr

theorem publicBatchWrapper86_f17175 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1046 35) = a (.wire 18 15) * a (.virt 3181) := by
  have c64650 := (publicBatchWrapper86_copies2020 a h).2.2.2.2.2.2.2.2.2.2.1
  have c64651 := (publicBatchWrapper86_copies2020 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c64652 := (publicBatchWrapper86_copies2020 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1046_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1046 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1046_8
  simp only [← c64650, ← c64651, ← c64652] at e_1046_8
  have hr := e_1046_8
  linear_combination hr

theorem publicBatchWrapper86_f17176 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1046 39) = a (.wire 18 15) * a (.virt 3182) := by
  have c64653 := (publicBatchWrapper86_copies2020 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64654 := (publicBatchWrapper86_copies2020 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64655 := (publicBatchWrapper86_copies2020 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1046_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1046 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1046_9
  simp only [← c64653, ← c64654, ← c64655] at e_1046_9
  have hr := e_1046_9
  linear_combination hr

theorem publicBatchWrapper86_f17177 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1046 43) = a (.wire 18 15) * a (.virt 3183) := by
  have c64656 := (publicBatchWrapper86_copies2020 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64657 := (publicBatchWrapper86_copies2020 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64658 := (publicBatchWrapper86_copies2020 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1046_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1046 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1046_10
  simp only [← c64656, ← c64657, ← c64658] at e_1046_10
  have hr := e_1046_10
  linear_combination hr

theorem publicBatchWrapper86_f17178 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1046 47) = a (.wire 18 15) * a (.virt 3184) := by
  have c64659 := (publicBatchWrapper86_copies2020 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64660 := (publicBatchWrapper86_copies2020 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64661 := (publicBatchWrapper86_copies2020 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1046_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1046 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1046_11
  simp only [← c64659, ← c64660, ← c64661] at e_1046_11
  have hr := e_1046_11
  linear_combination hr

theorem publicBatchWrapper86_f17179 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1046 51) = a (.wire 18 15) * a (.virt 3185) := by
  have c64662 := (publicBatchWrapper86_copies2020 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64663 := (publicBatchWrapper86_copies2020 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64664 := (publicBatchWrapper86_copies2020 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1046_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1046 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1046_12
  simp only [← c64662, ← c64663, ← c64664] at e_1046_12
  have hr := e_1046_12
  linear_combination hr

theorem publicBatchWrapper86_f17180 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1046 55) = a (.wire 18 15) * a (.virt 3186) := by
  have c64665 := (publicBatchWrapper86_copies2020 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64666 := (publicBatchWrapper86_copies2020 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64667 := (publicBatchWrapper86_copies2020 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1046_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1046 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1046_13
  simp only [← c64665, ← c64666, ← c64667] at e_1046_13
  have hr := e_1046_13
  linear_combination hr

theorem publicBatchWrapper86_f17181 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1046 59) = a (.wire 18 15) * a (.virt 3187) := by
  have c64668 := (publicBatchWrapper86_copies2020 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64669 := (publicBatchWrapper86_copies2020 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64670 := (publicBatchWrapper86_copies2020 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1046_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1046 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1046_14
  simp only [← c64668, ← c64669, ← c64670] at e_1046_14
  have hr := e_1046_14
  linear_combination hr

theorem publicBatchWrapper86_f17182 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1046 63) = a (.wire 18 15) * a (.virt 3188) := by
  have c64671 := (publicBatchWrapper86_copies2020 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c64672 := (publicBatchWrapper86_copies2021 a h).1
  have c64673 := (publicBatchWrapper86_copies2021 a h).2.1
  have e_1046_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1046 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1046_15
  simp only [← c64671, ← c64672, ← c64673] at e_1046_15
  have hr := e_1046_15
  linear_combination hr

theorem publicBatchWrapper86_f17183 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1046 67) = a (.wire 18 15) * a (.virt 3189) := by
  have c64674 := (publicBatchWrapper86_copies2021 a h).2.2.1
  have c64675 := (publicBatchWrapper86_copies2021 a h).2.2.2.1
  have c64676 := (publicBatchWrapper86_copies2021 a h).2.2.2.2.1
  have e_1046_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1046 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1046_16
  simp only [← c64674, ← c64675, ← c64676] at e_1046_16
  have hr := e_1046_16
  linear_combination hr

theorem publicBatchWrapper86_f17184 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1046 71) = a (.wire 18 15) * a (.virt 3190) := by
  have c64677 := (publicBatchWrapper86_copies2021 a h).2.2.2.2.2.1
  have c64678 := (publicBatchWrapper86_copies2021 a h).2.2.2.2.2.2.1
  have c64679 := (publicBatchWrapper86_copies2021 a h).2.2.2.2.2.2.2.1
  have e_1046_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1046 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1046_17
  simp only [← c64677, ← c64678, ← c64679] at e_1046_17
  have hr := e_1046_17
  linear_combination hr

theorem publicBatchWrapper86_f17185 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1046 75) = a (.wire 18 15) * a (.virt 3191) := by
  have c64680 := (publicBatchWrapper86_copies2021 a h).2.2.2.2.2.2.2.2.1
  have c64681 := (publicBatchWrapper86_copies2021 a h).2.2.2.2.2.2.2.2.2.1
  have c64682 := (publicBatchWrapper86_copies2021 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1046_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1046 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1046_18
  simp only [← c64680, ← c64681, ← c64682] at e_1046_18
  have hr := e_1046_18
  linear_combination hr

theorem publicBatchWrapper86_f17186 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1046 79) = a (.wire 18 15) * a (.virt 3192) := by
  have c64683 := (publicBatchWrapper86_copies2021 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c64684 := (publicBatchWrapper86_copies2021 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64685 := (publicBatchWrapper86_copies2021 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1046_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1046 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1046_19
  simp only [← c64683, ← c64684, ← c64685] at e_1046_19
  have hr := e_1046_19
  linear_combination hr

theorem publicBatchWrapper86_f17187 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1047 3) = a (.wire 18 15) * a (.virt 3193) := by
  have c64686 := (publicBatchWrapper86_copies2021 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64687 := (publicBatchWrapper86_copies2021 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64688 := (publicBatchWrapper86_copies2021 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1047_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1047 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1047_0
  simp only [← c64686, ← c64687, ← c64688] at e_1047_0
  have hr := e_1047_0
  linear_combination hr

theorem publicBatchWrapper86_f17188 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1047 7) = a (.wire 18 15) * a (.virt 3194) := by
  have c64689 := (publicBatchWrapper86_copies2021 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64690 := (publicBatchWrapper86_copies2021 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64691 := (publicBatchWrapper86_copies2021 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1047_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1047 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1047_1
  simp only [← c64689, ← c64690, ← c64691] at e_1047_1
  have hr := e_1047_1
  linear_combination hr

theorem publicBatchWrapper86_f17189 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1047 11) = a (.wire 18 15) * a (.virt 3195) := by
  have c64692 := (publicBatchWrapper86_copies2021 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64693 := (publicBatchWrapper86_copies2021 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64694 := (publicBatchWrapper86_copies2021 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1047_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1047 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1047_2
  simp only [← c64692, ← c64693, ← c64694] at e_1047_2
  have hr := e_1047_2
  linear_combination hr

theorem publicBatchWrapper86_f17190 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1047 15) = a (.wire 18 15) * a (.virt 3196) := by
  have c64695 := (publicBatchWrapper86_copies2021 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64696 := (publicBatchWrapper86_copies2021 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64697 := (publicBatchWrapper86_copies2021 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1047_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1047 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1047_3
  simp only [← c64695, ← c64696, ← c64697] at e_1047_3
  have hr := e_1047_3
  linear_combination hr

theorem publicBatchWrapper86_f17191 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1047 19) = a (.wire 18 15) * a (.virt 3197) := by
  have c64698 := (publicBatchWrapper86_copies2021 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64699 := (publicBatchWrapper86_copies2021 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64700 := (publicBatchWrapper86_copies2021 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1047_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1047 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1047_4
  simp only [← c64698, ← c64699, ← c64700] at e_1047_4
  have hr := e_1047_4
  linear_combination hr

theorem publicBatchWrapper86_f17192 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1047 23) = a (.wire 18 15) * a (.virt 3198) := by
  have c64701 := (publicBatchWrapper86_copies2021 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64702 := (publicBatchWrapper86_copies2021 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64703 := (publicBatchWrapper86_copies2021 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1047_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1047 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1047_5
  simp only [← c64701, ← c64702, ← c64703] at e_1047_5
  have hr := e_1047_5
  linear_combination hr

theorem publicBatchWrapper86_f17193 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1047 27) = a (.wire 18 15) * a (.virt 3199) := by
  have c64704 := (publicBatchWrapper86_copies2022 a h).1
  have c64705 := (publicBatchWrapper86_copies2022 a h).2.1
  have c64706 := (publicBatchWrapper86_copies2022 a h).2.2.1
  have e_1047_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1047 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1047_6
  simp only [← c64704, ← c64705, ← c64706] at e_1047_6
  have hr := e_1047_6
  linear_combination hr

theorem publicBatchWrapper86_f17194 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1047 31) = a (.wire 18 15) * a (.virt 3200) := by
  have c64707 := (publicBatchWrapper86_copies2022 a h).2.2.2.1
  have c64708 := (publicBatchWrapper86_copies2022 a h).2.2.2.2.1
  have c64709 := (publicBatchWrapper86_copies2022 a h).2.2.2.2.2.1
  have e_1047_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1047 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1047_7
  simp only [← c64707, ← c64708, ← c64709] at e_1047_7
  have hr := e_1047_7
  linear_combination hr

theorem publicBatchWrapper86_f17195 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1047 35) = a (.wire 18 15) * a (.virt 3201) := by
  have c64710 := (publicBatchWrapper86_copies2022 a h).2.2.2.2.2.2.1
  have c64711 := (publicBatchWrapper86_copies2022 a h).2.2.2.2.2.2.2.1
  have c64712 := (publicBatchWrapper86_copies2022 a h).2.2.2.2.2.2.2.2.1
  have e_1047_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1047 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1047_8
  simp only [← c64710, ← c64711, ← c64712] at e_1047_8
  have hr := e_1047_8
  linear_combination hr

theorem publicBatchWrapper86_f17196 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1047 39) = a (.wire 18 51) * a (.virt 3370) := by
  have c64713 := (publicBatchWrapper86_copies2022 a h).2.2.2.2.2.2.2.2.2.1
  have c64714 := (publicBatchWrapper86_copies2022 a h).2.2.2.2.2.2.2.2.2.2.1
  have c64715 := (publicBatchWrapper86_copies2022 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1047_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1047 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1047_9
  simp only [← c64713, ← c64714, ← c64715] at e_1047_9
  have hr := e_1047_9
  linear_combination hr

theorem publicBatchWrapper86_f17197 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1047 43) = a (.wire 18 51) * a (.virt 3371) := by
  have c64716 := (publicBatchWrapper86_copies2022 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64717 := (publicBatchWrapper86_copies2022 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64718 := (publicBatchWrapper86_copies2022 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1047_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1047 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1047_10
  simp only [← c64716, ← c64717, ← c64718] at e_1047_10
  have hr := e_1047_10
  linear_combination hr

theorem publicBatchWrapper86_f17198 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1047 47) = a (.wire 18 51) * a (.virt 3372) := by
  have c64719 := (publicBatchWrapper86_copies2022 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64720 := (publicBatchWrapper86_copies2022 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64721 := (publicBatchWrapper86_copies2022 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1047_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1047 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1047_11
  simp only [← c64719, ← c64720, ← c64721] at e_1047_11
  have hr := e_1047_11
  linear_combination hr

theorem publicBatchWrapper86_f17199 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1047 51) = a (.wire 18 51) * a (.virt 3373) := by
  have c64722 := (publicBatchWrapper86_copies2022 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64723 := (publicBatchWrapper86_copies2022 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64724 := (publicBatchWrapper86_copies2022 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1047_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1047 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1047_12
  simp only [← c64722, ← c64723, ← c64724] at e_1047_12
  have hr := e_1047_12
  linear_combination hr

theorem publicBatchWrapper86_f17200 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1047 55) = a (.wire 18 51) * a (.virt 3374) := by
  have c64725 := (publicBatchWrapper86_copies2022 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64726 := (publicBatchWrapper86_copies2022 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64727 := (publicBatchWrapper86_copies2022 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1047_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1047 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1047_13
  simp only [← c64725, ← c64726, ← c64727] at e_1047_13
  have hr := e_1047_13
  linear_combination hr

theorem publicBatchWrapper86_f17201 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1047 59) = a (.wire 18 51) * a (.virt 3375) := by
  have c64728 := (publicBatchWrapper86_copies2022 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64729 := (publicBatchWrapper86_copies2022 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64730 := (publicBatchWrapper86_copies2022 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1047_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1047 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1047_14
  simp only [← c64728, ← c64729, ← c64730] at e_1047_14
  have hr := e_1047_14
  linear_combination hr

theorem publicBatchWrapper86_f17202 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1047 63) = a (.wire 18 51) * a (.virt 3376) := by
  have c64731 := (publicBatchWrapper86_copies2022 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64732 := (publicBatchWrapper86_copies2022 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64733 := (publicBatchWrapper86_copies2022 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1047_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1047 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1047_15
  simp only [← c64731, ← c64732, ← c64733] at e_1047_15
  have hr := e_1047_15
  linear_combination hr

theorem publicBatchWrapper86_f17203 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1047 67) = a (.wire 18 51) * a (.virt 3377) := by
  have c64734 := (publicBatchWrapper86_copies2022 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64735 := (publicBatchWrapper86_copies2022 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c64736 := (publicBatchWrapper86_copies2023 a h).1
  have e_1047_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1047 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1047_16
  simp only [← c64734, ← c64735, ← c64736] at e_1047_16
  have hr := e_1047_16
  linear_combination hr

theorem publicBatchWrapper86_f17204 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1047 71) = a (.wire 18 51) * a (.virt 3378) := by
  have c64737 := (publicBatchWrapper86_copies2023 a h).2.1
  have c64738 := (publicBatchWrapper86_copies2023 a h).2.2.1
  have c64739 := (publicBatchWrapper86_copies2023 a h).2.2.2.1
  have e_1047_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1047 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1047_17
  simp only [← c64737, ← c64738, ← c64739] at e_1047_17
  have hr := e_1047_17
  linear_combination hr

theorem publicBatchWrapper86_f17205 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1047 75) = a (.wire 18 51) * a (.virt 3379) := by
  have c64740 := (publicBatchWrapper86_copies2023 a h).2.2.2.2.1
  have c64741 := (publicBatchWrapper86_copies2023 a h).2.2.2.2.2.1
  have c64742 := (publicBatchWrapper86_copies2023 a h).2.2.2.2.2.2.1
  have e_1047_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1047 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1047_18
  simp only [← c64740, ← c64741, ← c64742] at e_1047_18
  have hr := e_1047_18
  linear_combination hr

theorem publicBatchWrapper86_f17206 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1047 79) = a (.wire 18 51) * a (.virt 3380) := by
  have c64743 := (publicBatchWrapper86_copies2023 a h).2.2.2.2.2.2.2.1
  have c64744 := (publicBatchWrapper86_copies2023 a h).2.2.2.2.2.2.2.2.1
  have c64745 := (publicBatchWrapper86_copies2023 a h).2.2.2.2.2.2.2.2.2.1
  have e_1047_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1047 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1047_19
  simp only [← c64743, ← c64744, ← c64745] at e_1047_19
  have hr := e_1047_19
  linear_combination hr

theorem publicBatchWrapper86_f17207 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1048 3) = a (.wire 18 51) * a (.virt 3381) := by
  have c64746 := (publicBatchWrapper86_copies2023 a h).2.2.2.2.2.2.2.2.2.2.1
  have c64747 := (publicBatchWrapper86_copies2023 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c64748 := (publicBatchWrapper86_copies2023 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1048_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1048 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1048_0
  simp only [← c64746, ← c64747, ← c64748] at e_1048_0
  have hr := e_1048_0
  linear_combination hr

theorem publicBatchWrapper86_f17208 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1048 7) = a (.wire 18 51) * a (.virt 3382) := by
  have c64749 := (publicBatchWrapper86_copies2023 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64750 := (publicBatchWrapper86_copies2023 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64751 := (publicBatchWrapper86_copies2023 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1048_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1048 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1048_1
  simp only [← c64749, ← c64750, ← c64751] at e_1048_1
  have hr := e_1048_1
  linear_combination hr

theorem publicBatchWrapper86_f17209 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1048 11) = a (.wire 18 51) * a (.virt 3383) := by
  have c64752 := (publicBatchWrapper86_copies2023 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64753 := (publicBatchWrapper86_copies2023 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64754 := (publicBatchWrapper86_copies2023 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1048_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1048 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1048_2
  simp only [← c64752, ← c64753, ← c64754] at e_1048_2
  have hr := e_1048_2
  linear_combination hr

theorem publicBatchWrapper86_f17210 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1048 15) = a (.wire 18 51) * a (.virt 3384) := by
  have c64755 := (publicBatchWrapper86_copies2023 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64756 := (publicBatchWrapper86_copies2023 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64757 := (publicBatchWrapper86_copies2023 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1048_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1048 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1048_3
  simp only [← c64755, ← c64756, ← c64757] at e_1048_3
  have hr := e_1048_3
  linear_combination hr

theorem publicBatchWrapper86_f17211 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1048 19) = a (.wire 18 51) * a (.virt 3385) := by
  have c64758 := (publicBatchWrapper86_copies2023 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64759 := (publicBatchWrapper86_copies2023 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64760 := (publicBatchWrapper86_copies2023 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1048_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1048 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1048_4
  simp only [← c64758, ← c64759, ← c64760] at e_1048_4
  have hr := e_1048_4
  linear_combination hr

theorem publicBatchWrapper86_f17212 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1048 23) = a (.wire 18 51) * a (.virt 3386) := by
  have c64761 := (publicBatchWrapper86_copies2023 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64762 := (publicBatchWrapper86_copies2023 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64763 := (publicBatchWrapper86_copies2023 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1048_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1048 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1048_5
  simp only [← c64761, ← c64762, ← c64763] at e_1048_5
  have hr := e_1048_5
  linear_combination hr

theorem publicBatchWrapper86_f17213 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1048 27) = a (.wire 18 51) * a (.virt 3387) := by
  have c64764 := (publicBatchWrapper86_copies2023 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64765 := (publicBatchWrapper86_copies2023 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64766 := (publicBatchWrapper86_copies2023 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1048_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1048 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1048_6
  simp only [← c64764, ← c64765, ← c64766] at e_1048_6
  have hr := e_1048_6
  linear_combination hr

theorem publicBatchWrapper86_f17214 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1048 31) = a (.wire 18 51) * a (.virt 3388) := by
  have c64767 := (publicBatchWrapper86_copies2023 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c64768 := (publicBatchWrapper86_copies2024 a h).1
  have c64769 := (publicBatchWrapper86_copies2024 a h).2.1
  have e_1048_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1048 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1048_7
  simp only [← c64767, ← c64768, ← c64769] at e_1048_7
  have hr := e_1048_7
  linear_combination hr

theorem publicBatchWrapper86_f17215 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1048 35) = a (.wire 18 51) * a (.virt 3389) := by
  have c64770 := (publicBatchWrapper86_copies2024 a h).2.2.1
  have c64771 := (publicBatchWrapper86_copies2024 a h).2.2.2.1
  have c64772 := (publicBatchWrapper86_copies2024 a h).2.2.2.2.1
  have e_1048_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1048 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1048_8
  simp only [← c64770, ← c64771, ← c64772] at e_1048_8
  have hr := e_1048_8
  linear_combination hr

theorem publicBatchWrapper86_f17216 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1048 39) = a (.wire 18 51) * a (.virt 3390) := by
  have c64773 := (publicBatchWrapper86_copies2024 a h).2.2.2.2.2.1
  have c64774 := (publicBatchWrapper86_copies2024 a h).2.2.2.2.2.2.1
  have c64775 := (publicBatchWrapper86_copies2024 a h).2.2.2.2.2.2.2.1
  have e_1048_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1048 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1048_9
  simp only [← c64773, ← c64774, ← c64775] at e_1048_9
  have hr := e_1048_9
  linear_combination hr

theorem publicBatchWrapper86_f17217 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1048 43) = a (.wire 18 51) * a (.virt 3391) := by
  have c64776 := (publicBatchWrapper86_copies2024 a h).2.2.2.2.2.2.2.2.1
  have c64777 := (publicBatchWrapper86_copies2024 a h).2.2.2.2.2.2.2.2.2.1
  have c64778 := (publicBatchWrapper86_copies2024 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1048_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1048 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1048_10
  simp only [← c64776, ← c64777, ← c64778] at e_1048_10
  have hr := e_1048_10
  linear_combination hr

theorem publicBatchWrapper86_f17218 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1048 47) = a (.wire 18 51) * a (.virt 3392) := by
  have c64779 := (publicBatchWrapper86_copies2024 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c64780 := (publicBatchWrapper86_copies2024 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64781 := (publicBatchWrapper86_copies2024 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1048_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1048 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1048_11
  simp only [← c64779, ← c64780, ← c64781] at e_1048_11
  have hr := e_1048_11
  linear_combination hr

theorem publicBatchWrapper86_f17219 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1048 51) = a (.wire 18 51) * a (.virt 3393) := by
  have c64782 := (publicBatchWrapper86_copies2024 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64783 := (publicBatchWrapper86_copies2024 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64784 := (publicBatchWrapper86_copies2024 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1048_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1048 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1048_12
  simp only [← c64782, ← c64783, ← c64784] at e_1048_12
  have hr := e_1048_12
  linear_combination hr

theorem publicBatchWrapper86_f17220 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1048 55) = a (.wire 18 51) * a (.virt 3394) := by
  have c64785 := (publicBatchWrapper86_copies2024 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64786 := (publicBatchWrapper86_copies2024 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64787 := (publicBatchWrapper86_copies2024 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1048_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1048 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1048_13
  simp only [← c64785, ← c64786, ← c64787] at e_1048_13
  have hr := e_1048_13
  linear_combination hr

theorem publicBatchWrapper86_f17221 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1048 59) = a (.wire 18 51) * a (.virt 3395) := by
  have c64788 := (publicBatchWrapper86_copies2024 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64789 := (publicBatchWrapper86_copies2024 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64790 := (publicBatchWrapper86_copies2024 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1048_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1048 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1048_14
  simp only [← c64788, ← c64789, ← c64790] at e_1048_14
  have hr := e_1048_14
  linear_combination hr

theorem publicBatchWrapper86_f17222 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1048 63) = a (.wire 18 51) * a (.virt 3396) := by
  have c64791 := (publicBatchWrapper86_copies2024 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64792 := (publicBatchWrapper86_copies2024 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64793 := (publicBatchWrapper86_copies2024 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1048_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1048 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1048_15
  simp only [← c64791, ← c64792, ← c64793] at e_1048_15
  have hr := e_1048_15
  linear_combination hr

theorem publicBatchWrapper86_f17223 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1048 67) = a (.wire 18 51) * a (.virt 3397) := by
  have c64794 := (publicBatchWrapper86_copies2024 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64795 := (publicBatchWrapper86_copies2024 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64796 := (publicBatchWrapper86_copies2024 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1048_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1048 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1048_16
  simp only [← c64794, ← c64795, ← c64796] at e_1048_16
  have hr := e_1048_16
  linear_combination hr

theorem publicBatchWrapper86_f17224 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1048 71) = a (.wire 18 51) * a (.virt 3398) := by
  have c64797 := (publicBatchWrapper86_copies2024 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64798 := (publicBatchWrapper86_copies2024 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64799 := (publicBatchWrapper86_copies2024 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1048_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1048 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1048_17
  simp only [← c64797, ← c64798, ← c64799] at e_1048_17
  have hr := e_1048_17
  linear_combination hr

theorem publicBatchWrapper86_f17225 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1048 75) = a (.wire 18 51) * a (.virt 3399) := by
  have c64800 := (publicBatchWrapper86_copies2025 a h).1
  have c64801 := (publicBatchWrapper86_copies2025 a h).2.1
  have c64802 := (publicBatchWrapper86_copies2025 a h).2.2.1
  have e_1048_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1048 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1048_18
  simp only [← c64800, ← c64801, ← c64802] at e_1048_18
  have hr := e_1048_18
  linear_combination hr

theorem publicBatchWrapper86_f17226 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1048 79) = a (.wire 18 51) * a (.virt 3400) := by
  have c64803 := (publicBatchWrapper86_copies2025 a h).2.2.2.1
  have c64804 := (publicBatchWrapper86_copies2025 a h).2.2.2.2.1
  have c64805 := (publicBatchWrapper86_copies2025 a h).2.2.2.2.2.1
  have e_1048_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1048 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1048_19
  simp only [← c64803, ← c64804, ← c64805] at e_1048_19
  have hr := e_1048_19
  linear_combination hr

theorem publicBatchWrapper86_f17227 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1049 3) = a (.wire 18 51) * a (.virt 3401) := by
  have c64806 := (publicBatchWrapper86_copies2025 a h).2.2.2.2.2.2.1
  have c64807 := (publicBatchWrapper86_copies2025 a h).2.2.2.2.2.2.2.1
  have c64808 := (publicBatchWrapper86_copies2025 a h).2.2.2.2.2.2.2.2.1
  have e_1049_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1049 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1049_0
  simp only [← c64806, ← c64807, ← c64808] at e_1049_0
  have hr := e_1049_0
  linear_combination hr

theorem publicBatchWrapper86_f17228 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1049 7) = a (.wire 20 7) * a (.virt 3570) := by
  have c64809 := (publicBatchWrapper86_copies2025 a h).2.2.2.2.2.2.2.2.2.1
  have c64810 := (publicBatchWrapper86_copies2025 a h).2.2.2.2.2.2.2.2.2.2.1
  have c64811 := (publicBatchWrapper86_copies2025 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1049_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1049 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1049_1
  simp only [← c64809, ← c64810, ← c64811] at e_1049_1
  have hr := e_1049_1
  linear_combination hr

theorem publicBatchWrapper86_f17229 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1049 11) = a (.wire 20 7) * a (.virt 3571) := by
  have c64812 := (publicBatchWrapper86_copies2025 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64813 := (publicBatchWrapper86_copies2025 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64814 := (publicBatchWrapper86_copies2025 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1049_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1049 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1049_2
  simp only [← c64812, ← c64813, ← c64814] at e_1049_2
  have hr := e_1049_2
  linear_combination hr

theorem publicBatchWrapper86_f17230 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1049 15) = a (.wire 20 7) * a (.virt 3572) := by
  have c64815 := (publicBatchWrapper86_copies2025 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64816 := (publicBatchWrapper86_copies2025 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64817 := (publicBatchWrapper86_copies2025 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1049_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1049 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1049_3
  simp only [← c64815, ← c64816, ← c64817] at e_1049_3
  have hr := e_1049_3
  linear_combination hr

theorem publicBatchWrapper86_f17231 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1049 19) = a (.wire 20 7) * a (.virt 3573) := by
  have c64818 := (publicBatchWrapper86_copies2025 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64819 := (publicBatchWrapper86_copies2025 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64820 := (publicBatchWrapper86_copies2025 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1049_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1049 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1049_4
  simp only [← c64818, ← c64819, ← c64820] at e_1049_4
  have hr := e_1049_4
  linear_combination hr

theorem publicBatchWrapper86_f17232 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1049 23) = a (.wire 20 7) * a (.virt 3574) := by
  have c64821 := (publicBatchWrapper86_copies2025 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64822 := (publicBatchWrapper86_copies2025 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64823 := (publicBatchWrapper86_copies2025 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1049_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1049 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1049_5
  simp only [← c64821, ← c64822, ← c64823] at e_1049_5
  have hr := e_1049_5
  linear_combination hr

theorem publicBatchWrapper86_f17233 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1049 27) = a (.wire 20 7) * a (.virt 3575) := by
  have c64824 := (publicBatchWrapper86_copies2025 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64825 := (publicBatchWrapper86_copies2025 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64826 := (publicBatchWrapper86_copies2025 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1049_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1049 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1049_6
  simp only [← c64824, ← c64825, ← c64826] at e_1049_6
  have hr := e_1049_6
  linear_combination hr

theorem publicBatchWrapper86_f17234 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1049 31) = a (.wire 20 7) * a (.virt 3576) := by
  have c64827 := (publicBatchWrapper86_copies2025 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64828 := (publicBatchWrapper86_copies2025 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64829 := (publicBatchWrapper86_copies2025 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1049_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1049 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1049_7
  simp only [← c64827, ← c64828, ← c64829] at e_1049_7
  have hr := e_1049_7
  linear_combination hr

theorem publicBatchWrapper86_f17235 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1049 35) = a (.wire 20 7) * a (.virt 3577) := by
  have c64830 := (publicBatchWrapper86_copies2025 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64831 := (publicBatchWrapper86_copies2025 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c64832 := (publicBatchWrapper86_copies2026 a h).1
  have e_1049_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1049 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1049_8
  simp only [← c64830, ← c64831, ← c64832] at e_1049_8
  have hr := e_1049_8
  linear_combination hr

theorem publicBatchWrapper86_f17236 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1049 39) = a (.wire 20 7) * a (.virt 3578) := by
  have c64833 := (publicBatchWrapper86_copies2026 a h).2.1
  have c64834 := (publicBatchWrapper86_copies2026 a h).2.2.1
  have c64835 := (publicBatchWrapper86_copies2026 a h).2.2.2.1
  have e_1049_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1049 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1049_9
  simp only [← c64833, ← c64834, ← c64835] at e_1049_9
  have hr := e_1049_9
  linear_combination hr

theorem publicBatchWrapper86_f17237 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1049 43) = a (.wire 20 7) * a (.virt 3579) := by
  have c64836 := (publicBatchWrapper86_copies2026 a h).2.2.2.2.1
  have c64837 := (publicBatchWrapper86_copies2026 a h).2.2.2.2.2.1
  have c64838 := (publicBatchWrapper86_copies2026 a h).2.2.2.2.2.2.1
  have e_1049_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1049 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1049_10
  simp only [← c64836, ← c64837, ← c64838] at e_1049_10
  have hr := e_1049_10
  linear_combination hr

theorem publicBatchWrapper86_f17238 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1049 47) = a (.wire 20 7) * a (.virt 3580) := by
  have c64839 := (publicBatchWrapper86_copies2026 a h).2.2.2.2.2.2.2.1
  have c64840 := (publicBatchWrapper86_copies2026 a h).2.2.2.2.2.2.2.2.1
  have c64841 := (publicBatchWrapper86_copies2026 a h).2.2.2.2.2.2.2.2.2.1
  have e_1049_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1049 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1049_11
  simp only [← c64839, ← c64840, ← c64841] at e_1049_11
  have hr := e_1049_11
  linear_combination hr

theorem publicBatchWrapper86_f17239 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1049 51) = a (.wire 20 7) * a (.virt 3581) := by
  have c64842 := (publicBatchWrapper86_copies2026 a h).2.2.2.2.2.2.2.2.2.2.1
  have c64843 := (publicBatchWrapper86_copies2026 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c64844 := (publicBatchWrapper86_copies2026 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1049_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1049 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1049_12
  simp only [← c64842, ← c64843, ← c64844] at e_1049_12
  have hr := e_1049_12
  linear_combination hr

theorem publicBatchWrapper86_f17240 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1049 55) = a (.wire 20 7) * a (.virt 3582) := by
  have c64845 := (publicBatchWrapper86_copies2026 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64846 := (publicBatchWrapper86_copies2026 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64847 := (publicBatchWrapper86_copies2026 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1049_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1049 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1049_13
  simp only [← c64845, ← c64846, ← c64847] at e_1049_13
  have hr := e_1049_13
  linear_combination hr

theorem publicBatchWrapper86_f17241 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1049 59) = a (.wire 20 7) * a (.virt 3583) := by
  have c64848 := (publicBatchWrapper86_copies2026 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64849 := (publicBatchWrapper86_copies2026 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64850 := (publicBatchWrapper86_copies2026 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1049_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1049 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1049_14
  simp only [← c64848, ← c64849, ← c64850] at e_1049_14
  have hr := e_1049_14
  linear_combination hr

theorem publicBatchWrapper86_f17242 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1049 63) = a (.wire 20 7) * a (.virt 3584) := by
  have c64851 := (publicBatchWrapper86_copies2026 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64852 := (publicBatchWrapper86_copies2026 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64853 := (publicBatchWrapper86_copies2026 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1049_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1049 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1049_15
  simp only [← c64851, ← c64852, ← c64853] at e_1049_15
  have hr := e_1049_15
  linear_combination hr

theorem publicBatchWrapper86_f17243 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1049 67) = a (.wire 20 7) * a (.virt 3585) := by
  have c64854 := (publicBatchWrapper86_copies2026 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64855 := (publicBatchWrapper86_copies2026 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64856 := (publicBatchWrapper86_copies2026 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1049_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1049 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1049_16
  simp only [← c64854, ← c64855, ← c64856] at e_1049_16
  have hr := e_1049_16
  linear_combination hr

theorem publicBatchWrapper86_f17244 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1049 71) = a (.wire 20 7) * a (.virt 3586) := by
  have c64857 := (publicBatchWrapper86_copies2026 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64858 := (publicBatchWrapper86_copies2026 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64859 := (publicBatchWrapper86_copies2026 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1049_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1049 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1049_17
  simp only [← c64857, ← c64858, ← c64859] at e_1049_17
  have hr := e_1049_17
  linear_combination hr

theorem publicBatchWrapper86_f17245 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1049 75) = a (.wire 20 7) * a (.virt 3587) := by
  have c64860 := (publicBatchWrapper86_copies2026 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64861 := (publicBatchWrapper86_copies2026 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64862 := (publicBatchWrapper86_copies2026 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1049_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1049 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1049_18
  simp only [← c64860, ← c64861, ← c64862] at e_1049_18
  have hr := e_1049_18
  linear_combination hr

theorem publicBatchWrapper86_f17246 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1049 79) = a (.wire 20 7) * a (.virt 3588) := by
  have c64863 := (publicBatchWrapper86_copies2026 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c64864 := (publicBatchWrapper86_copies2027 a h).1
  have c64865 := (publicBatchWrapper86_copies2027 a h).2.1
  have e_1049_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1049 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1049_19
  simp only [← c64863, ← c64864, ← c64865] at e_1049_19
  have hr := e_1049_19
  linear_combination hr

theorem publicBatchWrapper86_f17247 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1050 3) = a (.wire 20 7) * a (.virt 3589) := by
  have c64866 := (publicBatchWrapper86_copies2027 a h).2.2.1
  have c64867 := (publicBatchWrapper86_copies2027 a h).2.2.2.1
  have c64868 := (publicBatchWrapper86_copies2027 a h).2.2.2.2.1
  have e_1050_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1050 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1050_0
  simp only [← c64866, ← c64867, ← c64868] at e_1050_0
  have hr := e_1050_0
  linear_combination hr

theorem publicBatchWrapper86_f17248 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1050 7) = a (.wire 20 7) * a (.virt 3590) := by
  have c64869 := (publicBatchWrapper86_copies2027 a h).2.2.2.2.2.1
  have c64870 := (publicBatchWrapper86_copies2027 a h).2.2.2.2.2.2.1
  have c64871 := (publicBatchWrapper86_copies2027 a h).2.2.2.2.2.2.2.1
  have e_1050_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1050 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1050_1
  simp only [← c64869, ← c64870, ← c64871] at e_1050_1
  have hr := e_1050_1
  linear_combination hr

theorem publicBatchWrapper86_f17249 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1050 11) = a (.wire 20 7) * a (.virt 3591) := by
  have c64872 := (publicBatchWrapper86_copies2027 a h).2.2.2.2.2.2.2.2.1
  have c64873 := (publicBatchWrapper86_copies2027 a h).2.2.2.2.2.2.2.2.2.1
  have c64874 := (publicBatchWrapper86_copies2027 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1050_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1050 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1050_2
  simp only [← c64872, ← c64873, ← c64874] at e_1050_2
  have hr := e_1050_2
  linear_combination hr

theorem publicBatchWrapper86_f17250 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1050 15) = a (.wire 20 7) * a (.virt 3592) := by
  have c64875 := (publicBatchWrapper86_copies2027 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c64876 := (publicBatchWrapper86_copies2027 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64877 := (publicBatchWrapper86_copies2027 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1050_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1050 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1050_3
  simp only [← c64875, ← c64876, ← c64877] at e_1050_3
  have hr := e_1050_3
  linear_combination hr

theorem publicBatchWrapper86_f17251 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1050 19) = a (.wire 20 7) * a (.virt 3593) := by
  have c64878 := (publicBatchWrapper86_copies2027 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64879 := (publicBatchWrapper86_copies2027 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64880 := (publicBatchWrapper86_copies2027 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1050_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1050 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1050_4
  simp only [← c64878, ← c64879, ← c64880] at e_1050_4
  have hr := e_1050_4
  linear_combination hr

theorem publicBatchWrapper86_f17252 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1050 23) = a (.wire 20 7) * a (.virt 3594) := by
  have c64881 := (publicBatchWrapper86_copies2027 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64882 := (publicBatchWrapper86_copies2027 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64883 := (publicBatchWrapper86_copies2027 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1050_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1050 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1050_5
  simp only [← c64881, ← c64882, ← c64883] at e_1050_5
  have hr := e_1050_5
  linear_combination hr

theorem publicBatchWrapper86_f17253 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1050 27) = a (.wire 20 7) * a (.virt 3595) := by
  have c64884 := (publicBatchWrapper86_copies2027 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64885 := (publicBatchWrapper86_copies2027 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64886 := (publicBatchWrapper86_copies2027 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1050_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1050 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1050_6
  simp only [← c64884, ← c64885, ← c64886] at e_1050_6
  have hr := e_1050_6
  linear_combination hr

theorem publicBatchWrapper86_f17254 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1050 31) = a (.wire 20 7) * a (.virt 3596) := by
  have c64887 := (publicBatchWrapper86_copies2027 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64888 := (publicBatchWrapper86_copies2027 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64889 := (publicBatchWrapper86_copies2027 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1050_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1050 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1050_7
  simp only [← c64887, ← c64888, ← c64889] at e_1050_7
  have hr := e_1050_7
  linear_combination hr

theorem publicBatchWrapper86_f17255 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1050 35) = a (.wire 20 7) * a (.virt 3597) := by
  have c64890 := (publicBatchWrapper86_copies2027 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64891 := (publicBatchWrapper86_copies2027 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64892 := (publicBatchWrapper86_copies2027 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1050_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1050 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1050_8
  simp only [← c64890, ← c64891, ← c64892] at e_1050_8
  have hr := e_1050_8
  linear_combination hr

theorem publicBatchWrapper86_f17256 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1050 39) = a (.wire 20 7) * a (.virt 3598) := by
  have c64893 := (publicBatchWrapper86_copies2027 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64894 := (publicBatchWrapper86_copies2027 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64895 := (publicBatchWrapper86_copies2027 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1050_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1050 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1050_9
  simp only [← c64893, ← c64894, ← c64895] at e_1050_9
  have hr := e_1050_9
  linear_combination hr

theorem publicBatchWrapper86_f17257 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1050 43) = a (.wire 20 7) * a (.virt 3599) := by
  have c64896 := (publicBatchWrapper86_copies2028 a h).1
  have c64897 := (publicBatchWrapper86_copies2028 a h).2.1
  have c64898 := (publicBatchWrapper86_copies2028 a h).2.2.1
  have e_1050_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1050 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1050_10
  simp only [← c64896, ← c64897, ← c64898] at e_1050_10
  have hr := e_1050_10
  linear_combination hr

theorem publicBatchWrapper86_f17258 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1050 47) = a (.wire 20 7) * a (.virt 3600) := by
  have c64899 := (publicBatchWrapper86_copies2028 a h).2.2.2.1
  have c64900 := (publicBatchWrapper86_copies2028 a h).2.2.2.2.1
  have c64901 := (publicBatchWrapper86_copies2028 a h).2.2.2.2.2.1
  have e_1050_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1050 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1050_11
  simp only [← c64899, ← c64900, ← c64901] at e_1050_11
  have hr := e_1050_11
  linear_combination hr

theorem publicBatchWrapper86_f17259 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1050 51) = a (.wire 20 7) * a (.virt 3601) := by
  have c64902 := (publicBatchWrapper86_copies2028 a h).2.2.2.2.2.2.1
  have c64903 := (publicBatchWrapper86_copies2028 a h).2.2.2.2.2.2.2.1
  have c64904 := (publicBatchWrapper86_copies2028 a h).2.2.2.2.2.2.2.2.1
  have e_1050_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1050 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1050_12
  simp only [← c64902, ← c64903, ← c64904] at e_1050_12
  have hr := e_1050_12
  linear_combination hr

theorem publicBatchWrapper86_f17260 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1050 55) = a (.wire 20 43) * a (.virt 3770) := by
  have c64905 := (publicBatchWrapper86_copies2028 a h).2.2.2.2.2.2.2.2.2.1
  have c64906 := (publicBatchWrapper86_copies2028 a h).2.2.2.2.2.2.2.2.2.2.1
  have c64907 := (publicBatchWrapper86_copies2028 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1050_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1050 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1050_13
  simp only [← c64905, ← c64906, ← c64907] at e_1050_13
  have hr := e_1050_13
  linear_combination hr

theorem publicBatchWrapper86_f17261 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1050 59) = a (.wire 20 43) * a (.virt 3771) := by
  have c64908 := (publicBatchWrapper86_copies2028 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64909 := (publicBatchWrapper86_copies2028 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64910 := (publicBatchWrapper86_copies2028 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1050_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1050 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1050_14
  simp only [← c64908, ← c64909, ← c64910] at e_1050_14
  have hr := e_1050_14
  linear_combination hr

theorem publicBatchWrapper86_f17262 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1050 63) = a (.wire 20 43) * a (.virt 3772) := by
  have c64911 := (publicBatchWrapper86_copies2028 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64912 := (publicBatchWrapper86_copies2028 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64913 := (publicBatchWrapper86_copies2028 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1050_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1050 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1050_15
  simp only [← c64911, ← c64912, ← c64913] at e_1050_15
  have hr := e_1050_15
  linear_combination hr

theorem publicBatchWrapper86_f17263 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1050 67) = a (.wire 20 43) * a (.virt 3773) := by
  have c64914 := (publicBatchWrapper86_copies2028 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64915 := (publicBatchWrapper86_copies2028 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64916 := (publicBatchWrapper86_copies2028 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1050_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1050 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1050_16
  simp only [← c64914, ← c64915, ← c64916] at e_1050_16
  have hr := e_1050_16
  linear_combination hr

theorem publicBatchWrapper86_f17264 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1050 71) = a (.wire 20 43) * a (.virt 3774) := by
  have c64917 := (publicBatchWrapper86_copies2028 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64918 := (publicBatchWrapper86_copies2028 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64919 := (publicBatchWrapper86_copies2028 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1050_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1050 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1050_17
  simp only [← c64917, ← c64918, ← c64919] at e_1050_17
  have hr := e_1050_17
  linear_combination hr

theorem publicBatchWrapper86_f17265 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1050 75) = a (.wire 20 43) * a (.virt 3775) := by
  have c64920 := (publicBatchWrapper86_copies2028 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64921 := (publicBatchWrapper86_copies2028 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64922 := (publicBatchWrapper86_copies2028 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1050_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1050 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1050_18
  simp only [← c64920, ← c64921, ← c64922] at e_1050_18
  have hr := e_1050_18
  linear_combination hr

theorem publicBatchWrapper86_f17266 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1050 79) = a (.wire 20 43) * a (.virt 3776) := by
  have c64923 := (publicBatchWrapper86_copies2028 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64924 := (publicBatchWrapper86_copies2028 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64925 := (publicBatchWrapper86_copies2028 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1050_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1050 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1050_19
  simp only [← c64923, ← c64924, ← c64925] at e_1050_19
  have hr := e_1050_19
  linear_combination hr

theorem publicBatchWrapper86_f17267 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1051 3) = a (.wire 20 43) * a (.virt 3777) := by
  have c64926 := (publicBatchWrapper86_copies2028 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64927 := (publicBatchWrapper86_copies2028 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c64928 := (publicBatchWrapper86_copies2029 a h).1
  have e_1051_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1051 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1051_0
  simp only [← c64926, ← c64927, ← c64928] at e_1051_0
  have hr := e_1051_0
  linear_combination hr

theorem publicBatchWrapper86_f17268 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1051 7) = a (.wire 20 43) * a (.virt 3778) := by
  have c64929 := (publicBatchWrapper86_copies2029 a h).2.1
  have c64930 := (publicBatchWrapper86_copies2029 a h).2.2.1
  have c64931 := (publicBatchWrapper86_copies2029 a h).2.2.2.1
  have e_1051_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1051 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1051_1
  simp only [← c64929, ← c64930, ← c64931] at e_1051_1
  have hr := e_1051_1
  linear_combination hr

theorem publicBatchWrapper86_f17269 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1051 11) = a (.wire 20 43) * a (.virt 3779) := by
  have c64932 := (publicBatchWrapper86_copies2029 a h).2.2.2.2.1
  have c64933 := (publicBatchWrapper86_copies2029 a h).2.2.2.2.2.1
  have c64934 := (publicBatchWrapper86_copies2029 a h).2.2.2.2.2.2.1
  have e_1051_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1051 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1051_2
  simp only [← c64932, ← c64933, ← c64934] at e_1051_2
  have hr := e_1051_2
  linear_combination hr

theorem publicBatchWrapper86_f17270 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1051 15) = a (.wire 20 43) * a (.virt 3780) := by
  have c64935 := (publicBatchWrapper86_copies2029 a h).2.2.2.2.2.2.2.1
  have c64936 := (publicBatchWrapper86_copies2029 a h).2.2.2.2.2.2.2.2.1
  have c64937 := (publicBatchWrapper86_copies2029 a h).2.2.2.2.2.2.2.2.2.1
  have e_1051_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1051 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1051_3
  simp only [← c64935, ← c64936, ← c64937] at e_1051_3
  have hr := e_1051_3
  linear_combination hr

theorem publicBatchWrapper86_f17271 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1051 19) = a (.wire 20 43) * a (.virt 3781) := by
  have c64938 := (publicBatchWrapper86_copies2029 a h).2.2.2.2.2.2.2.2.2.2.1
  have c64939 := (publicBatchWrapper86_copies2029 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c64940 := (publicBatchWrapper86_copies2029 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1051_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1051 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1051_4
  simp only [← c64938, ← c64939, ← c64940] at e_1051_4
  have hr := e_1051_4
  linear_combination hr

theorem publicBatchWrapper86_f17272 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1051 23) = a (.wire 20 43) * a (.virt 3782) := by
  have c64941 := (publicBatchWrapper86_copies2029 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64942 := (publicBatchWrapper86_copies2029 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64943 := (publicBatchWrapper86_copies2029 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1051_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1051 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1051_5
  simp only [← c64941, ← c64942, ← c64943] at e_1051_5
  have hr := e_1051_5
  linear_combination hr

theorem publicBatchWrapper86_f17273 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1051 27) = a (.wire 20 43) * a (.virt 3783) := by
  have c64944 := (publicBatchWrapper86_copies2029 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64945 := (publicBatchWrapper86_copies2029 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64946 := (publicBatchWrapper86_copies2029 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1051_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1051 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1051_6
  simp only [← c64944, ← c64945, ← c64946] at e_1051_6
  have hr := e_1051_6
  linear_combination hr

theorem publicBatchWrapper86_f17274 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1051 31) = a (.wire 20 43) * a (.virt 3784) := by
  have c64947 := (publicBatchWrapper86_copies2029 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64948 := (publicBatchWrapper86_copies2029 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64949 := (publicBatchWrapper86_copies2029 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1051_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1051 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1051_7
  simp only [← c64947, ← c64948, ← c64949] at e_1051_7
  have hr := e_1051_7
  linear_combination hr

theorem publicBatchWrapper86_f17275 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1051 35) = a (.wire 20 43) * a (.virt 3785) := by
  have c64950 := (publicBatchWrapper86_copies2029 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64951 := (publicBatchWrapper86_copies2029 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64952 := (publicBatchWrapper86_copies2029 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1051_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1051 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1051_8
  simp only [← c64950, ← c64951, ← c64952] at e_1051_8
  have hr := e_1051_8
  linear_combination hr

theorem publicBatchWrapper86_f17276 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1051 39) = a (.wire 20 43) * a (.virt 3786) := by
  have c64953 := (publicBatchWrapper86_copies2029 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64954 := (publicBatchWrapper86_copies2029 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64955 := (publicBatchWrapper86_copies2029 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1051_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1051 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1051_9
  simp only [← c64953, ← c64954, ← c64955] at e_1051_9
  have hr := e_1051_9
  linear_combination hr

theorem publicBatchWrapper86_f17277 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1051 43) = a (.wire 20 43) * a (.virt 3787) := by
  have c64956 := (publicBatchWrapper86_copies2029 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64957 := (publicBatchWrapper86_copies2029 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64958 := (publicBatchWrapper86_copies2029 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1051_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1051 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1051_10
  simp only [← c64956, ← c64957, ← c64958] at e_1051_10
  have hr := e_1051_10
  linear_combination hr

theorem publicBatchWrapper86_f17278 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1051 47) = a (.wire 20 43) * a (.virt 3788) := by
  have c64959 := (publicBatchWrapper86_copies2029 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c64960 := (publicBatchWrapper86_copies2030 a h).1
  have c64961 := (publicBatchWrapper86_copies2030 a h).2.1
  have e_1051_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1051 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1051_11
  simp only [← c64959, ← c64960, ← c64961] at e_1051_11
  have hr := e_1051_11
  linear_combination hr

theorem publicBatchWrapper86_f17279 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1051 51) = a (.wire 20 43) * a (.virt 3789) := by
  have c64962 := (publicBatchWrapper86_copies2030 a h).2.2.1
  have c64963 := (publicBatchWrapper86_copies2030 a h).2.2.2.1
  have c64964 := (publicBatchWrapper86_copies2030 a h).2.2.2.2.1
  have e_1051_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1051 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1051_12
  simp only [← c64962, ← c64963, ← c64964] at e_1051_12
  have hr := e_1051_12
  linear_combination hr

theorem publicBatchWrapper86_f17280 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1051 55) = a (.wire 20 43) * a (.virt 3790) := by
  have c64965 := (publicBatchWrapper86_copies2030 a h).2.2.2.2.2.1
  have c64966 := (publicBatchWrapper86_copies2030 a h).2.2.2.2.2.2.1
  have c64967 := (publicBatchWrapper86_copies2030 a h).2.2.2.2.2.2.2.1
  have e_1051_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1051 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1051_13
  simp only [← c64965, ← c64966, ← c64967] at e_1051_13
  have hr := e_1051_13
  linear_combination hr

theorem publicBatchWrapper86_f17281 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1051 59) = a (.wire 20 43) * a (.virt 3791) := by
  have c64968 := (publicBatchWrapper86_copies2030 a h).2.2.2.2.2.2.2.2.1
  have c64969 := (publicBatchWrapper86_copies2030 a h).2.2.2.2.2.2.2.2.2.1
  have c64970 := (publicBatchWrapper86_copies2030 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1051_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1051 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1051_14
  simp only [← c64968, ← c64969, ← c64970] at e_1051_14
  have hr := e_1051_14
  linear_combination hr

theorem publicBatchWrapper86_f17282 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1051 63) = a (.wire 20 43) * a (.virt 3792) := by
  have c64971 := (publicBatchWrapper86_copies2030 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c64972 := (publicBatchWrapper86_copies2030 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64973 := (publicBatchWrapper86_copies2030 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1051_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1051 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1051_15
  simp only [← c64971, ← c64972, ← c64973] at e_1051_15
  have hr := e_1051_15
  linear_combination hr

theorem publicBatchWrapper86_f17283 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1051 67) = a (.wire 20 43) * a (.virt 3793) := by
  have c64974 := (publicBatchWrapper86_copies2030 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64975 := (publicBatchWrapper86_copies2030 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64976 := (publicBatchWrapper86_copies2030 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1051_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1051 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1051_16
  simp only [← c64974, ← c64975, ← c64976] at e_1051_16
  have hr := e_1051_16
  linear_combination hr

theorem publicBatchWrapper86_f17284 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1051 71) = a (.wire 20 43) * a (.virt 3794) := by
  have c64977 := (publicBatchWrapper86_copies2030 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64978 := (publicBatchWrapper86_copies2030 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64979 := (publicBatchWrapper86_copies2030 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1051_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1051 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1051_17
  simp only [← c64977, ← c64978, ← c64979] at e_1051_17
  have hr := e_1051_17
  linear_combination hr

theorem publicBatchWrapper86_f17285 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1051 75) = a (.wire 20 43) * a (.virt 3795) := by
  have c64980 := (publicBatchWrapper86_copies2030 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64981 := (publicBatchWrapper86_copies2030 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64982 := (publicBatchWrapper86_copies2030 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1051_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1051 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1051_18
  simp only [← c64980, ← c64981, ← c64982] at e_1051_18
  have hr := e_1051_18
  linear_combination hr

theorem publicBatchWrapper86_f17286 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1051 79) = a (.wire 20 43) * a (.virt 3796) := by
  have c64983 := (publicBatchWrapper86_copies2030 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64984 := (publicBatchWrapper86_copies2030 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64985 := (publicBatchWrapper86_copies2030 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1051_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1051 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1051_19
  simp only [← c64983, ← c64984, ← c64985] at e_1051_19
  have hr := e_1051_19
  linear_combination hr

theorem publicBatchWrapper86_f17287 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1052 3) = a (.wire 20 43) * a (.virt 3797) := by
  have c64986 := (publicBatchWrapper86_copies2030 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64987 := (publicBatchWrapper86_copies2030 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64988 := (publicBatchWrapper86_copies2030 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1052_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1052 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1052_0
  simp only [← c64986, ← c64987, ← c64988] at e_1052_0
  have hr := e_1052_0
  linear_combination hr

theorem publicBatchWrapper86_f17288 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1052 7) = a (.wire 20 43) * a (.virt 3798) := by
  have c64989 := (publicBatchWrapper86_copies2030 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64990 := (publicBatchWrapper86_copies2030 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c64991 := (publicBatchWrapper86_copies2030 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1052_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1052 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1052_1
  simp only [← c64989, ← c64990, ← c64991] at e_1052_1
  have hr := e_1052_1
  linear_combination hr

theorem publicBatchWrapper86_f17289 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1052 11) = a (.wire 20 43) * a (.virt 3799) := by
  have c64992 := (publicBatchWrapper86_copies2031 a h).1
  have c64993 := (publicBatchWrapper86_copies2031 a h).2.1
  have c64994 := (publicBatchWrapper86_copies2031 a h).2.2.1
  have e_1052_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1052 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1052_2
  simp only [← c64992, ← c64993, ← c64994] at e_1052_2
  have hr := e_1052_2
  linear_combination hr

theorem publicBatchWrapper86_f17290 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1052 15) = a (.wire 20 43) * a (.virt 3800) := by
  have c64995 := (publicBatchWrapper86_copies2031 a h).2.2.2.1
  have c64996 := (publicBatchWrapper86_copies2031 a h).2.2.2.2.1
  have c64997 := (publicBatchWrapper86_copies2031 a h).2.2.2.2.2.1
  have e_1052_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1052 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1052_3
  simp only [← c64995, ← c64996, ← c64997] at e_1052_3
  have hr := e_1052_3
  linear_combination hr

theorem publicBatchWrapper86_f17291 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1052 19) = a (.wire 20 43) * a (.virt 3801) := by
  have c64998 := (publicBatchWrapper86_copies2031 a h).2.2.2.2.2.2.1
  have c64999 := (publicBatchWrapper86_copies2031 a h).2.2.2.2.2.2.2.1
  have c65000 := (publicBatchWrapper86_copies2031 a h).2.2.2.2.2.2.2.2.1
  have e_1052_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1052 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1052_4
  simp only [← c64998, ← c64999, ← c65000] at e_1052_4
  have hr := e_1052_4
  linear_combination hr

theorem publicBatchWrapper86_f17292 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1052 23) = a (.wire 20 79) * a (.virt 3970) := by
  have c65001 := (publicBatchWrapper86_copies2031 a h).2.2.2.2.2.2.2.2.2.1
  have c65002 := (publicBatchWrapper86_copies2031 a h).2.2.2.2.2.2.2.2.2.2.1
  have c65003 := (publicBatchWrapper86_copies2031 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1052_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1052 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1052_5
  simp only [← c65001, ← c65002, ← c65003] at e_1052_5
  have hr := e_1052_5
  linear_combination hr

theorem publicBatchWrapper86_f17293 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1052 27) = a (.wire 20 79) * a (.virt 3971) := by
  have c65004 := (publicBatchWrapper86_copies2031 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65005 := (publicBatchWrapper86_copies2031 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65006 := (publicBatchWrapper86_copies2031 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1052_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1052 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1052_6
  simp only [← c65004, ← c65005, ← c65006] at e_1052_6
  have hr := e_1052_6
  linear_combination hr

theorem publicBatchWrapper86_f17294 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1052 31) = a (.wire 20 79) * a (.virt 3972) := by
  have c65007 := (publicBatchWrapper86_copies2031 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65008 := (publicBatchWrapper86_copies2031 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65009 := (publicBatchWrapper86_copies2031 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1052_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1052 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1052_7
  simp only [← c65007, ← c65008, ← c65009] at e_1052_7
  have hr := e_1052_7
  linear_combination hr

theorem publicBatchWrapper86_f17295 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1052 35) = a (.wire 20 79) * a (.virt 3973) := by
  have c65010 := (publicBatchWrapper86_copies2031 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65011 := (publicBatchWrapper86_copies2031 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65012 := (publicBatchWrapper86_copies2031 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1052_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1052 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1052_8
  simp only [← c65010, ← c65011, ← c65012] at e_1052_8
  have hr := e_1052_8
  linear_combination hr

theorem publicBatchWrapper86_f17296 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1052 39) = a (.wire 20 79) * a (.virt 3974) := by
  have c65013 := (publicBatchWrapper86_copies2031 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65014 := (publicBatchWrapper86_copies2031 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65015 := (publicBatchWrapper86_copies2031 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1052_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1052 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1052_9
  simp only [← c65013, ← c65014, ← c65015] at e_1052_9
  have hr := e_1052_9
  linear_combination hr

theorem publicBatchWrapper86_f17297 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1052 43) = a (.wire 20 79) * a (.virt 3975) := by
  have c65016 := (publicBatchWrapper86_copies2031 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65017 := (publicBatchWrapper86_copies2031 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65018 := (publicBatchWrapper86_copies2031 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1052_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1052 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1052_10
  simp only [← c65016, ← c65017, ← c65018] at e_1052_10
  have hr := e_1052_10
  linear_combination hr

theorem publicBatchWrapper86_f17298 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1052 47) = a (.wire 20 79) * a (.virt 3976) := by
  have c65019 := (publicBatchWrapper86_copies2031 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65020 := (publicBatchWrapper86_copies2031 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65021 := (publicBatchWrapper86_copies2031 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1052_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1052 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1052_11
  simp only [← c65019, ← c65020, ← c65021] at e_1052_11
  have hr := e_1052_11
  linear_combination hr

theorem publicBatchWrapper86_f17299 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1052 51) = a (.wire 20 79) * a (.virt 3977) := by
  have c65022 := (publicBatchWrapper86_copies2031 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65023 := (publicBatchWrapper86_copies2031 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c65024 := (publicBatchWrapper86_copies2032 a h).1
  have e_1052_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1052 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1052_12
  simp only [← c65022, ← c65023, ← c65024] at e_1052_12
  have hr := e_1052_12
  linear_combination hr

theorem publicBatchWrapper86_f17300 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1052 55) = a (.wire 20 79) * a (.virt 3978) := by
  have c65025 := (publicBatchWrapper86_copies2032 a h).2.1
  have c65026 := (publicBatchWrapper86_copies2032 a h).2.2.1
  have c65027 := (publicBatchWrapper86_copies2032 a h).2.2.2.1
  have e_1052_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1052 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1052_13
  simp only [← c65025, ← c65026, ← c65027] at e_1052_13
  have hr := e_1052_13
  linear_combination hr

theorem publicBatchWrapper86_f17301 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1052 59) = a (.wire 20 79) * a (.virt 3979) := by
  have c65028 := (publicBatchWrapper86_copies2032 a h).2.2.2.2.1
  have c65029 := (publicBatchWrapper86_copies2032 a h).2.2.2.2.2.1
  have c65030 := (publicBatchWrapper86_copies2032 a h).2.2.2.2.2.2.1
  have e_1052_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1052 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1052_14
  simp only [← c65028, ← c65029, ← c65030] at e_1052_14
  have hr := e_1052_14
  linear_combination hr

theorem publicBatchWrapper86_f17302 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1052 63) = a (.wire 20 79) * a (.virt 3980) := by
  have c65031 := (publicBatchWrapper86_copies2032 a h).2.2.2.2.2.2.2.1
  have c65032 := (publicBatchWrapper86_copies2032 a h).2.2.2.2.2.2.2.2.1
  have c65033 := (publicBatchWrapper86_copies2032 a h).2.2.2.2.2.2.2.2.2.1
  have e_1052_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1052 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1052_15
  simp only [← c65031, ← c65032, ← c65033] at e_1052_15
  have hr := e_1052_15
  linear_combination hr

theorem publicBatchWrapper86_f17303 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1052 67) = a (.wire 20 79) * a (.virt 3981) := by
  have c65034 := (publicBatchWrapper86_copies2032 a h).2.2.2.2.2.2.2.2.2.2.1
  have c65035 := (publicBatchWrapper86_copies2032 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c65036 := (publicBatchWrapper86_copies2032 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1052_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1052 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1052_16
  simp only [← c65034, ← c65035, ← c65036] at e_1052_16
  have hr := e_1052_16
  linear_combination hr

theorem publicBatchWrapper86_f17304 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1052 71) = a (.wire 20 79) * a (.virt 3982) := by
  have c65037 := (publicBatchWrapper86_copies2032 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65038 := (publicBatchWrapper86_copies2032 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65039 := (publicBatchWrapper86_copies2032 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1052_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1052 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1052_17
  simp only [← c65037, ← c65038, ← c65039] at e_1052_17
  have hr := e_1052_17
  linear_combination hr

theorem publicBatchWrapper86_f17305 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1052 75) = a (.wire 20 79) * a (.virt 3983) := by
  have c65040 := (publicBatchWrapper86_copies2032 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65041 := (publicBatchWrapper86_copies2032 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65042 := (publicBatchWrapper86_copies2032 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1052_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1052 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1052_18
  simp only [← c65040, ← c65041, ← c65042] at e_1052_18
  have hr := e_1052_18
  linear_combination hr

theorem publicBatchWrapper86_f17306 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1052 79) = a (.wire 20 79) * a (.virt 3984) := by
  have c65043 := (publicBatchWrapper86_copies2032 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65044 := (publicBatchWrapper86_copies2032 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65045 := (publicBatchWrapper86_copies2032 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1052_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1052 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1052_19
  simp only [← c65043, ← c65044, ← c65045] at e_1052_19
  have hr := e_1052_19
  linear_combination hr

theorem publicBatchWrapper86_f17307 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1053 3) = a (.wire 20 79) * a (.virt 3985) := by
  have c65046 := (publicBatchWrapper86_copies2032 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65047 := (publicBatchWrapper86_copies2032 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65048 := (publicBatchWrapper86_copies2032 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1053_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1053 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1053_0
  simp only [← c65046, ← c65047, ← c65048] at e_1053_0
  have hr := e_1053_0
  linear_combination hr

theorem publicBatchWrapper86_f17308 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1053 7) = a (.wire 20 79) * a (.virt 3986) := by
  have c65049 := (publicBatchWrapper86_copies2032 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65050 := (publicBatchWrapper86_copies2032 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65051 := (publicBatchWrapper86_copies2032 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1053_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1053 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1053_1
  simp only [← c65049, ← c65050, ← c65051] at e_1053_1
  have hr := e_1053_1
  linear_combination hr

theorem publicBatchWrapper86_f17309 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1053 11) = a (.wire 20 79) * a (.virt 3987) := by
  have c65052 := (publicBatchWrapper86_copies2032 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65053 := (publicBatchWrapper86_copies2032 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65054 := (publicBatchWrapper86_copies2032 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1053_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1053 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1053_2
  simp only [← c65052, ← c65053, ← c65054] at e_1053_2
  have hr := e_1053_2
  linear_combination hr

theorem publicBatchWrapper86_f17310 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1053 15) = a (.wire 20 79) * a (.virt 3988) := by
  have c65055 := (publicBatchWrapper86_copies2032 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c65056 := (publicBatchWrapper86_copies2033 a h).1
  have c65057 := (publicBatchWrapper86_copies2033 a h).2.1
  have e_1053_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1053 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1053_3
  simp only [← c65055, ← c65056, ← c65057] at e_1053_3
  have hr := e_1053_3
  linear_combination hr

theorem publicBatchWrapper86_f17311 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1053 19) = a (.wire 20 79) * a (.virt 3989) := by
  have c65058 := (publicBatchWrapper86_copies2033 a h).2.2.1
  have c65059 := (publicBatchWrapper86_copies2033 a h).2.2.2.1
  have c65060 := (publicBatchWrapper86_copies2033 a h).2.2.2.2.1
  have e_1053_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1053 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1053_4
  simp only [← c65058, ← c65059, ← c65060] at e_1053_4
  have hr := e_1053_4
  linear_combination hr

theorem publicBatchWrapper86_f17312 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1053 23) = a (.wire 20 79) * a (.virt 3990) := by
  have c65061 := (publicBatchWrapper86_copies2033 a h).2.2.2.2.2.1
  have c65062 := (publicBatchWrapper86_copies2033 a h).2.2.2.2.2.2.1
  have c65063 := (publicBatchWrapper86_copies2033 a h).2.2.2.2.2.2.2.1
  have e_1053_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1053 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1053_5
  simp only [← c65061, ← c65062, ← c65063] at e_1053_5
  have hr := e_1053_5
  linear_combination hr

theorem publicBatchWrapper86_f17313 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1053 27) = a (.wire 20 79) * a (.virt 3991) := by
  have c65064 := (publicBatchWrapper86_copies2033 a h).2.2.2.2.2.2.2.2.1
  have c65065 := (publicBatchWrapper86_copies2033 a h).2.2.2.2.2.2.2.2.2.1
  have c65066 := (publicBatchWrapper86_copies2033 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1053_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1053 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1053_6
  simp only [← c65064, ← c65065, ← c65066] at e_1053_6
  have hr := e_1053_6
  linear_combination hr

theorem publicBatchWrapper86_f17314 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1053 31) = a (.wire 20 79) * a (.virt 3992) := by
  have c65067 := (publicBatchWrapper86_copies2033 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c65068 := (publicBatchWrapper86_copies2033 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65069 := (publicBatchWrapper86_copies2033 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1053_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1053 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1053_7
  simp only [← c65067, ← c65068, ← c65069] at e_1053_7
  have hr := e_1053_7
  linear_combination hr

theorem publicBatchWrapper86_f17315 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1053 35) = a (.wire 20 79) * a (.virt 3993) := by
  have c65070 := (publicBatchWrapper86_copies2033 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65071 := (publicBatchWrapper86_copies2033 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65072 := (publicBatchWrapper86_copies2033 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1053_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1053 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1053_8
  simp only [← c65070, ← c65071, ← c65072] at e_1053_8
  have hr := e_1053_8
  linear_combination hr

theorem publicBatchWrapper86_f17316 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1053 39) = a (.wire 20 79) * a (.virt 3994) := by
  have c65073 := (publicBatchWrapper86_copies2033 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65074 := (publicBatchWrapper86_copies2033 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65075 := (publicBatchWrapper86_copies2033 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1053_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1053 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1053_9
  simp only [← c65073, ← c65074, ← c65075] at e_1053_9
  have hr := e_1053_9
  linear_combination hr

theorem publicBatchWrapper86_f17317 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1053 43) = a (.wire 20 79) * a (.virt 3995) := by
  have c65076 := (publicBatchWrapper86_copies2033 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65077 := (publicBatchWrapper86_copies2033 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65078 := (publicBatchWrapper86_copies2033 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1053_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1053 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1053_10
  simp only [← c65076, ← c65077, ← c65078] at e_1053_10
  have hr := e_1053_10
  linear_combination hr

theorem publicBatchWrapper86_f17318 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1053 47) = a (.wire 20 79) * a (.virt 3996) := by
  have c65079 := (publicBatchWrapper86_copies2033 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65080 := (publicBatchWrapper86_copies2033 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65081 := (publicBatchWrapper86_copies2033 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1053_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1053 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1053_11
  simp only [← c65079, ← c65080, ← c65081] at e_1053_11
  have hr := e_1053_11
  linear_combination hr

theorem publicBatchWrapper86_f17319 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1053 51) = a (.wire 20 79) * a (.virt 3997) := by
  have c65082 := (publicBatchWrapper86_copies2033 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65083 := (publicBatchWrapper86_copies2033 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65084 := (publicBatchWrapper86_copies2033 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1053_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1053 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1053_12
  simp only [← c65082, ← c65083, ← c65084] at e_1053_12
  have hr := e_1053_12
  linear_combination hr

theorem publicBatchWrapper86_f17320 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1053 55) = a (.wire 20 79) * a (.virt 3998) := by
  have c65085 := (publicBatchWrapper86_copies2033 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65086 := (publicBatchWrapper86_copies2033 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65087 := (publicBatchWrapper86_copies2033 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1053_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1053 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1053_13
  simp only [← c65085, ← c65086, ← c65087] at e_1053_13
  have hr := e_1053_13
  linear_combination hr

theorem publicBatchWrapper86_f17321 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1053 59) = a (.wire 20 79) * a (.virt 3999) := by
  have c65088 := (publicBatchWrapper86_copies2034 a h).1
  have c65089 := (publicBatchWrapper86_copies2034 a h).2.1
  have c65090 := (publicBatchWrapper86_copies2034 a h).2.2.1
  have e_1053_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1053 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1053_14
  simp only [← c65088, ← c65089, ← c65090] at e_1053_14
  have hr := e_1053_14
  linear_combination hr

theorem publicBatchWrapper86_f17322 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1053 63) = a (.wire 20 79) * a (.virt 4000) := by
  have c65091 := (publicBatchWrapper86_copies2034 a h).2.2.2.1
  have c65092 := (publicBatchWrapper86_copies2034 a h).2.2.2.2.1
  have c65093 := (publicBatchWrapper86_copies2034 a h).2.2.2.2.2.1
  have e_1053_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1053 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1053_15
  simp only [← c65091, ← c65092, ← c65093] at e_1053_15
  have hr := e_1053_15
  linear_combination hr

theorem publicBatchWrapper86_f17323 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1053 67) = a (.wire 20 79) * a (.virt 4001) := by
  have c65094 := (publicBatchWrapper86_copies2034 a h).2.2.2.2.2.2.1
  have c65095 := (publicBatchWrapper86_copies2034 a h).2.2.2.2.2.2.2.1
  have c65096 := (publicBatchWrapper86_copies2034 a h).2.2.2.2.2.2.2.2.1
  have e_1053_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1053 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1053_16
  simp only [← c65094, ← c65095, ← c65096] at e_1053_16
  have hr := e_1053_16
  linear_combination hr

theorem publicBatchWrapper86_f17324 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1053 71) = a (.wire 22 35) * a (.virt 4170) := by
  have c65097 := (publicBatchWrapper86_copies2034 a h).2.2.2.2.2.2.2.2.2.1
  have c65098 := (publicBatchWrapper86_copies2034 a h).2.2.2.2.2.2.2.2.2.2.1
  have c65099 := (publicBatchWrapper86_copies2034 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1053_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1053 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1053_17
  simp only [← c65097, ← c65098, ← c65099] at e_1053_17
  have hr := e_1053_17
  linear_combination hr

theorem publicBatchWrapper86_f17325 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1053 75) = a (.wire 22 35) * a (.virt 4171) := by
  have c65100 := (publicBatchWrapper86_copies2034 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65101 := (publicBatchWrapper86_copies2034 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65102 := (publicBatchWrapper86_copies2034 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1053_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1053 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1053_18
  simp only [← c65100, ← c65101, ← c65102] at e_1053_18
  have hr := e_1053_18
  linear_combination hr

theorem publicBatchWrapper86_f17326 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1053 79) = a (.wire 22 35) * a (.virt 4172) := by
  have c65103 := (publicBatchWrapper86_copies2034 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65104 := (publicBatchWrapper86_copies2034 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65105 := (publicBatchWrapper86_copies2034 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1053_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1053 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1053_19
  simp only [← c65103, ← c65104, ← c65105] at e_1053_19
  have hr := e_1053_19
  linear_combination hr

theorem publicBatchWrapper86_f17327 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1054 3) = a (.wire 22 35) * a (.virt 4173) := by
  have c65106 := (publicBatchWrapper86_copies2034 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65107 := (publicBatchWrapper86_copies2034 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65108 := (publicBatchWrapper86_copies2034 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1054_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1054 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1054_0
  simp only [← c65106, ← c65107, ← c65108] at e_1054_0
  have hr := e_1054_0
  linear_combination hr

theorem publicBatchWrapper86_f17328 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1054 7) = a (.wire 22 35) * a (.virt 4174) := by
  have c65109 := (publicBatchWrapper86_copies2034 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65110 := (publicBatchWrapper86_copies2034 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65111 := (publicBatchWrapper86_copies2034 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1054_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1054 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1054_1
  simp only [← c65109, ← c65110, ← c65111] at e_1054_1
  have hr := e_1054_1
  linear_combination hr

theorem publicBatchWrapper86_f17329 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1054 11) = a (.wire 22 35) * a (.virt 4175) := by
  have c65112 := (publicBatchWrapper86_copies2034 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65113 := (publicBatchWrapper86_copies2034 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65114 := (publicBatchWrapper86_copies2034 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1054_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1054 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1054_2
  simp only [← c65112, ← c65113, ← c65114] at e_1054_2
  have hr := e_1054_2
  linear_combination hr

theorem publicBatchWrapper86_f17330 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1054 15) = a (.wire 22 35) * a (.virt 4176) := by
  have c65115 := (publicBatchWrapper86_copies2034 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65116 := (publicBatchWrapper86_copies2034 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65117 := (publicBatchWrapper86_copies2034 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1054_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1054 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1054_3
  simp only [← c65115, ← c65116, ← c65117] at e_1054_3
  have hr := e_1054_3
  linear_combination hr

theorem publicBatchWrapper86_f17331 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1054 19) = a (.wire 22 35) * a (.virt 4177) := by
  have c65118 := (publicBatchWrapper86_copies2034 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65119 := (publicBatchWrapper86_copies2034 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c65120 := (publicBatchWrapper86_copies2035 a h).1
  have e_1054_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1054 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1054_4
  simp only [← c65118, ← c65119, ← c65120] at e_1054_4
  have hr := e_1054_4
  linear_combination hr

theorem publicBatchWrapper86_f17332 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1054 23) = a (.wire 22 35) * a (.virt 4178) := by
  have c65121 := (publicBatchWrapper86_copies2035 a h).2.1
  have c65122 := (publicBatchWrapper86_copies2035 a h).2.2.1
  have c65123 := (publicBatchWrapper86_copies2035 a h).2.2.2.1
  have e_1054_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1054 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1054_5
  simp only [← c65121, ← c65122, ← c65123] at e_1054_5
  have hr := e_1054_5
  linear_combination hr

theorem publicBatchWrapper86_f17333 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1054 27) = a (.wire 22 35) * a (.virt 4179) := by
  have c65124 := (publicBatchWrapper86_copies2035 a h).2.2.2.2.1
  have c65125 := (publicBatchWrapper86_copies2035 a h).2.2.2.2.2.1
  have c65126 := (publicBatchWrapper86_copies2035 a h).2.2.2.2.2.2.1
  have e_1054_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1054 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1054_6
  simp only [← c65124, ← c65125, ← c65126] at e_1054_6
  have hr := e_1054_6
  linear_combination hr

theorem publicBatchWrapper86_f17334 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1054 31) = a (.wire 22 35) * a (.virt 4180) := by
  have c65127 := (publicBatchWrapper86_copies2035 a h).2.2.2.2.2.2.2.1
  have c65128 := (publicBatchWrapper86_copies2035 a h).2.2.2.2.2.2.2.2.1
  have c65129 := (publicBatchWrapper86_copies2035 a h).2.2.2.2.2.2.2.2.2.1
  have e_1054_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1054 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1054_7
  simp only [← c65127, ← c65128, ← c65129] at e_1054_7
  have hr := e_1054_7
  linear_combination hr

theorem publicBatchWrapper86_f17335 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1054 35) = a (.wire 22 35) * a (.virt 4181) := by
  have c65130 := (publicBatchWrapper86_copies2035 a h).2.2.2.2.2.2.2.2.2.2.1
  have c65131 := (publicBatchWrapper86_copies2035 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c65132 := (publicBatchWrapper86_copies2035 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1054_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1054 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1054_8
  simp only [← c65130, ← c65131, ← c65132] at e_1054_8
  have hr := e_1054_8
  linear_combination hr

theorem publicBatchWrapper86_f17336 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1054 39) = a (.wire 22 35) * a (.virt 4182) := by
  have c65133 := (publicBatchWrapper86_copies2035 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65134 := (publicBatchWrapper86_copies2035 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65135 := (publicBatchWrapper86_copies2035 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1054_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1054 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1054_9
  simp only [← c65133, ← c65134, ← c65135] at e_1054_9
  have hr := e_1054_9
  linear_combination hr

theorem publicBatchWrapper86_f17337 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1054 43) = a (.wire 22 35) * a (.virt 4183) := by
  have c65136 := (publicBatchWrapper86_copies2035 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65137 := (publicBatchWrapper86_copies2035 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65138 := (publicBatchWrapper86_copies2035 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1054_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1054 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1054_10
  simp only [← c65136, ← c65137, ← c65138] at e_1054_10
  have hr := e_1054_10
  linear_combination hr

theorem publicBatchWrapper86_f17338 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1054 47) = a (.wire 22 35) * a (.virt 4184) := by
  have c65139 := (publicBatchWrapper86_copies2035 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65140 := (publicBatchWrapper86_copies2035 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65141 := (publicBatchWrapper86_copies2035 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1054_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1054 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1054_11
  simp only [← c65139, ← c65140, ← c65141] at e_1054_11
  have hr := e_1054_11
  linear_combination hr

theorem publicBatchWrapper86_f17339 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1054 51) = a (.wire 22 35) * a (.virt 4185) := by
  have c65142 := (publicBatchWrapper86_copies2035 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65143 := (publicBatchWrapper86_copies2035 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65144 := (publicBatchWrapper86_copies2035 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1054_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1054 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1054_12
  simp only [← c65142, ← c65143, ← c65144] at e_1054_12
  have hr := e_1054_12
  linear_combination hr

theorem publicBatchWrapper86_f17340 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1054 55) = a (.wire 22 35) * a (.virt 4186) := by
  have c65145 := (publicBatchWrapper86_copies2035 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65146 := (publicBatchWrapper86_copies2035 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65147 := (publicBatchWrapper86_copies2035 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1054_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1054 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1054_13
  simp only [← c65145, ← c65146, ← c65147] at e_1054_13
  have hr := e_1054_13
  linear_combination hr

theorem publicBatchWrapper86_f17341 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1054 59) = a (.wire 22 35) * a (.virt 4187) := by
  have c65148 := (publicBatchWrapper86_copies2035 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65149 := (publicBatchWrapper86_copies2035 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65150 := (publicBatchWrapper86_copies2035 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1054_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1054 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1054_14
  simp only [← c65148, ← c65149, ← c65150] at e_1054_14
  have hr := e_1054_14
  linear_combination hr

theorem publicBatchWrapper86_f17342 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1054 63) = a (.wire 22 35) * a (.virt 4188) := by
  have c65151 := (publicBatchWrapper86_copies2035 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c65152 := (publicBatchWrapper86_copies2036 a h).1
  have c65153 := (publicBatchWrapper86_copies2036 a h).2.1
  have e_1054_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1054 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1054_15
  simp only [← c65151, ← c65152, ← c65153] at e_1054_15
  have hr := e_1054_15
  linear_combination hr

theorem publicBatchWrapper86_f17343 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1054 67) = a (.wire 22 35) * a (.virt 4189) := by
  have c65154 := (publicBatchWrapper86_copies2036 a h).2.2.1
  have c65155 := (publicBatchWrapper86_copies2036 a h).2.2.2.1
  have c65156 := (publicBatchWrapper86_copies2036 a h).2.2.2.2.1
  have e_1054_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1054 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1054_16
  simp only [← c65154, ← c65155, ← c65156] at e_1054_16
  have hr := e_1054_16
  linear_combination hr

theorem publicBatchWrapper86_f17344 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1054 71) = a (.wire 22 35) * a (.virt 4190) := by
  have c65157 := (publicBatchWrapper86_copies2036 a h).2.2.2.2.2.1
  have c65158 := (publicBatchWrapper86_copies2036 a h).2.2.2.2.2.2.1
  have c65159 := (publicBatchWrapper86_copies2036 a h).2.2.2.2.2.2.2.1
  have e_1054_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1054 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1054_17
  simp only [← c65157, ← c65158, ← c65159] at e_1054_17
  have hr := e_1054_17
  linear_combination hr

theorem publicBatchWrapper86_f17345 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1054 75) = a (.wire 22 35) * a (.virt 4191) := by
  have c65160 := (publicBatchWrapper86_copies2036 a h).2.2.2.2.2.2.2.2.1
  have c65161 := (publicBatchWrapper86_copies2036 a h).2.2.2.2.2.2.2.2.2.1
  have c65162 := (publicBatchWrapper86_copies2036 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1054_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1054 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1054_18
  simp only [← c65160, ← c65161, ← c65162] at e_1054_18
  have hr := e_1054_18
  linear_combination hr

theorem publicBatchWrapper86_f17346 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1054 79) = a (.wire 22 35) * a (.virt 4192) := by
  have c65163 := (publicBatchWrapper86_copies2036 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c65164 := (publicBatchWrapper86_copies2036 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65165 := (publicBatchWrapper86_copies2036 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1054_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1054 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1054_19
  simp only [← c65163, ← c65164, ← c65165] at e_1054_19
  have hr := e_1054_19
  linear_combination hr

theorem publicBatchWrapper86_f17347 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1055 3) = a (.wire 22 35) * a (.virt 4193) := by
  have c65166 := (publicBatchWrapper86_copies2036 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65167 := (publicBatchWrapper86_copies2036 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65168 := (publicBatchWrapper86_copies2036 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1055_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1055 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1055_0
  simp only [← c65166, ← c65167, ← c65168] at e_1055_0
  have hr := e_1055_0
  linear_combination hr

theorem publicBatchWrapper86_f17348 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1055 7) = a (.wire 22 35) * a (.virt 4194) := by
  have c65169 := (publicBatchWrapper86_copies2036 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65170 := (publicBatchWrapper86_copies2036 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65171 := (publicBatchWrapper86_copies2036 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1055_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1055 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1055_1
  simp only [← c65169, ← c65170, ← c65171] at e_1055_1
  have hr := e_1055_1
  linear_combination hr

theorem publicBatchWrapper86_f17349 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1055 11) = a (.wire 22 35) * a (.virt 4195) := by
  have c65172 := (publicBatchWrapper86_copies2036 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65173 := (publicBatchWrapper86_copies2036 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65174 := (publicBatchWrapper86_copies2036 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1055_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1055 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1055_2
  simp only [← c65172, ← c65173, ← c65174] at e_1055_2
  have hr := e_1055_2
  linear_combination hr

theorem publicBatchWrapper86_f17350 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1055 15) = a (.wire 22 35) * a (.virt 4196) := by
  have c65175 := (publicBatchWrapper86_copies2036 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65176 := (publicBatchWrapper86_copies2036 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65177 := (publicBatchWrapper86_copies2036 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1055_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1055 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1055_3
  simp only [← c65175, ← c65176, ← c65177] at e_1055_3
  have hr := e_1055_3
  linear_combination hr

theorem publicBatchWrapper86_f17351 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1055 19) = a (.wire 22 35) * a (.virt 4197) := by
  have c65178 := (publicBatchWrapper86_copies2036 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65179 := (publicBatchWrapper86_copies2036 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65180 := (publicBatchWrapper86_copies2036 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1055_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1055 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1055_4
  simp only [← c65178, ← c65179, ← c65180] at e_1055_4
  have hr := e_1055_4
  linear_combination hr

theorem publicBatchWrapper86_f17352 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1055 23) = a (.wire 22 35) * a (.virt 4198) := by
  have c65181 := (publicBatchWrapper86_copies2036 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65182 := (publicBatchWrapper86_copies2036 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65183 := (publicBatchWrapper86_copies2036 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1055_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1055 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1055_5
  simp only [← c65181, ← c65182, ← c65183] at e_1055_5
  have hr := e_1055_5
  linear_combination hr

theorem publicBatchWrapper86_f17353 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1055 27) = a (.wire 22 35) * a (.virt 4199) := by
  have c65184 := (publicBatchWrapper86_copies2037 a h).1
  have c65185 := (publicBatchWrapper86_copies2037 a h).2.1
  have c65186 := (publicBatchWrapper86_copies2037 a h).2.2.1
  have e_1055_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1055 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1055_6
  simp only [← c65184, ← c65185, ← c65186] at e_1055_6
  have hr := e_1055_6
  linear_combination hr

theorem publicBatchWrapper86_f17354 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1055 31) = a (.wire 22 35) * a (.virt 4200) := by
  have c65187 := (publicBatchWrapper86_copies2037 a h).2.2.2.1
  have c65188 := (publicBatchWrapper86_copies2037 a h).2.2.2.2.1
  have c65189 := (publicBatchWrapper86_copies2037 a h).2.2.2.2.2.1
  have e_1055_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1055 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1055_7
  simp only [← c65187, ← c65188, ← c65189] at e_1055_7
  have hr := e_1055_7
  linear_combination hr

theorem publicBatchWrapper86_f17355 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1055 35) = a (.wire 22 35) * a (.virt 4201) := by
  have c65190 := (publicBatchWrapper86_copies2037 a h).2.2.2.2.2.2.1
  have c65191 := (publicBatchWrapper86_copies2037 a h).2.2.2.2.2.2.2.1
  have c65192 := (publicBatchWrapper86_copies2037 a h).2.2.2.2.2.2.2.2.1
  have e_1055_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1055 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1055_8
  simp only [← c65190, ← c65191, ← c65192] at e_1055_8
  have hr := e_1055_8
  linear_combination hr

theorem publicBatchWrapper86_f17356 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1055 39) = a (.wire 22 71) * a (.virt 4370) := by
  have c65193 := (publicBatchWrapper86_copies2037 a h).2.2.2.2.2.2.2.2.2.1
  have c65194 := (publicBatchWrapper86_copies2037 a h).2.2.2.2.2.2.2.2.2.2.1
  have c65195 := (publicBatchWrapper86_copies2037 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1055_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1055 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1055_9
  simp only [← c65193, ← c65194, ← c65195] at e_1055_9
  have hr := e_1055_9
  linear_combination hr

theorem publicBatchWrapper86_f17357 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1055 43) = a (.wire 22 71) * a (.virt 4371) := by
  have c65196 := (publicBatchWrapper86_copies2037 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65197 := (publicBatchWrapper86_copies2037 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65198 := (publicBatchWrapper86_copies2037 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1055_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1055 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1055_10
  simp only [← c65196, ← c65197, ← c65198] at e_1055_10
  have hr := e_1055_10
  linear_combination hr

theorem publicBatchWrapper86_f17358 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1055 47) = a (.wire 22 71) * a (.virt 4372) := by
  have c65199 := (publicBatchWrapper86_copies2037 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65200 := (publicBatchWrapper86_copies2037 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65201 := (publicBatchWrapper86_copies2037 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1055_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1055 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1055_11
  simp only [← c65199, ← c65200, ← c65201] at e_1055_11
  have hr := e_1055_11
  linear_combination hr

theorem publicBatchWrapper86_f17359 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1055 51) = a (.wire 22 71) * a (.virt 4373) := by
  have c65202 := (publicBatchWrapper86_copies2037 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65203 := (publicBatchWrapper86_copies2037 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65204 := (publicBatchWrapper86_copies2037 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1055_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1055 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1055_12
  simp only [← c65202, ← c65203, ← c65204] at e_1055_12
  have hr := e_1055_12
  linear_combination hr

theorem publicBatchWrapper86_f17360 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1055 55) = a (.wire 22 71) * a (.virt 4374) := by
  have c65205 := (publicBatchWrapper86_copies2037 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65206 := (publicBatchWrapper86_copies2037 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65207 := (publicBatchWrapper86_copies2037 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1055_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1055 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1055_13
  simp only [← c65205, ← c65206, ← c65207] at e_1055_13
  have hr := e_1055_13
  linear_combination hr

theorem publicBatchWrapper86_f17361 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1055 59) = a (.wire 22 71) * a (.virt 4375) := by
  have c65208 := (publicBatchWrapper86_copies2037 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65209 := (publicBatchWrapper86_copies2037 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65210 := (publicBatchWrapper86_copies2037 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1055_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1055 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1055_14
  simp only [← c65208, ← c65209, ← c65210] at e_1055_14
  have hr := e_1055_14
  linear_combination hr

theorem publicBatchWrapper86_f17362 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1055 63) = a (.wire 22 71) * a (.virt 4376) := by
  have c65211 := (publicBatchWrapper86_copies2037 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65212 := (publicBatchWrapper86_copies2037 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65213 := (publicBatchWrapper86_copies2037 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1055_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1055 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1055_15
  simp only [← c65211, ← c65212, ← c65213] at e_1055_15
  have hr := e_1055_15
  linear_combination hr

theorem publicBatchWrapper86_f17363 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1055 67) = a (.wire 22 71) * a (.virt 4377) := by
  have c65214 := (publicBatchWrapper86_copies2037 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65215 := (publicBatchWrapper86_copies2037 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c65216 := (publicBatchWrapper86_copies2038 a h).1
  have e_1055_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1055 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1055_16
  simp only [← c65214, ← c65215, ← c65216] at e_1055_16
  have hr := e_1055_16
  linear_combination hr

theorem publicBatchWrapper86_f17364 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1055 71) = a (.wire 22 71) * a (.virt 4378) := by
  have c65217 := (publicBatchWrapper86_copies2038 a h).2.1
  have c65218 := (publicBatchWrapper86_copies2038 a h).2.2.1
  have c65219 := (publicBatchWrapper86_copies2038 a h).2.2.2.1
  have e_1055_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1055 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1055_17
  simp only [← c65217, ← c65218, ← c65219] at e_1055_17
  have hr := e_1055_17
  linear_combination hr

theorem publicBatchWrapper86_f17365 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1055 75) = a (.wire 22 71) * a (.virt 4379) := by
  have c65220 := (publicBatchWrapper86_copies2038 a h).2.2.2.2.1
  have c65221 := (publicBatchWrapper86_copies2038 a h).2.2.2.2.2.1
  have c65222 := (publicBatchWrapper86_copies2038 a h).2.2.2.2.2.2.1
  have e_1055_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1055 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1055_18
  simp only [← c65220, ← c65221, ← c65222] at e_1055_18
  have hr := e_1055_18
  linear_combination hr

theorem publicBatchWrapper86_f17366 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1055 79) = a (.wire 22 71) * a (.virt 4380) := by
  have c65223 := (publicBatchWrapper86_copies2038 a h).2.2.2.2.2.2.2.1
  have c65224 := (publicBatchWrapper86_copies2038 a h).2.2.2.2.2.2.2.2.1
  have c65225 := (publicBatchWrapper86_copies2038 a h).2.2.2.2.2.2.2.2.2.1
  have e_1055_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1055 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1055_19
  simp only [← c65223, ← c65224, ← c65225] at e_1055_19
  have hr := e_1055_19
  linear_combination hr

theorem publicBatchWrapper86_f17367 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1056 3) = a (.wire 22 71) * a (.virt 4381) := by
  have c65226 := (publicBatchWrapper86_copies2038 a h).2.2.2.2.2.2.2.2.2.2.1
  have c65227 := (publicBatchWrapper86_copies2038 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c65228 := (publicBatchWrapper86_copies2038 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1056_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1056 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1056_0
  simp only [← c65226, ← c65227, ← c65228] at e_1056_0
  have hr := e_1056_0
  linear_combination hr

theorem publicBatchWrapper86_f17368 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1056 7) = a (.wire 22 71) * a (.virt 4382) := by
  have c65229 := (publicBatchWrapper86_copies2038 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65230 := (publicBatchWrapper86_copies2038 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65231 := (publicBatchWrapper86_copies2038 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1056_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1056 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1056_1
  simp only [← c65229, ← c65230, ← c65231] at e_1056_1
  have hr := e_1056_1
  linear_combination hr

theorem publicBatchWrapper86_f17369 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1056 11) = a (.wire 22 71) * a (.virt 4383) := by
  have c65232 := (publicBatchWrapper86_copies2038 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65233 := (publicBatchWrapper86_copies2038 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65234 := (publicBatchWrapper86_copies2038 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1056_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1056 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1056_2
  simp only [← c65232, ← c65233, ← c65234] at e_1056_2
  have hr := e_1056_2
  linear_combination hr

theorem publicBatchWrapper86_f17370 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1056 15) = a (.wire 22 71) * a (.virt 4384) := by
  have c65235 := (publicBatchWrapper86_copies2038 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65236 := (publicBatchWrapper86_copies2038 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65237 := (publicBatchWrapper86_copies2038 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1056_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1056 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1056_3
  simp only [← c65235, ← c65236, ← c65237] at e_1056_3
  have hr := e_1056_3
  linear_combination hr

theorem publicBatchWrapper86_f17371 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1056 19) = a (.wire 22 71) * a (.virt 4385) := by
  have c65238 := (publicBatchWrapper86_copies2038 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65239 := (publicBatchWrapper86_copies2038 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65240 := (publicBatchWrapper86_copies2038 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1056_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1056 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1056_4
  simp only [← c65238, ← c65239, ← c65240] at e_1056_4
  have hr := e_1056_4
  linear_combination hr

theorem publicBatchWrapper86_f17372 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1056 23) = a (.wire 22 71) * a (.virt 4386) := by
  have c65241 := (publicBatchWrapper86_copies2038 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65242 := (publicBatchWrapper86_copies2038 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65243 := (publicBatchWrapper86_copies2038 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1056_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1056 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1056_5
  simp only [← c65241, ← c65242, ← c65243] at e_1056_5
  have hr := e_1056_5
  linear_combination hr

theorem publicBatchWrapper86_f17373 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1056 27) = a (.wire 22 71) * a (.virt 4387) := by
  have c65244 := (publicBatchWrapper86_copies2038 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65245 := (publicBatchWrapper86_copies2038 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65246 := (publicBatchWrapper86_copies2038 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1056_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1056 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1056_6
  simp only [← c65244, ← c65245, ← c65246] at e_1056_6
  have hr := e_1056_6
  linear_combination hr

theorem publicBatchWrapper86_f17374 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1056 31) = a (.wire 22 71) * a (.virt 4388) := by
  have c65247 := (publicBatchWrapper86_copies2038 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c65248 := (publicBatchWrapper86_copies2039 a h).1
  have c65249 := (publicBatchWrapper86_copies2039 a h).2.1
  have e_1056_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1056 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1056_7
  simp only [← c65247, ← c65248, ← c65249] at e_1056_7
  have hr := e_1056_7
  linear_combination hr

theorem publicBatchWrapper86_f17375 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1056 35) = a (.wire 22 71) * a (.virt 4389) := by
  have c65250 := (publicBatchWrapper86_copies2039 a h).2.2.1
  have c65251 := (publicBatchWrapper86_copies2039 a h).2.2.2.1
  have c65252 := (publicBatchWrapper86_copies2039 a h).2.2.2.2.1
  have e_1056_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1056 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1056_8
  simp only [← c65250, ← c65251, ← c65252] at e_1056_8
  have hr := e_1056_8
  linear_combination hr

theorem publicBatchWrapper86_f17376 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1056 39) = a (.wire 22 71) * a (.virt 4390) := by
  have c65253 := (publicBatchWrapper86_copies2039 a h).2.2.2.2.2.1
  have c65254 := (publicBatchWrapper86_copies2039 a h).2.2.2.2.2.2.1
  have c65255 := (publicBatchWrapper86_copies2039 a h).2.2.2.2.2.2.2.1
  have e_1056_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1056 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1056_9
  simp only [← c65253, ← c65254, ← c65255] at e_1056_9
  have hr := e_1056_9
  linear_combination hr

theorem publicBatchWrapper86_f17377 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1056 43) = a (.wire 22 71) * a (.virt 4391) := by
  have c65256 := (publicBatchWrapper86_copies2039 a h).2.2.2.2.2.2.2.2.1
  have c65257 := (publicBatchWrapper86_copies2039 a h).2.2.2.2.2.2.2.2.2.1
  have c65258 := (publicBatchWrapper86_copies2039 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1056_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1056 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1056_10
  simp only [← c65256, ← c65257, ← c65258] at e_1056_10
  have hr := e_1056_10
  linear_combination hr

theorem publicBatchWrapper86_f17378 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1056 47) = a (.wire 22 71) * a (.virt 4392) := by
  have c65259 := (publicBatchWrapper86_copies2039 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c65260 := (publicBatchWrapper86_copies2039 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65261 := (publicBatchWrapper86_copies2039 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1056_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1056 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1056_11
  simp only [← c65259, ← c65260, ← c65261] at e_1056_11
  have hr := e_1056_11
  linear_combination hr

theorem publicBatchWrapper86_f17379 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1056 51) = a (.wire 22 71) * a (.virt 4393) := by
  have c65262 := (publicBatchWrapper86_copies2039 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65263 := (publicBatchWrapper86_copies2039 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65264 := (publicBatchWrapper86_copies2039 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1056_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1056 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1056_12
  simp only [← c65262, ← c65263, ← c65264] at e_1056_12
  have hr := e_1056_12
  linear_combination hr

theorem publicBatchWrapper86_f17380 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1056 55) = a (.wire 22 71) * a (.virt 4394) := by
  have c65265 := (publicBatchWrapper86_copies2039 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65266 := (publicBatchWrapper86_copies2039 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65267 := (publicBatchWrapper86_copies2039 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1056_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1056 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1056_13
  simp only [← c65265, ← c65266, ← c65267] at e_1056_13
  have hr := e_1056_13
  linear_combination hr

theorem publicBatchWrapper86_f17381 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1056 59) = a (.wire 22 71) * a (.virt 4395) := by
  have c65268 := (publicBatchWrapper86_copies2039 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65269 := (publicBatchWrapper86_copies2039 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65270 := (publicBatchWrapper86_copies2039 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1056_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1056 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1056_14
  simp only [← c65268, ← c65269, ← c65270] at e_1056_14
  have hr := e_1056_14
  linear_combination hr

theorem publicBatchWrapper86_f17382 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1056 63) = a (.wire 22 71) * a (.virt 4396) := by
  have c65271 := (publicBatchWrapper86_copies2039 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65272 := (publicBatchWrapper86_copies2039 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65273 := (publicBatchWrapper86_copies2039 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1056_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1056 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1056_15
  simp only [← c65271, ← c65272, ← c65273] at e_1056_15
  have hr := e_1056_15
  linear_combination hr

theorem publicBatchWrapper86_f17383 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1056 67) = a (.wire 22 71) * a (.virt 4397) := by
  have c65274 := (publicBatchWrapper86_copies2039 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65275 := (publicBatchWrapper86_copies2039 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65276 := (publicBatchWrapper86_copies2039 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1056_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1056 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1056_16
  simp only [← c65274, ← c65275, ← c65276] at e_1056_16
  have hr := e_1056_16
  linear_combination hr

theorem publicBatchWrapper86_f17384 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1056 71) = a (.wire 22 71) * a (.virt 4398) := by
  have c65277 := (publicBatchWrapper86_copies2039 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65278 := (publicBatchWrapper86_copies2039 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65279 := (publicBatchWrapper86_copies2039 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1056_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1056 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1056_17
  simp only [← c65277, ← c65278, ← c65279] at e_1056_17
  have hr := e_1056_17
  linear_combination hr

theorem publicBatchWrapper86_f17385 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1056 75) = a (.wire 22 71) * a (.virt 4399) := by
  have c65280 := (publicBatchWrapper86_copies2040 a h).1
  have c65281 := (publicBatchWrapper86_copies2040 a h).2.1
  have c65282 := (publicBatchWrapper86_copies2040 a h).2.2.1
  have e_1056_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1056 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1056_18
  simp only [← c65280, ← c65281, ← c65282] at e_1056_18
  have hr := e_1056_18
  linear_combination hr

theorem publicBatchWrapper86_f17386 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1056 79) = a (.wire 22 71) * a (.virt 4400) := by
  have c65283 := (publicBatchWrapper86_copies2040 a h).2.2.2.1
  have c65284 := (publicBatchWrapper86_copies2040 a h).2.2.2.2.1
  have c65285 := (publicBatchWrapper86_copies2040 a h).2.2.2.2.2.1
  have e_1056_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1056 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1056_19
  simp only [← c65283, ← c65284, ← c65285] at e_1056_19
  have hr := e_1056_19
  linear_combination hr

theorem publicBatchWrapper86_f17387 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1057 3) = a (.wire 22 71) * a (.virt 4401) := by
  have c65286 := (publicBatchWrapper86_copies2040 a h).2.2.2.2.2.2.1
  have c65287 := (publicBatchWrapper86_copies2040 a h).2.2.2.2.2.2.2.1
  have c65288 := (publicBatchWrapper86_copies2040 a h).2.2.2.2.2.2.2.2.1
  have e_1057_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1057 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1057_0
  simp only [← c65286, ← c65287, ← c65288] at e_1057_0
  have hr := e_1057_0
  linear_combination hr

theorem publicBatchWrapper86_f17388 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1057 7) = a (.wire 24 27) * a (.virt 4570) := by
  have c65289 := (publicBatchWrapper86_copies2040 a h).2.2.2.2.2.2.2.2.2.1
  have c65290 := (publicBatchWrapper86_copies2040 a h).2.2.2.2.2.2.2.2.2.2.1
  have c65291 := (publicBatchWrapper86_copies2040 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1057_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1057 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1057_1
  simp only [← c65289, ← c65290, ← c65291] at e_1057_1
  have hr := e_1057_1
  linear_combination hr

theorem publicBatchWrapper86_f17389 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1057 11) = a (.wire 24 27) * a (.virt 4571) := by
  have c65292 := (publicBatchWrapper86_copies2040 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65293 := (publicBatchWrapper86_copies2040 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65294 := (publicBatchWrapper86_copies2040 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1057_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1057 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1057_2
  simp only [← c65292, ← c65293, ← c65294] at e_1057_2
  have hr := e_1057_2
  linear_combination hr

theorem publicBatchWrapper86_f17390 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1057 15) = a (.wire 24 27) * a (.virt 4572) := by
  have c65295 := (publicBatchWrapper86_copies2040 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65296 := (publicBatchWrapper86_copies2040 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65297 := (publicBatchWrapper86_copies2040 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1057_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1057 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1057_3
  simp only [← c65295, ← c65296, ← c65297] at e_1057_3
  have hr := e_1057_3
  linear_combination hr

theorem publicBatchWrapper86_f17391 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1057 19) = a (.wire 24 27) * a (.virt 4573) := by
  have c65298 := (publicBatchWrapper86_copies2040 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65299 := (publicBatchWrapper86_copies2040 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65300 := (publicBatchWrapper86_copies2040 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1057_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1057 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1057_4
  simp only [← c65298, ← c65299, ← c65300] at e_1057_4
  have hr := e_1057_4
  linear_combination hr

theorem publicBatchWrapper86_f17392 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1057 23) = a (.wire 24 27) * a (.virt 4574) := by
  have c65301 := (publicBatchWrapper86_copies2040 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65302 := (publicBatchWrapper86_copies2040 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65303 := (publicBatchWrapper86_copies2040 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1057_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1057 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1057_5
  simp only [← c65301, ← c65302, ← c65303] at e_1057_5
  have hr := e_1057_5
  linear_combination hr

theorem publicBatchWrapper86_f17393 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1057 27) = a (.wire 24 27) * a (.virt 4575) := by
  have c65304 := (publicBatchWrapper86_copies2040 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65305 := (publicBatchWrapper86_copies2040 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65306 := (publicBatchWrapper86_copies2040 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1057_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1057 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1057_6
  simp only [← c65304, ← c65305, ← c65306] at e_1057_6
  have hr := e_1057_6
  linear_combination hr

theorem publicBatchWrapper86_f17394 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1057 31) = a (.wire 24 27) * a (.virt 4576) := by
  have c65307 := (publicBatchWrapper86_copies2040 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65308 := (publicBatchWrapper86_copies2040 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65309 := (publicBatchWrapper86_copies2040 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1057_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1057 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1057_7
  simp only [← c65307, ← c65308, ← c65309] at e_1057_7
  have hr := e_1057_7
  linear_combination hr

theorem publicBatchWrapper86_f17395 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1057 35) = a (.wire 24 27) * a (.virt 4577) := by
  have c65310 := (publicBatchWrapper86_copies2040 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65311 := (publicBatchWrapper86_copies2040 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c65312 := (publicBatchWrapper86_copies2041 a h).1
  have e_1057_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1057 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1057_8
  simp only [← c65310, ← c65311, ← c65312] at e_1057_8
  have hr := e_1057_8
  linear_combination hr

theorem publicBatchWrapper86_f17396 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1057 39) = a (.wire 24 27) * a (.virt 4578) := by
  have c65313 := (publicBatchWrapper86_copies2041 a h).2.1
  have c65314 := (publicBatchWrapper86_copies2041 a h).2.2.1
  have c65315 := (publicBatchWrapper86_copies2041 a h).2.2.2.1
  have e_1057_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1057 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1057_9
  simp only [← c65313, ← c65314, ← c65315] at e_1057_9
  have hr := e_1057_9
  linear_combination hr

theorem publicBatchWrapper86_f17397 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1057 43) = a (.wire 24 27) * a (.virt 4579) := by
  have c65316 := (publicBatchWrapper86_copies2041 a h).2.2.2.2.1
  have c65317 := (publicBatchWrapper86_copies2041 a h).2.2.2.2.2.1
  have c65318 := (publicBatchWrapper86_copies2041 a h).2.2.2.2.2.2.1
  have e_1057_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1057 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1057_10
  simp only [← c65316, ← c65317, ← c65318] at e_1057_10
  have hr := e_1057_10
  linear_combination hr

theorem publicBatchWrapper86_f17398 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1057 47) = a (.wire 24 27) * a (.virt 4580) := by
  have c65319 := (publicBatchWrapper86_copies2041 a h).2.2.2.2.2.2.2.1
  have c65320 := (publicBatchWrapper86_copies2041 a h).2.2.2.2.2.2.2.2.1
  have c65321 := (publicBatchWrapper86_copies2041 a h).2.2.2.2.2.2.2.2.2.1
  have e_1057_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1057 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1057_11
  simp only [← c65319, ← c65320, ← c65321] at e_1057_11
  have hr := e_1057_11
  linear_combination hr

theorem publicBatchWrapper86_f17399 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1057 51) = a (.wire 24 27) * a (.virt 4581) := by
  have c65322 := (publicBatchWrapper86_copies2041 a h).2.2.2.2.2.2.2.2.2.2.1
  have c65323 := (publicBatchWrapper86_copies2041 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c65324 := (publicBatchWrapper86_copies2041 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1057_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1057 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1057_12
  simp only [← c65322, ← c65323, ← c65324] at e_1057_12
  have hr := e_1057_12
  linear_combination hr

theorem publicBatchWrapper86_f17400 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1057 55) = a (.wire 24 27) * a (.virt 4582) := by
  have c65325 := (publicBatchWrapper86_copies2041 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65326 := (publicBatchWrapper86_copies2041 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65327 := (publicBatchWrapper86_copies2041 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1057_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1057 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1057_13
  simp only [← c65325, ← c65326, ← c65327] at e_1057_13
  have hr := e_1057_13
  linear_combination hr

theorem publicBatchWrapper86_f17401 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1057 59) = a (.wire 24 27) * a (.virt 4583) := by
  have c65328 := (publicBatchWrapper86_copies2041 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65329 := (publicBatchWrapper86_copies2041 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65330 := (publicBatchWrapper86_copies2041 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1057_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1057 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1057_14
  simp only [← c65328, ← c65329, ← c65330] at e_1057_14
  have hr := e_1057_14
  linear_combination hr

theorem publicBatchWrapper86_f17402 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1057 63) = a (.wire 24 27) * a (.virt 4584) := by
  have c65331 := (publicBatchWrapper86_copies2041 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65332 := (publicBatchWrapper86_copies2041 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65333 := (publicBatchWrapper86_copies2041 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1057_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1057 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1057_15
  simp only [← c65331, ← c65332, ← c65333] at e_1057_15
  have hr := e_1057_15
  linear_combination hr

theorem publicBatchWrapper86_f17403 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1057 67) = a (.wire 24 27) * a (.virt 4585) := by
  have c65334 := (publicBatchWrapper86_copies2041 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65335 := (publicBatchWrapper86_copies2041 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65336 := (publicBatchWrapper86_copies2041 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1057_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1057 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1057_16
  simp only [← c65334, ← c65335, ← c65336] at e_1057_16
  have hr := e_1057_16
  linear_combination hr

theorem publicBatchWrapper86_f17404 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1057 71) = a (.wire 24 27) * a (.virt 4586) := by
  have c65337 := (publicBatchWrapper86_copies2041 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65338 := (publicBatchWrapper86_copies2041 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65339 := (publicBatchWrapper86_copies2041 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1057_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1057 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1057_17
  simp only [← c65337, ← c65338, ← c65339] at e_1057_17
  have hr := e_1057_17
  linear_combination hr

theorem publicBatchWrapper86_f17405 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1057 75) = a (.wire 24 27) * a (.virt 4587) := by
  have c65340 := (publicBatchWrapper86_copies2041 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65341 := (publicBatchWrapper86_copies2041 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65342 := (publicBatchWrapper86_copies2041 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1057_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1057 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1057_18
  simp only [← c65340, ← c65341, ← c65342] at e_1057_18
  have hr := e_1057_18
  linear_combination hr

theorem publicBatchWrapper86_f17406 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1057 79) = a (.wire 24 27) * a (.virt 4588) := by
  have c65343 := (publicBatchWrapper86_copies2041 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c65344 := (publicBatchWrapper86_copies2042 a h).1
  have c65345 := (publicBatchWrapper86_copies2042 a h).2.1
  have e_1057_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1057 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1057_19
  simp only [← c65343, ← c65344, ← c65345] at e_1057_19
  have hr := e_1057_19
  linear_combination hr

theorem publicBatchWrapper86_f17407 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1058 3) = a (.wire 24 27) * a (.virt 4589) := by
  have c65346 := (publicBatchWrapper86_copies2042 a h).2.2.1
  have c65347 := (publicBatchWrapper86_copies2042 a h).2.2.2.1
  have c65348 := (publicBatchWrapper86_copies2042 a h).2.2.2.2.1
  have e_1058_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1058 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1058_0
  simp only [← c65346, ← c65347, ← c65348] at e_1058_0
  have hr := e_1058_0
  linear_combination hr

theorem publicBatchWrapper86_f17408 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1058 7) = a (.wire 24 27) * a (.virt 4590) := by
  have c65349 := (publicBatchWrapper86_copies2042 a h).2.2.2.2.2.1
  have c65350 := (publicBatchWrapper86_copies2042 a h).2.2.2.2.2.2.1
  have c65351 := (publicBatchWrapper86_copies2042 a h).2.2.2.2.2.2.2.1
  have e_1058_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1058 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1058_1
  simp only [← c65349, ← c65350, ← c65351] at e_1058_1
  have hr := e_1058_1
  linear_combination hr

theorem publicBatchWrapper86_f17409 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1058 11) = a (.wire 24 27) * a (.virt 4591) := by
  have c65352 := (publicBatchWrapper86_copies2042 a h).2.2.2.2.2.2.2.2.1
  have c65353 := (publicBatchWrapper86_copies2042 a h).2.2.2.2.2.2.2.2.2.1
  have c65354 := (publicBatchWrapper86_copies2042 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1058_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1058 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1058_2
  simp only [← c65352, ← c65353, ← c65354] at e_1058_2
  have hr := e_1058_2
  linear_combination hr

theorem publicBatchWrapper86_f17410 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1058 15) = a (.wire 24 27) * a (.virt 4592) := by
  have c65355 := (publicBatchWrapper86_copies2042 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c65356 := (publicBatchWrapper86_copies2042 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65357 := (publicBatchWrapper86_copies2042 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1058_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1058 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1058_3
  simp only [← c65355, ← c65356, ← c65357] at e_1058_3
  have hr := e_1058_3
  linear_combination hr

theorem publicBatchWrapper86_f17411 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1058 19) = a (.wire 24 27) * a (.virt 4593) := by
  have c65358 := (publicBatchWrapper86_copies2042 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65359 := (publicBatchWrapper86_copies2042 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65360 := (publicBatchWrapper86_copies2042 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1058_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1058 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1058_4
  simp only [← c65358, ← c65359, ← c65360] at e_1058_4
  have hr := e_1058_4
  linear_combination hr

theorem publicBatchWrapper86_f17412 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1058 23) = a (.wire 24 27) * a (.virt 4594) := by
  have c65361 := (publicBatchWrapper86_copies2042 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65362 := (publicBatchWrapper86_copies2042 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65363 := (publicBatchWrapper86_copies2042 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1058_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1058 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1058_5
  simp only [← c65361, ← c65362, ← c65363] at e_1058_5
  have hr := e_1058_5
  linear_combination hr

theorem publicBatchWrapper86_f17413 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1058 27) = a (.wire 24 27) * a (.virt 4595) := by
  have c65364 := (publicBatchWrapper86_copies2042 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65365 := (publicBatchWrapper86_copies2042 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65366 := (publicBatchWrapper86_copies2042 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1058_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1058 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1058_6
  simp only [← c65364, ← c65365, ← c65366] at e_1058_6
  have hr := e_1058_6
  linear_combination hr

theorem publicBatchWrapper86_f17414 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1058 31) = a (.wire 24 27) * a (.virt 4596) := by
  have c65367 := (publicBatchWrapper86_copies2042 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65368 := (publicBatchWrapper86_copies2042 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65369 := (publicBatchWrapper86_copies2042 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1058_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1058 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1058_7
  simp only [← c65367, ← c65368, ← c65369] at e_1058_7
  have hr := e_1058_7
  linear_combination hr

theorem publicBatchWrapper86_f17415 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1058 35) = a (.wire 24 27) * a (.virt 4597) := by
  have c65370 := (publicBatchWrapper86_copies2042 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65371 := (publicBatchWrapper86_copies2042 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65372 := (publicBatchWrapper86_copies2042 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1058_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1058 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1058_8
  simp only [← c65370, ← c65371, ← c65372] at e_1058_8
  have hr := e_1058_8
  linear_combination hr

theorem publicBatchWrapper86_f17416 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1058 39) = a (.wire 24 27) * a (.virt 4598) := by
  have c65373 := (publicBatchWrapper86_copies2042 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65374 := (publicBatchWrapper86_copies2042 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65375 := (publicBatchWrapper86_copies2042 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1058_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1058 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1058_9
  simp only [← c65373, ← c65374, ← c65375] at e_1058_9
  have hr := e_1058_9
  linear_combination hr

theorem publicBatchWrapper86_f17417 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1058 43) = a (.wire 24 27) * a (.virt 4599) := by
  have c65376 := (publicBatchWrapper86_copies2043 a h).1
  have c65377 := (publicBatchWrapper86_copies2043 a h).2.1
  have c65378 := (publicBatchWrapper86_copies2043 a h).2.2.1
  have e_1058_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1058 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1058_10
  simp only [← c65376, ← c65377, ← c65378] at e_1058_10
  have hr := e_1058_10
  linear_combination hr

theorem publicBatchWrapper86_f17418 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1058 47) = a (.wire 24 27) * a (.virt 4600) := by
  have c65379 := (publicBatchWrapper86_copies2043 a h).2.2.2.1
  have c65380 := (publicBatchWrapper86_copies2043 a h).2.2.2.2.1
  have c65381 := (publicBatchWrapper86_copies2043 a h).2.2.2.2.2.1
  have e_1058_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1058 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1058_11
  simp only [← c65379, ← c65380, ← c65381] at e_1058_11
  have hr := e_1058_11
  linear_combination hr

theorem publicBatchWrapper86_f17419 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1058 51) = a (.wire 24 27) * a (.virt 4601) := by
  have c65382 := (publicBatchWrapper86_copies2043 a h).2.2.2.2.2.2.1
  have c65383 := (publicBatchWrapper86_copies2043 a h).2.2.2.2.2.2.2.1
  have c65384 := (publicBatchWrapper86_copies2043 a h).2.2.2.2.2.2.2.2.1
  have e_1058_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1058 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1058_12
  simp only [← c65382, ← c65383, ← c65384] at e_1058_12
  have hr := e_1058_12
  linear_combination hr

theorem publicBatchWrapper86_f17420 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1058 55) = a (.wire 24 63) * a (.virt 4770) := by
  have c65385 := (publicBatchWrapper86_copies2043 a h).2.2.2.2.2.2.2.2.2.1
  have c65386 := (publicBatchWrapper86_copies2043 a h).2.2.2.2.2.2.2.2.2.2.1
  have c65387 := (publicBatchWrapper86_copies2043 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1058_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1058 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1058_13
  simp only [← c65385, ← c65386, ← c65387] at e_1058_13
  have hr := e_1058_13
  linear_combination hr

theorem publicBatchWrapper86_f17421 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1058 59) = a (.wire 24 63) * a (.virt 4771) := by
  have c65388 := (publicBatchWrapper86_copies2043 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65389 := (publicBatchWrapper86_copies2043 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65390 := (publicBatchWrapper86_copies2043 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1058_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1058 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1058_14
  simp only [← c65388, ← c65389, ← c65390] at e_1058_14
  have hr := e_1058_14
  linear_combination hr

theorem publicBatchWrapper86_f17422 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1058 63) = a (.wire 24 63) * a (.virt 4772) := by
  have c65391 := (publicBatchWrapper86_copies2043 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65392 := (publicBatchWrapper86_copies2043 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65393 := (publicBatchWrapper86_copies2043 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1058_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1058 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1058_15
  simp only [← c65391, ← c65392, ← c65393] at e_1058_15
  have hr := e_1058_15
  linear_combination hr

theorem publicBatchWrapper86_f17423 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1058 67) = a (.wire 24 63) * a (.virt 4773) := by
  have c65394 := (publicBatchWrapper86_copies2043 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65395 := (publicBatchWrapper86_copies2043 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65396 := (publicBatchWrapper86_copies2043 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1058_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1058 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1058_16
  simp only [← c65394, ← c65395, ← c65396] at e_1058_16
  have hr := e_1058_16
  linear_combination hr

theorem publicBatchWrapper86_f17424 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1058 71) = a (.wire 24 63) * a (.virt 4774) := by
  have c65397 := (publicBatchWrapper86_copies2043 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65398 := (publicBatchWrapper86_copies2043 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65399 := (publicBatchWrapper86_copies2043 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1058_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1058 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1058_17
  simp only [← c65397, ← c65398, ← c65399] at e_1058_17
  have hr := e_1058_17
  linear_combination hr

theorem publicBatchWrapper86_f17425 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1058 75) = a (.wire 24 63) * a (.virt 4775) := by
  have c65400 := (publicBatchWrapper86_copies2043 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65401 := (publicBatchWrapper86_copies2043 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65402 := (publicBatchWrapper86_copies2043 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1058_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1058 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1058_18
  simp only [← c65400, ← c65401, ← c65402] at e_1058_18
  have hr := e_1058_18
  linear_combination hr

theorem publicBatchWrapper86_f17426 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1058 79) = a (.wire 24 63) * a (.virt 4776) := by
  have c65403 := (publicBatchWrapper86_copies2043 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65404 := (publicBatchWrapper86_copies2043 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65405 := (publicBatchWrapper86_copies2043 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1058_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1058 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1058_19
  simp only [← c65403, ← c65404, ← c65405] at e_1058_19
  have hr := e_1058_19
  linear_combination hr

theorem publicBatchWrapper86_f17427 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1059 3) = a (.wire 24 63) * a (.virt 4777) := by
  have c65406 := (publicBatchWrapper86_copies2043 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65407 := (publicBatchWrapper86_copies2043 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c65408 := (publicBatchWrapper86_copies2044 a h).1
  have e_1059_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1059 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1059_0
  simp only [← c65406, ← c65407, ← c65408] at e_1059_0
  have hr := e_1059_0
  linear_combination hr

theorem publicBatchWrapper86_f17428 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1059 7) = a (.wire 24 63) * a (.virt 4778) := by
  have c65409 := (publicBatchWrapper86_copies2044 a h).2.1
  have c65410 := (publicBatchWrapper86_copies2044 a h).2.2.1
  have c65411 := (publicBatchWrapper86_copies2044 a h).2.2.2.1
  have e_1059_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1059 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1059_1
  simp only [← c65409, ← c65410, ← c65411] at e_1059_1
  have hr := e_1059_1
  linear_combination hr

theorem publicBatchWrapper86_f17429 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1059 11) = a (.wire 24 63) * a (.virt 4779) := by
  have c65412 := (publicBatchWrapper86_copies2044 a h).2.2.2.2.1
  have c65413 := (publicBatchWrapper86_copies2044 a h).2.2.2.2.2.1
  have c65414 := (publicBatchWrapper86_copies2044 a h).2.2.2.2.2.2.1
  have e_1059_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1059 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1059_2
  simp only [← c65412, ← c65413, ← c65414] at e_1059_2
  have hr := e_1059_2
  linear_combination hr

theorem publicBatchWrapper86_f17430 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1059 15) = a (.wire 24 63) * a (.virt 4780) := by
  have c65415 := (publicBatchWrapper86_copies2044 a h).2.2.2.2.2.2.2.1
  have c65416 := (publicBatchWrapper86_copies2044 a h).2.2.2.2.2.2.2.2.1
  have c65417 := (publicBatchWrapper86_copies2044 a h).2.2.2.2.2.2.2.2.2.1
  have e_1059_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1059 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1059_3
  simp only [← c65415, ← c65416, ← c65417] at e_1059_3
  have hr := e_1059_3
  linear_combination hr

theorem publicBatchWrapper86_f17431 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1059 19) = a (.wire 24 63) * a (.virt 4781) := by
  have c65418 := (publicBatchWrapper86_copies2044 a h).2.2.2.2.2.2.2.2.2.2.1
  have c65419 := (publicBatchWrapper86_copies2044 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c65420 := (publicBatchWrapper86_copies2044 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1059_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1059 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1059_4
  simp only [← c65418, ← c65419, ← c65420] at e_1059_4
  have hr := e_1059_4
  linear_combination hr

theorem publicBatchWrapper86_f17432 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1059 23) = a (.wire 24 63) * a (.virt 4782) := by
  have c65421 := (publicBatchWrapper86_copies2044 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65422 := (publicBatchWrapper86_copies2044 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65423 := (publicBatchWrapper86_copies2044 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1059_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1059 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1059_5
  simp only [← c65421, ← c65422, ← c65423] at e_1059_5
  have hr := e_1059_5
  linear_combination hr

theorem publicBatchWrapper86_f17433 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1059 27) = a (.wire 24 63) * a (.virt 4783) := by
  have c65424 := (publicBatchWrapper86_copies2044 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65425 := (publicBatchWrapper86_copies2044 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65426 := (publicBatchWrapper86_copies2044 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1059_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1059 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1059_6
  simp only [← c65424, ← c65425, ← c65426] at e_1059_6
  have hr := e_1059_6
  linear_combination hr

theorem publicBatchWrapper86_f17434 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1059 31) = a (.wire 24 63) * a (.virt 4784) := by
  have c65427 := (publicBatchWrapper86_copies2044 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65428 := (publicBatchWrapper86_copies2044 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65429 := (publicBatchWrapper86_copies2044 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1059_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1059 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1059_7
  simp only [← c65427, ← c65428, ← c65429] at e_1059_7
  have hr := e_1059_7
  linear_combination hr

theorem publicBatchWrapper86_f17435 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1059 35) = a (.wire 24 63) * a (.virt 4785) := by
  have c65430 := (publicBatchWrapper86_copies2044 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65431 := (publicBatchWrapper86_copies2044 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65432 := (publicBatchWrapper86_copies2044 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1059_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1059 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1059_8
  simp only [← c65430, ← c65431, ← c65432] at e_1059_8
  have hr := e_1059_8
  linear_combination hr

theorem publicBatchWrapper86_f17436 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1059 39) = a (.wire 24 63) * a (.virt 4786) := by
  have c65433 := (publicBatchWrapper86_copies2044 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65434 := (publicBatchWrapper86_copies2044 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65435 := (publicBatchWrapper86_copies2044 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1059_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1059 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1059_9
  simp only [← c65433, ← c65434, ← c65435] at e_1059_9
  have hr := e_1059_9
  linear_combination hr

theorem publicBatchWrapper86_f17437 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1059 43) = a (.wire 24 63) * a (.virt 4787) := by
  have c65436 := (publicBatchWrapper86_copies2044 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65437 := (publicBatchWrapper86_copies2044 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65438 := (publicBatchWrapper86_copies2044 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1059_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1059 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1059_10
  simp only [← c65436, ← c65437, ← c65438] at e_1059_10
  have hr := e_1059_10
  linear_combination hr

theorem publicBatchWrapper86_f17438 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1059 47) = a (.wire 24 63) * a (.virt 4788) := by
  have c65439 := (publicBatchWrapper86_copies2044 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c65440 := (publicBatchWrapper86_copies2045 a h).1
  have c65441 := (publicBatchWrapper86_copies2045 a h).2.1
  have e_1059_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1059 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1059_11
  simp only [← c65439, ← c65440, ← c65441] at e_1059_11
  have hr := e_1059_11
  linear_combination hr

theorem publicBatchWrapper86_f17439 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1059 51) = a (.wire 24 63) * a (.virt 4789) := by
  have c65442 := (publicBatchWrapper86_copies2045 a h).2.2.1
  have c65443 := (publicBatchWrapper86_copies2045 a h).2.2.2.1
  have c65444 := (publicBatchWrapper86_copies2045 a h).2.2.2.2.1
  have e_1059_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1059 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1059_12
  simp only [← c65442, ← c65443, ← c65444] at e_1059_12
  have hr := e_1059_12
  linear_combination hr

theorem publicBatchWrapper86_f17440 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1059 55) = a (.wire 24 63) * a (.virt 4790) := by
  have c65445 := (publicBatchWrapper86_copies2045 a h).2.2.2.2.2.1
  have c65446 := (publicBatchWrapper86_copies2045 a h).2.2.2.2.2.2.1
  have c65447 := (publicBatchWrapper86_copies2045 a h).2.2.2.2.2.2.2.1
  have e_1059_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1059 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1059_13
  simp only [← c65445, ← c65446, ← c65447] at e_1059_13
  have hr := e_1059_13
  linear_combination hr

theorem publicBatchWrapper86_f17441 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1059 59) = a (.wire 24 63) * a (.virt 4791) := by
  have c65448 := (publicBatchWrapper86_copies2045 a h).2.2.2.2.2.2.2.2.1
  have c65449 := (publicBatchWrapper86_copies2045 a h).2.2.2.2.2.2.2.2.2.1
  have c65450 := (publicBatchWrapper86_copies2045 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1059_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1059 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1059_14
  simp only [← c65448, ← c65449, ← c65450] at e_1059_14
  have hr := e_1059_14
  linear_combination hr

theorem publicBatchWrapper86_f17442 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1059 63) = a (.wire 24 63) * a (.virt 4792) := by
  have c65451 := (publicBatchWrapper86_copies2045 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c65452 := (publicBatchWrapper86_copies2045 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65453 := (publicBatchWrapper86_copies2045 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1059_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1059 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1059_15
  simp only [← c65451, ← c65452, ← c65453] at e_1059_15
  have hr := e_1059_15
  linear_combination hr

theorem publicBatchWrapper86_f17443 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1059 67) = a (.wire 24 63) * a (.virt 4793) := by
  have c65454 := (publicBatchWrapper86_copies2045 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65455 := (publicBatchWrapper86_copies2045 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65456 := (publicBatchWrapper86_copies2045 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1059_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1059 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1059_16
  simp only [← c65454, ← c65455, ← c65456] at e_1059_16
  have hr := e_1059_16
  linear_combination hr

theorem publicBatchWrapper86_f17444 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1059 71) = a (.wire 24 63) * a (.virt 4794) := by
  have c65457 := (publicBatchWrapper86_copies2045 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65458 := (publicBatchWrapper86_copies2045 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65459 := (publicBatchWrapper86_copies2045 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1059_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1059 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1059_17
  simp only [← c65457, ← c65458, ← c65459] at e_1059_17
  have hr := e_1059_17
  linear_combination hr

theorem publicBatchWrapper86_f17445 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1059 75) = a (.wire 24 63) * a (.virt 4795) := by
  have c65460 := (publicBatchWrapper86_copies2045 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65461 := (publicBatchWrapper86_copies2045 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65462 := (publicBatchWrapper86_copies2045 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1059_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1059 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1059_18
  simp only [← c65460, ← c65461, ← c65462] at e_1059_18
  have hr := e_1059_18
  linear_combination hr

theorem publicBatchWrapper86_f17446 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1059 79) = a (.wire 24 63) * a (.virt 4796) := by
  have c65463 := (publicBatchWrapper86_copies2045 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65464 := (publicBatchWrapper86_copies2045 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65465 := (publicBatchWrapper86_copies2045 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1059_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1059 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1059_19
  simp only [← c65463, ← c65464, ← c65465] at e_1059_19
  have hr := e_1059_19
  linear_combination hr

theorem publicBatchWrapper86_f17447 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1060 3) = a (.wire 24 63) * a (.virt 4797) := by
  have c65466 := (publicBatchWrapper86_copies2045 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65467 := (publicBatchWrapper86_copies2045 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65468 := (publicBatchWrapper86_copies2045 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1060_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1060 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1060_0
  simp only [← c65466, ← c65467, ← c65468] at e_1060_0
  have hr := e_1060_0
  linear_combination hr

theorem publicBatchWrapper86_f17448 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1060 7) = a (.wire 24 63) * a (.virt 4798) := by
  have c65469 := (publicBatchWrapper86_copies2045 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65470 := (publicBatchWrapper86_copies2045 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65471 := (publicBatchWrapper86_copies2045 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1060_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1060 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1060_1
  simp only [← c65469, ← c65470, ← c65471] at e_1060_1
  have hr := e_1060_1
  linear_combination hr

theorem publicBatchWrapper86_f17449 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1060 11) = a (.wire 24 63) * a (.virt 4799) := by
  have c65472 := (publicBatchWrapper86_copies2046 a h).1
  have c65473 := (publicBatchWrapper86_copies2046 a h).2.1
  have c65474 := (publicBatchWrapper86_copies2046 a h).2.2.1
  have e_1060_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1060 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1060_2
  simp only [← c65472, ← c65473, ← c65474] at e_1060_2
  have hr := e_1060_2
  linear_combination hr

theorem publicBatchWrapper86_f17450 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1060 15) = a (.wire 24 63) * a (.virt 4800) := by
  have c65475 := (publicBatchWrapper86_copies2046 a h).2.2.2.1
  have c65476 := (publicBatchWrapper86_copies2046 a h).2.2.2.2.1
  have c65477 := (publicBatchWrapper86_copies2046 a h).2.2.2.2.2.1
  have e_1060_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1060 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1060_3
  simp only [← c65475, ← c65476, ← c65477] at e_1060_3
  have hr := e_1060_3
  linear_combination hr

theorem publicBatchWrapper86_f17451 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1060 19) = a (.wire 24 63) * a (.virt 4801) := by
  have c65478 := (publicBatchWrapper86_copies2046 a h).2.2.2.2.2.2.1
  have c65479 := (publicBatchWrapper86_copies2046 a h).2.2.2.2.2.2.2.1
  have c65480 := (publicBatchWrapper86_copies2046 a h).2.2.2.2.2.2.2.2.1
  have e_1060_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1060 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1060_4
  simp only [← c65478, ← c65479, ← c65480] at e_1060_4
  have hr := e_1060_4
  linear_combination hr

theorem publicBatchWrapper86_f17452 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1060 23) = a (.wire 27 19) * a (.virt 4970) := by
  have c65481 := (publicBatchWrapper86_copies2046 a h).2.2.2.2.2.2.2.2.2.1
  have c65482 := (publicBatchWrapper86_copies2046 a h).2.2.2.2.2.2.2.2.2.2.1
  have c65483 := (publicBatchWrapper86_copies2046 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1060_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1060 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1060_5
  simp only [← c65481, ← c65482, ← c65483] at e_1060_5
  have hr := e_1060_5
  linear_combination hr

theorem publicBatchWrapper86_f17453 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1060 27) = a (.wire 27 19) * a (.virt 4971) := by
  have c65484 := (publicBatchWrapper86_copies2046 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65485 := (publicBatchWrapper86_copies2046 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65486 := (publicBatchWrapper86_copies2046 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1060_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1060 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1060_6
  simp only [← c65484, ← c65485, ← c65486] at e_1060_6
  have hr := e_1060_6
  linear_combination hr

theorem publicBatchWrapper86_f17454 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1060 31) = a (.wire 27 19) * a (.virt 4972) := by
  have c65487 := (publicBatchWrapper86_copies2046 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65488 := (publicBatchWrapper86_copies2046 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65489 := (publicBatchWrapper86_copies2046 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1060_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1060 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1060_7
  simp only [← c65487, ← c65488, ← c65489] at e_1060_7
  have hr := e_1060_7
  linear_combination hr

theorem publicBatchWrapper86_f17455 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1060 35) = a (.wire 27 19) * a (.virt 4973) := by
  have c65490 := (publicBatchWrapper86_copies2046 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65491 := (publicBatchWrapper86_copies2046 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65492 := (publicBatchWrapper86_copies2046 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1060_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1060 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1060_8
  simp only [← c65490, ← c65491, ← c65492] at e_1060_8
  have hr := e_1060_8
  linear_combination hr

theorem publicBatchWrapper86_f17456 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1060 39) = a (.wire 27 19) * a (.virt 4974) := by
  have c65493 := (publicBatchWrapper86_copies2046 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65494 := (publicBatchWrapper86_copies2046 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65495 := (publicBatchWrapper86_copies2046 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1060_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1060 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1060_9
  simp only [← c65493, ← c65494, ← c65495] at e_1060_9
  have hr := e_1060_9
  linear_combination hr

theorem publicBatchWrapper86_f17457 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1060 43) = a (.wire 27 19) * a (.virt 4975) := by
  have c65496 := (publicBatchWrapper86_copies2046 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65497 := (publicBatchWrapper86_copies2046 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65498 := (publicBatchWrapper86_copies2046 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1060_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1060 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1060_10
  simp only [← c65496, ← c65497, ← c65498] at e_1060_10
  have hr := e_1060_10
  linear_combination hr

theorem publicBatchWrapper86_f17458 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1060 47) = a (.wire 27 19) * a (.virt 4976) := by
  have c65499 := (publicBatchWrapper86_copies2046 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65500 := (publicBatchWrapper86_copies2046 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65501 := (publicBatchWrapper86_copies2046 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1060_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1060 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1060_11
  simp only [← c65499, ← c65500, ← c65501] at e_1060_11
  have hr := e_1060_11
  linear_combination hr

theorem publicBatchWrapper86_f17459 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1060 51) = a (.wire 27 19) * a (.virt 4977) := by
  have c65502 := (publicBatchWrapper86_copies2046 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65503 := (publicBatchWrapper86_copies2046 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c65504 := (publicBatchWrapper86_copies2047 a h).1
  have e_1060_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1060 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1060_12
  simp only [← c65502, ← c65503, ← c65504] at e_1060_12
  have hr := e_1060_12
  linear_combination hr

theorem publicBatchWrapper86_f17460 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1060 55) = a (.wire 27 19) * a (.virt 4978) := by
  have c65505 := (publicBatchWrapper86_copies2047 a h).2.1
  have c65506 := (publicBatchWrapper86_copies2047 a h).2.2.1
  have c65507 := (publicBatchWrapper86_copies2047 a h).2.2.2.1
  have e_1060_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1060 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1060_13
  simp only [← c65505, ← c65506, ← c65507] at e_1060_13
  have hr := e_1060_13
  linear_combination hr

theorem publicBatchWrapper86_f17461 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1060 59) = a (.wire 27 19) * a (.virt 4979) := by
  have c65508 := (publicBatchWrapper86_copies2047 a h).2.2.2.2.1
  have c65509 := (publicBatchWrapper86_copies2047 a h).2.2.2.2.2.1
  have c65510 := (publicBatchWrapper86_copies2047 a h).2.2.2.2.2.2.1
  have e_1060_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1060 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1060_14
  simp only [← c65508, ← c65509, ← c65510] at e_1060_14
  have hr := e_1060_14
  linear_combination hr

theorem publicBatchWrapper86_f17462 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1060 63) = a (.wire 27 19) * a (.virt 4980) := by
  have c65511 := (publicBatchWrapper86_copies2047 a h).2.2.2.2.2.2.2.1
  have c65512 := (publicBatchWrapper86_copies2047 a h).2.2.2.2.2.2.2.2.1
  have c65513 := (publicBatchWrapper86_copies2047 a h).2.2.2.2.2.2.2.2.2.1
  have e_1060_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1060 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1060_15
  simp only [← c65511, ← c65512, ← c65513] at e_1060_15
  have hr := e_1060_15
  linear_combination hr

theorem publicBatchWrapper86_f17463 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1060 67) = a (.wire 27 19) * a (.virt 4981) := by
  have c65514 := (publicBatchWrapper86_copies2047 a h).2.2.2.2.2.2.2.2.2.2.1
  have c65515 := (publicBatchWrapper86_copies2047 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c65516 := (publicBatchWrapper86_copies2047 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1060_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1060 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1060_16
  simp only [← c65514, ← c65515, ← c65516] at e_1060_16
  have hr := e_1060_16
  linear_combination hr

theorem publicBatchWrapper86_f17464 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1060 71) = a (.wire 27 19) * a (.virt 4982) := by
  have c65517 := (publicBatchWrapper86_copies2047 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65518 := (publicBatchWrapper86_copies2047 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65519 := (publicBatchWrapper86_copies2047 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1060_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1060 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1060_17
  simp only [← c65517, ← c65518, ← c65519] at e_1060_17
  have hr := e_1060_17
  linear_combination hr

theorem publicBatchWrapper86_f17465 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1060 75) = a (.wire 27 19) * a (.virt 4983) := by
  have c65520 := (publicBatchWrapper86_copies2047 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65521 := (publicBatchWrapper86_copies2047 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65522 := (publicBatchWrapper86_copies2047 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1060_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1060 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1060_18
  simp only [← c65520, ← c65521, ← c65522] at e_1060_18
  have hr := e_1060_18
  linear_combination hr

theorem publicBatchWrapper86_f17466 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1060 79) = a (.wire 27 19) * a (.virt 4984) := by
  have c65523 := (publicBatchWrapper86_copies2047 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65524 := (publicBatchWrapper86_copies2047 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65525 := (publicBatchWrapper86_copies2047 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1060_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1060 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1060_19
  simp only [← c65523, ← c65524, ← c65525] at e_1060_19
  have hr := e_1060_19
  linear_combination hr

theorem publicBatchWrapper86_f17467 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1061 3) = a (.wire 27 19) * a (.virt 4985) := by
  have c65526 := (publicBatchWrapper86_copies2047 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65527 := (publicBatchWrapper86_copies2047 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65528 := (publicBatchWrapper86_copies2047 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1061_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1061 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1061_0
  simp only [← c65526, ← c65527, ← c65528] at e_1061_0
  have hr := e_1061_0
  linear_combination hr

theorem publicBatchWrapper86_f17468 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1061 7) = a (.wire 27 19) * a (.virt 4986) := by
  have c65529 := (publicBatchWrapper86_copies2047 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65530 := (publicBatchWrapper86_copies2047 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65531 := (publicBatchWrapper86_copies2047 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1061_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1061 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1061_1
  simp only [← c65529, ← c65530, ← c65531] at e_1061_1
  have hr := e_1061_1
  linear_combination hr

theorem publicBatchWrapper86_f17469 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1061 11) = a (.wire 27 19) * a (.virt 4987) := by
  have c65532 := (publicBatchWrapper86_copies2047 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65533 := (publicBatchWrapper86_copies2047 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65534 := (publicBatchWrapper86_copies2047 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1061_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1061 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1061_2
  simp only [← c65532, ← c65533, ← c65534] at e_1061_2
  have hr := e_1061_2
  linear_combination hr

theorem publicBatchWrapper86_f17470 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1061 15) = a (.wire 27 19) * a (.virt 4988) := by
  have c65535 := (publicBatchWrapper86_copies2047 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c65536 := (publicBatchWrapper86_copies2048 a h).1
  have c65537 := (publicBatchWrapper86_copies2048 a h).2.1
  have e_1061_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1061 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1061_3
  simp only [← c65535, ← c65536, ← c65537] at e_1061_3
  have hr := e_1061_3
  linear_combination hr

theorem publicBatchWrapper86_f17471 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1061 19) = a (.wire 27 19) * a (.virt 4989) := by
  have c65538 := (publicBatchWrapper86_copies2048 a h).2.2.1
  have c65539 := (publicBatchWrapper86_copies2048 a h).2.2.2.1
  have c65540 := (publicBatchWrapper86_copies2048 a h).2.2.2.2.1
  have e_1061_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1061 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1061_4
  simp only [← c65538, ← c65539, ← c65540] at e_1061_4
  have hr := e_1061_4
  linear_combination hr

theorem publicBatchWrapper86_f17472 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1061 23) = a (.wire 27 19) * a (.virt 4990) := by
  have c65541 := (publicBatchWrapper86_copies2048 a h).2.2.2.2.2.1
  have c65542 := (publicBatchWrapper86_copies2048 a h).2.2.2.2.2.2.1
  have c65543 := (publicBatchWrapper86_copies2048 a h).2.2.2.2.2.2.2.1
  have e_1061_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1061 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1061_5
  simp only [← c65541, ← c65542, ← c65543] at e_1061_5
  have hr := e_1061_5
  linear_combination hr

theorem publicBatchWrapper86_f17473 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1061 27) = a (.wire 27 19) * a (.virt 4991) := by
  have c65544 := (publicBatchWrapper86_copies2048 a h).2.2.2.2.2.2.2.2.1
  have c65545 := (publicBatchWrapper86_copies2048 a h).2.2.2.2.2.2.2.2.2.1
  have c65546 := (publicBatchWrapper86_copies2048 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1061_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1061 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1061_6
  simp only [← c65544, ← c65545, ← c65546] at e_1061_6
  have hr := e_1061_6
  linear_combination hr

theorem publicBatchWrapper86_f17474 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1061 31) = a (.wire 27 19) * a (.virt 4992) := by
  have c65547 := (publicBatchWrapper86_copies2048 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c65548 := (publicBatchWrapper86_copies2048 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65549 := (publicBatchWrapper86_copies2048 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1061_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1061 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1061_7
  simp only [← c65547, ← c65548, ← c65549] at e_1061_7
  have hr := e_1061_7
  linear_combination hr

theorem publicBatchWrapper86_f17475 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1061 35) = a (.wire 27 19) * a (.virt 4993) := by
  have c65550 := (publicBatchWrapper86_copies2048 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65551 := (publicBatchWrapper86_copies2048 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65552 := (publicBatchWrapper86_copies2048 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1061_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1061 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1061_8
  simp only [← c65550, ← c65551, ← c65552] at e_1061_8
  have hr := e_1061_8
  linear_combination hr

theorem publicBatchWrapper86_f17476 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1061 39) = a (.wire 27 19) * a (.virt 4994) := by
  have c65553 := (publicBatchWrapper86_copies2048 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65554 := (publicBatchWrapper86_copies2048 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65555 := (publicBatchWrapper86_copies2048 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1061_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1061 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1061_9
  simp only [← c65553, ← c65554, ← c65555] at e_1061_9
  have hr := e_1061_9
  linear_combination hr

theorem publicBatchWrapper86_f17477 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1061 43) = a (.wire 27 19) * a (.virt 4995) := by
  have c65556 := (publicBatchWrapper86_copies2048 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65557 := (publicBatchWrapper86_copies2048 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65558 := (publicBatchWrapper86_copies2048 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1061_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1061 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1061_10
  simp only [← c65556, ← c65557, ← c65558] at e_1061_10
  have hr := e_1061_10
  linear_combination hr

theorem publicBatchWrapper86_f17478 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1061 47) = a (.wire 27 19) * a (.virt 4996) := by
  have c65559 := (publicBatchWrapper86_copies2048 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65560 := (publicBatchWrapper86_copies2048 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65561 := (publicBatchWrapper86_copies2048 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1061_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1061 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1061_11
  simp only [← c65559, ← c65560, ← c65561] at e_1061_11
  have hr := e_1061_11
  linear_combination hr

theorem publicBatchWrapper86_f17479 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1061 51) = a (.wire 27 19) * a (.virt 4997) := by
  have c65562 := (publicBatchWrapper86_copies2048 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65563 := (publicBatchWrapper86_copies2048 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65564 := (publicBatchWrapper86_copies2048 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1061_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1061 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1061_12
  simp only [← c65562, ← c65563, ← c65564] at e_1061_12
  have hr := e_1061_12
  linear_combination hr

theorem publicBatchWrapper86_f17480 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1061 55) = a (.wire 27 19) * a (.virt 4998) := by
  have c65565 := (publicBatchWrapper86_copies2048 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65566 := (publicBatchWrapper86_copies2048 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65567 := (publicBatchWrapper86_copies2048 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1061_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1061 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1061_13
  simp only [← c65565, ← c65566, ← c65567] at e_1061_13
  have hr := e_1061_13
  linear_combination hr

theorem publicBatchWrapper86_f17481 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1061 59) = a (.wire 27 19) * a (.virt 4999) := by
  have c65568 := (publicBatchWrapper86_copies2049 a h).1
  have c65569 := (publicBatchWrapper86_copies2049 a h).2.1
  have c65570 := (publicBatchWrapper86_copies2049 a h).2.2.1
  have e_1061_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1061 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1061_14
  simp only [← c65568, ← c65569, ← c65570] at e_1061_14
  have hr := e_1061_14
  linear_combination hr

theorem publicBatchWrapper86_f17482 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1061 63) = a (.wire 27 19) * a (.virt 5000) := by
  have c65571 := (publicBatchWrapper86_copies2049 a h).2.2.2.1
  have c65572 := (publicBatchWrapper86_copies2049 a h).2.2.2.2.1
  have c65573 := (publicBatchWrapper86_copies2049 a h).2.2.2.2.2.1
  have e_1061_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1061 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1061_15
  simp only [← c65571, ← c65572, ← c65573] at e_1061_15
  have hr := e_1061_15
  linear_combination hr

theorem publicBatchWrapper86_f17483 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1061 67) = a (.wire 27 19) * a (.virt 5001) := by
  have c65574 := (publicBatchWrapper86_copies2049 a h).2.2.2.2.2.2.1
  have c65575 := (publicBatchWrapper86_copies2049 a h).2.2.2.2.2.2.2.1
  have c65576 := (publicBatchWrapper86_copies2049 a h).2.2.2.2.2.2.2.2.1
  have e_1061_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1061 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1061_16
  simp only [← c65574, ← c65575, ← c65576] at e_1061_16
  have hr := e_1061_16
  linear_combination hr

theorem publicBatchWrapper86_f17484 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1061 71) = a (.wire 27 55) * a (.virt 5170) := by
  have c65577 := (publicBatchWrapper86_copies2049 a h).2.2.2.2.2.2.2.2.2.1
  have c65578 := (publicBatchWrapper86_copies2049 a h).2.2.2.2.2.2.2.2.2.2.1
  have c65579 := (publicBatchWrapper86_copies2049 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1061_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1061 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1061_17
  simp only [← c65577, ← c65578, ← c65579] at e_1061_17
  have hr := e_1061_17
  linear_combination hr

theorem publicBatchWrapper86_f17485 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1061 75) = a (.wire 27 55) * a (.virt 5171) := by
  have c65580 := (publicBatchWrapper86_copies2049 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65581 := (publicBatchWrapper86_copies2049 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65582 := (publicBatchWrapper86_copies2049 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1061_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1061 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1061_18
  simp only [← c65580, ← c65581, ← c65582] at e_1061_18
  have hr := e_1061_18
  linear_combination hr

theorem publicBatchWrapper86_f17486 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1061 79) = a (.wire 27 55) * a (.virt 5172) := by
  have c65583 := (publicBatchWrapper86_copies2049 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65584 := (publicBatchWrapper86_copies2049 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65585 := (publicBatchWrapper86_copies2049 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1061_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1061 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1061_19
  simp only [← c65583, ← c65584, ← c65585] at e_1061_19
  have hr := e_1061_19
  linear_combination hr

theorem publicBatchWrapper86_f17487 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1062 3) = a (.wire 27 55) * a (.virt 5173) := by
  have c65586 := (publicBatchWrapper86_copies2049 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65587 := (publicBatchWrapper86_copies2049 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65588 := (publicBatchWrapper86_copies2049 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1062_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1062 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1062_0
  simp only [← c65586, ← c65587, ← c65588] at e_1062_0
  have hr := e_1062_0
  linear_combination hr

theorem publicBatchWrapper86_f17488 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1062 7) = a (.wire 27 55) * a (.virt 5174) := by
  have c65589 := (publicBatchWrapper86_copies2049 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65590 := (publicBatchWrapper86_copies2049 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65591 := (publicBatchWrapper86_copies2049 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1062_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1062 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1062_1
  simp only [← c65589, ← c65590, ← c65591] at e_1062_1
  have hr := e_1062_1
  linear_combination hr

theorem publicBatchWrapper86_f17489 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1062 11) = a (.wire 27 55) * a (.virt 5175) := by
  have c65592 := (publicBatchWrapper86_copies2049 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65593 := (publicBatchWrapper86_copies2049 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65594 := (publicBatchWrapper86_copies2049 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1062_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1062 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1062_2
  simp only [← c65592, ← c65593, ← c65594] at e_1062_2
  have hr := e_1062_2
  linear_combination hr

theorem publicBatchWrapper86_f17490 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1062 15) = a (.wire 27 55) * a (.virt 5176) := by
  have c65595 := (publicBatchWrapper86_copies2049 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65596 := (publicBatchWrapper86_copies2049 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65597 := (publicBatchWrapper86_copies2049 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1062_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1062 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1062_3
  simp only [← c65595, ← c65596, ← c65597] at e_1062_3
  have hr := e_1062_3
  linear_combination hr

theorem publicBatchWrapper86_f17491 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1062 19) = a (.wire 27 55) * a (.virt 5177) := by
  have c65598 := (publicBatchWrapper86_copies2049 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65599 := (publicBatchWrapper86_copies2049 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c65600 := (publicBatchWrapper86_copies2050 a h).1
  have e_1062_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1062 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1062_4
  simp only [← c65598, ← c65599, ← c65600] at e_1062_4
  have hr := e_1062_4
  linear_combination hr

theorem publicBatchWrapper86_f17492 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1062 23) = a (.wire 27 55) * a (.virt 5178) := by
  have c65601 := (publicBatchWrapper86_copies2050 a h).2.1
  have c65602 := (publicBatchWrapper86_copies2050 a h).2.2.1
  have c65603 := (publicBatchWrapper86_copies2050 a h).2.2.2.1
  have e_1062_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1062 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1062_5
  simp only [← c65601, ← c65602, ← c65603] at e_1062_5
  have hr := e_1062_5
  linear_combination hr

theorem publicBatchWrapper86_f17493 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1062 27) = a (.wire 27 55) * a (.virt 5179) := by
  have c65604 := (publicBatchWrapper86_copies2050 a h).2.2.2.2.1
  have c65605 := (publicBatchWrapper86_copies2050 a h).2.2.2.2.2.1
  have c65606 := (publicBatchWrapper86_copies2050 a h).2.2.2.2.2.2.1
  have e_1062_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1062 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1062_6
  simp only [← c65604, ← c65605, ← c65606] at e_1062_6
  have hr := e_1062_6
  linear_combination hr

theorem publicBatchWrapper86_f17494 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1062 31) = a (.wire 27 55) * a (.virt 5180) := by
  have c65607 := (publicBatchWrapper86_copies2050 a h).2.2.2.2.2.2.2.1
  have c65608 := (publicBatchWrapper86_copies2050 a h).2.2.2.2.2.2.2.2.1
  have c65609 := (publicBatchWrapper86_copies2050 a h).2.2.2.2.2.2.2.2.2.1
  have e_1062_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1062 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1062_7
  simp only [← c65607, ← c65608, ← c65609] at e_1062_7
  have hr := e_1062_7
  linear_combination hr

theorem publicBatchWrapper86_f17495 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1062 35) = a (.wire 27 55) * a (.virt 5181) := by
  have c65610 := (publicBatchWrapper86_copies2050 a h).2.2.2.2.2.2.2.2.2.2.1
  have c65611 := (publicBatchWrapper86_copies2050 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c65612 := (publicBatchWrapper86_copies2050 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1062_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1062 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1062_8
  simp only [← c65610, ← c65611, ← c65612] at e_1062_8
  have hr := e_1062_8
  linear_combination hr

theorem publicBatchWrapper86_f17496 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1062 39) = a (.wire 27 55) * a (.virt 5182) := by
  have c65613 := (publicBatchWrapper86_copies2050 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65614 := (publicBatchWrapper86_copies2050 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65615 := (publicBatchWrapper86_copies2050 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1062_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1062 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1062_9
  simp only [← c65613, ← c65614, ← c65615] at e_1062_9
  have hr := e_1062_9
  linear_combination hr

theorem publicBatchWrapper86_f17497 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1062 43) = a (.wire 27 55) * a (.virt 5183) := by
  have c65616 := (publicBatchWrapper86_copies2050 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65617 := (publicBatchWrapper86_copies2050 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65618 := (publicBatchWrapper86_copies2050 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1062_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1062 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1062_10
  simp only [← c65616, ← c65617, ← c65618] at e_1062_10
  have hr := e_1062_10
  linear_combination hr

theorem publicBatchWrapper86_f17498 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1062 47) = a (.wire 27 55) * a (.virt 5184) := by
  have c65619 := (publicBatchWrapper86_copies2050 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65620 := (publicBatchWrapper86_copies2050 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65621 := (publicBatchWrapper86_copies2050 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1062_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1062 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1062_11
  simp only [← c65619, ← c65620, ← c65621] at e_1062_11
  have hr := e_1062_11
  linear_combination hr

theorem publicBatchWrapper86_f17499 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1062 51) = a (.wire 27 55) * a (.virt 5185) := by
  have c65622 := (publicBatchWrapper86_copies2050 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65623 := (publicBatchWrapper86_copies2050 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65624 := (publicBatchWrapper86_copies2050 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1062_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1062 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1062_12
  simp only [← c65622, ← c65623, ← c65624] at e_1062_12
  have hr := e_1062_12
  linear_combination hr

theorem publicBatchWrapper86_f17500 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1062 55) = a (.wire 27 55) * a (.virt 5186) := by
  have c65625 := (publicBatchWrapper86_copies2050 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65626 := (publicBatchWrapper86_copies2050 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65627 := (publicBatchWrapper86_copies2050 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1062_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1062 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1062_13
  simp only [← c65625, ← c65626, ← c65627] at e_1062_13
  have hr := e_1062_13
  linear_combination hr

theorem publicBatchWrapper86_f17501 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1062 59) = a (.wire 27 55) * a (.virt 5187) := by
  have c65628 := (publicBatchWrapper86_copies2050 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65629 := (publicBatchWrapper86_copies2050 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65630 := (publicBatchWrapper86_copies2050 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1062_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1062 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1062_14
  simp only [← c65628, ← c65629, ← c65630] at e_1062_14
  have hr := e_1062_14
  linear_combination hr

theorem publicBatchWrapper86_f17502 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1062 63) = a (.wire 27 55) * a (.virt 5188) := by
  have c65631 := (publicBatchWrapper86_copies2050 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c65632 := (publicBatchWrapper86_copies2051 a h).1
  have c65633 := (publicBatchWrapper86_copies2051 a h).2.1
  have e_1062_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1062 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1062_15
  simp only [← c65631, ← c65632, ← c65633] at e_1062_15
  have hr := e_1062_15
  linear_combination hr

theorem publicBatchWrapper86_f17503 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1062 67) = a (.wire 27 55) * a (.virt 5189) := by
  have c65634 := (publicBatchWrapper86_copies2051 a h).2.2.1
  have c65635 := (publicBatchWrapper86_copies2051 a h).2.2.2.1
  have c65636 := (publicBatchWrapper86_copies2051 a h).2.2.2.2.1
  have e_1062_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1062 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1062_16
  simp only [← c65634, ← c65635, ← c65636] at e_1062_16
  have hr := e_1062_16
  linear_combination hr

theorem publicBatchWrapper86_f17504 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1062 71) = a (.wire 27 55) * a (.virt 5190) := by
  have c65637 := (publicBatchWrapper86_copies2051 a h).2.2.2.2.2.1
  have c65638 := (publicBatchWrapper86_copies2051 a h).2.2.2.2.2.2.1
  have c65639 := (publicBatchWrapper86_copies2051 a h).2.2.2.2.2.2.2.1
  have e_1062_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1062 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1062_17
  simp only [← c65637, ← c65638, ← c65639] at e_1062_17
  have hr := e_1062_17
  linear_combination hr

theorem publicBatchWrapper86_f17505 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1062 75) = a (.wire 27 55) * a (.virt 5191) := by
  have c65640 := (publicBatchWrapper86_copies2051 a h).2.2.2.2.2.2.2.2.1
  have c65641 := (publicBatchWrapper86_copies2051 a h).2.2.2.2.2.2.2.2.2.1
  have c65642 := (publicBatchWrapper86_copies2051 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1062_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1062 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1062_18
  simp only [← c65640, ← c65641, ← c65642] at e_1062_18
  have hr := e_1062_18
  linear_combination hr

theorem publicBatchWrapper86_f17506 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1062 79) = a (.wire 27 55) * a (.virt 5192) := by
  have c65643 := (publicBatchWrapper86_copies2051 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c65644 := (publicBatchWrapper86_copies2051 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65645 := (publicBatchWrapper86_copies2051 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1062_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1062 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1062_19
  simp only [← c65643, ← c65644, ← c65645] at e_1062_19
  have hr := e_1062_19
  linear_combination hr

theorem publicBatchWrapper86_f17507 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1063 3) = a (.wire 27 55) * a (.virt 5193) := by
  have c65646 := (publicBatchWrapper86_copies2051 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65647 := (publicBatchWrapper86_copies2051 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65648 := (publicBatchWrapper86_copies2051 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1063_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1063 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1063_0
  simp only [← c65646, ← c65647, ← c65648] at e_1063_0
  have hr := e_1063_0
  linear_combination hr

theorem publicBatchWrapper86_f17508 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1063 7) = a (.wire 27 55) * a (.virt 5194) := by
  have c65649 := (publicBatchWrapper86_copies2051 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65650 := (publicBatchWrapper86_copies2051 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65651 := (publicBatchWrapper86_copies2051 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1063_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1063 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1063_1
  simp only [← c65649, ← c65650, ← c65651] at e_1063_1
  have hr := e_1063_1
  linear_combination hr

theorem publicBatchWrapper86_f17509 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1063 11) = a (.wire 27 55) * a (.virt 5195) := by
  have c65652 := (publicBatchWrapper86_copies2051 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65653 := (publicBatchWrapper86_copies2051 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65654 := (publicBatchWrapper86_copies2051 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1063_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1063 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1063_2
  simp only [← c65652, ← c65653, ← c65654] at e_1063_2
  have hr := e_1063_2
  linear_combination hr

theorem publicBatchWrapper86_f17510 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1063 15) = a (.wire 27 55) * a (.virt 5196) := by
  have c65655 := (publicBatchWrapper86_copies2051 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65656 := (publicBatchWrapper86_copies2051 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65657 := (publicBatchWrapper86_copies2051 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1063_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1063 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1063_3
  simp only [← c65655, ← c65656, ← c65657] at e_1063_3
  have hr := e_1063_3
  linear_combination hr

theorem publicBatchWrapper86_f17511 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1063 19) = a (.wire 27 55) * a (.virt 5197) := by
  have c65658 := (publicBatchWrapper86_copies2051 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65659 := (publicBatchWrapper86_copies2051 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65660 := (publicBatchWrapper86_copies2051 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1063_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1063 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1063_4
  simp only [← c65658, ← c65659, ← c65660] at e_1063_4
  have hr := e_1063_4
  linear_combination hr

theorem publicBatchWrapper86_f17512 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1063 23) = a (.wire 27 55) * a (.virt 5198) := by
  have c65661 := (publicBatchWrapper86_copies2051 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65662 := (publicBatchWrapper86_copies2051 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65663 := (publicBatchWrapper86_copies2051 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1063_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1063 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1063_5
  simp only [← c65661, ← c65662, ← c65663] at e_1063_5
  have hr := e_1063_5
  linear_combination hr

theorem publicBatchWrapper86_f17513 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1063 27) = a (.wire 27 55) * a (.virt 5199) := by
  have c65664 := (publicBatchWrapper86_copies2052 a h).1
  have c65665 := (publicBatchWrapper86_copies2052 a h).2.1
  have c65666 := (publicBatchWrapper86_copies2052 a h).2.2.1
  have e_1063_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1063 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1063_6
  simp only [← c65664, ← c65665, ← c65666] at e_1063_6
  have hr := e_1063_6
  linear_combination hr

theorem publicBatchWrapper86_f17514 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1063 31) = a (.wire 27 55) * a (.virt 5200) := by
  have c65667 := (publicBatchWrapper86_copies2052 a h).2.2.2.1
  have c65668 := (publicBatchWrapper86_copies2052 a h).2.2.2.2.1
  have c65669 := (publicBatchWrapper86_copies2052 a h).2.2.2.2.2.1
  have e_1063_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1063 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1063_7
  simp only [← c65667, ← c65668, ← c65669] at e_1063_7
  have hr := e_1063_7
  linear_combination hr

theorem publicBatchWrapper86_f17515 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1063 35) = a (.wire 27 55) * a (.virt 5201) := by
  have c65670 := (publicBatchWrapper86_copies2052 a h).2.2.2.2.2.2.1
  have c65671 := (publicBatchWrapper86_copies2052 a h).2.2.2.2.2.2.2.1
  have c65672 := (publicBatchWrapper86_copies2052 a h).2.2.2.2.2.2.2.2.1
  have e_1063_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1063 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1063_8
  simp only [← c65670, ← c65671, ← c65672] at e_1063_8
  have hr := e_1063_8
  linear_combination hr

theorem publicBatchWrapper86_f17516 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1063 39) = a (.wire 29 11) * a (.virt 5370) := by
  have c65673 := (publicBatchWrapper86_copies2052 a h).2.2.2.2.2.2.2.2.2.1
  have c65674 := (publicBatchWrapper86_copies2052 a h).2.2.2.2.2.2.2.2.2.2.1
  have c65675 := (publicBatchWrapper86_copies2052 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1063_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1063 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1063_9
  simp only [← c65673, ← c65674, ← c65675] at e_1063_9
  have hr := e_1063_9
  linear_combination hr

theorem publicBatchWrapper86_f17517 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1063 43) = a (.wire 29 11) * a (.virt 5371) := by
  have c65676 := (publicBatchWrapper86_copies2052 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65677 := (publicBatchWrapper86_copies2052 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65678 := (publicBatchWrapper86_copies2052 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1063_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1063 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1063_10
  simp only [← c65676, ← c65677, ← c65678] at e_1063_10
  have hr := e_1063_10
  linear_combination hr

theorem publicBatchWrapper86_f17518 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1063 47) = a (.wire 29 11) * a (.virt 5372) := by
  have c65679 := (publicBatchWrapper86_copies2052 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65680 := (publicBatchWrapper86_copies2052 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65681 := (publicBatchWrapper86_copies2052 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1063_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1063 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1063_11
  simp only [← c65679, ← c65680, ← c65681] at e_1063_11
  have hr := e_1063_11
  linear_combination hr

theorem publicBatchWrapper86_f17519 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1063 51) = a (.wire 29 11) * a (.virt 5373) := by
  have c65682 := (publicBatchWrapper86_copies2052 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65683 := (publicBatchWrapper86_copies2052 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65684 := (publicBatchWrapper86_copies2052 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1063_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1063 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1063_12
  simp only [← c65682, ← c65683, ← c65684] at e_1063_12
  have hr := e_1063_12
  linear_combination hr

theorem publicBatchWrapper86_f17520 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1063 55) = a (.wire 29 11) * a (.virt 5374) := by
  have c65685 := (publicBatchWrapper86_copies2052 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65686 := (publicBatchWrapper86_copies2052 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65687 := (publicBatchWrapper86_copies2052 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1063_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1063 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1063_13
  simp only [← c65685, ← c65686, ← c65687] at e_1063_13
  have hr := e_1063_13
  linear_combination hr

theorem publicBatchWrapper86_f17521 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1063 59) = a (.wire 29 11) * a (.virt 5375) := by
  have c65688 := (publicBatchWrapper86_copies2052 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65689 := (publicBatchWrapper86_copies2052 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65690 := (publicBatchWrapper86_copies2052 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1063_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1063 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1063_14
  simp only [← c65688, ← c65689, ← c65690] at e_1063_14
  have hr := e_1063_14
  linear_combination hr

theorem publicBatchWrapper86_f17522 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1063 63) = a (.wire 29 11) * a (.virt 5376) := by
  have c65691 := (publicBatchWrapper86_copies2052 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65692 := (publicBatchWrapper86_copies2052 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65693 := (publicBatchWrapper86_copies2052 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1063_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1063 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1063_15
  simp only [← c65691, ← c65692, ← c65693] at e_1063_15
  have hr := e_1063_15
  linear_combination hr

theorem publicBatchWrapper86_f17523 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1063 67) = a (.wire 29 11) * a (.virt 5377) := by
  have c65694 := (publicBatchWrapper86_copies2052 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65695 := (publicBatchWrapper86_copies2052 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c65696 := (publicBatchWrapper86_copies2053 a h).1
  have e_1063_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1063 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1063_16
  simp only [← c65694, ← c65695, ← c65696] at e_1063_16
  have hr := e_1063_16
  linear_combination hr

theorem publicBatchWrapper86_f17524 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1063 71) = a (.wire 29 11) * a (.virt 5378) := by
  have c65697 := (publicBatchWrapper86_copies2053 a h).2.1
  have c65698 := (publicBatchWrapper86_copies2053 a h).2.2.1
  have c65699 := (publicBatchWrapper86_copies2053 a h).2.2.2.1
  have e_1063_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1063 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1063_17
  simp only [← c65697, ← c65698, ← c65699] at e_1063_17
  have hr := e_1063_17
  linear_combination hr

theorem publicBatchWrapper86_f17525 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1063 75) = a (.wire 29 11) * a (.virt 5379) := by
  have c65700 := (publicBatchWrapper86_copies2053 a h).2.2.2.2.1
  have c65701 := (publicBatchWrapper86_copies2053 a h).2.2.2.2.2.1
  have c65702 := (publicBatchWrapper86_copies2053 a h).2.2.2.2.2.2.1
  have e_1063_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1063 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1063_18
  simp only [← c65700, ← c65701, ← c65702] at e_1063_18
  have hr := e_1063_18
  linear_combination hr

theorem publicBatchWrapper86_f17526 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1063 79) = a (.wire 29 11) * a (.virt 5380) := by
  have c65703 := (publicBatchWrapper86_copies2053 a h).2.2.2.2.2.2.2.1
  have c65704 := (publicBatchWrapper86_copies2053 a h).2.2.2.2.2.2.2.2.1
  have c65705 := (publicBatchWrapper86_copies2053 a h).2.2.2.2.2.2.2.2.2.1
  have e_1063_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1063 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1063_19
  simp only [← c65703, ← c65704, ← c65705] at e_1063_19
  have hr := e_1063_19
  linear_combination hr

theorem publicBatchWrapper86_f17527 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1064 3) = a (.wire 29 11) * a (.virt 5381) := by
  have c65706 := (publicBatchWrapper86_copies2053 a h).2.2.2.2.2.2.2.2.2.2.1
  have c65707 := (publicBatchWrapper86_copies2053 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c65708 := (publicBatchWrapper86_copies2053 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1064_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1064 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1064_0
  simp only [← c65706, ← c65707, ← c65708] at e_1064_0
  have hr := e_1064_0
  linear_combination hr

theorem publicBatchWrapper86_f17528 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1064 7) = a (.wire 29 11) * a (.virt 5382) := by
  have c65709 := (publicBatchWrapper86_copies2053 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65710 := (publicBatchWrapper86_copies2053 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65711 := (publicBatchWrapper86_copies2053 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1064_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1064 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1064_1
  simp only [← c65709, ← c65710, ← c65711] at e_1064_1
  have hr := e_1064_1
  linear_combination hr

theorem publicBatchWrapper86_f17529 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1064 11) = a (.wire 29 11) * a (.virt 5383) := by
  have c65712 := (publicBatchWrapper86_copies2053 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65713 := (publicBatchWrapper86_copies2053 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65714 := (publicBatchWrapper86_copies2053 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1064_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1064 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1064_2
  simp only [← c65712, ← c65713, ← c65714] at e_1064_2
  have hr := e_1064_2
  linear_combination hr

theorem publicBatchWrapper86_f17530 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1064 15) = a (.wire 29 11) * a (.virt 5384) := by
  have c65715 := (publicBatchWrapper86_copies2053 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65716 := (publicBatchWrapper86_copies2053 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65717 := (publicBatchWrapper86_copies2053 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1064_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1064 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1064_3
  simp only [← c65715, ← c65716, ← c65717] at e_1064_3
  have hr := e_1064_3
  linear_combination hr

theorem publicBatchWrapper86_f17531 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1064 19) = a (.wire 29 11) * a (.virt 5385) := by
  have c65718 := (publicBatchWrapper86_copies2053 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65719 := (publicBatchWrapper86_copies2053 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65720 := (publicBatchWrapper86_copies2053 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1064_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1064 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1064_4
  simp only [← c65718, ← c65719, ← c65720] at e_1064_4
  have hr := e_1064_4
  linear_combination hr

theorem publicBatchWrapper86_f17532 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1064 23) = a (.wire 29 11) * a (.virt 5386) := by
  have c65721 := (publicBatchWrapper86_copies2053 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65722 := (publicBatchWrapper86_copies2053 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65723 := (publicBatchWrapper86_copies2053 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1064_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1064 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1064_5
  simp only [← c65721, ← c65722, ← c65723] at e_1064_5
  have hr := e_1064_5
  linear_combination hr

theorem publicBatchWrapper86_f17533 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1064 27) = a (.wire 29 11) * a (.virt 5387) := by
  have c65724 := (publicBatchWrapper86_copies2053 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65725 := (publicBatchWrapper86_copies2053 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65726 := (publicBatchWrapper86_copies2053 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1064_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1064 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1064_6
  simp only [← c65724, ← c65725, ← c65726] at e_1064_6
  have hr := e_1064_6
  linear_combination hr

theorem publicBatchWrapper86_f17534 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1064 31) = a (.wire 29 11) * a (.virt 5388) := by
  have c65727 := (publicBatchWrapper86_copies2053 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c65728 := (publicBatchWrapper86_copies2054 a h).1
  have c65729 := (publicBatchWrapper86_copies2054 a h).2.1
  have e_1064_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1064 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1064_7
  simp only [← c65727, ← c65728, ← c65729] at e_1064_7
  have hr := e_1064_7
  linear_combination hr

theorem publicBatchWrapper86_f17535 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1064 35) = a (.wire 29 11) * a (.virt 5389) := by
  have c65730 := (publicBatchWrapper86_copies2054 a h).2.2.1
  have c65731 := (publicBatchWrapper86_copies2054 a h).2.2.2.1
  have c65732 := (publicBatchWrapper86_copies2054 a h).2.2.2.2.1
  have e_1064_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1064 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1064_8
  simp only [← c65730, ← c65731, ← c65732] at e_1064_8
  have hr := e_1064_8
  linear_combination hr

theorem publicBatchWrapper86_f17536 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1064 39) = a (.wire 29 11) * a (.virt 5390) := by
  have c65733 := (publicBatchWrapper86_copies2054 a h).2.2.2.2.2.1
  have c65734 := (publicBatchWrapper86_copies2054 a h).2.2.2.2.2.2.1
  have c65735 := (publicBatchWrapper86_copies2054 a h).2.2.2.2.2.2.2.1
  have e_1064_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1064 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1064_9
  simp only [← c65733, ← c65734, ← c65735] at e_1064_9
  have hr := e_1064_9
  linear_combination hr

theorem publicBatchWrapper86_f17537 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1064 43) = a (.wire 29 11) * a (.virt 5391) := by
  have c65736 := (publicBatchWrapper86_copies2054 a h).2.2.2.2.2.2.2.2.1
  have c65737 := (publicBatchWrapper86_copies2054 a h).2.2.2.2.2.2.2.2.2.1
  have c65738 := (publicBatchWrapper86_copies2054 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1064_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1064 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1064_10
  simp only [← c65736, ← c65737, ← c65738] at e_1064_10
  have hr := e_1064_10
  linear_combination hr

theorem publicBatchWrapper86_f17538 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1064 47) = a (.wire 29 11) * a (.virt 5392) := by
  have c65739 := (publicBatchWrapper86_copies2054 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c65740 := (publicBatchWrapper86_copies2054 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65741 := (publicBatchWrapper86_copies2054 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1064_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1064 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1064_11
  simp only [← c65739, ← c65740, ← c65741] at e_1064_11
  have hr := e_1064_11
  linear_combination hr

theorem publicBatchWrapper86_f17539 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1064 51) = a (.wire 29 11) * a (.virt 5393) := by
  have c65742 := (publicBatchWrapper86_copies2054 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65743 := (publicBatchWrapper86_copies2054 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65744 := (publicBatchWrapper86_copies2054 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1064_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1064 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1064_12
  simp only [← c65742, ← c65743, ← c65744] at e_1064_12
  have hr := e_1064_12
  linear_combination hr

theorem publicBatchWrapper86_f17540 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1064 55) = a (.wire 29 11) * a (.virt 5394) := by
  have c65745 := (publicBatchWrapper86_copies2054 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65746 := (publicBatchWrapper86_copies2054 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65747 := (publicBatchWrapper86_copies2054 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1064_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1064 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1064_13
  simp only [← c65745, ← c65746, ← c65747] at e_1064_13
  have hr := e_1064_13
  linear_combination hr

theorem publicBatchWrapper86_f17541 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1064 59) = a (.wire 29 11) * a (.virt 5395) := by
  have c65748 := (publicBatchWrapper86_copies2054 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65749 := (publicBatchWrapper86_copies2054 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65750 := (publicBatchWrapper86_copies2054 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1064_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1064 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1064_14
  simp only [← c65748, ← c65749, ← c65750] at e_1064_14
  have hr := e_1064_14
  linear_combination hr

theorem publicBatchWrapper86_f17542 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1064 63) = a (.wire 29 11) * a (.virt 5396) := by
  have c65751 := (publicBatchWrapper86_copies2054 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65752 := (publicBatchWrapper86_copies2054 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65753 := (publicBatchWrapper86_copies2054 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1064_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1064 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1064_15
  simp only [← c65751, ← c65752, ← c65753] at e_1064_15
  have hr := e_1064_15
  linear_combination hr

theorem publicBatchWrapper86_f17543 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1064 67) = a (.wire 29 11) * a (.virt 5397) := by
  have c65754 := (publicBatchWrapper86_copies2054 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65755 := (publicBatchWrapper86_copies2054 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65756 := (publicBatchWrapper86_copies2054 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1064_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1064 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1064_16
  simp only [← c65754, ← c65755, ← c65756] at e_1064_16
  have hr := e_1064_16
  linear_combination hr

theorem publicBatchWrapper86_f17544 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1064 71) = a (.wire 29 11) * a (.virt 5398) := by
  have c65757 := (publicBatchWrapper86_copies2054 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65758 := (publicBatchWrapper86_copies2054 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65759 := (publicBatchWrapper86_copies2054 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1064_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1064 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1064_17
  simp only [← c65757, ← c65758, ← c65759] at e_1064_17
  have hr := e_1064_17
  linear_combination hr

theorem publicBatchWrapper86_f17545 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1064 75) = a (.wire 29 11) * a (.virt 5399) := by
  have c65760 := (publicBatchWrapper86_copies2055 a h).1
  have c65761 := (publicBatchWrapper86_copies2055 a h).2.1
  have c65762 := (publicBatchWrapper86_copies2055 a h).2.2.1
  have e_1064_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1064 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1064_18
  simp only [← c65760, ← c65761, ← c65762] at e_1064_18
  have hr := e_1064_18
  linear_combination hr

theorem publicBatchWrapper86_f17546 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1064 79) = a (.wire 29 11) * a (.virt 5400) := by
  have c65763 := (publicBatchWrapper86_copies2055 a h).2.2.2.1
  have c65764 := (publicBatchWrapper86_copies2055 a h).2.2.2.2.1
  have c65765 := (publicBatchWrapper86_copies2055 a h).2.2.2.2.2.1
  have e_1064_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1064 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1064_19
  simp only [← c65763, ← c65764, ← c65765] at e_1064_19
  have hr := e_1064_19
  linear_combination hr

theorem publicBatchWrapper86_f17547 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1065 3) = a (.wire 29 11) * a (.virt 5401) := by
  have c65766 := (publicBatchWrapper86_copies2055 a h).2.2.2.2.2.2.1
  have c65767 := (publicBatchWrapper86_copies2055 a h).2.2.2.2.2.2.2.1
  have c65768 := (publicBatchWrapper86_copies2055 a h).2.2.2.2.2.2.2.2.1
  have e_1065_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1065 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1065_0
  simp only [← c65766, ← c65767, ← c65768] at e_1065_0
  have hr := e_1065_0
  linear_combination hr

theorem publicBatchWrapper86_f17548 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1065 7) = a (.wire 29 47) * a (.virt 5570) := by
  have c65769 := (publicBatchWrapper86_copies2055 a h).2.2.2.2.2.2.2.2.2.1
  have c65770 := (publicBatchWrapper86_copies2055 a h).2.2.2.2.2.2.2.2.2.2.1
  have c65771 := (publicBatchWrapper86_copies2055 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1065_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1065 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1065_1
  simp only [← c65769, ← c65770, ← c65771] at e_1065_1
  have hr := e_1065_1
  linear_combination hr

theorem publicBatchWrapper86_f17549 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1065 11) = a (.wire 29 47) * a (.virt 5571) := by
  have c65772 := (publicBatchWrapper86_copies2055 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65773 := (publicBatchWrapper86_copies2055 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65774 := (publicBatchWrapper86_copies2055 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1065_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1065 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1065_2
  simp only [← c65772, ← c65773, ← c65774] at e_1065_2
  have hr := e_1065_2
  linear_combination hr

theorem publicBatchWrapper86_f17550 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1065 15) = a (.wire 29 47) * a (.virt 5572) := by
  have c65775 := (publicBatchWrapper86_copies2055 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65776 := (publicBatchWrapper86_copies2055 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65777 := (publicBatchWrapper86_copies2055 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1065_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1065 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1065_3
  simp only [← c65775, ← c65776, ← c65777] at e_1065_3
  have hr := e_1065_3
  linear_combination hr

theorem publicBatchWrapper86_f17551 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1065 19) = a (.wire 29 47) * a (.virt 5573) := by
  have c65778 := (publicBatchWrapper86_copies2055 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65779 := (publicBatchWrapper86_copies2055 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65780 := (publicBatchWrapper86_copies2055 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1065_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1065 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1065_4
  simp only [← c65778, ← c65779, ← c65780] at e_1065_4
  have hr := e_1065_4
  linear_combination hr

theorem publicBatchWrapper86_f17552 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1065 23) = a (.wire 29 47) * a (.virt 5574) := by
  have c65781 := (publicBatchWrapper86_copies2055 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65782 := (publicBatchWrapper86_copies2055 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65783 := (publicBatchWrapper86_copies2055 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1065_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1065 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1065_5
  simp only [← c65781, ← c65782, ← c65783] at e_1065_5
  have hr := e_1065_5
  linear_combination hr

theorem publicBatchWrapper86_f17553 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1065 27) = a (.wire 29 47) * a (.virt 5575) := by
  have c65784 := (publicBatchWrapper86_copies2055 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65785 := (publicBatchWrapper86_copies2055 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65786 := (publicBatchWrapper86_copies2055 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1065_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1065 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1065_6
  simp only [← c65784, ← c65785, ← c65786] at e_1065_6
  have hr := e_1065_6
  linear_combination hr

theorem publicBatchWrapper86_f17554 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1065 31) = a (.wire 29 47) * a (.virt 5576) := by
  have c65787 := (publicBatchWrapper86_copies2055 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65788 := (publicBatchWrapper86_copies2055 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65789 := (publicBatchWrapper86_copies2055 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1065_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1065 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1065_7
  simp only [← c65787, ← c65788, ← c65789] at e_1065_7
  have hr := e_1065_7
  linear_combination hr

theorem publicBatchWrapper86_f17555 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1065 35) = a (.wire 29 47) * a (.virt 5577) := by
  have c65790 := (publicBatchWrapper86_copies2055 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65791 := (publicBatchWrapper86_copies2055 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c65792 := (publicBatchWrapper86_copies2056 a h).1
  have e_1065_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1065 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1065_8
  simp only [← c65790, ← c65791, ← c65792] at e_1065_8
  have hr := e_1065_8
  linear_combination hr

theorem publicBatchWrapper86_f17556 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1065 39) = a (.wire 29 47) * a (.virt 5578) := by
  have c65793 := (publicBatchWrapper86_copies2056 a h).2.1
  have c65794 := (publicBatchWrapper86_copies2056 a h).2.2.1
  have c65795 := (publicBatchWrapper86_copies2056 a h).2.2.2.1
  have e_1065_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1065 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1065_9
  simp only [← c65793, ← c65794, ← c65795] at e_1065_9
  have hr := e_1065_9
  linear_combination hr

theorem publicBatchWrapper86_f17557 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1065 43) = a (.wire 29 47) * a (.virt 5579) := by
  have c65796 := (publicBatchWrapper86_copies2056 a h).2.2.2.2.1
  have c65797 := (publicBatchWrapper86_copies2056 a h).2.2.2.2.2.1
  have c65798 := (publicBatchWrapper86_copies2056 a h).2.2.2.2.2.2.1
  have e_1065_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1065 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1065_10
  simp only [← c65796, ← c65797, ← c65798] at e_1065_10
  have hr := e_1065_10
  linear_combination hr

theorem publicBatchWrapper86_f17558 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1065 47) = a (.wire 29 47) * a (.virt 5580) := by
  have c65799 := (publicBatchWrapper86_copies2056 a h).2.2.2.2.2.2.2.1
  have c65800 := (publicBatchWrapper86_copies2056 a h).2.2.2.2.2.2.2.2.1
  have c65801 := (publicBatchWrapper86_copies2056 a h).2.2.2.2.2.2.2.2.2.1
  have e_1065_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1065 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1065_11
  simp only [← c65799, ← c65800, ← c65801] at e_1065_11
  have hr := e_1065_11
  linear_combination hr

theorem publicBatchWrapper86_f17559 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1065 51) = a (.wire 29 47) * a (.virt 5581) := by
  have c65802 := (publicBatchWrapper86_copies2056 a h).2.2.2.2.2.2.2.2.2.2.1
  have c65803 := (publicBatchWrapper86_copies2056 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c65804 := (publicBatchWrapper86_copies2056 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1065_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1065 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1065_12
  simp only [← c65802, ← c65803, ← c65804] at e_1065_12
  have hr := e_1065_12
  linear_combination hr

theorem publicBatchWrapper86_f17560 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1065 55) = a (.wire 29 47) * a (.virt 5582) := by
  have c65805 := (publicBatchWrapper86_copies2056 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65806 := (publicBatchWrapper86_copies2056 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65807 := (publicBatchWrapper86_copies2056 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1065_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1065 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1065_13
  simp only [← c65805, ← c65806, ← c65807] at e_1065_13
  have hr := e_1065_13
  linear_combination hr

theorem publicBatchWrapper86_f17561 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1065 59) = a (.wire 29 47) * a (.virt 5583) := by
  have c65808 := (publicBatchWrapper86_copies2056 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65809 := (publicBatchWrapper86_copies2056 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65810 := (publicBatchWrapper86_copies2056 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1065_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1065 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1065_14
  simp only [← c65808, ← c65809, ← c65810] at e_1065_14
  have hr := e_1065_14
  linear_combination hr

theorem publicBatchWrapper86_f17562 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1065 63) = a (.wire 29 47) * a (.virt 5584) := by
  have c65811 := (publicBatchWrapper86_copies2056 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65812 := (publicBatchWrapper86_copies2056 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65813 := (publicBatchWrapper86_copies2056 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1065_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1065 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1065_15
  simp only [← c65811, ← c65812, ← c65813] at e_1065_15
  have hr := e_1065_15
  linear_combination hr

theorem publicBatchWrapper86_f17563 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1065 67) = a (.wire 29 47) * a (.virt 5585) := by
  have c65814 := (publicBatchWrapper86_copies2056 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65815 := (publicBatchWrapper86_copies2056 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65816 := (publicBatchWrapper86_copies2056 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1065_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1065 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1065_16
  simp only [← c65814, ← c65815, ← c65816] at e_1065_16
  have hr := e_1065_16
  linear_combination hr

theorem publicBatchWrapper86_f17564 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1065 71) = a (.wire 29 47) * a (.virt 5586) := by
  have c65817 := (publicBatchWrapper86_copies2056 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65818 := (publicBatchWrapper86_copies2056 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65819 := (publicBatchWrapper86_copies2056 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1065_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1065 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1065_17
  simp only [← c65817, ← c65818, ← c65819] at e_1065_17
  have hr := e_1065_17
  linear_combination hr

theorem publicBatchWrapper86_f17565 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1065 75) = a (.wire 29 47) * a (.virt 5587) := by
  have c65820 := (publicBatchWrapper86_copies2056 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65821 := (publicBatchWrapper86_copies2056 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65822 := (publicBatchWrapper86_copies2056 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1065_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1065 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1065_18
  simp only [← c65820, ← c65821, ← c65822] at e_1065_18
  have hr := e_1065_18
  linear_combination hr

theorem publicBatchWrapper86_f17566 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1065 79) = a (.wire 29 47) * a (.virt 5588) := by
  have c65823 := (publicBatchWrapper86_copies2056 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c65824 := (publicBatchWrapper86_copies2057 a h).1
  have c65825 := (publicBatchWrapper86_copies2057 a h).2.1
  have e_1065_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1065 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1065_19
  simp only [← c65823, ← c65824, ← c65825] at e_1065_19
  have hr := e_1065_19
  linear_combination hr

theorem publicBatchWrapper86_f17567 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1066 3) = a (.wire 29 47) * a (.virt 5589) := by
  have c65826 := (publicBatchWrapper86_copies2057 a h).2.2.1
  have c65827 := (publicBatchWrapper86_copies2057 a h).2.2.2.1
  have c65828 := (publicBatchWrapper86_copies2057 a h).2.2.2.2.1
  have e_1066_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1066 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1066_0
  simp only [← c65826, ← c65827, ← c65828] at e_1066_0
  have hr := e_1066_0
  linear_combination hr

theorem publicBatchWrapper86_f17568 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1066 7) = a (.wire 29 47) * a (.virt 5590) := by
  have c65829 := (publicBatchWrapper86_copies2057 a h).2.2.2.2.2.1
  have c65830 := (publicBatchWrapper86_copies2057 a h).2.2.2.2.2.2.1
  have c65831 := (publicBatchWrapper86_copies2057 a h).2.2.2.2.2.2.2.1
  have e_1066_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1066 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1066_1
  simp only [← c65829, ← c65830, ← c65831] at e_1066_1
  have hr := e_1066_1
  linear_combination hr

theorem publicBatchWrapper86_f17569 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1066 11) = a (.wire 29 47) * a (.virt 5591) := by
  have c65832 := (publicBatchWrapper86_copies2057 a h).2.2.2.2.2.2.2.2.1
  have c65833 := (publicBatchWrapper86_copies2057 a h).2.2.2.2.2.2.2.2.2.1
  have c65834 := (publicBatchWrapper86_copies2057 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1066_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1066 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1066_2
  simp only [← c65832, ← c65833, ← c65834] at e_1066_2
  have hr := e_1066_2
  linear_combination hr

theorem publicBatchWrapper86_f17570 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1066 15) = a (.wire 29 47) * a (.virt 5592) := by
  have c65835 := (publicBatchWrapper86_copies2057 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c65836 := (publicBatchWrapper86_copies2057 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65837 := (publicBatchWrapper86_copies2057 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1066_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1066 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1066_3
  simp only [← c65835, ← c65836, ← c65837] at e_1066_3
  have hr := e_1066_3
  linear_combination hr

theorem publicBatchWrapper86_f17571 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1066 19) = a (.wire 29 47) * a (.virt 5593) := by
  have c65838 := (publicBatchWrapper86_copies2057 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65839 := (publicBatchWrapper86_copies2057 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65840 := (publicBatchWrapper86_copies2057 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1066_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1066 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1066_4
  simp only [← c65838, ← c65839, ← c65840] at e_1066_4
  have hr := e_1066_4
  linear_combination hr

theorem publicBatchWrapper86_f17572 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1066 23) = a (.wire 29 47) * a (.virt 5594) := by
  have c65841 := (publicBatchWrapper86_copies2057 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65842 := (publicBatchWrapper86_copies2057 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65843 := (publicBatchWrapper86_copies2057 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1066_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1066 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1066_5
  simp only [← c65841, ← c65842, ← c65843] at e_1066_5
  have hr := e_1066_5
  linear_combination hr

theorem publicBatchWrapper86_f17573 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1066 27) = a (.wire 29 47) * a (.virt 5595) := by
  have c65844 := (publicBatchWrapper86_copies2057 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65845 := (publicBatchWrapper86_copies2057 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65846 := (publicBatchWrapper86_copies2057 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1066_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1066 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1066_6
  simp only [← c65844, ← c65845, ← c65846] at e_1066_6
  have hr := e_1066_6
  linear_combination hr

theorem publicBatchWrapper86_f17574 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1066 31) = a (.wire 29 47) * a (.virt 5596) := by
  have c65847 := (publicBatchWrapper86_copies2057 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65848 := (publicBatchWrapper86_copies2057 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65849 := (publicBatchWrapper86_copies2057 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1066_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1066 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1066_7
  simp only [← c65847, ← c65848, ← c65849] at e_1066_7
  have hr := e_1066_7
  linear_combination hr

theorem publicBatchWrapper86_f17575 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1066 35) = a (.wire 29 47) * a (.virt 5597) := by
  have c65850 := (publicBatchWrapper86_copies2057 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65851 := (publicBatchWrapper86_copies2057 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65852 := (publicBatchWrapper86_copies2057 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1066_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1066 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1066_8
  simp only [← c65850, ← c65851, ← c65852] at e_1066_8
  have hr := e_1066_8
  linear_combination hr

theorem publicBatchWrapper86_f17576 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1066 39) = a (.wire 29 47) * a (.virt 5598) := by
  have c65853 := (publicBatchWrapper86_copies2057 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65854 := (publicBatchWrapper86_copies2057 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65855 := (publicBatchWrapper86_copies2057 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1066_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1066 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1066_9
  simp only [← c65853, ← c65854, ← c65855] at e_1066_9
  have hr := e_1066_9
  linear_combination hr

theorem publicBatchWrapper86_f17577 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1066 43) = a (.wire 29 47) * a (.virt 5599) := by
  have c65856 := (publicBatchWrapper86_copies2058 a h).1
  have c65857 := (publicBatchWrapper86_copies2058 a h).2.1
  have c65858 := (publicBatchWrapper86_copies2058 a h).2.2.1
  have e_1066_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1066 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1066_10
  simp only [← c65856, ← c65857, ← c65858] at e_1066_10
  have hr := e_1066_10
  linear_combination hr

theorem publicBatchWrapper86_f17578 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1066 47) = a (.wire 29 47) * a (.virt 5600) := by
  have c65859 := (publicBatchWrapper86_copies2058 a h).2.2.2.1
  have c65860 := (publicBatchWrapper86_copies2058 a h).2.2.2.2.1
  have c65861 := (publicBatchWrapper86_copies2058 a h).2.2.2.2.2.1
  have e_1066_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1066 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1066_11
  simp only [← c65859, ← c65860, ← c65861] at e_1066_11
  have hr := e_1066_11
  linear_combination hr

theorem publicBatchWrapper86_f17579 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1066 51) = a (.wire 29 47) * a (.virt 5601) := by
  have c65862 := (publicBatchWrapper86_copies2058 a h).2.2.2.2.2.2.1
  have c65863 := (publicBatchWrapper86_copies2058 a h).2.2.2.2.2.2.2.1
  have c65864 := (publicBatchWrapper86_copies2058 a h).2.2.2.2.2.2.2.2.1
  have e_1066_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1066 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1066_12
  simp only [← c65862, ← c65863, ← c65864] at e_1066_12
  have hr := e_1066_12
  linear_combination hr

theorem publicBatchWrapper86_f17580 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1066 55) = a (.wire 31 3) * a (.virt 5770) := by
  have c65865 := (publicBatchWrapper86_copies2058 a h).2.2.2.2.2.2.2.2.2.1
  have c65866 := (publicBatchWrapper86_copies2058 a h).2.2.2.2.2.2.2.2.2.2.1
  have c65867 := (publicBatchWrapper86_copies2058 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1066_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1066 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1066_13
  simp only [← c65865, ← c65866, ← c65867] at e_1066_13
  have hr := e_1066_13
  linear_combination hr

theorem publicBatchWrapper86_f17581 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1066 59) = a (.wire 31 3) * a (.virt 5771) := by
  have c65868 := (publicBatchWrapper86_copies2058 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65869 := (publicBatchWrapper86_copies2058 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65870 := (publicBatchWrapper86_copies2058 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1066_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1066 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1066_14
  simp only [← c65868, ← c65869, ← c65870] at e_1066_14
  have hr := e_1066_14
  linear_combination hr

theorem publicBatchWrapper86_f17582 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1066 63) = a (.wire 31 3) * a (.virt 5772) := by
  have c65871 := (publicBatchWrapper86_copies2058 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65872 := (publicBatchWrapper86_copies2058 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65873 := (publicBatchWrapper86_copies2058 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1066_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1066 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1066_15
  simp only [← c65871, ← c65872, ← c65873] at e_1066_15
  have hr := e_1066_15
  linear_combination hr

theorem publicBatchWrapper86_f17583 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1066 67) = a (.wire 31 3) * a (.virt 5773) := by
  have c65874 := (publicBatchWrapper86_copies2058 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65875 := (publicBatchWrapper86_copies2058 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65876 := (publicBatchWrapper86_copies2058 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1066_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1066 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1066_16
  simp only [← c65874, ← c65875, ← c65876] at e_1066_16
  have hr := e_1066_16
  linear_combination hr

theorem publicBatchWrapper86_f17584 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1066 71) = a (.wire 31 3) * a (.virt 5774) := by
  have c65877 := (publicBatchWrapper86_copies2058 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65878 := (publicBatchWrapper86_copies2058 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65879 := (publicBatchWrapper86_copies2058 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1066_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1066 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1066_17
  simp only [← c65877, ← c65878, ← c65879] at e_1066_17
  have hr := e_1066_17
  linear_combination hr

theorem publicBatchWrapper86_f17585 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1066 75) = a (.wire 31 3) * a (.virt 5775) := by
  have c65880 := (publicBatchWrapper86_copies2058 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65881 := (publicBatchWrapper86_copies2058 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65882 := (publicBatchWrapper86_copies2058 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1066_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1066 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1066_18
  simp only [← c65880, ← c65881, ← c65882] at e_1066_18
  have hr := e_1066_18
  linear_combination hr

theorem publicBatchWrapper86_f17586 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1066 79) = a (.wire 31 3) * a (.virt 5776) := by
  have c65883 := (publicBatchWrapper86_copies2058 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65884 := (publicBatchWrapper86_copies2058 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65885 := (publicBatchWrapper86_copies2058 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1066_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1066 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1066_19
  simp only [← c65883, ← c65884, ← c65885] at e_1066_19
  have hr := e_1066_19
  linear_combination hr

theorem publicBatchWrapper86_f17587 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1067 3) = a (.wire 31 3) * a (.virt 5777) := by
  have c65886 := (publicBatchWrapper86_copies2058 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65887 := (publicBatchWrapper86_copies2058 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c65888 := (publicBatchWrapper86_copies2059 a h).1
  have e_1067_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1067 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1067_0
  simp only [← c65886, ← c65887, ← c65888] at e_1067_0
  have hr := e_1067_0
  linear_combination hr

theorem publicBatchWrapper86_f17588 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1067 7) = a (.wire 31 3) * a (.virt 5778) := by
  have c65889 := (publicBatchWrapper86_copies2059 a h).2.1
  have c65890 := (publicBatchWrapper86_copies2059 a h).2.2.1
  have c65891 := (publicBatchWrapper86_copies2059 a h).2.2.2.1
  have e_1067_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1067 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1067_1
  simp only [← c65889, ← c65890, ← c65891] at e_1067_1
  have hr := e_1067_1
  linear_combination hr

theorem publicBatchWrapper86_f17589 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1067 11) = a (.wire 31 3) * a (.virt 5779) := by
  have c65892 := (publicBatchWrapper86_copies2059 a h).2.2.2.2.1
  have c65893 := (publicBatchWrapper86_copies2059 a h).2.2.2.2.2.1
  have c65894 := (publicBatchWrapper86_copies2059 a h).2.2.2.2.2.2.1
  have e_1067_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1067 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1067_2
  simp only [← c65892, ← c65893, ← c65894] at e_1067_2
  have hr := e_1067_2
  linear_combination hr

theorem publicBatchWrapper86_f17590 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1067 15) = a (.wire 31 3) * a (.virt 5780) := by
  have c65895 := (publicBatchWrapper86_copies2059 a h).2.2.2.2.2.2.2.1
  have c65896 := (publicBatchWrapper86_copies2059 a h).2.2.2.2.2.2.2.2.1
  have c65897 := (publicBatchWrapper86_copies2059 a h).2.2.2.2.2.2.2.2.2.1
  have e_1067_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1067 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1067_3
  simp only [← c65895, ← c65896, ← c65897] at e_1067_3
  have hr := e_1067_3
  linear_combination hr

theorem publicBatchWrapper86_f17591 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1067 19) = a (.wire 31 3) * a (.virt 5781) := by
  have c65898 := (publicBatchWrapper86_copies2059 a h).2.2.2.2.2.2.2.2.2.2.1
  have c65899 := (publicBatchWrapper86_copies2059 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c65900 := (publicBatchWrapper86_copies2059 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1067_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1067 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1067_4
  simp only [← c65898, ← c65899, ← c65900] at e_1067_4
  have hr := e_1067_4
  linear_combination hr

theorem publicBatchWrapper86_f17592 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1067 23) = a (.wire 31 3) * a (.virt 5782) := by
  have c65901 := (publicBatchWrapper86_copies2059 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65902 := (publicBatchWrapper86_copies2059 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65903 := (publicBatchWrapper86_copies2059 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1067_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1067 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1067_5
  simp only [← c65901, ← c65902, ← c65903] at e_1067_5
  have hr := e_1067_5
  linear_combination hr

theorem publicBatchWrapper86_f17593 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1067 27) = a (.wire 31 3) * a (.virt 5783) := by
  have c65904 := (publicBatchWrapper86_copies2059 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65905 := (publicBatchWrapper86_copies2059 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65906 := (publicBatchWrapper86_copies2059 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1067_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1067 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1067_6
  simp only [← c65904, ← c65905, ← c65906] at e_1067_6
  have hr := e_1067_6
  linear_combination hr

theorem publicBatchWrapper86_f17594 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1067 31) = a (.wire 31 3) * a (.virt 5784) := by
  have c65907 := (publicBatchWrapper86_copies2059 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65908 := (publicBatchWrapper86_copies2059 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65909 := (publicBatchWrapper86_copies2059 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1067_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1067 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1067_7
  simp only [← c65907, ← c65908, ← c65909] at e_1067_7
  have hr := e_1067_7
  linear_combination hr

theorem publicBatchWrapper86_f17595 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1067 35) = a (.wire 31 3) * a (.virt 5785) := by
  have c65910 := (publicBatchWrapper86_copies2059 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65911 := (publicBatchWrapper86_copies2059 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65912 := (publicBatchWrapper86_copies2059 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1067_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1067 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1067_8
  simp only [← c65910, ← c65911, ← c65912] at e_1067_8
  have hr := e_1067_8
  linear_combination hr

theorem publicBatchWrapper86_f17596 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1067 39) = a (.wire 31 3) * a (.virt 5786) := by
  have c65913 := (publicBatchWrapper86_copies2059 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65914 := (publicBatchWrapper86_copies2059 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65915 := (publicBatchWrapper86_copies2059 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1067_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1067 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1067_9
  simp only [← c65913, ← c65914, ← c65915] at e_1067_9
  have hr := e_1067_9
  linear_combination hr

theorem publicBatchWrapper86_f17597 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1067 43) = a (.wire 31 3) * a (.virt 5787) := by
  have c65916 := (publicBatchWrapper86_copies2059 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65917 := (publicBatchWrapper86_copies2059 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65918 := (publicBatchWrapper86_copies2059 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1067_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1067 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1067_10
  simp only [← c65916, ← c65917, ← c65918] at e_1067_10
  have hr := e_1067_10
  linear_combination hr

theorem publicBatchWrapper86_f17598 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1067 47) = a (.wire 31 3) * a (.virt 5788) := by
  have c65919 := (publicBatchWrapper86_copies2059 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c65920 := (publicBatchWrapper86_copies2060 a h).1
  have c65921 := (publicBatchWrapper86_copies2060 a h).2.1
  have e_1067_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1067 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1067_11
  simp only [← c65919, ← c65920, ← c65921] at e_1067_11
  have hr := e_1067_11
  linear_combination hr

theorem publicBatchWrapper86_f17599 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1067 51) = a (.wire 31 3) * a (.virt 5789) := by
  have c65922 := (publicBatchWrapper86_copies2060 a h).2.2.1
  have c65923 := (publicBatchWrapper86_copies2060 a h).2.2.2.1
  have c65924 := (publicBatchWrapper86_copies2060 a h).2.2.2.2.1
  have e_1067_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1067 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1067_12
  simp only [← c65922, ← c65923, ← c65924] at e_1067_12
  have hr := e_1067_12
  linear_combination hr

theorem publicBatchWrapper86_f17600 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1067 55) = a (.wire 31 3) * a (.virt 5790) := by
  have c65925 := (publicBatchWrapper86_copies2060 a h).2.2.2.2.2.1
  have c65926 := (publicBatchWrapper86_copies2060 a h).2.2.2.2.2.2.1
  have c65927 := (publicBatchWrapper86_copies2060 a h).2.2.2.2.2.2.2.1
  have e_1067_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1067 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1067_13
  simp only [← c65925, ← c65926, ← c65927] at e_1067_13
  have hr := e_1067_13
  linear_combination hr

theorem publicBatchWrapper86_f17601 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1067 59) = a (.wire 31 3) * a (.virt 5791) := by
  have c65928 := (publicBatchWrapper86_copies2060 a h).2.2.2.2.2.2.2.2.1
  have c65929 := (publicBatchWrapper86_copies2060 a h).2.2.2.2.2.2.2.2.2.1
  have c65930 := (publicBatchWrapper86_copies2060 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1067_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1067 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1067_14
  simp only [← c65928, ← c65929, ← c65930] at e_1067_14
  have hr := e_1067_14
  linear_combination hr

theorem publicBatchWrapper86_f17602 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1067 63) = a (.wire 31 3) * a (.virt 5792) := by
  have c65931 := (publicBatchWrapper86_copies2060 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c65932 := (publicBatchWrapper86_copies2060 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65933 := (publicBatchWrapper86_copies2060 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1067_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1067 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1067_15
  simp only [← c65931, ← c65932, ← c65933] at e_1067_15
  have hr := e_1067_15
  linear_combination hr

theorem publicBatchWrapper86_f17603 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1067 67) = a (.wire 31 3) * a (.virt 5793) := by
  have c65934 := (publicBatchWrapper86_copies2060 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65935 := (publicBatchWrapper86_copies2060 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65936 := (publicBatchWrapper86_copies2060 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1067_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1067 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1067_16
  simp only [← c65934, ← c65935, ← c65936] at e_1067_16
  have hr := e_1067_16
  linear_combination hr

theorem publicBatchWrapper86_f17604 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1067 71) = a (.wire 31 3) * a (.virt 5794) := by
  have c65937 := (publicBatchWrapper86_copies2060 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65938 := (publicBatchWrapper86_copies2060 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65939 := (publicBatchWrapper86_copies2060 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1067_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1067 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1067_17
  simp only [← c65937, ← c65938, ← c65939] at e_1067_17
  have hr := e_1067_17
  linear_combination hr

theorem publicBatchWrapper86_f17605 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1067 75) = a (.wire 31 3) * a (.virt 5795) := by
  have c65940 := (publicBatchWrapper86_copies2060 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65941 := (publicBatchWrapper86_copies2060 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65942 := (publicBatchWrapper86_copies2060 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1067_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1067 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1067_18
  simp only [← c65940, ← c65941, ← c65942] at e_1067_18
  have hr := e_1067_18
  linear_combination hr

theorem publicBatchWrapper86_f17606 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1067 79) = a (.wire 31 3) * a (.virt 5796) := by
  have c65943 := (publicBatchWrapper86_copies2060 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65944 := (publicBatchWrapper86_copies2060 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65945 := (publicBatchWrapper86_copies2060 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1067_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1067 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1067_19
  simp only [← c65943, ← c65944, ← c65945] at e_1067_19
  have hr := e_1067_19
  linear_combination hr

theorem publicBatchWrapper86_f17607 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1068 3) = a (.wire 31 3) * a (.virt 5797) := by
  have c65946 := (publicBatchWrapper86_copies2060 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65947 := (publicBatchWrapper86_copies2060 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65948 := (publicBatchWrapper86_copies2060 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1068_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1068 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1068_0
  simp only [← c65946, ← c65947, ← c65948] at e_1068_0
  have hr := e_1068_0
  linear_combination hr

theorem publicBatchWrapper86_f17608 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1068 7) = a (.wire 31 3) * a (.virt 5798) := by
  have c65949 := (publicBatchWrapper86_copies2060 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65950 := (publicBatchWrapper86_copies2060 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65951 := (publicBatchWrapper86_copies2060 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1068_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1068 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1068_1
  simp only [← c65949, ← c65950, ← c65951] at e_1068_1
  have hr := e_1068_1
  linear_combination hr

theorem publicBatchWrapper86_f17609 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1068 11) = a (.wire 31 3) * a (.virt 5799) := by
  have c65952 := (publicBatchWrapper86_copies2061 a h).1
  have c65953 := (publicBatchWrapper86_copies2061 a h).2.1
  have c65954 := (publicBatchWrapper86_copies2061 a h).2.2.1
  have e_1068_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1068 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1068_2
  simp only [← c65952, ← c65953, ← c65954] at e_1068_2
  have hr := e_1068_2
  linear_combination hr

theorem publicBatchWrapper86_f17610 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1068 15) = a (.wire 31 3) * a (.virt 5800) := by
  have c65955 := (publicBatchWrapper86_copies2061 a h).2.2.2.1
  have c65956 := (publicBatchWrapper86_copies2061 a h).2.2.2.2.1
  have c65957 := (publicBatchWrapper86_copies2061 a h).2.2.2.2.2.1
  have e_1068_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1068 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1068_3
  simp only [← c65955, ← c65956, ← c65957] at e_1068_3
  have hr := e_1068_3
  linear_combination hr

theorem publicBatchWrapper86_f17611 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1068 19) = a (.wire 31 3) * a (.virt 5801) := by
  have c65958 := (publicBatchWrapper86_copies2061 a h).2.2.2.2.2.2.1
  have c65959 := (publicBatchWrapper86_copies2061 a h).2.2.2.2.2.2.2.1
  have c65960 := (publicBatchWrapper86_copies2061 a h).2.2.2.2.2.2.2.2.1
  have e_1068_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1068 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1068_4
  simp only [← c65958, ← c65959, ← c65960] at e_1068_4
  have hr := e_1068_4
  linear_combination hr

theorem publicBatchWrapper86_f17612 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1068 23) = a (.wire 31 39) * a (.virt 5970) := by
  have c65961 := (publicBatchWrapper86_copies2061 a h).2.2.2.2.2.2.2.2.2.1
  have c65962 := (publicBatchWrapper86_copies2061 a h).2.2.2.2.2.2.2.2.2.2.1
  have c65963 := (publicBatchWrapper86_copies2061 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1068_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1068 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1068_5
  simp only [← c65961, ← c65962, ← c65963] at e_1068_5
  have hr := e_1068_5
  linear_combination hr

theorem publicBatchWrapper86_f17613 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1068 27) = a (.wire 31 39) * a (.virt 5971) := by
  have c65964 := (publicBatchWrapper86_copies2061 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65965 := (publicBatchWrapper86_copies2061 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65966 := (publicBatchWrapper86_copies2061 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1068_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1068 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1068_6
  simp only [← c65964, ← c65965, ← c65966] at e_1068_6
  have hr := e_1068_6
  linear_combination hr

theorem publicBatchWrapper86_f17614 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1068 31) = a (.wire 31 39) * a (.virt 5972) := by
  have c65967 := (publicBatchWrapper86_copies2061 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65968 := (publicBatchWrapper86_copies2061 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65969 := (publicBatchWrapper86_copies2061 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1068_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1068 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1068_7
  simp only [← c65967, ← c65968, ← c65969] at e_1068_7
  have hr := e_1068_7
  linear_combination hr

theorem publicBatchWrapper86_f17615 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1068 35) = a (.wire 31 39) * a (.virt 5973) := by
  have c65970 := (publicBatchWrapper86_copies2061 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65971 := (publicBatchWrapper86_copies2061 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65972 := (publicBatchWrapper86_copies2061 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1068_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1068 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1068_8
  simp only [← c65970, ← c65971, ← c65972] at e_1068_8
  have hr := e_1068_8
  linear_combination hr

theorem publicBatchWrapper86_f17616 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1068 39) = a (.wire 31 39) * a (.virt 5974) := by
  have c65973 := (publicBatchWrapper86_copies2061 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65974 := (publicBatchWrapper86_copies2061 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65975 := (publicBatchWrapper86_copies2061 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1068_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1068 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1068_9
  simp only [← c65973, ← c65974, ← c65975] at e_1068_9
  have hr := e_1068_9
  linear_combination hr

theorem publicBatchWrapper86_f17617 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1068 43) = a (.wire 31 39) * a (.virt 5975) := by
  have c65976 := (publicBatchWrapper86_copies2061 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65977 := (publicBatchWrapper86_copies2061 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65978 := (publicBatchWrapper86_copies2061 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1068_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1068 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1068_10
  simp only [← c65976, ← c65977, ← c65978] at e_1068_10
  have hr := e_1068_10
  linear_combination hr

theorem publicBatchWrapper86_f17618 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1068 47) = a (.wire 31 39) * a (.virt 5976) := by
  have c65979 := (publicBatchWrapper86_copies2061 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65980 := (publicBatchWrapper86_copies2061 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65981 := (publicBatchWrapper86_copies2061 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1068_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1068 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1068_11
  simp only [← c65979, ← c65980, ← c65981] at e_1068_11
  have hr := e_1068_11
  linear_combination hr

theorem publicBatchWrapper86_f17619 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1068 51) = a (.wire 31 39) * a (.virt 5977) := by
  have c65982 := (publicBatchWrapper86_copies2061 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65983 := (publicBatchWrapper86_copies2061 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c65984 := (publicBatchWrapper86_copies2062 a h).1
  have e_1068_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1068 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1068_12
  simp only [← c65982, ← c65983, ← c65984] at e_1068_12
  have hr := e_1068_12
  linear_combination hr

theorem publicBatchWrapper86_f17620 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1068 55) = a (.wire 31 39) * a (.virt 5978) := by
  have c65985 := (publicBatchWrapper86_copies2062 a h).2.1
  have c65986 := (publicBatchWrapper86_copies2062 a h).2.2.1
  have c65987 := (publicBatchWrapper86_copies2062 a h).2.2.2.1
  have e_1068_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1068 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1068_13
  simp only [← c65985, ← c65986, ← c65987] at e_1068_13
  have hr := e_1068_13
  linear_combination hr

theorem publicBatchWrapper86_f17621 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1068 59) = a (.wire 31 39) * a (.virt 5979) := by
  have c65988 := (publicBatchWrapper86_copies2062 a h).2.2.2.2.1
  have c65989 := (publicBatchWrapper86_copies2062 a h).2.2.2.2.2.1
  have c65990 := (publicBatchWrapper86_copies2062 a h).2.2.2.2.2.2.1
  have e_1068_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1068 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1068_14
  simp only [← c65988, ← c65989, ← c65990] at e_1068_14
  have hr := e_1068_14
  linear_combination hr

theorem publicBatchWrapper86_f17622 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1068 63) = a (.wire 31 39) * a (.virt 5980) := by
  have c65991 := (publicBatchWrapper86_copies2062 a h).2.2.2.2.2.2.2.1
  have c65992 := (publicBatchWrapper86_copies2062 a h).2.2.2.2.2.2.2.2.1
  have c65993 := (publicBatchWrapper86_copies2062 a h).2.2.2.2.2.2.2.2.2.1
  have e_1068_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1068 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1068_15
  simp only [← c65991, ← c65992, ← c65993] at e_1068_15
  have hr := e_1068_15
  linear_combination hr

theorem publicBatchWrapper86_f17623 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1068 67) = a (.wire 31 39) * a (.virt 5981) := by
  have c65994 := (publicBatchWrapper86_copies2062 a h).2.2.2.2.2.2.2.2.2.2.1
  have c65995 := (publicBatchWrapper86_copies2062 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c65996 := (publicBatchWrapper86_copies2062 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1068_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1068 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1068_16
  simp only [← c65994, ← c65995, ← c65996] at e_1068_16
  have hr := e_1068_16
  linear_combination hr

theorem publicBatchWrapper86_f17624 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1068 71) = a (.wire 31 39) * a (.virt 5982) := by
  have c65997 := (publicBatchWrapper86_copies2062 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65998 := (publicBatchWrapper86_copies2062 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c65999 := (publicBatchWrapper86_copies2062 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1068_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1068 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1068_17
  simp only [← c65997, ← c65998, ← c65999] at e_1068_17
  have hr := e_1068_17
  linear_combination hr

theorem publicBatchWrapper86_f17625 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1068 75) = a (.wire 31 39) * a (.virt 5983) := by
  have c66000 := (publicBatchWrapper86_copies2062 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66001 := (publicBatchWrapper86_copies2062 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66002 := (publicBatchWrapper86_copies2062 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1068_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1068 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1068_18
  simp only [← c66000, ← c66001, ← c66002] at e_1068_18
  have hr := e_1068_18
  linear_combination hr

theorem publicBatchWrapper86_f17626 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1068 79) = a (.wire 31 39) * a (.virt 5984) := by
  have c66003 := (publicBatchWrapper86_copies2062 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66004 := (publicBatchWrapper86_copies2062 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66005 := (publicBatchWrapper86_copies2062 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1068_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1068 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1068_19
  simp only [← c66003, ← c66004, ← c66005] at e_1068_19
  have hr := e_1068_19
  linear_combination hr

theorem publicBatchWrapper86_f17627 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1069 3) = a (.wire 31 39) * a (.virt 5985) := by
  have c66006 := (publicBatchWrapper86_copies2062 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66007 := (publicBatchWrapper86_copies2062 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66008 := (publicBatchWrapper86_copies2062 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1069_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1069 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1069_0
  simp only [← c66006, ← c66007, ← c66008] at e_1069_0
  have hr := e_1069_0
  linear_combination hr

theorem publicBatchWrapper86_f17628 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1069 7) = a (.wire 31 39) * a (.virt 5986) := by
  have c66009 := (publicBatchWrapper86_copies2062 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66010 := (publicBatchWrapper86_copies2062 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66011 := (publicBatchWrapper86_copies2062 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1069_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1069 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1069_1
  simp only [← c66009, ← c66010, ← c66011] at e_1069_1
  have hr := e_1069_1
  linear_combination hr

theorem publicBatchWrapper86_f17629 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1069 11) = a (.wire 31 39) * a (.virt 5987) := by
  have c66012 := (publicBatchWrapper86_copies2062 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66013 := (publicBatchWrapper86_copies2062 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66014 := (publicBatchWrapper86_copies2062 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1069_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1069 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1069_2
  simp only [← c66012, ← c66013, ← c66014] at e_1069_2
  have hr := e_1069_2
  linear_combination hr

theorem publicBatchWrapper86_f17630 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1069 15) = a (.wire 31 39) * a (.virt 5988) := by
  have c66015 := (publicBatchWrapper86_copies2062 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c66016 := (publicBatchWrapper86_copies2063 a h).1
  have c66017 := (publicBatchWrapper86_copies2063 a h).2.1
  have e_1069_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1069 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1069_3
  simp only [← c66015, ← c66016, ← c66017] at e_1069_3
  have hr := e_1069_3
  linear_combination hr

theorem publicBatchWrapper86_f17631 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1069 19) = a (.wire 31 39) * a (.virt 5989) := by
  have c66018 := (publicBatchWrapper86_copies2063 a h).2.2.1
  have c66019 := (publicBatchWrapper86_copies2063 a h).2.2.2.1
  have c66020 := (publicBatchWrapper86_copies2063 a h).2.2.2.2.1
  have e_1069_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1069 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1069_4
  simp only [← c66018, ← c66019, ← c66020] at e_1069_4
  have hr := e_1069_4
  linear_combination hr

theorem publicBatchWrapper86_f17632 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1069 23) = a (.wire 31 39) * a (.virt 5990) := by
  have c66021 := (publicBatchWrapper86_copies2063 a h).2.2.2.2.2.1
  have c66022 := (publicBatchWrapper86_copies2063 a h).2.2.2.2.2.2.1
  have c66023 := (publicBatchWrapper86_copies2063 a h).2.2.2.2.2.2.2.1
  have e_1069_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1069 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1069_5
  simp only [← c66021, ← c66022, ← c66023] at e_1069_5
  have hr := e_1069_5
  linear_combination hr

theorem publicBatchWrapper86_f17633 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1069 27) = a (.wire 31 39) * a (.virt 5991) := by
  have c66024 := (publicBatchWrapper86_copies2063 a h).2.2.2.2.2.2.2.2.1
  have c66025 := (publicBatchWrapper86_copies2063 a h).2.2.2.2.2.2.2.2.2.1
  have c66026 := (publicBatchWrapper86_copies2063 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1069_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1069 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1069_6
  simp only [← c66024, ← c66025, ← c66026] at e_1069_6
  have hr := e_1069_6
  linear_combination hr

theorem publicBatchWrapper86_f17634 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1069 31) = a (.wire 31 39) * a (.virt 5992) := by
  have c66027 := (publicBatchWrapper86_copies2063 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c66028 := (publicBatchWrapper86_copies2063 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66029 := (publicBatchWrapper86_copies2063 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1069_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1069 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1069_7
  simp only [← c66027, ← c66028, ← c66029] at e_1069_7
  have hr := e_1069_7
  linear_combination hr

theorem publicBatchWrapper86_f17635 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1069 35) = a (.wire 31 39) * a (.virt 5993) := by
  have c66030 := (publicBatchWrapper86_copies2063 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66031 := (publicBatchWrapper86_copies2063 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66032 := (publicBatchWrapper86_copies2063 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1069_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1069 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1069_8
  simp only [← c66030, ← c66031, ← c66032] at e_1069_8
  have hr := e_1069_8
  linear_combination hr

theorem publicBatchWrapper86_f17636 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1069 39) = a (.wire 31 39) * a (.virt 5994) := by
  have c66033 := (publicBatchWrapper86_copies2063 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66034 := (publicBatchWrapper86_copies2063 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66035 := (publicBatchWrapper86_copies2063 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1069_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1069 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1069_9
  simp only [← c66033, ← c66034, ← c66035] at e_1069_9
  have hr := e_1069_9
  linear_combination hr

theorem publicBatchWrapper86_f17637 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1069 43) = a (.wire 31 39) * a (.virt 5995) := by
  have c66036 := (publicBatchWrapper86_copies2063 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66037 := (publicBatchWrapper86_copies2063 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66038 := (publicBatchWrapper86_copies2063 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1069_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1069 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1069_10
  simp only [← c66036, ← c66037, ← c66038] at e_1069_10
  have hr := e_1069_10
  linear_combination hr

theorem publicBatchWrapper86_f17638 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1069 47) = a (.wire 31 39) * a (.virt 5996) := by
  have c66039 := (publicBatchWrapper86_copies2063 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66040 := (publicBatchWrapper86_copies2063 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66041 := (publicBatchWrapper86_copies2063 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1069_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1069 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1069_11
  simp only [← c66039, ← c66040, ← c66041] at e_1069_11
  have hr := e_1069_11
  linear_combination hr

theorem publicBatchWrapper86_f17639 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1069 51) = a (.wire 31 39) * a (.virt 5997) := by
  have c66042 := (publicBatchWrapper86_copies2063 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66043 := (publicBatchWrapper86_copies2063 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66044 := (publicBatchWrapper86_copies2063 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1069_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1069 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1069_12
  simp only [← c66042, ← c66043, ← c66044] at e_1069_12
  have hr := e_1069_12
  linear_combination hr

theorem publicBatchWrapper86_f17640 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1069 55) = a (.wire 31 39) * a (.virt 5998) := by
  have c66045 := (publicBatchWrapper86_copies2063 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66046 := (publicBatchWrapper86_copies2063 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66047 := (publicBatchWrapper86_copies2063 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1069_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1069 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1069_13
  simp only [← c66045, ← c66046, ← c66047] at e_1069_13
  have hr := e_1069_13
  linear_combination hr

theorem publicBatchWrapper86_f17641 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1069 59) = a (.wire 31 39) * a (.virt 5999) := by
  have c66048 := (publicBatchWrapper86_copies2064 a h).1
  have c66049 := (publicBatchWrapper86_copies2064 a h).2.1
  have c66050 := (publicBatchWrapper86_copies2064 a h).2.2.1
  have e_1069_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1069 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1069_14
  simp only [← c66048, ← c66049, ← c66050] at e_1069_14
  have hr := e_1069_14
  linear_combination hr

theorem publicBatchWrapper86_f17642 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1069 63) = a (.wire 31 39) * a (.virt 6000) := by
  have c66051 := (publicBatchWrapper86_copies2064 a h).2.2.2.1
  have c66052 := (publicBatchWrapper86_copies2064 a h).2.2.2.2.1
  have c66053 := (publicBatchWrapper86_copies2064 a h).2.2.2.2.2.1
  have e_1069_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1069 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1069_15
  simp only [← c66051, ← c66052, ← c66053] at e_1069_15
  have hr := e_1069_15
  linear_combination hr

theorem publicBatchWrapper86_f17643 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1069 67) = a (.wire 31 39) * a (.virt 6001) := by
  have c66054 := (publicBatchWrapper86_copies2064 a h).2.2.2.2.2.2.1
  have c66055 := (publicBatchWrapper86_copies2064 a h).2.2.2.2.2.2.2.1
  have c66056 := (publicBatchWrapper86_copies2064 a h).2.2.2.2.2.2.2.2.1
  have e_1069_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1069 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1069_16
  simp only [← c66054, ← c66055, ← c66056] at e_1069_16
  have hr := e_1069_16
  linear_combination hr

theorem publicBatchWrapper86_f17644 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1069 71) = a (.wire 31 75) * a (.virt 6170) := by
  have c66057 := (publicBatchWrapper86_copies2064 a h).2.2.2.2.2.2.2.2.2.1
  have c66058 := (publicBatchWrapper86_copies2064 a h).2.2.2.2.2.2.2.2.2.2.1
  have c66059 := (publicBatchWrapper86_copies2064 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1069_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1069 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1069_17
  simp only [← c66057, ← c66058, ← c66059] at e_1069_17
  have hr := e_1069_17
  linear_combination hr

theorem publicBatchWrapper86_f17645 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1069 75) = a (.wire 31 75) * a (.virt 6171) := by
  have c66060 := (publicBatchWrapper86_copies2064 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66061 := (publicBatchWrapper86_copies2064 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66062 := (publicBatchWrapper86_copies2064 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1069_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1069 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1069_18
  simp only [← c66060, ← c66061, ← c66062] at e_1069_18
  have hr := e_1069_18
  linear_combination hr

theorem publicBatchWrapper86_f17646 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1069 79) = a (.wire 31 75) * a (.virt 6172) := by
  have c66063 := (publicBatchWrapper86_copies2064 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66064 := (publicBatchWrapper86_copies2064 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66065 := (publicBatchWrapper86_copies2064 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1069_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1069 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1069_19
  simp only [← c66063, ← c66064, ← c66065] at e_1069_19
  have hr := e_1069_19
  linear_combination hr

theorem publicBatchWrapper86_f17647 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1070 3) = a (.wire 31 75) * a (.virt 6173) := by
  have c66066 := (publicBatchWrapper86_copies2064 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66067 := (publicBatchWrapper86_copies2064 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66068 := (publicBatchWrapper86_copies2064 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1070_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1070 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1070_0
  simp only [← c66066, ← c66067, ← c66068] at e_1070_0
  have hr := e_1070_0
  linear_combination hr

theorem publicBatchWrapper86_f17648 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1070 7) = a (.wire 31 75) * a (.virt 6174) := by
  have c66069 := (publicBatchWrapper86_copies2064 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66070 := (publicBatchWrapper86_copies2064 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66071 := (publicBatchWrapper86_copies2064 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1070_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1070 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1070_1
  simp only [← c66069, ← c66070, ← c66071] at e_1070_1
  have hr := e_1070_1
  linear_combination hr

theorem publicBatchWrapper86_f17649 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1070 11) = a (.wire 31 75) * a (.virt 6175) := by
  have c66072 := (publicBatchWrapper86_copies2064 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66073 := (publicBatchWrapper86_copies2064 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66074 := (publicBatchWrapper86_copies2064 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1070_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1070 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1070_2
  simp only [← c66072, ← c66073, ← c66074] at e_1070_2
  have hr := e_1070_2
  linear_combination hr

theorem publicBatchWrapper86_f17650 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1070 15) = a (.wire 31 75) * a (.virt 6176) := by
  have c66075 := (publicBatchWrapper86_copies2064 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66076 := (publicBatchWrapper86_copies2064 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66077 := (publicBatchWrapper86_copies2064 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1070_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1070 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1070_3
  simp only [← c66075, ← c66076, ← c66077] at e_1070_3
  have hr := e_1070_3
  linear_combination hr

theorem publicBatchWrapper86_f17651 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1070 19) = a (.wire 31 75) * a (.virt 6177) := by
  have c66078 := (publicBatchWrapper86_copies2064 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66079 := (publicBatchWrapper86_copies2064 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c66080 := (publicBatchWrapper86_copies2065 a h).1
  have e_1070_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1070 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1070_4
  simp only [← c66078, ← c66079, ← c66080] at e_1070_4
  have hr := e_1070_4
  linear_combination hr

theorem publicBatchWrapper86_f17652 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1070 23) = a (.wire 31 75) * a (.virt 6178) := by
  have c66081 := (publicBatchWrapper86_copies2065 a h).2.1
  have c66082 := (publicBatchWrapper86_copies2065 a h).2.2.1
  have c66083 := (publicBatchWrapper86_copies2065 a h).2.2.2.1
  have e_1070_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1070 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1070_5
  simp only [← c66081, ← c66082, ← c66083] at e_1070_5
  have hr := e_1070_5
  linear_combination hr

theorem publicBatchWrapper86_f17653 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1070 27) = a (.wire 31 75) * a (.virt 6179) := by
  have c66084 := (publicBatchWrapper86_copies2065 a h).2.2.2.2.1
  have c66085 := (publicBatchWrapper86_copies2065 a h).2.2.2.2.2.1
  have c66086 := (publicBatchWrapper86_copies2065 a h).2.2.2.2.2.2.1
  have e_1070_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1070 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1070_6
  simp only [← c66084, ← c66085, ← c66086] at e_1070_6
  have hr := e_1070_6
  linear_combination hr

theorem publicBatchWrapper86_f17654 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1070 31) = a (.wire 31 75) * a (.virt 6180) := by
  have c66087 := (publicBatchWrapper86_copies2065 a h).2.2.2.2.2.2.2.1
  have c66088 := (publicBatchWrapper86_copies2065 a h).2.2.2.2.2.2.2.2.1
  have c66089 := (publicBatchWrapper86_copies2065 a h).2.2.2.2.2.2.2.2.2.1
  have e_1070_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1070 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1070_7
  simp only [← c66087, ← c66088, ← c66089] at e_1070_7
  have hr := e_1070_7
  linear_combination hr

theorem publicBatchWrapper86_f17655 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1070 35) = a (.wire 31 75) * a (.virt 6181) := by
  have c66090 := (publicBatchWrapper86_copies2065 a h).2.2.2.2.2.2.2.2.2.2.1
  have c66091 := (publicBatchWrapper86_copies2065 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c66092 := (publicBatchWrapper86_copies2065 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1070_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1070 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1070_8
  simp only [← c66090, ← c66091, ← c66092] at e_1070_8
  have hr := e_1070_8
  linear_combination hr

theorem publicBatchWrapper86_f17656 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1070 39) = a (.wire 31 75) * a (.virt 6182) := by
  have c66093 := (publicBatchWrapper86_copies2065 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66094 := (publicBatchWrapper86_copies2065 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66095 := (publicBatchWrapper86_copies2065 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1070_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1070 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1070_9
  simp only [← c66093, ← c66094, ← c66095] at e_1070_9
  have hr := e_1070_9
  linear_combination hr

theorem publicBatchWrapper86_f17657 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1070 43) = a (.wire 31 75) * a (.virt 6183) := by
  have c66096 := (publicBatchWrapper86_copies2065 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66097 := (publicBatchWrapper86_copies2065 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66098 := (publicBatchWrapper86_copies2065 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1070_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1070 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1070_10
  simp only [← c66096, ← c66097, ← c66098] at e_1070_10
  have hr := e_1070_10
  linear_combination hr

theorem publicBatchWrapper86_f17658 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1070 47) = a (.wire 31 75) * a (.virt 6184) := by
  have c66099 := (publicBatchWrapper86_copies2065 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66100 := (publicBatchWrapper86_copies2065 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66101 := (publicBatchWrapper86_copies2065 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1070_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1070 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1070_11
  simp only [← c66099, ← c66100, ← c66101] at e_1070_11
  have hr := e_1070_11
  linear_combination hr

theorem publicBatchWrapper86_f17659 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1070 51) = a (.wire 31 75) * a (.virt 6185) := by
  have c66102 := (publicBatchWrapper86_copies2065 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66103 := (publicBatchWrapper86_copies2065 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66104 := (publicBatchWrapper86_copies2065 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1070_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1070 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1070_12
  simp only [← c66102, ← c66103, ← c66104] at e_1070_12
  have hr := e_1070_12
  linear_combination hr

theorem publicBatchWrapper86_f17660 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1070 55) = a (.wire 31 75) * a (.virt 6186) := by
  have c66105 := (publicBatchWrapper86_copies2065 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66106 := (publicBatchWrapper86_copies2065 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66107 := (publicBatchWrapper86_copies2065 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1070_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1070 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1070_13
  simp only [← c66105, ← c66106, ← c66107] at e_1070_13
  have hr := e_1070_13
  linear_combination hr

theorem publicBatchWrapper86_f17661 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1070 59) = a (.wire 31 75) * a (.virt 6187) := by
  have c66108 := (publicBatchWrapper86_copies2065 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66109 := (publicBatchWrapper86_copies2065 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66110 := (publicBatchWrapper86_copies2065 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1070_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1070 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1070_14
  simp only [← c66108, ← c66109, ← c66110] at e_1070_14
  have hr := e_1070_14
  linear_combination hr

theorem publicBatchWrapper86_f17662 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1070 63) = a (.wire 31 75) * a (.virt 6188) := by
  have c66111 := (publicBatchWrapper86_copies2065 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c66112 := (publicBatchWrapper86_copies2066 a h).1
  have c66113 := (publicBatchWrapper86_copies2066 a h).2.1
  have e_1070_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1070 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1070_15
  simp only [← c66111, ← c66112, ← c66113] at e_1070_15
  have hr := e_1070_15
  linear_combination hr

theorem publicBatchWrapper86_f17663 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1070 67) = a (.wire 31 75) * a (.virt 6189) := by
  have c66114 := (publicBatchWrapper86_copies2066 a h).2.2.1
  have c66115 := (publicBatchWrapper86_copies2066 a h).2.2.2.1
  have c66116 := (publicBatchWrapper86_copies2066 a h).2.2.2.2.1
  have e_1070_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1070 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1070_16
  simp only [← c66114, ← c66115, ← c66116] at e_1070_16
  have hr := e_1070_16
  linear_combination hr

theorem publicBatchWrapper86_f17664 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1070 71) = a (.wire 31 75) * a (.virt 6190) := by
  have c66117 := (publicBatchWrapper86_copies2066 a h).2.2.2.2.2.1
  have c66118 := (publicBatchWrapper86_copies2066 a h).2.2.2.2.2.2.1
  have c66119 := (publicBatchWrapper86_copies2066 a h).2.2.2.2.2.2.2.1
  have e_1070_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1070 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1070_17
  simp only [← c66117, ← c66118, ← c66119] at e_1070_17
  have hr := e_1070_17
  linear_combination hr

theorem publicBatchWrapper86_f17665 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1070 75) = a (.wire 31 75) * a (.virt 6191) := by
  have c66120 := (publicBatchWrapper86_copies2066 a h).2.2.2.2.2.2.2.2.1
  have c66121 := (publicBatchWrapper86_copies2066 a h).2.2.2.2.2.2.2.2.2.1
  have c66122 := (publicBatchWrapper86_copies2066 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1070_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1070 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1070_18
  simp only [← c66120, ← c66121, ← c66122] at e_1070_18
  have hr := e_1070_18
  linear_combination hr

theorem publicBatchWrapper86_f17666 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1070 79) = a (.wire 31 75) * a (.virt 6192) := by
  have c66123 := (publicBatchWrapper86_copies2066 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c66124 := (publicBatchWrapper86_copies2066 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66125 := (publicBatchWrapper86_copies2066 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1070_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1070 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1070_19
  simp only [← c66123, ← c66124, ← c66125] at e_1070_19
  have hr := e_1070_19
  linear_combination hr

theorem publicBatchWrapper86_f17667 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1071 3) = a (.wire 31 75) * a (.virt 6193) := by
  have c66126 := (publicBatchWrapper86_copies2066 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66127 := (publicBatchWrapper86_copies2066 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66128 := (publicBatchWrapper86_copies2066 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1071_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1071 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1071_0
  simp only [← c66126, ← c66127, ← c66128] at e_1071_0
  have hr := e_1071_0
  linear_combination hr

theorem publicBatchWrapper86_f17668 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1071 7) = a (.wire 31 75) * a (.virt 6194) := by
  have c66129 := (publicBatchWrapper86_copies2066 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66130 := (publicBatchWrapper86_copies2066 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66131 := (publicBatchWrapper86_copies2066 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1071_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1071 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1071_1
  simp only [← c66129, ← c66130, ← c66131] at e_1071_1
  have hr := e_1071_1
  linear_combination hr

theorem publicBatchWrapper86_f17669 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1071 11) = a (.wire 31 75) * a (.virt 6195) := by
  have c66132 := (publicBatchWrapper86_copies2066 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66133 := (publicBatchWrapper86_copies2066 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66134 := (publicBatchWrapper86_copies2066 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1071_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1071 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1071_2
  simp only [← c66132, ← c66133, ← c66134] at e_1071_2
  have hr := e_1071_2
  linear_combination hr

theorem publicBatchWrapper86_f17670 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1071 15) = a (.wire 31 75) * a (.virt 6196) := by
  have c66135 := (publicBatchWrapper86_copies2066 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66136 := (publicBatchWrapper86_copies2066 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66137 := (publicBatchWrapper86_copies2066 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1071_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1071 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1071_3
  simp only [← c66135, ← c66136, ← c66137] at e_1071_3
  have hr := e_1071_3
  linear_combination hr

theorem publicBatchWrapper86_f17671 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1071 19) = a (.wire 31 75) * a (.virt 6197) := by
  have c66138 := (publicBatchWrapper86_copies2066 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66139 := (publicBatchWrapper86_copies2066 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66140 := (publicBatchWrapper86_copies2066 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1071_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1071 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1071_4
  simp only [← c66138, ← c66139, ← c66140] at e_1071_4
  have hr := e_1071_4
  linear_combination hr

theorem publicBatchWrapper86_f17672 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1071 23) = a (.wire 31 75) * a (.virt 6198) := by
  have c66141 := (publicBatchWrapper86_copies2066 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66142 := (publicBatchWrapper86_copies2066 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66143 := (publicBatchWrapper86_copies2066 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1071_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1071 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1071_5
  simp only [← c66141, ← c66142, ← c66143] at e_1071_5
  have hr := e_1071_5
  linear_combination hr

theorem publicBatchWrapper86_f17673 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1071 27) = a (.wire 31 75) * a (.virt 6199) := by
  have c66144 := (publicBatchWrapper86_copies2067 a h).1
  have c66145 := (publicBatchWrapper86_copies2067 a h).2.1
  have c66146 := (publicBatchWrapper86_copies2067 a h).2.2.1
  have e_1071_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1071 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1071_6
  simp only [← c66144, ← c66145, ← c66146] at e_1071_6
  have hr := e_1071_6
  linear_combination hr

theorem publicBatchWrapper86_f17674 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1071 31) = a (.wire 31 75) * a (.virt 6200) := by
  have c66147 := (publicBatchWrapper86_copies2067 a h).2.2.2.1
  have c66148 := (publicBatchWrapper86_copies2067 a h).2.2.2.2.1
  have c66149 := (publicBatchWrapper86_copies2067 a h).2.2.2.2.2.1
  have e_1071_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1071 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1071_7
  simp only [← c66147, ← c66148, ← c66149] at e_1071_7
  have hr := e_1071_7
  linear_combination hr

theorem publicBatchWrapper86_f17675 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1071 35) = a (.wire 31 75) * a (.virt 6201) := by
  have c66150 := (publicBatchWrapper86_copies2067 a h).2.2.2.2.2.2.1
  have c66151 := (publicBatchWrapper86_copies2067 a h).2.2.2.2.2.2.2.1
  have c66152 := (publicBatchWrapper86_copies2067 a h).2.2.2.2.2.2.2.2.1
  have e_1071_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1071 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1071_8
  simp only [← c66150, ← c66151, ← c66152] at e_1071_8
  have hr := e_1071_8
  linear_combination hr

theorem publicBatchWrapper86_f17676 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1071 39) = a (.wire 33 31) * a (.virt 6370) := by
  have c66153 := (publicBatchWrapper86_copies2067 a h).2.2.2.2.2.2.2.2.2.1
  have c66154 := (publicBatchWrapper86_copies2067 a h).2.2.2.2.2.2.2.2.2.2.1
  have c66155 := (publicBatchWrapper86_copies2067 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1071_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1071 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1071_9
  simp only [← c66153, ← c66154, ← c66155] at e_1071_9
  have hr := e_1071_9
  linear_combination hr

theorem publicBatchWrapper86_f17677 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1071 43) = a (.wire 33 31) * a (.virt 6371) := by
  have c66156 := (publicBatchWrapper86_copies2067 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66157 := (publicBatchWrapper86_copies2067 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66158 := (publicBatchWrapper86_copies2067 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1071_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1071 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1071_10
  simp only [← c66156, ← c66157, ← c66158] at e_1071_10
  have hr := e_1071_10
  linear_combination hr

theorem publicBatchWrapper86_f17678 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1071 47) = a (.wire 33 31) * a (.virt 6372) := by
  have c66159 := (publicBatchWrapper86_copies2067 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66160 := (publicBatchWrapper86_copies2067 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66161 := (publicBatchWrapper86_copies2067 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1071_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1071 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1071_11
  simp only [← c66159, ← c66160, ← c66161] at e_1071_11
  have hr := e_1071_11
  linear_combination hr

theorem publicBatchWrapper86_f17679 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1071 51) = a (.wire 33 31) * a (.virt 6373) := by
  have c66162 := (publicBatchWrapper86_copies2067 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66163 := (publicBatchWrapper86_copies2067 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66164 := (publicBatchWrapper86_copies2067 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1071_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1071 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1071_12
  simp only [← c66162, ← c66163, ← c66164] at e_1071_12
  have hr := e_1071_12
  linear_combination hr

theorem publicBatchWrapper86_f17680 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1071 55) = a (.wire 33 31) * a (.virt 6374) := by
  have c66165 := (publicBatchWrapper86_copies2067 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66166 := (publicBatchWrapper86_copies2067 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66167 := (publicBatchWrapper86_copies2067 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1071_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1071 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1071_13
  simp only [← c66165, ← c66166, ← c66167] at e_1071_13
  have hr := e_1071_13
  linear_combination hr

theorem publicBatchWrapper86_f17681 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1071 59) = a (.wire 33 31) * a (.virt 6375) := by
  have c66168 := (publicBatchWrapper86_copies2067 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66169 := (publicBatchWrapper86_copies2067 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66170 := (publicBatchWrapper86_copies2067 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1071_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1071 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1071_14
  simp only [← c66168, ← c66169, ← c66170] at e_1071_14
  have hr := e_1071_14
  linear_combination hr

theorem publicBatchWrapper86_f17682 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1071 63) = a (.wire 33 31) * a (.virt 6376) := by
  have c66171 := (publicBatchWrapper86_copies2067 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66172 := (publicBatchWrapper86_copies2067 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66173 := (publicBatchWrapper86_copies2067 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1071_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1071 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1071_15
  simp only [← c66171, ← c66172, ← c66173] at e_1071_15
  have hr := e_1071_15
  linear_combination hr

theorem publicBatchWrapper86_f17683 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1071 67) = a (.wire 33 31) * a (.virt 6377) := by
  have c66174 := (publicBatchWrapper86_copies2067 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66175 := (publicBatchWrapper86_copies2067 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c66176 := (publicBatchWrapper86_copies2068 a h).1
  have e_1071_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1071 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1071_16
  simp only [← c66174, ← c66175, ← c66176] at e_1071_16
  have hr := e_1071_16
  linear_combination hr

theorem publicBatchWrapper86_f17684 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1071 71) = a (.wire 33 31) * a (.virt 6378) := by
  have c66177 := (publicBatchWrapper86_copies2068 a h).2.1
  have c66178 := (publicBatchWrapper86_copies2068 a h).2.2.1
  have c66179 := (publicBatchWrapper86_copies2068 a h).2.2.2.1
  have e_1071_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1071 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1071_17
  simp only [← c66177, ← c66178, ← c66179] at e_1071_17
  have hr := e_1071_17
  linear_combination hr

theorem publicBatchWrapper86_f17685 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1071 75) = a (.wire 33 31) * a (.virt 6379) := by
  have c66180 := (publicBatchWrapper86_copies2068 a h).2.2.2.2.1
  have c66181 := (publicBatchWrapper86_copies2068 a h).2.2.2.2.2.1
  have c66182 := (publicBatchWrapper86_copies2068 a h).2.2.2.2.2.2.1
  have e_1071_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1071 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1071_18
  simp only [← c66180, ← c66181, ← c66182] at e_1071_18
  have hr := e_1071_18
  linear_combination hr

theorem publicBatchWrapper86_f17686 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1071 79) = a (.wire 33 31) * a (.virt 6380) := by
  have c66183 := (publicBatchWrapper86_copies2068 a h).2.2.2.2.2.2.2.1
  have c66184 := (publicBatchWrapper86_copies2068 a h).2.2.2.2.2.2.2.2.1
  have c66185 := (publicBatchWrapper86_copies2068 a h).2.2.2.2.2.2.2.2.2.1
  have e_1071_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1071 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1071_19
  simp only [← c66183, ← c66184, ← c66185] at e_1071_19
  have hr := e_1071_19
  linear_combination hr

theorem publicBatchWrapper86_f17687 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1072 3) = a (.wire 33 31) * a (.virt 6381) := by
  have c66186 := (publicBatchWrapper86_copies2068 a h).2.2.2.2.2.2.2.2.2.2.1
  have c66187 := (publicBatchWrapper86_copies2068 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c66188 := (publicBatchWrapper86_copies2068 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1072_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1072 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1072_0
  simp only [← c66186, ← c66187, ← c66188] at e_1072_0
  have hr := e_1072_0
  linear_combination hr

theorem publicBatchWrapper86_f17688 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1072 7) = a (.wire 33 31) * a (.virt 6382) := by
  have c66189 := (publicBatchWrapper86_copies2068 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66190 := (publicBatchWrapper86_copies2068 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66191 := (publicBatchWrapper86_copies2068 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1072_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1072 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1072_1
  simp only [← c66189, ← c66190, ← c66191] at e_1072_1
  have hr := e_1072_1
  linear_combination hr

theorem publicBatchWrapper86_f17689 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1072 11) = a (.wire 33 31) * a (.virt 6383) := by
  have c66192 := (publicBatchWrapper86_copies2068 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66193 := (publicBatchWrapper86_copies2068 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66194 := (publicBatchWrapper86_copies2068 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1072_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1072 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1072_2
  simp only [← c66192, ← c66193, ← c66194] at e_1072_2
  have hr := e_1072_2
  linear_combination hr

theorem publicBatchWrapper86_f17690 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1072 15) = a (.wire 33 31) * a (.virt 6384) := by
  have c66195 := (publicBatchWrapper86_copies2068 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66196 := (publicBatchWrapper86_copies2068 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66197 := (publicBatchWrapper86_copies2068 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1072_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1072 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1072_3
  simp only [← c66195, ← c66196, ← c66197] at e_1072_3
  have hr := e_1072_3
  linear_combination hr

theorem publicBatchWrapper86_f17691 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1072 19) = a (.wire 33 31) * a (.virt 6385) := by
  have c66198 := (publicBatchWrapper86_copies2068 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66199 := (publicBatchWrapper86_copies2068 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66200 := (publicBatchWrapper86_copies2068 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1072_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1072 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1072_4
  simp only [← c66198, ← c66199, ← c66200] at e_1072_4
  have hr := e_1072_4
  linear_combination hr

theorem publicBatchWrapper86_f17692 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1072 23) = a (.wire 33 31) * a (.virt 6386) := by
  have c66201 := (publicBatchWrapper86_copies2068 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66202 := (publicBatchWrapper86_copies2068 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66203 := (publicBatchWrapper86_copies2068 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1072_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1072 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1072_5
  simp only [← c66201, ← c66202, ← c66203] at e_1072_5
  have hr := e_1072_5
  linear_combination hr

theorem publicBatchWrapper86_f17693 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1072 27) = a (.wire 33 31) * a (.virt 6387) := by
  have c66204 := (publicBatchWrapper86_copies2068 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66205 := (publicBatchWrapper86_copies2068 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66206 := (publicBatchWrapper86_copies2068 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1072_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1072 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1072_6
  simp only [← c66204, ← c66205, ← c66206] at e_1072_6
  have hr := e_1072_6
  linear_combination hr

theorem publicBatchWrapper86_f17694 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1072 31) = a (.wire 33 31) * a (.virt 6388) := by
  have c66207 := (publicBatchWrapper86_copies2068 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c66208 := (publicBatchWrapper86_copies2069 a h).1
  have c66209 := (publicBatchWrapper86_copies2069 a h).2.1
  have e_1072_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1072 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1072_7
  simp only [← c66207, ← c66208, ← c66209] at e_1072_7
  have hr := e_1072_7
  linear_combination hr

theorem publicBatchWrapper86_f17695 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1072 35) = a (.wire 33 31) * a (.virt 6389) := by
  have c66210 := (publicBatchWrapper86_copies2069 a h).2.2.1
  have c66211 := (publicBatchWrapper86_copies2069 a h).2.2.2.1
  have c66212 := (publicBatchWrapper86_copies2069 a h).2.2.2.2.1
  have e_1072_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1072 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1072_8
  simp only [← c66210, ← c66211, ← c66212] at e_1072_8
  have hr := e_1072_8
  linear_combination hr

theorem publicBatchWrapper86_f17696 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1072 39) = a (.wire 33 31) * a (.virt 6390) := by
  have c66213 := (publicBatchWrapper86_copies2069 a h).2.2.2.2.2.1
  have c66214 := (publicBatchWrapper86_copies2069 a h).2.2.2.2.2.2.1
  have c66215 := (publicBatchWrapper86_copies2069 a h).2.2.2.2.2.2.2.1
  have e_1072_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1072 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1072_9
  simp only [← c66213, ← c66214, ← c66215] at e_1072_9
  have hr := e_1072_9
  linear_combination hr

theorem publicBatchWrapper86_f17697 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1072 43) = a (.wire 33 31) * a (.virt 6391) := by
  have c66216 := (publicBatchWrapper86_copies2069 a h).2.2.2.2.2.2.2.2.1
  have c66217 := (publicBatchWrapper86_copies2069 a h).2.2.2.2.2.2.2.2.2.1
  have c66218 := (publicBatchWrapper86_copies2069 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1072_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1072 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1072_10
  simp only [← c66216, ← c66217, ← c66218] at e_1072_10
  have hr := e_1072_10
  linear_combination hr

theorem publicBatchWrapper86_f17698 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1072 47) = a (.wire 33 31) * a (.virt 6392) := by
  have c66219 := (publicBatchWrapper86_copies2069 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c66220 := (publicBatchWrapper86_copies2069 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66221 := (publicBatchWrapper86_copies2069 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1072_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1072 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1072_11
  simp only [← c66219, ← c66220, ← c66221] at e_1072_11
  have hr := e_1072_11
  linear_combination hr

theorem publicBatchWrapper86_f17699 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1072 51) = a (.wire 33 31) * a (.virt 6393) := by
  have c66222 := (publicBatchWrapper86_copies2069 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66223 := (publicBatchWrapper86_copies2069 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66224 := (publicBatchWrapper86_copies2069 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1072_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1072 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1072_12
  simp only [← c66222, ← c66223, ← c66224] at e_1072_12
  have hr := e_1072_12
  linear_combination hr

theorem publicBatchWrapper86_f17700 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1072 55) = a (.wire 33 31) * a (.virt 6394) := by
  have c66225 := (publicBatchWrapper86_copies2069 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66226 := (publicBatchWrapper86_copies2069 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66227 := (publicBatchWrapper86_copies2069 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1072_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1072 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1072_13
  simp only [← c66225, ← c66226, ← c66227] at e_1072_13
  have hr := e_1072_13
  linear_combination hr

theorem publicBatchWrapper86_f17701 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1072 59) = a (.wire 33 31) * a (.virt 6395) := by
  have c66228 := (publicBatchWrapper86_copies2069 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66229 := (publicBatchWrapper86_copies2069 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66230 := (publicBatchWrapper86_copies2069 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1072_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1072 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1072_14
  simp only [← c66228, ← c66229, ← c66230] at e_1072_14
  have hr := e_1072_14
  linear_combination hr

theorem publicBatchWrapper86_f17702 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1072 63) = a (.wire 33 31) * a (.virt 6396) := by
  have c66231 := (publicBatchWrapper86_copies2069 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66232 := (publicBatchWrapper86_copies2069 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66233 := (publicBatchWrapper86_copies2069 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1072_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1072 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1072_15
  simp only [← c66231, ← c66232, ← c66233] at e_1072_15
  have hr := e_1072_15
  linear_combination hr

theorem publicBatchWrapper86_f17703 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1072 67) = a (.wire 33 31) * a (.virt 6397) := by
  have c66234 := (publicBatchWrapper86_copies2069 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66235 := (publicBatchWrapper86_copies2069 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66236 := (publicBatchWrapper86_copies2069 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1072_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1072 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1072_16
  simp only [← c66234, ← c66235, ← c66236] at e_1072_16
  have hr := e_1072_16
  linear_combination hr

theorem publicBatchWrapper86_f17704 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1072 71) = a (.wire 33 31) * a (.virt 6398) := by
  have c66237 := (publicBatchWrapper86_copies2069 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66238 := (publicBatchWrapper86_copies2069 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66239 := (publicBatchWrapper86_copies2069 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1072_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1072 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1072_17
  simp only [← c66237, ← c66238, ← c66239] at e_1072_17
  have hr := e_1072_17
  linear_combination hr

theorem publicBatchWrapper86_f17705 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1072 75) = a (.wire 33 31) * a (.virt 6399) := by
  have c66240 := (publicBatchWrapper86_copies2070 a h).1
  have c66241 := (publicBatchWrapper86_copies2070 a h).2.1
  have c66242 := (publicBatchWrapper86_copies2070 a h).2.2.1
  have e_1072_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1072 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1072_18
  simp only [← c66240, ← c66241, ← c66242] at e_1072_18
  have hr := e_1072_18
  linear_combination hr

theorem publicBatchWrapper86_f17706 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1072 79) = a (.wire 33 31) * a (.virt 6400) := by
  have c66243 := (publicBatchWrapper86_copies2070 a h).2.2.2.1
  have c66244 := (publicBatchWrapper86_copies2070 a h).2.2.2.2.1
  have c66245 := (publicBatchWrapper86_copies2070 a h).2.2.2.2.2.1
  have e_1072_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1072 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1072_19
  simp only [← c66243, ← c66244, ← c66245] at e_1072_19
  have hr := e_1072_19
  linear_combination hr

theorem publicBatchWrapper86_f17707 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1073 3) = a (.wire 33 31) * a (.virt 6401) := by
  have c66246 := (publicBatchWrapper86_copies2070 a h).2.2.2.2.2.2.1
  have c66247 := (publicBatchWrapper86_copies2070 a h).2.2.2.2.2.2.2.1
  have c66248 := (publicBatchWrapper86_copies2070 a h).2.2.2.2.2.2.2.2.1
  have e_1073_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1073 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1073_0
  simp only [← c66246, ← c66247, ← c66248] at e_1073_0
  have hr := e_1073_0
  linear_combination hr

theorem publicBatchWrapper86_f17708 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1073 7) = a (.wire 33 67) * a (.virt 6570) := by
  have c66249 := (publicBatchWrapper86_copies2070 a h).2.2.2.2.2.2.2.2.2.1
  have c66250 := (publicBatchWrapper86_copies2070 a h).2.2.2.2.2.2.2.2.2.2.1
  have c66251 := (publicBatchWrapper86_copies2070 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1073_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1073 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1073_1
  simp only [← c66249, ← c66250, ← c66251] at e_1073_1
  have hr := e_1073_1
  linear_combination hr

theorem publicBatchWrapper86_f17709 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1073 11) = a (.wire 33 67) * a (.virt 6571) := by
  have c66252 := (publicBatchWrapper86_copies2070 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66253 := (publicBatchWrapper86_copies2070 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66254 := (publicBatchWrapper86_copies2070 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1073_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1073 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1073_2
  simp only [← c66252, ← c66253, ← c66254] at e_1073_2
  have hr := e_1073_2
  linear_combination hr

theorem publicBatchWrapper86_f17710 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1073 15) = a (.wire 33 67) * a (.virt 6572) := by
  have c66255 := (publicBatchWrapper86_copies2070 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66256 := (publicBatchWrapper86_copies2070 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66257 := (publicBatchWrapper86_copies2070 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1073_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1073 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1073_3
  simp only [← c66255, ← c66256, ← c66257] at e_1073_3
  have hr := e_1073_3
  linear_combination hr

theorem publicBatchWrapper86_f17711 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1073 19) = a (.wire 33 67) * a (.virt 6573) := by
  have c66258 := (publicBatchWrapper86_copies2070 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66259 := (publicBatchWrapper86_copies2070 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66260 := (publicBatchWrapper86_copies2070 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1073_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1073 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1073_4
  simp only [← c66258, ← c66259, ← c66260] at e_1073_4
  have hr := e_1073_4
  linear_combination hr

theorem publicBatchWrapper86_f17712 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1073 23) = a (.wire 33 67) * a (.virt 6574) := by
  have c66261 := (publicBatchWrapper86_copies2070 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66262 := (publicBatchWrapper86_copies2070 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66263 := (publicBatchWrapper86_copies2070 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1073_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1073 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1073_5
  simp only [← c66261, ← c66262, ← c66263] at e_1073_5
  have hr := e_1073_5
  linear_combination hr

theorem publicBatchWrapper86_f17713 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1073 27) = a (.wire 33 67) * a (.virt 6575) := by
  have c66264 := (publicBatchWrapper86_copies2070 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66265 := (publicBatchWrapper86_copies2070 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66266 := (publicBatchWrapper86_copies2070 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1073_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1073 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1073_6
  simp only [← c66264, ← c66265, ← c66266] at e_1073_6
  have hr := e_1073_6
  linear_combination hr

theorem publicBatchWrapper86_f17714 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1073 31) = a (.wire 33 67) * a (.virt 6576) := by
  have c66267 := (publicBatchWrapper86_copies2070 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66268 := (publicBatchWrapper86_copies2070 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66269 := (publicBatchWrapper86_copies2070 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1073_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1073 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1073_7
  simp only [← c66267, ← c66268, ← c66269] at e_1073_7
  have hr := e_1073_7
  linear_combination hr

theorem publicBatchWrapper86_f17715 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1073 35) = a (.wire 33 67) * a (.virt 6577) := by
  have c66270 := (publicBatchWrapper86_copies2070 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66271 := (publicBatchWrapper86_copies2070 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c66272 := (publicBatchWrapper86_copies2071 a h).1
  have e_1073_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1073 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1073_8
  simp only [← c66270, ← c66271, ← c66272] at e_1073_8
  have hr := e_1073_8
  linear_combination hr

theorem publicBatchWrapper86_f17716 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1073 39) = a (.wire 33 67) * a (.virt 6578) := by
  have c66273 := (publicBatchWrapper86_copies2071 a h).2.1
  have c66274 := (publicBatchWrapper86_copies2071 a h).2.2.1
  have c66275 := (publicBatchWrapper86_copies2071 a h).2.2.2.1
  have e_1073_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1073 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1073_9
  simp only [← c66273, ← c66274, ← c66275] at e_1073_9
  have hr := e_1073_9
  linear_combination hr

theorem publicBatchWrapper86_f17717 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1073 43) = a (.wire 33 67) * a (.virt 6579) := by
  have c66276 := (publicBatchWrapper86_copies2071 a h).2.2.2.2.1
  have c66277 := (publicBatchWrapper86_copies2071 a h).2.2.2.2.2.1
  have c66278 := (publicBatchWrapper86_copies2071 a h).2.2.2.2.2.2.1
  have e_1073_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1073 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1073_10
  simp only [← c66276, ← c66277, ← c66278] at e_1073_10
  have hr := e_1073_10
  linear_combination hr

theorem publicBatchWrapper86_f17718 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1073 47) = a (.wire 33 67) * a (.virt 6580) := by
  have c66279 := (publicBatchWrapper86_copies2071 a h).2.2.2.2.2.2.2.1
  have c66280 := (publicBatchWrapper86_copies2071 a h).2.2.2.2.2.2.2.2.1
  have c66281 := (publicBatchWrapper86_copies2071 a h).2.2.2.2.2.2.2.2.2.1
  have e_1073_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1073 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1073_11
  simp only [← c66279, ← c66280, ← c66281] at e_1073_11
  have hr := e_1073_11
  linear_combination hr

theorem publicBatchWrapper86_f17719 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1073 51) = a (.wire 33 67) * a (.virt 6581) := by
  have c66282 := (publicBatchWrapper86_copies2071 a h).2.2.2.2.2.2.2.2.2.2.1
  have c66283 := (publicBatchWrapper86_copies2071 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c66284 := (publicBatchWrapper86_copies2071 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1073_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1073 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1073_12
  simp only [← c66282, ← c66283, ← c66284] at e_1073_12
  have hr := e_1073_12
  linear_combination hr

theorem publicBatchWrapper86_f17720 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1073 55) = a (.wire 33 67) * a (.virt 6582) := by
  have c66285 := (publicBatchWrapper86_copies2071 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66286 := (publicBatchWrapper86_copies2071 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66287 := (publicBatchWrapper86_copies2071 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1073_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1073 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1073_13
  simp only [← c66285, ← c66286, ← c66287] at e_1073_13
  have hr := e_1073_13
  linear_combination hr

theorem publicBatchWrapper86_f17721 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1073 59) = a (.wire 33 67) * a (.virt 6583) := by
  have c66288 := (publicBatchWrapper86_copies2071 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66289 := (publicBatchWrapper86_copies2071 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66290 := (publicBatchWrapper86_copies2071 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1073_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1073 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1073_14
  simp only [← c66288, ← c66289, ← c66290] at e_1073_14
  have hr := e_1073_14
  linear_combination hr

theorem publicBatchWrapper86_f17722 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1073 63) = a (.wire 33 67) * a (.virt 6584) := by
  have c66291 := (publicBatchWrapper86_copies2071 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66292 := (publicBatchWrapper86_copies2071 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66293 := (publicBatchWrapper86_copies2071 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1073_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1073 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1073_15
  simp only [← c66291, ← c66292, ← c66293] at e_1073_15
  have hr := e_1073_15
  linear_combination hr

theorem publicBatchWrapper86_f17723 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1073 67) = a (.wire 33 67) * a (.virt 6585) := by
  have c66294 := (publicBatchWrapper86_copies2071 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66295 := (publicBatchWrapper86_copies2071 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66296 := (publicBatchWrapper86_copies2071 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1073_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1073 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1073_16
  simp only [← c66294, ← c66295, ← c66296] at e_1073_16
  have hr := e_1073_16
  linear_combination hr

theorem publicBatchWrapper86_f17724 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1073 71) = a (.wire 33 67) * a (.virt 6586) := by
  have c66297 := (publicBatchWrapper86_copies2071 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66298 := (publicBatchWrapper86_copies2071 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66299 := (publicBatchWrapper86_copies2071 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1073_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1073 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1073_17
  simp only [← c66297, ← c66298, ← c66299] at e_1073_17
  have hr := e_1073_17
  linear_combination hr

theorem publicBatchWrapper86_f17725 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1073 75) = a (.wire 33 67) * a (.virt 6587) := by
  have c66300 := (publicBatchWrapper86_copies2071 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66301 := (publicBatchWrapper86_copies2071 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66302 := (publicBatchWrapper86_copies2071 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1073_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1073 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1073_18
  simp only [← c66300, ← c66301, ← c66302] at e_1073_18
  have hr := e_1073_18
  linear_combination hr

theorem publicBatchWrapper86_f17726 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1073 79) = a (.wire 33 67) * a (.virt 6588) := by
  have c66303 := (publicBatchWrapper86_copies2071 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c66304 := (publicBatchWrapper86_copies2072 a h).1
  have c66305 := (publicBatchWrapper86_copies2072 a h).2.1
  have e_1073_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1073 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1073_19
  simp only [← c66303, ← c66304, ← c66305] at e_1073_19
  have hr := e_1073_19
  linear_combination hr

theorem publicBatchWrapper86_f17727 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1074 3) = a (.wire 33 67) * a (.virt 6589) := by
  have c66306 := (publicBatchWrapper86_copies2072 a h).2.2.1
  have c66307 := (publicBatchWrapper86_copies2072 a h).2.2.2.1
  have c66308 := (publicBatchWrapper86_copies2072 a h).2.2.2.2.1
  have e_1074_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1074 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1074_0
  simp only [← c66306, ← c66307, ← c66308] at e_1074_0
  have hr := e_1074_0
  linear_combination hr

theorem publicBatchWrapper86_f17728 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1074 7) = a (.wire 33 67) * a (.virt 6590) := by
  have c66309 := (publicBatchWrapper86_copies2072 a h).2.2.2.2.2.1
  have c66310 := (publicBatchWrapper86_copies2072 a h).2.2.2.2.2.2.1
  have c66311 := (publicBatchWrapper86_copies2072 a h).2.2.2.2.2.2.2.1
  have e_1074_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1074 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1074_1
  simp only [← c66309, ← c66310, ← c66311] at e_1074_1
  have hr := e_1074_1
  linear_combination hr

theorem publicBatchWrapper86_f17729 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1074 11) = a (.wire 33 67) * a (.virt 6591) := by
  have c66312 := (publicBatchWrapper86_copies2072 a h).2.2.2.2.2.2.2.2.1
  have c66313 := (publicBatchWrapper86_copies2072 a h).2.2.2.2.2.2.2.2.2.1
  have c66314 := (publicBatchWrapper86_copies2072 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1074_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1074 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1074_2
  simp only [← c66312, ← c66313, ← c66314] at e_1074_2
  have hr := e_1074_2
  linear_combination hr

theorem publicBatchWrapper86_f17730 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1074 15) = a (.wire 33 67) * a (.virt 6592) := by
  have c66315 := (publicBatchWrapper86_copies2072 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c66316 := (publicBatchWrapper86_copies2072 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66317 := (publicBatchWrapper86_copies2072 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1074_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1074 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1074_3
  simp only [← c66315, ← c66316, ← c66317] at e_1074_3
  have hr := e_1074_3
  linear_combination hr

theorem publicBatchWrapper86_f17731 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1074 19) = a (.wire 33 67) * a (.virt 6593) := by
  have c66318 := (publicBatchWrapper86_copies2072 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66319 := (publicBatchWrapper86_copies2072 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66320 := (publicBatchWrapper86_copies2072 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1074_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1074 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1074_4
  simp only [← c66318, ← c66319, ← c66320] at e_1074_4
  have hr := e_1074_4
  linear_combination hr

theorem publicBatchWrapper86_f17732 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1074 23) = a (.wire 33 67) * a (.virt 6594) := by
  have c66321 := (publicBatchWrapper86_copies2072 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66322 := (publicBatchWrapper86_copies2072 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66323 := (publicBatchWrapper86_copies2072 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1074_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1074 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1074_5
  simp only [← c66321, ← c66322, ← c66323] at e_1074_5
  have hr := e_1074_5
  linear_combination hr

theorem publicBatchWrapper86_f17733 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1074 27) = a (.wire 33 67) * a (.virt 6595) := by
  have c66324 := (publicBatchWrapper86_copies2072 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66325 := (publicBatchWrapper86_copies2072 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66326 := (publicBatchWrapper86_copies2072 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1074_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1074 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1074_6
  simp only [← c66324, ← c66325, ← c66326] at e_1074_6
  have hr := e_1074_6
  linear_combination hr

theorem publicBatchWrapper86_f17734 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1074 31) = a (.wire 33 67) * a (.virt 6596) := by
  have c66327 := (publicBatchWrapper86_copies2072 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66328 := (publicBatchWrapper86_copies2072 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66329 := (publicBatchWrapper86_copies2072 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1074_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1074 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1074_7
  simp only [← c66327, ← c66328, ← c66329] at e_1074_7
  have hr := e_1074_7
  linear_combination hr

theorem publicBatchWrapper86_f17735 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1074 35) = a (.wire 33 67) * a (.virt 6597) := by
  have c66330 := (publicBatchWrapper86_copies2072 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66331 := (publicBatchWrapper86_copies2072 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66332 := (publicBatchWrapper86_copies2072 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1074_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1074 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1074_8
  simp only [← c66330, ← c66331, ← c66332] at e_1074_8
  have hr := e_1074_8
  linear_combination hr

theorem publicBatchWrapper86_f17736 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1074 39) = a (.wire 33 67) * a (.virt 6598) := by
  have c66333 := (publicBatchWrapper86_copies2072 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66334 := (publicBatchWrapper86_copies2072 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66335 := (publicBatchWrapper86_copies2072 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1074_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1074 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1074_9
  simp only [← c66333, ← c66334, ← c66335] at e_1074_9
  have hr := e_1074_9
  linear_combination hr

theorem publicBatchWrapper86_f17737 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1074 43) = a (.wire 33 67) * a (.virt 6599) := by
  have c66336 := (publicBatchWrapper86_copies2073 a h).1
  have c66337 := (publicBatchWrapper86_copies2073 a h).2.1
  have c66338 := (publicBatchWrapper86_copies2073 a h).2.2.1
  have e_1074_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1074 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1074_10
  simp only [← c66336, ← c66337, ← c66338] at e_1074_10
  have hr := e_1074_10
  linear_combination hr

theorem publicBatchWrapper86_f17738 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1074 47) = a (.wire 33 67) * a (.virt 6600) := by
  have c66339 := (publicBatchWrapper86_copies2073 a h).2.2.2.1
  have c66340 := (publicBatchWrapper86_copies2073 a h).2.2.2.2.1
  have c66341 := (publicBatchWrapper86_copies2073 a h).2.2.2.2.2.1
  have e_1074_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1074 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1074_11
  simp only [← c66339, ← c66340, ← c66341] at e_1074_11
  have hr := e_1074_11
  linear_combination hr

theorem publicBatchWrapper86_f17739 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1074 51) = a (.wire 33 67) * a (.virt 6601) := by
  have c66342 := (publicBatchWrapper86_copies2073 a h).2.2.2.2.2.2.1
  have c66343 := (publicBatchWrapper86_copies2073 a h).2.2.2.2.2.2.2.1
  have c66344 := (publicBatchWrapper86_copies2073 a h).2.2.2.2.2.2.2.2.1
  have e_1074_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1074 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1074_12
  simp only [← c66342, ← c66343, ← c66344] at e_1074_12
  have hr := e_1074_12
  linear_combination hr

theorem publicBatchWrapper86_f17740 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1074 55) = a (.wire 36 23) * a (.virt 6770) := by
  have c66345 := (publicBatchWrapper86_copies2073 a h).2.2.2.2.2.2.2.2.2.1
  have c66346 := (publicBatchWrapper86_copies2073 a h).2.2.2.2.2.2.2.2.2.2.1
  have c66347 := (publicBatchWrapper86_copies2073 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1074_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1074 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1074_13
  simp only [← c66345, ← c66346, ← c66347] at e_1074_13
  have hr := e_1074_13
  linear_combination hr

theorem publicBatchWrapper86_f17741 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1074 59) = a (.wire 36 23) * a (.virt 6771) := by
  have c66348 := (publicBatchWrapper86_copies2073 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66349 := (publicBatchWrapper86_copies2073 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66350 := (publicBatchWrapper86_copies2073 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1074_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1074 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1074_14
  simp only [← c66348, ← c66349, ← c66350] at e_1074_14
  have hr := e_1074_14
  linear_combination hr

theorem publicBatchWrapper86_f17742 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1074 63) = a (.wire 36 23) * a (.virt 6772) := by
  have c66351 := (publicBatchWrapper86_copies2073 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66352 := (publicBatchWrapper86_copies2073 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66353 := (publicBatchWrapper86_copies2073 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1074_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1074 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1074_15
  simp only [← c66351, ← c66352, ← c66353] at e_1074_15
  have hr := e_1074_15
  linear_combination hr

theorem publicBatchWrapper86_f17743 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1074 67) = a (.wire 36 23) * a (.virt 6773) := by
  have c66354 := (publicBatchWrapper86_copies2073 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66355 := (publicBatchWrapper86_copies2073 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66356 := (publicBatchWrapper86_copies2073 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1074_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1074 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1074_16
  simp only [← c66354, ← c66355, ← c66356] at e_1074_16
  have hr := e_1074_16
  linear_combination hr

theorem publicBatchWrapper86_f17744 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1074 71) = a (.wire 36 23) * a (.virt 6774) := by
  have c66357 := (publicBatchWrapper86_copies2073 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66358 := (publicBatchWrapper86_copies2073 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66359 := (publicBatchWrapper86_copies2073 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1074_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1074 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1074_17
  simp only [← c66357, ← c66358, ← c66359] at e_1074_17
  have hr := e_1074_17
  linear_combination hr

theorem publicBatchWrapper86_f17745 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1074 75) = a (.wire 36 23) * a (.virt 6775) := by
  have c66360 := (publicBatchWrapper86_copies2073 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66361 := (publicBatchWrapper86_copies2073 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66362 := (publicBatchWrapper86_copies2073 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1074_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1074 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1074_18
  simp only [← c66360, ← c66361, ← c66362] at e_1074_18
  have hr := e_1074_18
  linear_combination hr

theorem publicBatchWrapper86_f17746 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1074 79) = a (.wire 36 23) * a (.virt 6776) := by
  have c66363 := (publicBatchWrapper86_copies2073 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66364 := (publicBatchWrapper86_copies2073 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66365 := (publicBatchWrapper86_copies2073 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1074_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1074 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1074_19
  simp only [← c66363, ← c66364, ← c66365] at e_1074_19
  have hr := e_1074_19
  linear_combination hr

theorem publicBatchWrapper86_f17747 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1075 3) = a (.wire 36 23) * a (.virt 6777) := by
  have c66366 := (publicBatchWrapper86_copies2073 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66367 := (publicBatchWrapper86_copies2073 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c66368 := (publicBatchWrapper86_copies2074 a h).1
  have e_1075_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1075 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1075_0
  simp only [← c66366, ← c66367, ← c66368] at e_1075_0
  have hr := e_1075_0
  linear_combination hr

theorem publicBatchWrapper86_f17748 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1075 7) = a (.wire 36 23) * a (.virt 6778) := by
  have c66369 := (publicBatchWrapper86_copies2074 a h).2.1
  have c66370 := (publicBatchWrapper86_copies2074 a h).2.2.1
  have c66371 := (publicBatchWrapper86_copies2074 a h).2.2.2.1
  have e_1075_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1075 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1075_1
  simp only [← c66369, ← c66370, ← c66371] at e_1075_1
  have hr := e_1075_1
  linear_combination hr

theorem publicBatchWrapper86_f17749 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1075 11) = a (.wire 36 23) * a (.virt 6779) := by
  have c66372 := (publicBatchWrapper86_copies2074 a h).2.2.2.2.1
  have c66373 := (publicBatchWrapper86_copies2074 a h).2.2.2.2.2.1
  have c66374 := (publicBatchWrapper86_copies2074 a h).2.2.2.2.2.2.1
  have e_1075_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1075 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1075_2
  simp only [← c66372, ← c66373, ← c66374] at e_1075_2
  have hr := e_1075_2
  linear_combination hr

theorem publicBatchWrapper86_f17750 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1075 15) = a (.wire 36 23) * a (.virt 6780) := by
  have c66375 := (publicBatchWrapper86_copies2074 a h).2.2.2.2.2.2.2.1
  have c66376 := (publicBatchWrapper86_copies2074 a h).2.2.2.2.2.2.2.2.1
  have c66377 := (publicBatchWrapper86_copies2074 a h).2.2.2.2.2.2.2.2.2.1
  have e_1075_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1075 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1075_3
  simp only [← c66375, ← c66376, ← c66377] at e_1075_3
  have hr := e_1075_3
  linear_combination hr

theorem publicBatchWrapper86_f17751 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1075 19) = a (.wire 36 23) * a (.virt 6781) := by
  have c66378 := (publicBatchWrapper86_copies2074 a h).2.2.2.2.2.2.2.2.2.2.1
  have c66379 := (publicBatchWrapper86_copies2074 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c66380 := (publicBatchWrapper86_copies2074 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1075_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1075 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1075_4
  simp only [← c66378, ← c66379, ← c66380] at e_1075_4
  have hr := e_1075_4
  linear_combination hr

theorem publicBatchWrapper86_f17752 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1075 23) = a (.wire 36 23) * a (.virt 6782) := by
  have c66381 := (publicBatchWrapper86_copies2074 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66382 := (publicBatchWrapper86_copies2074 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66383 := (publicBatchWrapper86_copies2074 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1075_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1075 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1075_5
  simp only [← c66381, ← c66382, ← c66383] at e_1075_5
  have hr := e_1075_5
  linear_combination hr

theorem publicBatchWrapper86_f17753 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1075 27) = a (.wire 36 23) * a (.virt 6783) := by
  have c66384 := (publicBatchWrapper86_copies2074 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66385 := (publicBatchWrapper86_copies2074 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66386 := (publicBatchWrapper86_copies2074 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1075_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1075 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1075_6
  simp only [← c66384, ← c66385, ← c66386] at e_1075_6
  have hr := e_1075_6
  linear_combination hr

theorem publicBatchWrapper86_f17754 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1075 31) = a (.wire 36 23) * a (.virt 6784) := by
  have c66387 := (publicBatchWrapper86_copies2074 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66388 := (publicBatchWrapper86_copies2074 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66389 := (publicBatchWrapper86_copies2074 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1075_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1075 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1075_7
  simp only [← c66387, ← c66388, ← c66389] at e_1075_7
  have hr := e_1075_7
  linear_combination hr

theorem publicBatchWrapper86_f17755 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1075 35) = a (.wire 36 23) * a (.virt 6785) := by
  have c66390 := (publicBatchWrapper86_copies2074 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66391 := (publicBatchWrapper86_copies2074 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66392 := (publicBatchWrapper86_copies2074 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1075_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1075 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1075_8
  simp only [← c66390, ← c66391, ← c66392] at e_1075_8
  have hr := e_1075_8
  linear_combination hr

theorem publicBatchWrapper86_f17756 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1075 39) = a (.wire 36 23) * a (.virt 6786) := by
  have c66393 := (publicBatchWrapper86_copies2074 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66394 := (publicBatchWrapper86_copies2074 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66395 := (publicBatchWrapper86_copies2074 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1075_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1075 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1075_9
  simp only [← c66393, ← c66394, ← c66395] at e_1075_9
  have hr := e_1075_9
  linear_combination hr

theorem publicBatchWrapper86_f17757 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1075 43) = a (.wire 36 23) * a (.virt 6787) := by
  have c66396 := (publicBatchWrapper86_copies2074 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66397 := (publicBatchWrapper86_copies2074 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66398 := (publicBatchWrapper86_copies2074 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1075_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1075 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1075_10
  simp only [← c66396, ← c66397, ← c66398] at e_1075_10
  have hr := e_1075_10
  linear_combination hr

theorem publicBatchWrapper86_f17758 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1075 47) = a (.wire 36 23) * a (.virt 6788) := by
  have c66399 := (publicBatchWrapper86_copies2074 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c66400 := (publicBatchWrapper86_copies2075 a h).1
  have c66401 := (publicBatchWrapper86_copies2075 a h).2.1
  have e_1075_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1075 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1075_11
  simp only [← c66399, ← c66400, ← c66401] at e_1075_11
  have hr := e_1075_11
  linear_combination hr

theorem publicBatchWrapper86_f17759 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1075 51) = a (.wire 36 23) * a (.virt 6789) := by
  have c66402 := (publicBatchWrapper86_copies2075 a h).2.2.1
  have c66403 := (publicBatchWrapper86_copies2075 a h).2.2.2.1
  have c66404 := (publicBatchWrapper86_copies2075 a h).2.2.2.2.1
  have e_1075_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1075 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1075_12
  simp only [← c66402, ← c66403, ← c66404] at e_1075_12
  have hr := e_1075_12
  linear_combination hr

theorem publicBatchWrapper86_f17760 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1075 55) = a (.wire 36 23) * a (.virt 6790) := by
  have c66405 := (publicBatchWrapper86_copies2075 a h).2.2.2.2.2.1
  have c66406 := (publicBatchWrapper86_copies2075 a h).2.2.2.2.2.2.1
  have c66407 := (publicBatchWrapper86_copies2075 a h).2.2.2.2.2.2.2.1
  have e_1075_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1075 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1075_13
  simp only [← c66405, ← c66406, ← c66407] at e_1075_13
  have hr := e_1075_13
  linear_combination hr

theorem publicBatchWrapper86_f17761 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1075 59) = a (.wire 36 23) * a (.virt 6791) := by
  have c66408 := (publicBatchWrapper86_copies2075 a h).2.2.2.2.2.2.2.2.1
  have c66409 := (publicBatchWrapper86_copies2075 a h).2.2.2.2.2.2.2.2.2.1
  have c66410 := (publicBatchWrapper86_copies2075 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1075_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1075 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1075_14
  simp only [← c66408, ← c66409, ← c66410] at e_1075_14
  have hr := e_1075_14
  linear_combination hr

theorem publicBatchWrapper86_f17762 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1075 63) = a (.wire 36 23) * a (.virt 6792) := by
  have c66411 := (publicBatchWrapper86_copies2075 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c66412 := (publicBatchWrapper86_copies2075 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66413 := (publicBatchWrapper86_copies2075 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1075_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1075 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1075_15
  simp only [← c66411, ← c66412, ← c66413] at e_1075_15
  have hr := e_1075_15
  linear_combination hr

theorem publicBatchWrapper86_f17763 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1075 67) = a (.wire 36 23) * a (.virt 6793) := by
  have c66414 := (publicBatchWrapper86_copies2075 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66415 := (publicBatchWrapper86_copies2075 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66416 := (publicBatchWrapper86_copies2075 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1075_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1075 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1075_16
  simp only [← c66414, ← c66415, ← c66416] at e_1075_16
  have hr := e_1075_16
  linear_combination hr

theorem publicBatchWrapper86_f17764 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1075 71) = a (.wire 36 23) * a (.virt 6794) := by
  have c66417 := (publicBatchWrapper86_copies2075 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66418 := (publicBatchWrapper86_copies2075 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66419 := (publicBatchWrapper86_copies2075 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1075_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1075 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1075_17
  simp only [← c66417, ← c66418, ← c66419] at e_1075_17
  have hr := e_1075_17
  linear_combination hr

theorem publicBatchWrapper86_f17765 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1075 75) = a (.wire 36 23) * a (.virt 6795) := by
  have c66420 := (publicBatchWrapper86_copies2075 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66421 := (publicBatchWrapper86_copies2075 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66422 := (publicBatchWrapper86_copies2075 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1075_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1075 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1075_18
  simp only [← c66420, ← c66421, ← c66422] at e_1075_18
  have hr := e_1075_18
  linear_combination hr

theorem publicBatchWrapper86_f17766 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1075 79) = a (.wire 36 23) * a (.virt 6796) := by
  have c66423 := (publicBatchWrapper86_copies2075 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66424 := (publicBatchWrapper86_copies2075 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66425 := (publicBatchWrapper86_copies2075 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1075_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1075 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1075_19
  simp only [← c66423, ← c66424, ← c66425] at e_1075_19
  have hr := e_1075_19
  linear_combination hr

theorem publicBatchWrapper86_f17767 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1076 3) = a (.wire 36 23) * a (.virt 6797) := by
  have c66426 := (publicBatchWrapper86_copies2075 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66427 := (publicBatchWrapper86_copies2075 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66428 := (publicBatchWrapper86_copies2075 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1076_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1076 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1076_0
  simp only [← c66426, ← c66427, ← c66428] at e_1076_0
  have hr := e_1076_0
  linear_combination hr

theorem publicBatchWrapper86_f17768 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1076 7) = a (.wire 36 23) * a (.virt 6798) := by
  have c66429 := (publicBatchWrapper86_copies2075 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66430 := (publicBatchWrapper86_copies2075 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66431 := (publicBatchWrapper86_copies2075 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1076_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1076 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1076_1
  simp only [← c66429, ← c66430, ← c66431] at e_1076_1
  have hr := e_1076_1
  linear_combination hr

theorem publicBatchWrapper86_f17769 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1076 11) = a (.wire 36 23) * a (.virt 6799) := by
  have c66432 := (publicBatchWrapper86_copies2076 a h).1
  have c66433 := (publicBatchWrapper86_copies2076 a h).2.1
  have c66434 := (publicBatchWrapper86_copies2076 a h).2.2.1
  have e_1076_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1076 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1076_2
  simp only [← c66432, ← c66433, ← c66434] at e_1076_2
  have hr := e_1076_2
  linear_combination hr

theorem publicBatchWrapper86_f17770 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1076 15) = a (.wire 36 23) * a (.virt 6800) := by
  have c66435 := (publicBatchWrapper86_copies2076 a h).2.2.2.1
  have c66436 := (publicBatchWrapper86_copies2076 a h).2.2.2.2.1
  have c66437 := (publicBatchWrapper86_copies2076 a h).2.2.2.2.2.1
  have e_1076_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1076 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1076_3
  simp only [← c66435, ← c66436, ← c66437] at e_1076_3
  have hr := e_1076_3
  linear_combination hr

theorem publicBatchWrapper86_f17771 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1076 19) = a (.wire 36 23) * a (.virt 6801) := by
  have c66438 := (publicBatchWrapper86_copies2076 a h).2.2.2.2.2.2.1
  have c66439 := (publicBatchWrapper86_copies2076 a h).2.2.2.2.2.2.2.1
  have c66440 := (publicBatchWrapper86_copies2076 a h).2.2.2.2.2.2.2.2.1
  have e_1076_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1076 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1076_4
  simp only [← c66438, ← c66439, ← c66440] at e_1076_4
  have hr := e_1076_4
  linear_combination hr

theorem publicBatchWrapper86_f17772 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1076 23) = a (.wire 36 59) * a (.virt 6970) := by
  have c66441 := (publicBatchWrapper86_copies2076 a h).2.2.2.2.2.2.2.2.2.1
  have c66442 := (publicBatchWrapper86_copies2076 a h).2.2.2.2.2.2.2.2.2.2.1
  have c66443 := (publicBatchWrapper86_copies2076 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1076_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1076 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1076_5
  simp only [← c66441, ← c66442, ← c66443] at e_1076_5
  have hr := e_1076_5
  linear_combination hr

theorem publicBatchWrapper86_f17773 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1076 27) = a (.wire 36 59) * a (.virt 6971) := by
  have c66444 := (publicBatchWrapper86_copies2076 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66445 := (publicBatchWrapper86_copies2076 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66446 := (publicBatchWrapper86_copies2076 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1076_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1076 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1076_6
  simp only [← c66444, ← c66445, ← c66446] at e_1076_6
  have hr := e_1076_6
  linear_combination hr

theorem publicBatchWrapper86_f17774 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1076 31) = a (.wire 36 59) * a (.virt 6972) := by
  have c66447 := (publicBatchWrapper86_copies2076 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66448 := (publicBatchWrapper86_copies2076 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66449 := (publicBatchWrapper86_copies2076 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1076_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1076 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1076_7
  simp only [← c66447, ← c66448, ← c66449] at e_1076_7
  have hr := e_1076_7
  linear_combination hr

theorem publicBatchWrapper86_f17775 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1076 35) = a (.wire 36 59) * a (.virt 6973) := by
  have c66450 := (publicBatchWrapper86_copies2076 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66451 := (publicBatchWrapper86_copies2076 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66452 := (publicBatchWrapper86_copies2076 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1076_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1076 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1076_8
  simp only [← c66450, ← c66451, ← c66452] at e_1076_8
  have hr := e_1076_8
  linear_combination hr

theorem publicBatchWrapper86_f17776 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1076 39) = a (.wire 36 59) * a (.virt 6974) := by
  have c66453 := (publicBatchWrapper86_copies2076 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66454 := (publicBatchWrapper86_copies2076 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66455 := (publicBatchWrapper86_copies2076 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1076_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1076 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1076_9
  simp only [← c66453, ← c66454, ← c66455] at e_1076_9
  have hr := e_1076_9
  linear_combination hr

theorem publicBatchWrapper86_f17777 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1076 43) = a (.wire 36 59) * a (.virt 6975) := by
  have c66456 := (publicBatchWrapper86_copies2076 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66457 := (publicBatchWrapper86_copies2076 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66458 := (publicBatchWrapper86_copies2076 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1076_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1076 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1076_10
  simp only [← c66456, ← c66457, ← c66458] at e_1076_10
  have hr := e_1076_10
  linear_combination hr

theorem publicBatchWrapper86_f17778 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1076 47) = a (.wire 36 59) * a (.virt 6976) := by
  have c66459 := (publicBatchWrapper86_copies2076 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66460 := (publicBatchWrapper86_copies2076 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66461 := (publicBatchWrapper86_copies2076 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1076_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1076 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1076_11
  simp only [← c66459, ← c66460, ← c66461] at e_1076_11
  have hr := e_1076_11
  linear_combination hr

theorem publicBatchWrapper86_f17779 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1076 51) = a (.wire 36 59) * a (.virt 6977) := by
  have c66462 := (publicBatchWrapper86_copies2076 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66463 := (publicBatchWrapper86_copies2076 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c66464 := (publicBatchWrapper86_copies2077 a h).1
  have e_1076_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1076 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1076_12
  simp only [← c66462, ← c66463, ← c66464] at e_1076_12
  have hr := e_1076_12
  linear_combination hr

theorem publicBatchWrapper86_f17780 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1076 55) = a (.wire 36 59) * a (.virt 6978) := by
  have c66465 := (publicBatchWrapper86_copies2077 a h).2.1
  have c66466 := (publicBatchWrapper86_copies2077 a h).2.2.1
  have c66467 := (publicBatchWrapper86_copies2077 a h).2.2.2.1
  have e_1076_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1076 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1076_13
  simp only [← c66465, ← c66466, ← c66467] at e_1076_13
  have hr := e_1076_13
  linear_combination hr

theorem publicBatchWrapper86_f17781 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1076 59) = a (.wire 36 59) * a (.virt 6979) := by
  have c66468 := (publicBatchWrapper86_copies2077 a h).2.2.2.2.1
  have c66469 := (publicBatchWrapper86_copies2077 a h).2.2.2.2.2.1
  have c66470 := (publicBatchWrapper86_copies2077 a h).2.2.2.2.2.2.1
  have e_1076_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1076 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1076_14
  simp only [← c66468, ← c66469, ← c66470] at e_1076_14
  have hr := e_1076_14
  linear_combination hr

theorem publicBatchWrapper86_f17782 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1076 63) = a (.wire 36 59) * a (.virt 6980) := by
  have c66471 := (publicBatchWrapper86_copies2077 a h).2.2.2.2.2.2.2.1
  have c66472 := (publicBatchWrapper86_copies2077 a h).2.2.2.2.2.2.2.2.1
  have c66473 := (publicBatchWrapper86_copies2077 a h).2.2.2.2.2.2.2.2.2.1
  have e_1076_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1076 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1076_15
  simp only [← c66471, ← c66472, ← c66473] at e_1076_15
  have hr := e_1076_15
  linear_combination hr

theorem publicBatchWrapper86_f17783 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1076 67) = a (.wire 36 59) * a (.virt 6981) := by
  have c66474 := (publicBatchWrapper86_copies2077 a h).2.2.2.2.2.2.2.2.2.2.1
  have c66475 := (publicBatchWrapper86_copies2077 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c66476 := (publicBatchWrapper86_copies2077 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1076_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1076 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1076_16
  simp only [← c66474, ← c66475, ← c66476] at e_1076_16
  have hr := e_1076_16
  linear_combination hr

theorem publicBatchWrapper86_f17784 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1076 71) = a (.wire 36 59) * a (.virt 6982) := by
  have c66477 := (publicBatchWrapper86_copies2077 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66478 := (publicBatchWrapper86_copies2077 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66479 := (publicBatchWrapper86_copies2077 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1076_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1076 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1076_17
  simp only [← c66477, ← c66478, ← c66479] at e_1076_17
  have hr := e_1076_17
  linear_combination hr

theorem publicBatchWrapper86_f17785 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1076 75) = a (.wire 36 59) * a (.virt 6983) := by
  have c66480 := (publicBatchWrapper86_copies2077 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66481 := (publicBatchWrapper86_copies2077 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66482 := (publicBatchWrapper86_copies2077 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1076_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1076 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1076_18
  simp only [← c66480, ← c66481, ← c66482] at e_1076_18
  have hr := e_1076_18
  linear_combination hr

theorem publicBatchWrapper86_f17786 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1076 79) = a (.wire 36 59) * a (.virt 6984) := by
  have c66483 := (publicBatchWrapper86_copies2077 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66484 := (publicBatchWrapper86_copies2077 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66485 := (publicBatchWrapper86_copies2077 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1076_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1076 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1076_19
  simp only [← c66483, ← c66484, ← c66485] at e_1076_19
  have hr := e_1076_19
  linear_combination hr

theorem publicBatchWrapper86_f17787 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1077 3) = a (.wire 36 59) * a (.virt 6985) := by
  have c66486 := (publicBatchWrapper86_copies2077 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66487 := (publicBatchWrapper86_copies2077 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66488 := (publicBatchWrapper86_copies2077 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1077_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1077 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1077_0
  simp only [← c66486, ← c66487, ← c66488] at e_1077_0
  have hr := e_1077_0
  linear_combination hr

theorem publicBatchWrapper86_f17788 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1077 7) = a (.wire 36 59) * a (.virt 6986) := by
  have c66489 := (publicBatchWrapper86_copies2077 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66490 := (publicBatchWrapper86_copies2077 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66491 := (publicBatchWrapper86_copies2077 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1077_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1077 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1077_1
  simp only [← c66489, ← c66490, ← c66491] at e_1077_1
  have hr := e_1077_1
  linear_combination hr

theorem publicBatchWrapper86_f17789 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1077 11) = a (.wire 36 59) * a (.virt 6987) := by
  have c66492 := (publicBatchWrapper86_copies2077 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66493 := (publicBatchWrapper86_copies2077 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66494 := (publicBatchWrapper86_copies2077 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1077_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1077 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1077_2
  simp only [← c66492, ← c66493, ← c66494] at e_1077_2
  have hr := e_1077_2
  linear_combination hr

theorem publicBatchWrapper86_f17790 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1077 15) = a (.wire 36 59) * a (.virt 6988) := by
  have c66495 := (publicBatchWrapper86_copies2077 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c66496 := (publicBatchWrapper86_copies2078 a h).1
  have c66497 := (publicBatchWrapper86_copies2078 a h).2.1
  have e_1077_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1077 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1077_3
  simp only [← c66495, ← c66496, ← c66497] at e_1077_3
  have hr := e_1077_3
  linear_combination hr

theorem publicBatchWrapper86_f17791 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1077 19) = a (.wire 36 59) * a (.virt 6989) := by
  have c66498 := (publicBatchWrapper86_copies2078 a h).2.2.1
  have c66499 := (publicBatchWrapper86_copies2078 a h).2.2.2.1
  have c66500 := (publicBatchWrapper86_copies2078 a h).2.2.2.2.1
  have e_1077_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1077 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1077_4
  simp only [← c66498, ← c66499, ← c66500] at e_1077_4
  have hr := e_1077_4
  linear_combination hr

theorem publicBatchWrapper86_f17792 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1077 23) = a (.wire 36 59) * a (.virt 6990) := by
  have c66501 := (publicBatchWrapper86_copies2078 a h).2.2.2.2.2.1
  have c66502 := (publicBatchWrapper86_copies2078 a h).2.2.2.2.2.2.1
  have c66503 := (publicBatchWrapper86_copies2078 a h).2.2.2.2.2.2.2.1
  have e_1077_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1077 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1077_5
  simp only [← c66501, ← c66502, ← c66503] at e_1077_5
  have hr := e_1077_5
  linear_combination hr

theorem publicBatchWrapper86_f17793 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1077 27) = a (.wire 36 59) * a (.virt 6991) := by
  have c66504 := (publicBatchWrapper86_copies2078 a h).2.2.2.2.2.2.2.2.1
  have c66505 := (publicBatchWrapper86_copies2078 a h).2.2.2.2.2.2.2.2.2.1
  have c66506 := (publicBatchWrapper86_copies2078 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1077_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1077 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1077_6
  simp only [← c66504, ← c66505, ← c66506] at e_1077_6
  have hr := e_1077_6
  linear_combination hr

theorem publicBatchWrapper86_f17794 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1077 31) = a (.wire 36 59) * a (.virt 6992) := by
  have c66507 := (publicBatchWrapper86_copies2078 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c66508 := (publicBatchWrapper86_copies2078 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66509 := (publicBatchWrapper86_copies2078 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1077_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1077 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1077_7
  simp only [← c66507, ← c66508, ← c66509] at e_1077_7
  have hr := e_1077_7
  linear_combination hr

theorem publicBatchWrapper86_f17795 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1077 35) = a (.wire 36 59) * a (.virt 6993) := by
  have c66510 := (publicBatchWrapper86_copies2078 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66511 := (publicBatchWrapper86_copies2078 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66512 := (publicBatchWrapper86_copies2078 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1077_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1077 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1077_8
  simp only [← c66510, ← c66511, ← c66512] at e_1077_8
  have hr := e_1077_8
  linear_combination hr

theorem publicBatchWrapper86_f17796 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1077 39) = a (.wire 36 59) * a (.virt 6994) := by
  have c66513 := (publicBatchWrapper86_copies2078 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66514 := (publicBatchWrapper86_copies2078 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66515 := (publicBatchWrapper86_copies2078 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1077_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1077 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1077_9
  simp only [← c66513, ← c66514, ← c66515] at e_1077_9
  have hr := e_1077_9
  linear_combination hr

theorem publicBatchWrapper86_f17797 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1077 43) = a (.wire 36 59) * a (.virt 6995) := by
  have c66516 := (publicBatchWrapper86_copies2078 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66517 := (publicBatchWrapper86_copies2078 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66518 := (publicBatchWrapper86_copies2078 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1077_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1077 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1077_10
  simp only [← c66516, ← c66517, ← c66518] at e_1077_10
  have hr := e_1077_10
  linear_combination hr

theorem publicBatchWrapper86_f17798 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1077 47) = a (.wire 36 59) * a (.virt 6996) := by
  have c66519 := (publicBatchWrapper86_copies2078 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66520 := (publicBatchWrapper86_copies2078 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66521 := (publicBatchWrapper86_copies2078 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1077_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1077 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1077_11
  simp only [← c66519, ← c66520, ← c66521] at e_1077_11
  have hr := e_1077_11
  linear_combination hr

theorem publicBatchWrapper86_f17799 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1077 51) = a (.wire 36 59) * a (.virt 6997) := by
  have c66522 := (publicBatchWrapper86_copies2078 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66523 := (publicBatchWrapper86_copies2078 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66524 := (publicBatchWrapper86_copies2078 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1077_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1077 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1077_12
  simp only [← c66522, ← c66523, ← c66524] at e_1077_12
  have hr := e_1077_12
  linear_combination hr

theorem publicBatchWrapper86_f17800 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1077 55) = a (.wire 36 59) * a (.virt 6998) := by
  have c66525 := (publicBatchWrapper86_copies2078 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66526 := (publicBatchWrapper86_copies2078 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66527 := (publicBatchWrapper86_copies2078 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1077_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1077 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1077_13
  simp only [← c66525, ← c66526, ← c66527] at e_1077_13
  have hr := e_1077_13
  linear_combination hr

theorem publicBatchWrapper86_f17801 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1077 59) = a (.wire 36 59) * a (.virt 6999) := by
  have c66528 := (publicBatchWrapper86_copies2079 a h).1
  have c66529 := (publicBatchWrapper86_copies2079 a h).2.1
  have c66530 := (publicBatchWrapper86_copies2079 a h).2.2.1
  have e_1077_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1077 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1077_14
  simp only [← c66528, ← c66529, ← c66530] at e_1077_14
  have hr := e_1077_14
  linear_combination hr

theorem publicBatchWrapper86_f17802 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1077 63) = a (.wire 36 59) * a (.virt 7000) := by
  have c66531 := (publicBatchWrapper86_copies2079 a h).2.2.2.1
  have c66532 := (publicBatchWrapper86_copies2079 a h).2.2.2.2.1
  have c66533 := (publicBatchWrapper86_copies2079 a h).2.2.2.2.2.1
  have e_1077_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1077 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1077_15
  simp only [← c66531, ← c66532, ← c66533] at e_1077_15
  have hr := e_1077_15
  linear_combination hr

theorem publicBatchWrapper86_f17803 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1077 67) = a (.wire 36 59) * a (.virt 7001) := by
  have c66534 := (publicBatchWrapper86_copies2079 a h).2.2.2.2.2.2.1
  have c66535 := (publicBatchWrapper86_copies2079 a h).2.2.2.2.2.2.2.1
  have c66536 := (publicBatchWrapper86_copies2079 a h).2.2.2.2.2.2.2.2.1
  have e_1077_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1077 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1077_16
  simp only [← c66534, ← c66535, ← c66536] at e_1077_16
  have hr := e_1077_16
  linear_combination hr

theorem publicBatchWrapper86_f17804 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1077 71) = a (.wire 38 15) * a (.virt 7170) := by
  have c66537 := (publicBatchWrapper86_copies2079 a h).2.2.2.2.2.2.2.2.2.1
  have c66538 := (publicBatchWrapper86_copies2079 a h).2.2.2.2.2.2.2.2.2.2.1
  have c66539 := (publicBatchWrapper86_copies2079 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1077_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1077 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1077_17
  simp only [← c66537, ← c66538, ← c66539] at e_1077_17
  have hr := e_1077_17
  linear_combination hr

theorem publicBatchWrapper86_f17805 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1077 75) = a (.wire 38 15) * a (.virt 7171) := by
  have c66540 := (publicBatchWrapper86_copies2079 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66541 := (publicBatchWrapper86_copies2079 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66542 := (publicBatchWrapper86_copies2079 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1077_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1077 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1077_18
  simp only [← c66540, ← c66541, ← c66542] at e_1077_18
  have hr := e_1077_18
  linear_combination hr

theorem publicBatchWrapper86_f17806 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1077 79) = a (.wire 38 15) * a (.virt 7172) := by
  have c66543 := (publicBatchWrapper86_copies2079 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66544 := (publicBatchWrapper86_copies2079 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66545 := (publicBatchWrapper86_copies2079 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1077_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1077 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1077_19
  simp only [← c66543, ← c66544, ← c66545] at e_1077_19
  have hr := e_1077_19
  linear_combination hr

theorem publicBatchWrapper86_f17807 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1078 3) = a (.wire 38 15) * a (.virt 7173) := by
  have c66546 := (publicBatchWrapper86_copies2079 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66547 := (publicBatchWrapper86_copies2079 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66548 := (publicBatchWrapper86_copies2079 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1078_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1078 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1078_0
  simp only [← c66546, ← c66547, ← c66548] at e_1078_0
  have hr := e_1078_0
  linear_combination hr

theorem publicBatchWrapper86_f17808 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1078 7) = a (.wire 38 15) * a (.virt 7174) := by
  have c66549 := (publicBatchWrapper86_copies2079 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66550 := (publicBatchWrapper86_copies2079 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66551 := (publicBatchWrapper86_copies2079 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1078_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1078 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1078_1
  simp only [← c66549, ← c66550, ← c66551] at e_1078_1
  have hr := e_1078_1
  linear_combination hr

theorem publicBatchWrapper86_f17809 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1078 11) = a (.wire 38 15) * a (.virt 7175) := by
  have c66552 := (publicBatchWrapper86_copies2079 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66553 := (publicBatchWrapper86_copies2079 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66554 := (publicBatchWrapper86_copies2079 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1078_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1078 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1078_2
  simp only [← c66552, ← c66553, ← c66554] at e_1078_2
  have hr := e_1078_2
  linear_combination hr

theorem publicBatchWrapper86_f17810 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1078 15) = a (.wire 38 15) * a (.virt 7176) := by
  have c66555 := (publicBatchWrapper86_copies2079 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66556 := (publicBatchWrapper86_copies2079 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66557 := (publicBatchWrapper86_copies2079 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1078_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1078 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1078_3
  simp only [← c66555, ← c66556, ← c66557] at e_1078_3
  have hr := e_1078_3
  linear_combination hr

theorem publicBatchWrapper86_f17811 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1078 19) = a (.wire 38 15) * a (.virt 7177) := by
  have c66558 := (publicBatchWrapper86_copies2079 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66559 := (publicBatchWrapper86_copies2079 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c66560 := (publicBatchWrapper86_copies2080 a h).1
  have e_1078_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1078 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1078_4
  simp only [← c66558, ← c66559, ← c66560] at e_1078_4
  have hr := e_1078_4
  linear_combination hr

theorem publicBatchWrapper86_f17812 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1078 23) = a (.wire 38 15) * a (.virt 7178) := by
  have c66561 := (publicBatchWrapper86_copies2080 a h).2.1
  have c66562 := (publicBatchWrapper86_copies2080 a h).2.2.1
  have c66563 := (publicBatchWrapper86_copies2080 a h).2.2.2.1
  have e_1078_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1078 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1078_5
  simp only [← c66561, ← c66562, ← c66563] at e_1078_5
  have hr := e_1078_5
  linear_combination hr

theorem publicBatchWrapper86_f17813 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1078 27) = a (.wire 38 15) * a (.virt 7179) := by
  have c66564 := (publicBatchWrapper86_copies2080 a h).2.2.2.2.1
  have c66565 := (publicBatchWrapper86_copies2080 a h).2.2.2.2.2.1
  have c66566 := (publicBatchWrapper86_copies2080 a h).2.2.2.2.2.2.1
  have e_1078_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1078 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1078_6
  simp only [← c66564, ← c66565, ← c66566] at e_1078_6
  have hr := e_1078_6
  linear_combination hr

theorem publicBatchWrapper86_f17814 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1078 31) = a (.wire 38 15) * a (.virt 7180) := by
  have c66567 := (publicBatchWrapper86_copies2080 a h).2.2.2.2.2.2.2.1
  have c66568 := (publicBatchWrapper86_copies2080 a h).2.2.2.2.2.2.2.2.1
  have c66569 := (publicBatchWrapper86_copies2080 a h).2.2.2.2.2.2.2.2.2.1
  have e_1078_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1078 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1078_7
  simp only [← c66567, ← c66568, ← c66569] at e_1078_7
  have hr := e_1078_7
  linear_combination hr

theorem publicBatchWrapper86_f17815 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1078 35) = a (.wire 38 15) * a (.virt 7181) := by
  have c66570 := (publicBatchWrapper86_copies2080 a h).2.2.2.2.2.2.2.2.2.2.1
  have c66571 := (publicBatchWrapper86_copies2080 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c66572 := (publicBatchWrapper86_copies2080 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1078_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1078 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1078_8
  simp only [← c66570, ← c66571, ← c66572] at e_1078_8
  have hr := e_1078_8
  linear_combination hr

theorem publicBatchWrapper86_f17816 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1078 39) = a (.wire 38 15) * a (.virt 7182) := by
  have c66573 := (publicBatchWrapper86_copies2080 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66574 := (publicBatchWrapper86_copies2080 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66575 := (publicBatchWrapper86_copies2080 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1078_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1078 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1078_9
  simp only [← c66573, ← c66574, ← c66575] at e_1078_9
  have hr := e_1078_9
  linear_combination hr

theorem publicBatchWrapper86_f17817 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1078 43) = a (.wire 38 15) * a (.virt 7183) := by
  have c66576 := (publicBatchWrapper86_copies2080 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66577 := (publicBatchWrapper86_copies2080 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66578 := (publicBatchWrapper86_copies2080 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1078_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1078 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1078_10
  simp only [← c66576, ← c66577, ← c66578] at e_1078_10
  have hr := e_1078_10
  linear_combination hr

theorem publicBatchWrapper86_f17818 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1078 47) = a (.wire 38 15) * a (.virt 7184) := by
  have c66579 := (publicBatchWrapper86_copies2080 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66580 := (publicBatchWrapper86_copies2080 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66581 := (publicBatchWrapper86_copies2080 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1078_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1078 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1078_11
  simp only [← c66579, ← c66580, ← c66581] at e_1078_11
  have hr := e_1078_11
  linear_combination hr

theorem publicBatchWrapper86_f17819 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1078 51) = a (.wire 38 15) * a (.virt 7185) := by
  have c66582 := (publicBatchWrapper86_copies2080 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66583 := (publicBatchWrapper86_copies2080 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66584 := (publicBatchWrapper86_copies2080 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1078_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1078 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1078_12
  simp only [← c66582, ← c66583, ← c66584] at e_1078_12
  have hr := e_1078_12
  linear_combination hr

theorem publicBatchWrapper86_f17820 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1078 55) = a (.wire 38 15) * a (.virt 7186) := by
  have c66585 := (publicBatchWrapper86_copies2080 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66586 := (publicBatchWrapper86_copies2080 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66587 := (publicBatchWrapper86_copies2080 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1078_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1078 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1078_13
  simp only [← c66585, ← c66586, ← c66587] at e_1078_13
  have hr := e_1078_13
  linear_combination hr

theorem publicBatchWrapper86_f17821 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1078 59) = a (.wire 38 15) * a (.virt 7187) := by
  have c66588 := (publicBatchWrapper86_copies2080 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66589 := (publicBatchWrapper86_copies2080 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c66590 := (publicBatchWrapper86_copies2080 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1078_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1078 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1078_14
  simp only [← c66588, ← c66589, ← c66590] at e_1078_14
  have hr := e_1078_14
  linear_combination hr

theorem publicBatchWrapper86_f17822 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1078 63) = a (.wire 38 15) * a (.virt 7188) := by
  have c66591 := (publicBatchWrapper86_copies2080 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c66592 := (publicBatchWrapper86_copies2081 a h).1
  have c66593 := (publicBatchWrapper86_copies2081 a h).2.1
  have e_1078_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1078 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1078_15
  simp only [← c66591, ← c66592, ← c66593] at e_1078_15
  have hr := e_1078_15
  linear_combination hr

theorem publicBatchWrapper86_f17823 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1078 67) = a (.wire 38 15) * a (.virt 7189) := by
  have c66594 := (publicBatchWrapper86_copies2081 a h).2.2.1
  have c66595 := (publicBatchWrapper86_copies2081 a h).2.2.2.1
  have c66596 := (publicBatchWrapper86_copies2081 a h).2.2.2.2.1
  have e_1078_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1078 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1078_16
  simp only [← c66594, ← c66595, ← c66596] at e_1078_16
  have hr := e_1078_16
  linear_combination hr

theorem publicBatchWrapper86_f17824 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1078 71) = a (.wire 38 15) * a (.virt 7190) := by
  have c66597 := (publicBatchWrapper86_copies2081 a h).2.2.2.2.2.1
  have c66598 := (publicBatchWrapper86_copies2081 a h).2.2.2.2.2.2.1
  have c66599 := (publicBatchWrapper86_copies2081 a h).2.2.2.2.2.2.2.1
  have e_1078_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1078 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1078_17
  simp only [← c66597, ← c66598, ← c66599] at e_1078_17
  have hr := e_1078_17
  linear_combination hr

theorem publicBatchWrapper86_f17825 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1078 75) = a (.wire 38 15) * a (.virt 7191) := by
  have c66600 := (publicBatchWrapper86_copies2081 a h).2.2.2.2.2.2.2.2.1
  have c66601 := (publicBatchWrapper86_copies2081 a h).2.2.2.2.2.2.2.2.2.1
  have c66602 := (publicBatchWrapper86_copies2081 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1078_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1078 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1078_18
  simp only [← c66600, ← c66601, ← c66602] at e_1078_18
  have hr := e_1078_18
  linear_combination hr

end Plonky2Spec.Generated
