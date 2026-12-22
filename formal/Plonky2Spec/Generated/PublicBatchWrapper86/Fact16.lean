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

theorem publicBatchWrapper86_f14826 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 928 79) = a (.wire 76 59) * a (.virt 14872) := by
  have c57603 := (publicBatchWrapper86_copies1800 a h).2.2.2.1
  have c57604 := (publicBatchWrapper86_copies1800 a h).2.2.2.2.1
  have c57605 := (publicBatchWrapper86_copies1800 a h).2.2.2.2.2.1
  have e_928_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row928 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_928_19
  simp only [← c57603, ← c57604, ← c57605] at e_928_19
  have hr := e_928_19
  linear_combination hr

theorem publicBatchWrapper86_f14827 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 929 3) = a (.wire 76 59) * a (.virt 14873) := by
  have c57606 := (publicBatchWrapper86_copies1800 a h).2.2.2.2.2.2.1
  have c57607 := (publicBatchWrapper86_copies1800 a h).2.2.2.2.2.2.2.1
  have c57608 := (publicBatchWrapper86_copies1800 a h).2.2.2.2.2.2.2.2.1
  have e_929_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row929 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_929_0
  simp only [← c57606, ← c57607, ← c57608] at e_929_0
  have hr := e_929_0
  linear_combination hr

theorem publicBatchWrapper86_f14828 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 929 7) = a (.wire 76 59) * a (.virt 14874) := by
  have c57609 := (publicBatchWrapper86_copies1800 a h).2.2.2.2.2.2.2.2.2.1
  have c57610 := (publicBatchWrapper86_copies1800 a h).2.2.2.2.2.2.2.2.2.2.1
  have c57611 := (publicBatchWrapper86_copies1800 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_929_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row929 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_929_1
  simp only [← c57609, ← c57610, ← c57611] at e_929_1
  have hr := e_929_1
  linear_combination hr

theorem publicBatchWrapper86_f14829 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 929 11) = a (.wire 76 59) * a (.virt 14875) := by
  have c57612 := (publicBatchWrapper86_copies1800 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57613 := (publicBatchWrapper86_copies1800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57614 := (publicBatchWrapper86_copies1800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_929_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row929 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_929_2
  simp only [← c57612, ← c57613, ← c57614] at e_929_2
  have hr := e_929_2
  linear_combination hr

theorem publicBatchWrapper86_f14830 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 929 15) = a (.wire 76 59) * a (.virt 14876) := by
  have c57615 := (publicBatchWrapper86_copies1800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57616 := (publicBatchWrapper86_copies1800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57617 := (publicBatchWrapper86_copies1800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_929_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row929 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_929_3
  simp only [← c57615, ← c57616, ← c57617] at e_929_3
  have hr := e_929_3
  linear_combination hr

theorem publicBatchWrapper86_f14831 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 929 19) = a (.wire 76 59) * a (.virt 14877) := by
  have c57618 := (publicBatchWrapper86_copies1800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57619 := (publicBatchWrapper86_copies1800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57620 := (publicBatchWrapper86_copies1800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_929_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row929 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_929_4
  simp only [← c57618, ← c57619, ← c57620] at e_929_4
  have hr := e_929_4
  linear_combination hr

theorem publicBatchWrapper86_f14832 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 929 23) = a (.wire 76 59) * a (.virt 14878) := by
  have c57621 := (publicBatchWrapper86_copies1800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57622 := (publicBatchWrapper86_copies1800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57623 := (publicBatchWrapper86_copies1800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_929_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row929 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_929_5
  simp only [← c57621, ← c57622, ← c57623] at e_929_5
  have hr := e_929_5
  linear_combination hr

theorem publicBatchWrapper86_f14833 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 929 27) = a (.wire 76 59) * a (.virt 14879) := by
  have c57624 := (publicBatchWrapper86_copies1800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57625 := (publicBatchWrapper86_copies1800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57626 := (publicBatchWrapper86_copies1800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_929_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row929 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_929_6
  simp only [← c57624, ← c57625, ← c57626] at e_929_6
  have hr := e_929_6
  linear_combination hr

theorem publicBatchWrapper86_f14834 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 929 31) = a (.wire 76 59) * a (.virt 14880) := by
  have c57627 := (publicBatchWrapper86_copies1800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57628 := (publicBatchWrapper86_copies1800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57629 := (publicBatchWrapper86_copies1800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_929_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row929 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_929_7
  simp only [← c57627, ← c57628, ← c57629] at e_929_7
  have hr := e_929_7
  linear_combination hr

theorem publicBatchWrapper86_f14835 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 929 35) = a (.wire 76 59) * a (.virt 14881) := by
  have c57630 := (publicBatchWrapper86_copies1800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57631 := (publicBatchWrapper86_copies1800 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c57632 := (publicBatchWrapper86_copies1801 a h).1
  have e_929_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row929 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_929_8
  simp only [← c57630, ← c57631, ← c57632] at e_929_8
  have hr := e_929_8
  linear_combination hr

theorem publicBatchWrapper86_f14836 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 929 39) = a (.wire 76 59) * a (.virt 14882) := by
  have c57633 := (publicBatchWrapper86_copies1801 a h).2.1
  have c57634 := (publicBatchWrapper86_copies1801 a h).2.2.1
  have c57635 := (publicBatchWrapper86_copies1801 a h).2.2.2.1
  have e_929_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row929 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_929_9
  simp only [← c57633, ← c57634, ← c57635] at e_929_9
  have hr := e_929_9
  linear_combination hr

theorem publicBatchWrapper86_f14837 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 929 43) = a (.wire 76 59) * a (.virt 14883) := by
  have c57636 := (publicBatchWrapper86_copies1801 a h).2.2.2.2.1
  have c57637 := (publicBatchWrapper86_copies1801 a h).2.2.2.2.2.1
  have c57638 := (publicBatchWrapper86_copies1801 a h).2.2.2.2.2.2.1
  have e_929_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row929 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_929_10
  simp only [← c57636, ← c57637, ← c57638] at e_929_10
  have hr := e_929_10
  linear_combination hr

theorem publicBatchWrapper86_f14838 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 929 47) = a (.wire 76 59) * a (.virt 14884) := by
  have c57639 := (publicBatchWrapper86_copies1801 a h).2.2.2.2.2.2.2.1
  have c57640 := (publicBatchWrapper86_copies1801 a h).2.2.2.2.2.2.2.2.1
  have c57641 := (publicBatchWrapper86_copies1801 a h).2.2.2.2.2.2.2.2.2.1
  have e_929_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row929 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_929_11
  simp only [← c57639, ← c57640, ← c57641] at e_929_11
  have hr := e_929_11
  linear_combination hr

theorem publicBatchWrapper86_f14839 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 929 51) = a (.wire 76 59) * a (.virt 14885) := by
  have c57642 := (publicBatchWrapper86_copies1801 a h).2.2.2.2.2.2.2.2.2.2.1
  have c57643 := (publicBatchWrapper86_copies1801 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c57644 := (publicBatchWrapper86_copies1801 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_929_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row929 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_929_12
  simp only [← c57642, ← c57643, ← c57644] at e_929_12
  have hr := e_929_12
  linear_combination hr

theorem publicBatchWrapper86_f14840 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 929 55) = a (.wire 76 59) * a (.virt 14886) := by
  have c57645 := (publicBatchWrapper86_copies1801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57646 := (publicBatchWrapper86_copies1801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57647 := (publicBatchWrapper86_copies1801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_929_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row929 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_929_13
  simp only [← c57645, ← c57646, ← c57647] at e_929_13
  have hr := e_929_13
  linear_combination hr

theorem publicBatchWrapper86_f14841 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 929 59) = a (.wire 76 59) * a (.virt 14887) := by
  have c57648 := (publicBatchWrapper86_copies1801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57649 := (publicBatchWrapper86_copies1801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57650 := (publicBatchWrapper86_copies1801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_929_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row929 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_929_14
  simp only [← c57648, ← c57649, ← c57650] at e_929_14
  have hr := e_929_14
  linear_combination hr

theorem publicBatchWrapper86_f14842 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 929 63) = a (.wire 76 59) * a (.virt 14888) := by
  have c57651 := (publicBatchWrapper86_copies1801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57652 := (publicBatchWrapper86_copies1801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57653 := (publicBatchWrapper86_copies1801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_929_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row929 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_929_15
  simp only [← c57651, ← c57652, ← c57653] at e_929_15
  have hr := e_929_15
  linear_combination hr

theorem publicBatchWrapper86_f14843 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 929 67) = a (.wire 76 59) * a (.virt 14889) := by
  have c57654 := (publicBatchWrapper86_copies1801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57655 := (publicBatchWrapper86_copies1801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57656 := (publicBatchWrapper86_copies1801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_929_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row929 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_929_16
  simp only [← c57654, ← c57655, ← c57656] at e_929_16
  have hr := e_929_16
  linear_combination hr

theorem publicBatchWrapper86_f14844 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 929 71) = a (.wire 76 59) * a (.virt 14890) := by
  have c57657 := (publicBatchWrapper86_copies1801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57658 := (publicBatchWrapper86_copies1801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57659 := (publicBatchWrapper86_copies1801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_929_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row929 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_929_17
  simp only [← c57657, ← c57658, ← c57659] at e_929_17
  have hr := e_929_17
  linear_combination hr

theorem publicBatchWrapper86_f14845 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 929 75) = a (.wire 76 59) * a (.virt 14891) := by
  have c57660 := (publicBatchWrapper86_copies1801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57661 := (publicBatchWrapper86_copies1801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57662 := (publicBatchWrapper86_copies1801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_929_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row929 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_929_18
  simp only [← c57660, ← c57661, ← c57662] at e_929_18
  have hr := e_929_18
  linear_combination hr

theorem publicBatchWrapper86_f14846 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 929 79) = a (.wire 76 59) * a (.virt 14892) := by
  have c57663 := (publicBatchWrapper86_copies1801 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c57664 := (publicBatchWrapper86_copies1802 a h).1
  have c57665 := (publicBatchWrapper86_copies1802 a h).2.1
  have e_929_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row929 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_929_19
  simp only [← c57663, ← c57664, ← c57665] at e_929_19
  have hr := e_929_19
  linear_combination hr

theorem publicBatchWrapper86_f14847 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 930 3) = a (.wire 76 59) * a (.virt 14893) := by
  have c57666 := (publicBatchWrapper86_copies1802 a h).2.2.1
  have c57667 := (publicBatchWrapper86_copies1802 a h).2.2.2.1
  have c57668 := (publicBatchWrapper86_copies1802 a h).2.2.2.2.1
  have e_930_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row930 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_930_0
  simp only [← c57666, ← c57667, ← c57668] at e_930_0
  have hr := e_930_0
  linear_combination hr

theorem publicBatchWrapper86_f14848 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 930 7) = a (.wire 76 59) * a (.virt 14894) := by
  have c57669 := (publicBatchWrapper86_copies1802 a h).2.2.2.2.2.1
  have c57670 := (publicBatchWrapper86_copies1802 a h).2.2.2.2.2.2.1
  have c57671 := (publicBatchWrapper86_copies1802 a h).2.2.2.2.2.2.2.1
  have e_930_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row930 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_930_1
  simp only [← c57669, ← c57670, ← c57671] at e_930_1
  have hr := e_930_1
  linear_combination hr

theorem publicBatchWrapper86_f14849 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 930 11) = a (.wire 76 59) * a (.virt 14895) := by
  have c57672 := (publicBatchWrapper86_copies1802 a h).2.2.2.2.2.2.2.2.1
  have c57673 := (publicBatchWrapper86_copies1802 a h).2.2.2.2.2.2.2.2.2.1
  have c57674 := (publicBatchWrapper86_copies1802 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_930_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row930 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_930_2
  simp only [← c57672, ← c57673, ← c57674] at e_930_2
  have hr := e_930_2
  linear_combination hr

theorem publicBatchWrapper86_f14850 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 930 15) = a (.wire 76 59) * a (.virt 14896) := by
  have c57675 := (publicBatchWrapper86_copies1802 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c57676 := (publicBatchWrapper86_copies1802 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57677 := (publicBatchWrapper86_copies1802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_930_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row930 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_930_3
  simp only [← c57675, ← c57676, ← c57677] at e_930_3
  have hr := e_930_3
  linear_combination hr

theorem publicBatchWrapper86_f14851 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 930 19) = a (.wire 76 59) * a (.virt 14897) := by
  have c57678 := (publicBatchWrapper86_copies1802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57679 := (publicBatchWrapper86_copies1802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57680 := (publicBatchWrapper86_copies1802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_930_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row930 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_930_4
  simp only [← c57678, ← c57679, ← c57680] at e_930_4
  have hr := e_930_4
  linear_combination hr

theorem publicBatchWrapper86_f14852 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 930 23) = a (.wire 76 59) * a (.virt 14898) := by
  have c57681 := (publicBatchWrapper86_copies1802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57682 := (publicBatchWrapper86_copies1802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57683 := (publicBatchWrapper86_copies1802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_930_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row930 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_930_5
  simp only [← c57681, ← c57682, ← c57683] at e_930_5
  have hr := e_930_5
  linear_combination hr

theorem publicBatchWrapper86_f14853 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 930 27) = a (.wire 76 59) * a (.virt 14899) := by
  have c57684 := (publicBatchWrapper86_copies1802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57685 := (publicBatchWrapper86_copies1802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57686 := (publicBatchWrapper86_copies1802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_930_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row930 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_930_6
  simp only [← c57684, ← c57685, ← c57686] at e_930_6
  have hr := e_930_6
  linear_combination hr

theorem publicBatchWrapper86_f14854 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 930 31) = a (.wire 76 59) * a (.virt 14900) := by
  have c57687 := (publicBatchWrapper86_copies1802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57688 := (publicBatchWrapper86_copies1802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57689 := (publicBatchWrapper86_copies1802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_930_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row930 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_930_7
  simp only [← c57687, ← c57688, ← c57689] at e_930_7
  have hr := e_930_7
  linear_combination hr

theorem publicBatchWrapper86_f14855 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 930 35) = a (.wire 76 59) * a (.virt 14901) := by
  have c57690 := (publicBatchWrapper86_copies1802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57691 := (publicBatchWrapper86_copies1802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57692 := (publicBatchWrapper86_copies1802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_930_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row930 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_930_8
  simp only [← c57690, ← c57691, ← c57692] at e_930_8
  have hr := e_930_8
  linear_combination hr

theorem publicBatchWrapper86_f14856 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 930 39) = a (.wire 76 59) * a (.virt 14902) := by
  have c57693 := (publicBatchWrapper86_copies1802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57694 := (publicBatchWrapper86_copies1802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57695 := (publicBatchWrapper86_copies1802 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_930_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row930 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_930_9
  simp only [← c57693, ← c57694, ← c57695] at e_930_9
  have hr := e_930_9
  linear_combination hr

theorem publicBatchWrapper86_f14857 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 930 43) = a (.wire 76 59) * a (.virt 14903) := by
  have c57696 := (publicBatchWrapper86_copies1803 a h).1
  have c57697 := (publicBatchWrapper86_copies1803 a h).2.1
  have c57698 := (publicBatchWrapper86_copies1803 a h).2.2.1
  have e_930_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row930 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_930_10
  simp only [← c57696, ← c57697, ← c57698] at e_930_10
  have hr := e_930_10
  linear_combination hr

theorem publicBatchWrapper86_f14858 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 930 47) = a (.wire 76 59) * a (.virt 14904) := by
  have c57699 := (publicBatchWrapper86_copies1803 a h).2.2.2.1
  have c57700 := (publicBatchWrapper86_copies1803 a h).2.2.2.2.1
  have c57701 := (publicBatchWrapper86_copies1803 a h).2.2.2.2.2.1
  have e_930_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row930 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_930_11
  simp only [← c57699, ← c57700, ← c57701] at e_930_11
  have hr := e_930_11
  linear_combination hr

theorem publicBatchWrapper86_f14859 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 930 51) = a (.wire 76 59) * a (.virt 14905) := by
  have c57702 := (publicBatchWrapper86_copies1803 a h).2.2.2.2.2.2.1
  have c57703 := (publicBatchWrapper86_copies1803 a h).2.2.2.2.2.2.2.1
  have c57704 := (publicBatchWrapper86_copies1803 a h).2.2.2.2.2.2.2.2.1
  have e_930_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row930 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_930_12
  simp only [← c57702, ← c57703, ← c57704] at e_930_12
  have hr := e_930_12
  linear_combination hr

theorem publicBatchWrapper86_f14860 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 930 55) = a (.wire 76 59) * a (.virt 14906) := by
  have c57705 := (publicBatchWrapper86_copies1803 a h).2.2.2.2.2.2.2.2.2.1
  have c57706 := (publicBatchWrapper86_copies1803 a h).2.2.2.2.2.2.2.2.2.2.1
  have c57707 := (publicBatchWrapper86_copies1803 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_930_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row930 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_930_13
  simp only [← c57705, ← c57706, ← c57707] at e_930_13
  have hr := e_930_13
  linear_combination hr

theorem publicBatchWrapper86_f14861 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 930 59) = a (.wire 76 59) * a (.virt 14907) := by
  have c57708 := (publicBatchWrapper86_copies1803 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57709 := (publicBatchWrapper86_copies1803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57710 := (publicBatchWrapper86_copies1803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_930_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row930 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_930_14
  simp only [← c57708, ← c57709, ← c57710] at e_930_14
  have hr := e_930_14
  linear_combination hr

theorem publicBatchWrapper86_f14862 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 930 63) = a (.wire 76 59) * a (.virt 14908) := by
  have c57711 := (publicBatchWrapper86_copies1803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57712 := (publicBatchWrapper86_copies1803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57713 := (publicBatchWrapper86_copies1803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_930_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row930 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_930_15
  simp only [← c57711, ← c57712, ← c57713] at e_930_15
  have hr := e_930_15
  linear_combination hr

theorem publicBatchWrapper86_f14863 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 930 67) = a (.wire 76 59) * a (.virt 14909) := by
  have c57714 := (publicBatchWrapper86_copies1803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57715 := (publicBatchWrapper86_copies1803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57716 := (publicBatchWrapper86_copies1803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_930_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row930 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_930_16
  simp only [← c57714, ← c57715, ← c57716] at e_930_16
  have hr := e_930_16
  linear_combination hr

theorem publicBatchWrapper86_f14864 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 930 71) = a (.wire 76 59) * a (.virt 14910) := by
  have c57717 := (publicBatchWrapper86_copies1803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57718 := (publicBatchWrapper86_copies1803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57719 := (publicBatchWrapper86_copies1803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_930_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row930 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_930_17
  simp only [← c57717, ← c57718, ← c57719] at e_930_17
  have hr := e_930_17
  linear_combination hr

theorem publicBatchWrapper86_f14865 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 930 75) = a (.wire 76 59) * a (.virt 14911) := by
  have c57720 := (publicBatchWrapper86_copies1803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57721 := (publicBatchWrapper86_copies1803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57722 := (publicBatchWrapper86_copies1803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_930_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row930 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_930_18
  simp only [← c57720, ← c57721, ← c57722] at e_930_18
  have hr := e_930_18
  linear_combination hr

theorem publicBatchWrapper86_f14866 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 930 79) = a (.wire 76 59) * a (.virt 14912) := by
  have c57723 := (publicBatchWrapper86_copies1803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57724 := (publicBatchWrapper86_copies1803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57725 := (publicBatchWrapper86_copies1803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_930_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row930 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_930_19
  simp only [← c57723, ← c57724, ← c57725] at e_930_19
  have hr := e_930_19
  linear_combination hr

theorem publicBatchWrapper86_f14867 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 931 3) = a (.wire 76 59) * a (.virt 14913) := by
  have c57726 := (publicBatchWrapper86_copies1803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57727 := (publicBatchWrapper86_copies1803 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c57728 := (publicBatchWrapper86_copies1804 a h).1
  have e_931_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row931 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_931_0
  simp only [← c57726, ← c57727, ← c57728] at e_931_0
  have hr := e_931_0
  linear_combination hr

theorem publicBatchWrapper86_f14868 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 931 7) = a (.wire 76 59) * a (.virt 14914) := by
  have c57729 := (publicBatchWrapper86_copies1804 a h).2.1
  have c57730 := (publicBatchWrapper86_copies1804 a h).2.2.1
  have c57731 := (publicBatchWrapper86_copies1804 a h).2.2.2.1
  have e_931_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row931 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_931_1
  simp only [← c57729, ← c57730, ← c57731] at e_931_1
  have hr := e_931_1
  linear_combination hr

theorem publicBatchWrapper86_f14869 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 931 11) = a (.wire 76 59) * a (.virt 14915) := by
  have c57732 := (publicBatchWrapper86_copies1804 a h).2.2.2.2.1
  have c57733 := (publicBatchWrapper86_copies1804 a h).2.2.2.2.2.1
  have c57734 := (publicBatchWrapper86_copies1804 a h).2.2.2.2.2.2.1
  have e_931_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row931 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_931_2
  simp only [← c57732, ← c57733, ← c57734] at e_931_2
  have hr := e_931_2
  linear_combination hr

theorem publicBatchWrapper86_f14870 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 931 15) = a (.wire 76 59) * a (.virt 14916) := by
  have c57735 := (publicBatchWrapper86_copies1804 a h).2.2.2.2.2.2.2.1
  have c57736 := (publicBatchWrapper86_copies1804 a h).2.2.2.2.2.2.2.2.1
  have c57737 := (publicBatchWrapper86_copies1804 a h).2.2.2.2.2.2.2.2.2.1
  have e_931_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row931 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_931_3
  simp only [← c57735, ← c57736, ← c57737] at e_931_3
  have hr := e_931_3
  linear_combination hr

theorem publicBatchWrapper86_f14871 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 931 19) = a (.wire 76 59) * a (.virt 14917) := by
  have c57738 := (publicBatchWrapper86_copies1804 a h).2.2.2.2.2.2.2.2.2.2.1
  have c57739 := (publicBatchWrapper86_copies1804 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c57740 := (publicBatchWrapper86_copies1804 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_931_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row931 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_931_4
  simp only [← c57738, ← c57739, ← c57740] at e_931_4
  have hr := e_931_4
  linear_combination hr

theorem publicBatchWrapper86_f14872 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 931 23) = a (.wire 76 59) * a (.virt 14918) := by
  have c57741 := (publicBatchWrapper86_copies1804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57742 := (publicBatchWrapper86_copies1804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57743 := (publicBatchWrapper86_copies1804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_931_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row931 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_931_5
  simp only [← c57741, ← c57742, ← c57743] at e_931_5
  have hr := e_931_5
  linear_combination hr

theorem publicBatchWrapper86_f14873 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 931 27) = a (.wire 76 59) * a (.virt 14919) := by
  have c57744 := (publicBatchWrapper86_copies1804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57745 := (publicBatchWrapper86_copies1804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57746 := (publicBatchWrapper86_copies1804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_931_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row931 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_931_6
  simp only [← c57744, ← c57745, ← c57746] at e_931_6
  have hr := e_931_6
  linear_combination hr

theorem publicBatchWrapper86_f14874 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 931 31) = a (.wire 76 59) * a (.virt 14920) := by
  have c57747 := (publicBatchWrapper86_copies1804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57748 := (publicBatchWrapper86_copies1804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57749 := (publicBatchWrapper86_copies1804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_931_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row931 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_931_7
  simp only [← c57747, ← c57748, ← c57749] at e_931_7
  have hr := e_931_7
  linear_combination hr

theorem publicBatchWrapper86_f14875 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 931 35) = a (.wire 76 59) * a (.virt 14921) := by
  have c57750 := (publicBatchWrapper86_copies1804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57751 := (publicBatchWrapper86_copies1804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57752 := (publicBatchWrapper86_copies1804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_931_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row931 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_931_8
  simp only [← c57750, ← c57751, ← c57752] at e_931_8
  have hr := e_931_8
  linear_combination hr

theorem publicBatchWrapper86_f14876 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 931 39) = a (.wire 76 59) * a (.virt 14922) := by
  have c57753 := (publicBatchWrapper86_copies1804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57754 := (publicBatchWrapper86_copies1804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57755 := (publicBatchWrapper86_copies1804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_931_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row931 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_931_9
  simp only [← c57753, ← c57754, ← c57755] at e_931_9
  have hr := e_931_9
  linear_combination hr

theorem publicBatchWrapper86_f14877 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 931 43) = a (.wire 76 59) * a (.virt 14923) := by
  have c57756 := (publicBatchWrapper86_copies1804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57757 := (publicBatchWrapper86_copies1804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57758 := (publicBatchWrapper86_copies1804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_931_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row931 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_931_10
  simp only [← c57756, ← c57757, ← c57758] at e_931_10
  have hr := e_931_10
  linear_combination hr

theorem publicBatchWrapper86_f14878 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 931 47) = a (.wire 76 59) * a (.virt 14924) := by
  have c57759 := (publicBatchWrapper86_copies1804 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c57760 := (publicBatchWrapper86_copies1805 a h).1
  have c57761 := (publicBatchWrapper86_copies1805 a h).2.1
  have e_931_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row931 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_931_11
  simp only [← c57759, ← c57760, ← c57761] at e_931_11
  have hr := e_931_11
  linear_combination hr

theorem publicBatchWrapper86_f14879 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 931 51) = a (.wire 76 59) * a (.virt 14925) := by
  have c57762 := (publicBatchWrapper86_copies1805 a h).2.2.1
  have c57763 := (publicBatchWrapper86_copies1805 a h).2.2.2.1
  have c57764 := (publicBatchWrapper86_copies1805 a h).2.2.2.2.1
  have e_931_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row931 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_931_12
  simp only [← c57762, ← c57763, ← c57764] at e_931_12
  have hr := e_931_12
  linear_combination hr

theorem publicBatchWrapper86_f14880 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 931 55) = a (.wire 76 59) * a (.virt 14926) := by
  have c57765 := (publicBatchWrapper86_copies1805 a h).2.2.2.2.2.1
  have c57766 := (publicBatchWrapper86_copies1805 a h).2.2.2.2.2.2.1
  have c57767 := (publicBatchWrapper86_copies1805 a h).2.2.2.2.2.2.2.1
  have e_931_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row931 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_931_13
  simp only [← c57765, ← c57766, ← c57767] at e_931_13
  have hr := e_931_13
  linear_combination hr

theorem publicBatchWrapper86_f14881 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 931 59) = a (.wire 76 59) * a (.virt 14927) := by
  have c57768 := (publicBatchWrapper86_copies1805 a h).2.2.2.2.2.2.2.2.1
  have c57769 := (publicBatchWrapper86_copies1805 a h).2.2.2.2.2.2.2.2.2.1
  have c57770 := (publicBatchWrapper86_copies1805 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_931_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row931 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_931_14
  simp only [← c57768, ← c57769, ← c57770] at e_931_14
  have hr := e_931_14
  linear_combination hr

theorem publicBatchWrapper86_f14882 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 931 63) = a (.wire 76 59) * a (.virt 14928) := by
  have c57771 := (publicBatchWrapper86_copies1805 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c57772 := (publicBatchWrapper86_copies1805 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57773 := (publicBatchWrapper86_copies1805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_931_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row931 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_931_15
  simp only [← c57771, ← c57772, ← c57773] at e_931_15
  have hr := e_931_15
  linear_combination hr

theorem publicBatchWrapper86_f14883 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 931 67) = a (.wire 76 59) * a (.virt 14929) := by
  have c57774 := (publicBatchWrapper86_copies1805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57775 := (publicBatchWrapper86_copies1805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57776 := (publicBatchWrapper86_copies1805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_931_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row931 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_931_16
  simp only [← c57774, ← c57775, ← c57776] at e_931_16
  have hr := e_931_16
  linear_combination hr

theorem publicBatchWrapper86_f14884 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 931 71) = a (.wire 76 59) * a (.virt 14930) := by
  have c57777 := (publicBatchWrapper86_copies1805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57778 := (publicBatchWrapper86_copies1805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57779 := (publicBatchWrapper86_copies1805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_931_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row931 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_931_17
  simp only [← c57777, ← c57778, ← c57779] at e_931_17
  have hr := e_931_17
  linear_combination hr

theorem publicBatchWrapper86_f14885 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 931 75) = a (.wire 76 59) * a (.virt 14931) := by
  have c57780 := (publicBatchWrapper86_copies1805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57781 := (publicBatchWrapper86_copies1805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57782 := (publicBatchWrapper86_copies1805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_931_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row931 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_931_18
  simp only [← c57780, ← c57781, ← c57782] at e_931_18
  have hr := e_931_18
  linear_combination hr

theorem publicBatchWrapper86_f14886 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 931 79) = a (.wire 76 59) * a (.virt 14932) := by
  have c57783 := (publicBatchWrapper86_copies1805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57784 := (publicBatchWrapper86_copies1805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57785 := (publicBatchWrapper86_copies1805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_931_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row931 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_931_19
  simp only [← c57783, ← c57784, ← c57785] at e_931_19
  have hr := e_931_19
  linear_combination hr

theorem publicBatchWrapper86_f14887 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 932 3) = a (.wire 76 59) * a (.virt 14933) := by
  have c57786 := (publicBatchWrapper86_copies1805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57787 := (publicBatchWrapper86_copies1805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57788 := (publicBatchWrapper86_copies1805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_932_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row932 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_932_0
  simp only [← c57786, ← c57787, ← c57788] at e_932_0
  have hr := e_932_0
  linear_combination hr

theorem publicBatchWrapper86_f14888 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 932 7) = a (.wire 76 59) * a (.virt 14934) := by
  have c57789 := (publicBatchWrapper86_copies1805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57790 := (publicBatchWrapper86_copies1805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57791 := (publicBatchWrapper86_copies1805 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_932_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row932 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_932_1
  simp only [← c57789, ← c57790, ← c57791] at e_932_1
  have hr := e_932_1
  linear_combination hr

theorem publicBatchWrapper86_f14889 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 932 11) = a (.wire 76 59) * a (.virt 14935) := by
  have c57792 := (publicBatchWrapper86_copies1806 a h).1
  have c57793 := (publicBatchWrapper86_copies1806 a h).2.1
  have c57794 := (publicBatchWrapper86_copies1806 a h).2.2.1
  have e_932_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row932 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_932_2
  simp only [← c57792, ← c57793, ← c57794] at e_932_2
  have hr := e_932_2
  linear_combination hr

theorem publicBatchWrapper86_f14890 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 932 15) = a (.wire 76 59) * a (.virt 14936) := by
  have c57795 := (publicBatchWrapper86_copies1806 a h).2.2.2.1
  have c57796 := (publicBatchWrapper86_copies1806 a h).2.2.2.2.1
  have c57797 := (publicBatchWrapper86_copies1806 a h).2.2.2.2.2.1
  have e_932_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row932 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_932_3
  simp only [← c57795, ← c57796, ← c57797] at e_932_3
  have hr := e_932_3
  linear_combination hr

theorem publicBatchWrapper86_f14891 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 932 19) = a (.wire 76 59) * a (.virt 14937) := by
  have c57798 := (publicBatchWrapper86_copies1806 a h).2.2.2.2.2.2.1
  have c57799 := (publicBatchWrapper86_copies1806 a h).2.2.2.2.2.2.2.1
  have c57800 := (publicBatchWrapper86_copies1806 a h).2.2.2.2.2.2.2.2.1
  have e_932_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row932 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_932_4
  simp only [← c57798, ← c57799, ← c57800] at e_932_4
  have hr := e_932_4
  linear_combination hr

theorem publicBatchWrapper86_f14892 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 932 23) = a (.wire 76 59) * a (.virt 14938) := by
  have c57801 := (publicBatchWrapper86_copies1806 a h).2.2.2.2.2.2.2.2.2.1
  have c57802 := (publicBatchWrapper86_copies1806 a h).2.2.2.2.2.2.2.2.2.2.1
  have c57803 := (publicBatchWrapper86_copies1806 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_932_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row932 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_932_5
  simp only [← c57801, ← c57802, ← c57803] at e_932_5
  have hr := e_932_5
  linear_combination hr

theorem publicBatchWrapper86_f14893 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 932 27) = a (.wire 76 59) * a (.virt 14939) := by
  have c57804 := (publicBatchWrapper86_copies1806 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57805 := (publicBatchWrapper86_copies1806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57806 := (publicBatchWrapper86_copies1806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_932_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row932 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_932_6
  simp only [← c57804, ← c57805, ← c57806] at e_932_6
  have hr := e_932_6
  linear_combination hr

theorem publicBatchWrapper86_f14894 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 932 31) = a (.wire 76 59) * a (.virt 14940) := by
  have c57807 := (publicBatchWrapper86_copies1806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57808 := (publicBatchWrapper86_copies1806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57809 := (publicBatchWrapper86_copies1806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_932_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row932 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_932_7
  simp only [← c57807, ← c57808, ← c57809] at e_932_7
  have hr := e_932_7
  linear_combination hr

theorem publicBatchWrapper86_f14895 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 932 35) = a (.wire 76 59) * a (.virt 14941) := by
  have c57810 := (publicBatchWrapper86_copies1806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57811 := (publicBatchWrapper86_copies1806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57812 := (publicBatchWrapper86_copies1806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_932_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row932 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_932_8
  simp only [← c57810, ← c57811, ← c57812] at e_932_8
  have hr := e_932_8
  linear_combination hr

theorem publicBatchWrapper86_f14896 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 932 39) = a (.wire 76 59) * a (.virt 14942) := by
  have c57813 := (publicBatchWrapper86_copies1806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57814 := (publicBatchWrapper86_copies1806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57815 := (publicBatchWrapper86_copies1806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_932_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row932 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_932_9
  simp only [← c57813, ← c57814, ← c57815] at e_932_9
  have hr := e_932_9
  linear_combination hr

theorem publicBatchWrapper86_f14897 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 932 43) = a (.wire 76 59) * a (.virt 14943) := by
  have c57816 := (publicBatchWrapper86_copies1806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57817 := (publicBatchWrapper86_copies1806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57818 := (publicBatchWrapper86_copies1806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_932_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row932 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_932_10
  simp only [← c57816, ← c57817, ← c57818] at e_932_10
  have hr := e_932_10
  linear_combination hr

theorem publicBatchWrapper86_f14898 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 932 47) = a (.wire 76 59) * a (.virt 14944) := by
  have c57819 := (publicBatchWrapper86_copies1806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57820 := (publicBatchWrapper86_copies1806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57821 := (publicBatchWrapper86_copies1806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_932_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row932 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_932_11
  simp only [← c57819, ← c57820, ← c57821] at e_932_11
  have hr := e_932_11
  linear_combination hr

theorem publicBatchWrapper86_f14899 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 932 51) = a (.wire 76 59) * a (.virt 14945) := by
  have c57822 := (publicBatchWrapper86_copies1806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57823 := (publicBatchWrapper86_copies1806 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c57824 := (publicBatchWrapper86_copies1807 a h).1
  have e_932_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row932 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_932_12
  simp only [← c57822, ← c57823, ← c57824] at e_932_12
  have hr := e_932_12
  linear_combination hr

theorem publicBatchWrapper86_f14900 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 932 55) = a (.wire 76 59) * a (.virt 14946) := by
  have c57825 := (publicBatchWrapper86_copies1807 a h).2.1
  have c57826 := (publicBatchWrapper86_copies1807 a h).2.2.1
  have c57827 := (publicBatchWrapper86_copies1807 a h).2.2.2.1
  have e_932_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row932 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_932_13
  simp only [← c57825, ← c57826, ← c57827] at e_932_13
  have hr := e_932_13
  linear_combination hr

theorem publicBatchWrapper86_f14901 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 932 59) = a (.wire 76 59) * a (.virt 14947) := by
  have c57828 := (publicBatchWrapper86_copies1807 a h).2.2.2.2.1
  have c57829 := (publicBatchWrapper86_copies1807 a h).2.2.2.2.2.1
  have c57830 := (publicBatchWrapper86_copies1807 a h).2.2.2.2.2.2.1
  have e_932_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row932 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_932_14
  simp only [← c57828, ← c57829, ← c57830] at e_932_14
  have hr := e_932_14
  linear_combination hr

theorem publicBatchWrapper86_f14902 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 932 63) = a (.wire 76 59) * a (.virt 14948) := by
  have c57831 := (publicBatchWrapper86_copies1807 a h).2.2.2.2.2.2.2.1
  have c57832 := (publicBatchWrapper86_copies1807 a h).2.2.2.2.2.2.2.2.1
  have c57833 := (publicBatchWrapper86_copies1807 a h).2.2.2.2.2.2.2.2.2.1
  have e_932_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row932 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_932_15
  simp only [← c57831, ← c57832, ← c57833] at e_932_15
  have hr := e_932_15
  linear_combination hr

theorem publicBatchWrapper86_f14903 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 932 67) = a (.wire 76 59) * a (.virt 14949) := by
  have c57834 := (publicBatchWrapper86_copies1807 a h).2.2.2.2.2.2.2.2.2.2.1
  have c57835 := (publicBatchWrapper86_copies1807 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c57836 := (publicBatchWrapper86_copies1807 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_932_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row932 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_932_16
  simp only [← c57834, ← c57835, ← c57836] at e_932_16
  have hr := e_932_16
  linear_combination hr

theorem publicBatchWrapper86_f14904 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 932 71) = a (.wire 76 59) * a (.virt 14950) := by
  have c57837 := (publicBatchWrapper86_copies1807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57838 := (publicBatchWrapper86_copies1807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57839 := (publicBatchWrapper86_copies1807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_932_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row932 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_932_17
  simp only [← c57837, ← c57838, ← c57839] at e_932_17
  have hr := e_932_17
  linear_combination hr

theorem publicBatchWrapper86_f14905 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 932 75) = a (.wire 76 59) * a (.virt 14951) := by
  have c57840 := (publicBatchWrapper86_copies1807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57841 := (publicBatchWrapper86_copies1807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57842 := (publicBatchWrapper86_copies1807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_932_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row932 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_932_18
  simp only [← c57840, ← c57841, ← c57842] at e_932_18
  have hr := e_932_18
  linear_combination hr

theorem publicBatchWrapper86_f14906 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 932 79) = a (.wire 76 59) * a (.virt 14952) := by
  have c57843 := (publicBatchWrapper86_copies1807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57844 := (publicBatchWrapper86_copies1807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57845 := (publicBatchWrapper86_copies1807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_932_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row932 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_932_19
  simp only [← c57843, ← c57844, ← c57845] at e_932_19
  have hr := e_932_19
  linear_combination hr

theorem publicBatchWrapper86_f14907 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 933 3) = a (.wire 76 59) * a (.virt 14953) := by
  have c57846 := (publicBatchWrapper86_copies1807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57847 := (publicBatchWrapper86_copies1807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57848 := (publicBatchWrapper86_copies1807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_933_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row933 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_933_0
  simp only [← c57846, ← c57847, ← c57848] at e_933_0
  have hr := e_933_0
  linear_combination hr

theorem publicBatchWrapper86_f14908 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 933 7) = a (.wire 76 59) * a (.virt 14954) := by
  have c57849 := (publicBatchWrapper86_copies1807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57850 := (publicBatchWrapper86_copies1807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57851 := (publicBatchWrapper86_copies1807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_933_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row933 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_933_1
  simp only [← c57849, ← c57850, ← c57851] at e_933_1
  have hr := e_933_1
  linear_combination hr

theorem publicBatchWrapper86_f14909 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 933 11) = a (.wire 76 59) * a (.virt 14955) := by
  have c57852 := (publicBatchWrapper86_copies1807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57853 := (publicBatchWrapper86_copies1807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57854 := (publicBatchWrapper86_copies1807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_933_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row933 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_933_2
  simp only [← c57852, ← c57853, ← c57854] at e_933_2
  have hr := e_933_2
  linear_combination hr

theorem publicBatchWrapper86_f14910 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 933 15) = a (.wire 76 59) * a (.virt 14956) := by
  have c57855 := (publicBatchWrapper86_copies1807 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c57856 := (publicBatchWrapper86_copies1808 a h).1
  have c57857 := (publicBatchWrapper86_copies1808 a h).2.1
  have e_933_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row933 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_933_3
  simp only [← c57855, ← c57856, ← c57857] at e_933_3
  have hr := e_933_3
  linear_combination hr

theorem publicBatchWrapper86_f14911 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 933 19) = a (.wire 76 59) * a (.virt 14957) := by
  have c57858 := (publicBatchWrapper86_copies1808 a h).2.2.1
  have c57859 := (publicBatchWrapper86_copies1808 a h).2.2.2.1
  have c57860 := (publicBatchWrapper86_copies1808 a h).2.2.2.2.1
  have e_933_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row933 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_933_4
  simp only [← c57858, ← c57859, ← c57860] at e_933_4
  have hr := e_933_4
  linear_combination hr

theorem publicBatchWrapper86_f14912 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 933 23) = a (.wire 76 59) * a (.virt 14958) := by
  have c57861 := (publicBatchWrapper86_copies1808 a h).2.2.2.2.2.1
  have c57862 := (publicBatchWrapper86_copies1808 a h).2.2.2.2.2.2.1
  have c57863 := (publicBatchWrapper86_copies1808 a h).2.2.2.2.2.2.2.1
  have e_933_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row933 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_933_5
  simp only [← c57861, ← c57862, ← c57863] at e_933_5
  have hr := e_933_5
  linear_combination hr

theorem publicBatchWrapper86_f14913 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 933 27) = a (.wire 76 59) * a (.virt 14959) := by
  have c57864 := (publicBatchWrapper86_copies1808 a h).2.2.2.2.2.2.2.2.1
  have c57865 := (publicBatchWrapper86_copies1808 a h).2.2.2.2.2.2.2.2.2.1
  have c57866 := (publicBatchWrapper86_copies1808 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_933_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row933 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_933_6
  simp only [← c57864, ← c57865, ← c57866] at e_933_6
  have hr := e_933_6
  linear_combination hr

theorem publicBatchWrapper86_f14914 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 933 31) = a (.wire 76 59) * a (.virt 14960) := by
  have c57867 := (publicBatchWrapper86_copies1808 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c57868 := (publicBatchWrapper86_copies1808 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57869 := (publicBatchWrapper86_copies1808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_933_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row933 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_933_7
  simp only [← c57867, ← c57868, ← c57869] at e_933_7
  have hr := e_933_7
  linear_combination hr

theorem publicBatchWrapper86_f14915 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 933 35) = a (.wire 76 59) * a (.virt 14961) := by
  have c57870 := (publicBatchWrapper86_copies1808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57871 := (publicBatchWrapper86_copies1808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57872 := (publicBatchWrapper86_copies1808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_933_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row933 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_933_8
  simp only [← c57870, ← c57871, ← c57872] at e_933_8
  have hr := e_933_8
  linear_combination hr

theorem publicBatchWrapper86_f14916 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 933 39) = a (.wire 76 59) * a (.virt 14962) := by
  have c57873 := (publicBatchWrapper86_copies1808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57874 := (publicBatchWrapper86_copies1808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57875 := (publicBatchWrapper86_copies1808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_933_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row933 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_933_9
  simp only [← c57873, ← c57874, ← c57875] at e_933_9
  have hr := e_933_9
  linear_combination hr

theorem publicBatchWrapper86_f14917 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 933 43) = a (.wire 76 59) * a (.virt 14963) := by
  have c57876 := (publicBatchWrapper86_copies1808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57877 := (publicBatchWrapper86_copies1808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57878 := (publicBatchWrapper86_copies1808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_933_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row933 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_933_10
  simp only [← c57876, ← c57877, ← c57878] at e_933_10
  have hr := e_933_10
  linear_combination hr

theorem publicBatchWrapper86_f14918 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 933 47) = a (.wire 76 59) * a (.virt 14964) := by
  have c57879 := (publicBatchWrapper86_copies1808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57880 := (publicBatchWrapper86_copies1808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57881 := (publicBatchWrapper86_copies1808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_933_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row933 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_933_11
  simp only [← c57879, ← c57880, ← c57881] at e_933_11
  have hr := e_933_11
  linear_combination hr

theorem publicBatchWrapper86_f14919 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 933 51) = a (.wire 76 59) * a (.virt 14965) := by
  have c57882 := (publicBatchWrapper86_copies1808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57883 := (publicBatchWrapper86_copies1808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57884 := (publicBatchWrapper86_copies1808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_933_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row933 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_933_12
  simp only [← c57882, ← c57883, ← c57884] at e_933_12
  have hr := e_933_12
  linear_combination hr

theorem publicBatchWrapper86_f14920 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 933 55) = a (.wire 76 59) * a (.virt 14966) := by
  have c57885 := (publicBatchWrapper86_copies1808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57886 := (publicBatchWrapper86_copies1808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57887 := (publicBatchWrapper86_copies1808 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_933_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row933 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_933_13
  simp only [← c57885, ← c57886, ← c57887] at e_933_13
  have hr := e_933_13
  linear_combination hr

theorem publicBatchWrapper86_f14921 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 933 59) = a (.wire 76 59) * a (.virt 14967) := by
  have c57888 := (publicBatchWrapper86_copies1809 a h).1
  have c57889 := (publicBatchWrapper86_copies1809 a h).2.1
  have c57890 := (publicBatchWrapper86_copies1809 a h).2.2.1
  have e_933_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row933 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_933_14
  simp only [← c57888, ← c57889, ← c57890] at e_933_14
  have hr := e_933_14
  linear_combination hr

theorem publicBatchWrapper86_f14922 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 933 63) = a (.wire 76 59) * a (.virt 14968) := by
  have c57891 := (publicBatchWrapper86_copies1809 a h).2.2.2.1
  have c57892 := (publicBatchWrapper86_copies1809 a h).2.2.2.2.1
  have c57893 := (publicBatchWrapper86_copies1809 a h).2.2.2.2.2.1
  have e_933_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row933 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_933_15
  simp only [← c57891, ← c57892, ← c57893] at e_933_15
  have hr := e_933_15
  linear_combination hr

theorem publicBatchWrapper86_f14923 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 933 67) = a (.wire 76 59) * a (.virt 14969) := by
  have c57894 := (publicBatchWrapper86_copies1809 a h).2.2.2.2.2.2.1
  have c57895 := (publicBatchWrapper86_copies1809 a h).2.2.2.2.2.2.2.1
  have c57896 := (publicBatchWrapper86_copies1809 a h).2.2.2.2.2.2.2.2.1
  have e_933_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row933 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_933_16
  simp only [← c57894, ← c57895, ← c57896] at e_933_16
  have hr := e_933_16
  linear_combination hr

theorem publicBatchWrapper86_f14924 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 933 71) = a (.wire 78 15) * a (.virt 15010) := by
  have c57897 := (publicBatchWrapper86_copies1809 a h).2.2.2.2.2.2.2.2.2.1
  have c57898 := (publicBatchWrapper86_copies1809 a h).2.2.2.2.2.2.2.2.2.2.1
  have c57899 := (publicBatchWrapper86_copies1809 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_933_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row933 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_933_17
  simp only [← c57897, ← c57898, ← c57899] at e_933_17
  have hr := e_933_17
  linear_combination hr

theorem publicBatchWrapper86_f14925 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 933 75) = a (.wire 78 15) * a (.virt 15011) := by
  have c57900 := (publicBatchWrapper86_copies1809 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57901 := (publicBatchWrapper86_copies1809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57902 := (publicBatchWrapper86_copies1809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_933_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row933 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_933_18
  simp only [← c57900, ← c57901, ← c57902] at e_933_18
  have hr := e_933_18
  linear_combination hr

theorem publicBatchWrapper86_f14926 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 933 79) = a (.wire 78 15) * a (.virt 15012) := by
  have c57903 := (publicBatchWrapper86_copies1809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57904 := (publicBatchWrapper86_copies1809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57905 := (publicBatchWrapper86_copies1809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_933_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row933 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_933_19
  simp only [← c57903, ← c57904, ← c57905] at e_933_19
  have hr := e_933_19
  linear_combination hr

theorem publicBatchWrapper86_f14927 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 934 3) = a (.wire 78 15) * a (.virt 15013) := by
  have c57906 := (publicBatchWrapper86_copies1809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57907 := (publicBatchWrapper86_copies1809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57908 := (publicBatchWrapper86_copies1809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_934_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row934 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_934_0
  simp only [← c57906, ← c57907, ← c57908] at e_934_0
  have hr := e_934_0
  linear_combination hr

theorem publicBatchWrapper86_f14928 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 934 7) = a (.wire 78 15) * a (.virt 15014) := by
  have c57909 := (publicBatchWrapper86_copies1809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57910 := (publicBatchWrapper86_copies1809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57911 := (publicBatchWrapper86_copies1809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_934_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row934 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_934_1
  simp only [← c57909, ← c57910, ← c57911] at e_934_1
  have hr := e_934_1
  linear_combination hr

theorem publicBatchWrapper86_f14929 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 934 11) = a (.wire 78 15) * a (.virt 15015) := by
  have c57912 := (publicBatchWrapper86_copies1809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57913 := (publicBatchWrapper86_copies1809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57914 := (publicBatchWrapper86_copies1809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_934_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row934 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_934_2
  simp only [← c57912, ← c57913, ← c57914] at e_934_2
  have hr := e_934_2
  linear_combination hr

theorem publicBatchWrapper86_f14930 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 934 15) = a (.wire 78 15) * a (.virt 15016) := by
  have c57915 := (publicBatchWrapper86_copies1809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57916 := (publicBatchWrapper86_copies1809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57917 := (publicBatchWrapper86_copies1809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_934_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row934 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_934_3
  simp only [← c57915, ← c57916, ← c57917] at e_934_3
  have hr := e_934_3
  linear_combination hr

theorem publicBatchWrapper86_f14931 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 934 19) = a (.wire 78 15) * a (.virt 15017) := by
  have c57918 := (publicBatchWrapper86_copies1809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57919 := (publicBatchWrapper86_copies1809 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c57920 := (publicBatchWrapper86_copies1810 a h).1
  have e_934_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row934 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_934_4
  simp only [← c57918, ← c57919, ← c57920] at e_934_4
  have hr := e_934_4
  linear_combination hr

theorem publicBatchWrapper86_f14932 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 934 23) = a (.wire 78 15) * a (.virt 15018) := by
  have c57921 := (publicBatchWrapper86_copies1810 a h).2.1
  have c57922 := (publicBatchWrapper86_copies1810 a h).2.2.1
  have c57923 := (publicBatchWrapper86_copies1810 a h).2.2.2.1
  have e_934_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row934 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_934_5
  simp only [← c57921, ← c57922, ← c57923] at e_934_5
  have hr := e_934_5
  linear_combination hr

theorem publicBatchWrapper86_f14933 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 934 27) = a (.wire 78 15) * a (.virt 15019) := by
  have c57924 := (publicBatchWrapper86_copies1810 a h).2.2.2.2.1
  have c57925 := (publicBatchWrapper86_copies1810 a h).2.2.2.2.2.1
  have c57926 := (publicBatchWrapper86_copies1810 a h).2.2.2.2.2.2.1
  have e_934_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row934 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_934_6
  simp only [← c57924, ← c57925, ← c57926] at e_934_6
  have hr := e_934_6
  linear_combination hr

theorem publicBatchWrapper86_f14934 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 934 31) = a (.wire 78 15) * a (.virt 15020) := by
  have c57927 := (publicBatchWrapper86_copies1810 a h).2.2.2.2.2.2.2.1
  have c57928 := (publicBatchWrapper86_copies1810 a h).2.2.2.2.2.2.2.2.1
  have c57929 := (publicBatchWrapper86_copies1810 a h).2.2.2.2.2.2.2.2.2.1
  have e_934_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row934 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_934_7
  simp only [← c57927, ← c57928, ← c57929] at e_934_7
  have hr := e_934_7
  linear_combination hr

theorem publicBatchWrapper86_f14935 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 934 35) = a (.wire 78 15) * a (.virt 15021) := by
  have c57930 := (publicBatchWrapper86_copies1810 a h).2.2.2.2.2.2.2.2.2.2.1
  have c57931 := (publicBatchWrapper86_copies1810 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c57932 := (publicBatchWrapper86_copies1810 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_934_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row934 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_934_8
  simp only [← c57930, ← c57931, ← c57932] at e_934_8
  have hr := e_934_8
  linear_combination hr

theorem publicBatchWrapper86_f14936 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 934 39) = a (.wire 78 15) * a (.virt 15022) := by
  have c57933 := (publicBatchWrapper86_copies1810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57934 := (publicBatchWrapper86_copies1810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57935 := (publicBatchWrapper86_copies1810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_934_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row934 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_934_9
  simp only [← c57933, ← c57934, ← c57935] at e_934_9
  have hr := e_934_9
  linear_combination hr

theorem publicBatchWrapper86_f14937 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 934 43) = a (.wire 78 15) * a (.virt 15023) := by
  have c57936 := (publicBatchWrapper86_copies1810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57937 := (publicBatchWrapper86_copies1810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57938 := (publicBatchWrapper86_copies1810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_934_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row934 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_934_10
  simp only [← c57936, ← c57937, ← c57938] at e_934_10
  have hr := e_934_10
  linear_combination hr

theorem publicBatchWrapper86_f14938 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 934 47) = a (.wire 78 15) * a (.virt 15024) := by
  have c57939 := (publicBatchWrapper86_copies1810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57940 := (publicBatchWrapper86_copies1810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57941 := (publicBatchWrapper86_copies1810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_934_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row934 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_934_11
  simp only [← c57939, ← c57940, ← c57941] at e_934_11
  have hr := e_934_11
  linear_combination hr

theorem publicBatchWrapper86_f14939 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 934 51) = a (.wire 78 15) * a (.virt 15025) := by
  have c57942 := (publicBatchWrapper86_copies1810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57943 := (publicBatchWrapper86_copies1810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57944 := (publicBatchWrapper86_copies1810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_934_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row934 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_934_12
  simp only [← c57942, ← c57943, ← c57944] at e_934_12
  have hr := e_934_12
  linear_combination hr

theorem publicBatchWrapper86_f14940 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 934 55) = a (.wire 78 15) * a (.virt 15026) := by
  have c57945 := (publicBatchWrapper86_copies1810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57946 := (publicBatchWrapper86_copies1810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57947 := (publicBatchWrapper86_copies1810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_934_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row934 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_934_13
  simp only [← c57945, ← c57946, ← c57947] at e_934_13
  have hr := e_934_13
  linear_combination hr

theorem publicBatchWrapper86_f14941 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 934 59) = a (.wire 78 15) * a (.virt 15027) := by
  have c57948 := (publicBatchWrapper86_copies1810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57949 := (publicBatchWrapper86_copies1810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57950 := (publicBatchWrapper86_copies1810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_934_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row934 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_934_14
  simp only [← c57948, ← c57949, ← c57950] at e_934_14
  have hr := e_934_14
  linear_combination hr

theorem publicBatchWrapper86_f14942 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 934 63) = a (.wire 78 15) * a (.virt 15028) := by
  have c57951 := (publicBatchWrapper86_copies1810 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c57952 := (publicBatchWrapper86_copies1811 a h).1
  have c57953 := (publicBatchWrapper86_copies1811 a h).2.1
  have e_934_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row934 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_934_15
  simp only [← c57951, ← c57952, ← c57953] at e_934_15
  have hr := e_934_15
  linear_combination hr

theorem publicBatchWrapper86_f14943 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 934 67) = a (.wire 78 15) * a (.virt 15029) := by
  have c57954 := (publicBatchWrapper86_copies1811 a h).2.2.1
  have c57955 := (publicBatchWrapper86_copies1811 a h).2.2.2.1
  have c57956 := (publicBatchWrapper86_copies1811 a h).2.2.2.2.1
  have e_934_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row934 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_934_16
  simp only [← c57954, ← c57955, ← c57956] at e_934_16
  have hr := e_934_16
  linear_combination hr

theorem publicBatchWrapper86_f14944 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 934 71) = a (.wire 78 15) * a (.virt 15030) := by
  have c57957 := (publicBatchWrapper86_copies1811 a h).2.2.2.2.2.1
  have c57958 := (publicBatchWrapper86_copies1811 a h).2.2.2.2.2.2.1
  have c57959 := (publicBatchWrapper86_copies1811 a h).2.2.2.2.2.2.2.1
  have e_934_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row934 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_934_17
  simp only [← c57957, ← c57958, ← c57959] at e_934_17
  have hr := e_934_17
  linear_combination hr

theorem publicBatchWrapper86_f14945 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 934 75) = a (.wire 78 15) * a (.virt 15031) := by
  have c57960 := (publicBatchWrapper86_copies1811 a h).2.2.2.2.2.2.2.2.1
  have c57961 := (publicBatchWrapper86_copies1811 a h).2.2.2.2.2.2.2.2.2.1
  have c57962 := (publicBatchWrapper86_copies1811 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_934_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row934 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_934_18
  simp only [← c57960, ← c57961, ← c57962] at e_934_18
  have hr := e_934_18
  linear_combination hr

theorem publicBatchWrapper86_f14946 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 934 79) = a (.wire 78 15) * a (.virt 15032) := by
  have c57963 := (publicBatchWrapper86_copies1811 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c57964 := (publicBatchWrapper86_copies1811 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57965 := (publicBatchWrapper86_copies1811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_934_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row934 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_934_19
  simp only [← c57963, ← c57964, ← c57965] at e_934_19
  have hr := e_934_19
  linear_combination hr

theorem publicBatchWrapper86_f14947 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 935 3) = a (.wire 78 15) * a (.virt 15033) := by
  have c57966 := (publicBatchWrapper86_copies1811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57967 := (publicBatchWrapper86_copies1811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57968 := (publicBatchWrapper86_copies1811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_935_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row935 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_935_0
  simp only [← c57966, ← c57967, ← c57968] at e_935_0
  have hr := e_935_0
  linear_combination hr

theorem publicBatchWrapper86_f14948 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 935 7) = a (.wire 78 15) * a (.virt 15034) := by
  have c57969 := (publicBatchWrapper86_copies1811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57970 := (publicBatchWrapper86_copies1811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57971 := (publicBatchWrapper86_copies1811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_935_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row935 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_935_1
  simp only [← c57969, ← c57970, ← c57971] at e_935_1
  have hr := e_935_1
  linear_combination hr

theorem publicBatchWrapper86_f14949 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 935 11) = a (.wire 78 15) * a (.virt 15035) := by
  have c57972 := (publicBatchWrapper86_copies1811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57973 := (publicBatchWrapper86_copies1811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57974 := (publicBatchWrapper86_copies1811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_935_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row935 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_935_2
  simp only [← c57972, ← c57973, ← c57974] at e_935_2
  have hr := e_935_2
  linear_combination hr

theorem publicBatchWrapper86_f14950 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 935 15) = a (.wire 78 15) * a (.virt 15036) := by
  have c57975 := (publicBatchWrapper86_copies1811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57976 := (publicBatchWrapper86_copies1811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57977 := (publicBatchWrapper86_copies1811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_935_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row935 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_935_3
  simp only [← c57975, ← c57976, ← c57977] at e_935_3
  have hr := e_935_3
  linear_combination hr

theorem publicBatchWrapper86_f14951 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 935 19) = a (.wire 78 15) * a (.virt 15037) := by
  have c57978 := (publicBatchWrapper86_copies1811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57979 := (publicBatchWrapper86_copies1811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57980 := (publicBatchWrapper86_copies1811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_935_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row935 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_935_4
  simp only [← c57978, ← c57979, ← c57980] at e_935_4
  have hr := e_935_4
  linear_combination hr

theorem publicBatchWrapper86_f14952 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 935 23) = a (.wire 78 15) * a (.virt 15038) := by
  have c57981 := (publicBatchWrapper86_copies1811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57982 := (publicBatchWrapper86_copies1811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57983 := (publicBatchWrapper86_copies1811 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_935_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row935 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_935_5
  simp only [← c57981, ← c57982, ← c57983] at e_935_5
  have hr := e_935_5
  linear_combination hr

theorem publicBatchWrapper86_f14953 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 935 27) = a (.wire 78 15) * a (.virt 15039) := by
  have c57984 := (publicBatchWrapper86_copies1812 a h).1
  have c57985 := (publicBatchWrapper86_copies1812 a h).2.1
  have c57986 := (publicBatchWrapper86_copies1812 a h).2.2.1
  have e_935_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row935 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_935_6
  simp only [← c57984, ← c57985, ← c57986] at e_935_6
  have hr := e_935_6
  linear_combination hr

theorem publicBatchWrapper86_f14954 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 935 31) = a (.wire 78 15) * a (.virt 15040) := by
  have c57987 := (publicBatchWrapper86_copies1812 a h).2.2.2.1
  have c57988 := (publicBatchWrapper86_copies1812 a h).2.2.2.2.1
  have c57989 := (publicBatchWrapper86_copies1812 a h).2.2.2.2.2.1
  have e_935_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row935 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_935_7
  simp only [← c57987, ← c57988, ← c57989] at e_935_7
  have hr := e_935_7
  linear_combination hr

theorem publicBatchWrapper86_f14955 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 935 35) = a (.wire 78 15) * a (.virt 15041) := by
  have c57990 := (publicBatchWrapper86_copies1812 a h).2.2.2.2.2.2.1
  have c57991 := (publicBatchWrapper86_copies1812 a h).2.2.2.2.2.2.2.1
  have c57992 := (publicBatchWrapper86_copies1812 a h).2.2.2.2.2.2.2.2.1
  have e_935_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row935 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_935_8
  simp only [← c57990, ← c57991, ← c57992] at e_935_8
  have hr := e_935_8
  linear_combination hr

theorem publicBatchWrapper86_f14956 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 935 39) = a (.wire 78 15) * a (.virt 15042) := by
  have c57993 := (publicBatchWrapper86_copies1812 a h).2.2.2.2.2.2.2.2.2.1
  have c57994 := (publicBatchWrapper86_copies1812 a h).2.2.2.2.2.2.2.2.2.2.1
  have c57995 := (publicBatchWrapper86_copies1812 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_935_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row935 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_935_9
  simp only [← c57993, ← c57994, ← c57995] at e_935_9
  have hr := e_935_9
  linear_combination hr

theorem publicBatchWrapper86_f14957 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 935 43) = a (.wire 78 15) * a (.virt 15043) := by
  have c57996 := (publicBatchWrapper86_copies1812 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57997 := (publicBatchWrapper86_copies1812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57998 := (publicBatchWrapper86_copies1812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_935_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row935 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_935_10
  simp only [← c57996, ← c57997, ← c57998] at e_935_10
  have hr := e_935_10
  linear_combination hr

theorem publicBatchWrapper86_f14958 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 935 47) = a (.wire 78 15) * a (.virt 15044) := by
  have c57999 := (publicBatchWrapper86_copies1812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58000 := (publicBatchWrapper86_copies1812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58001 := (publicBatchWrapper86_copies1812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_935_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row935 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_935_11
  simp only [← c57999, ← c58000, ← c58001] at e_935_11
  have hr := e_935_11
  linear_combination hr

theorem publicBatchWrapper86_f14959 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 935 51) = a (.wire 78 15) * a (.virt 15045) := by
  have c58002 := (publicBatchWrapper86_copies1812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58003 := (publicBatchWrapper86_copies1812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58004 := (publicBatchWrapper86_copies1812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_935_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row935 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_935_12
  simp only [← c58002, ← c58003, ← c58004] at e_935_12
  have hr := e_935_12
  linear_combination hr

theorem publicBatchWrapper86_f14960 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 935 55) = a (.wire 78 15) * a (.virt 15046) := by
  have c58005 := (publicBatchWrapper86_copies1812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58006 := (publicBatchWrapper86_copies1812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58007 := (publicBatchWrapper86_copies1812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_935_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row935 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_935_13
  simp only [← c58005, ← c58006, ← c58007] at e_935_13
  have hr := e_935_13
  linear_combination hr

theorem publicBatchWrapper86_f14961 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 935 59) = a (.wire 78 15) * a (.virt 15047) := by
  have c58008 := (publicBatchWrapper86_copies1812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58009 := (publicBatchWrapper86_copies1812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58010 := (publicBatchWrapper86_copies1812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_935_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row935 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_935_14
  simp only [← c58008, ← c58009, ← c58010] at e_935_14
  have hr := e_935_14
  linear_combination hr

theorem publicBatchWrapper86_f14962 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 935 63) = a (.wire 78 15) * a (.virt 15048) := by
  have c58011 := (publicBatchWrapper86_copies1812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58012 := (publicBatchWrapper86_copies1812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58013 := (publicBatchWrapper86_copies1812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_935_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row935 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_935_15
  simp only [← c58011, ← c58012, ← c58013] at e_935_15
  have hr := e_935_15
  linear_combination hr

theorem publicBatchWrapper86_f14963 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 935 67) = a (.wire 78 15) * a (.virt 15049) := by
  have c58014 := (publicBatchWrapper86_copies1812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58015 := (publicBatchWrapper86_copies1812 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c58016 := (publicBatchWrapper86_copies1813 a h).1
  have e_935_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row935 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_935_16
  simp only [← c58014, ← c58015, ← c58016] at e_935_16
  have hr := e_935_16
  linear_combination hr

theorem publicBatchWrapper86_f14964 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 935 71) = a (.wire 78 15) * a (.virt 15050) := by
  have c58017 := (publicBatchWrapper86_copies1813 a h).2.1
  have c58018 := (publicBatchWrapper86_copies1813 a h).2.2.1
  have c58019 := (publicBatchWrapper86_copies1813 a h).2.2.2.1
  have e_935_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row935 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_935_17
  simp only [← c58017, ← c58018, ← c58019] at e_935_17
  have hr := e_935_17
  linear_combination hr

theorem publicBatchWrapper86_f14965 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 935 75) = a (.wire 78 15) * a (.virt 15051) := by
  have c58020 := (publicBatchWrapper86_copies1813 a h).2.2.2.2.1
  have c58021 := (publicBatchWrapper86_copies1813 a h).2.2.2.2.2.1
  have c58022 := (publicBatchWrapper86_copies1813 a h).2.2.2.2.2.2.1
  have e_935_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row935 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_935_18
  simp only [← c58020, ← c58021, ← c58022] at e_935_18
  have hr := e_935_18
  linear_combination hr

theorem publicBatchWrapper86_f14966 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 935 79) = a (.wire 78 15) * a (.virt 15052) := by
  have c58023 := (publicBatchWrapper86_copies1813 a h).2.2.2.2.2.2.2.1
  have c58024 := (publicBatchWrapper86_copies1813 a h).2.2.2.2.2.2.2.2.1
  have c58025 := (publicBatchWrapper86_copies1813 a h).2.2.2.2.2.2.2.2.2.1
  have e_935_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row935 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_935_19
  simp only [← c58023, ← c58024, ← c58025] at e_935_19
  have hr := e_935_19
  linear_combination hr

theorem publicBatchWrapper86_f14967 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 936 3) = a (.wire 78 15) * a (.virt 15053) := by
  have c58026 := (publicBatchWrapper86_copies1813 a h).2.2.2.2.2.2.2.2.2.2.1
  have c58027 := (publicBatchWrapper86_copies1813 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c58028 := (publicBatchWrapper86_copies1813 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_936_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row936 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_936_0
  simp only [← c58026, ← c58027, ← c58028] at e_936_0
  have hr := e_936_0
  linear_combination hr

theorem publicBatchWrapper86_f14968 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 936 7) = a (.wire 78 15) * a (.virt 15054) := by
  have c58029 := (publicBatchWrapper86_copies1813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58030 := (publicBatchWrapper86_copies1813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58031 := (publicBatchWrapper86_copies1813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_936_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row936 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_936_1
  simp only [← c58029, ← c58030, ← c58031] at e_936_1
  have hr := e_936_1
  linear_combination hr

theorem publicBatchWrapper86_f14969 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 936 11) = a (.wire 78 15) * a (.virt 15055) := by
  have c58032 := (publicBatchWrapper86_copies1813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58033 := (publicBatchWrapper86_copies1813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58034 := (publicBatchWrapper86_copies1813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_936_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row936 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_936_2
  simp only [← c58032, ← c58033, ← c58034] at e_936_2
  have hr := e_936_2
  linear_combination hr

theorem publicBatchWrapper86_f14970 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 936 15) = a (.wire 78 15) * a (.virt 15056) := by
  have c58035 := (publicBatchWrapper86_copies1813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58036 := (publicBatchWrapper86_copies1813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58037 := (publicBatchWrapper86_copies1813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_936_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row936 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_936_3
  simp only [← c58035, ← c58036, ← c58037] at e_936_3
  have hr := e_936_3
  linear_combination hr

theorem publicBatchWrapper86_f14971 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 936 19) = a (.wire 78 15) * a (.virt 15057) := by
  have c58038 := (publicBatchWrapper86_copies1813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58039 := (publicBatchWrapper86_copies1813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58040 := (publicBatchWrapper86_copies1813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_936_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row936 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_936_4
  simp only [← c58038, ← c58039, ← c58040] at e_936_4
  have hr := e_936_4
  linear_combination hr

theorem publicBatchWrapper86_f14972 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 936 23) = a (.wire 78 15) * a (.virt 15058) := by
  have c58041 := (publicBatchWrapper86_copies1813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58042 := (publicBatchWrapper86_copies1813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58043 := (publicBatchWrapper86_copies1813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_936_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row936 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_936_5
  simp only [← c58041, ← c58042, ← c58043] at e_936_5
  have hr := e_936_5
  linear_combination hr

theorem publicBatchWrapper86_f14973 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 936 27) = a (.wire 78 15) * a (.virt 15059) := by
  have c58044 := (publicBatchWrapper86_copies1813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58045 := (publicBatchWrapper86_copies1813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58046 := (publicBatchWrapper86_copies1813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_936_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row936 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_936_6
  simp only [← c58044, ← c58045, ← c58046] at e_936_6
  have hr := e_936_6
  linear_combination hr

theorem publicBatchWrapper86_f14974 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 936 31) = a (.wire 78 15) * a (.virt 15060) := by
  have c58047 := (publicBatchWrapper86_copies1813 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c58048 := (publicBatchWrapper86_copies1814 a h).1
  have c58049 := (publicBatchWrapper86_copies1814 a h).2.1
  have e_936_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row936 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_936_7
  simp only [← c58047, ← c58048, ← c58049] at e_936_7
  have hr := e_936_7
  linear_combination hr

theorem publicBatchWrapper86_f14975 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 936 35) = a (.wire 78 15) * a (.virt 15061) := by
  have c58050 := (publicBatchWrapper86_copies1814 a h).2.2.1
  have c58051 := (publicBatchWrapper86_copies1814 a h).2.2.2.1
  have c58052 := (publicBatchWrapper86_copies1814 a h).2.2.2.2.1
  have e_936_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row936 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_936_8
  simp only [← c58050, ← c58051, ← c58052] at e_936_8
  have hr := e_936_8
  linear_combination hr

theorem publicBatchWrapper86_f14976 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 936 39) = a (.wire 78 15) * a (.virt 15062) := by
  have c58053 := (publicBatchWrapper86_copies1814 a h).2.2.2.2.2.1
  have c58054 := (publicBatchWrapper86_copies1814 a h).2.2.2.2.2.2.1
  have c58055 := (publicBatchWrapper86_copies1814 a h).2.2.2.2.2.2.2.1
  have e_936_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row936 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_936_9
  simp only [← c58053, ← c58054, ← c58055] at e_936_9
  have hr := e_936_9
  linear_combination hr

theorem publicBatchWrapper86_f14977 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 936 43) = a (.wire 78 15) * a (.virt 15063) := by
  have c58056 := (publicBatchWrapper86_copies1814 a h).2.2.2.2.2.2.2.2.1
  have c58057 := (publicBatchWrapper86_copies1814 a h).2.2.2.2.2.2.2.2.2.1
  have c58058 := (publicBatchWrapper86_copies1814 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_936_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row936 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_936_10
  simp only [← c58056, ← c58057, ← c58058] at e_936_10
  have hr := e_936_10
  linear_combination hr

theorem publicBatchWrapper86_f14978 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 936 47) = a (.wire 78 15) * a (.virt 15064) := by
  have c58059 := (publicBatchWrapper86_copies1814 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c58060 := (publicBatchWrapper86_copies1814 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58061 := (publicBatchWrapper86_copies1814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_936_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row936 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_936_11
  simp only [← c58059, ← c58060, ← c58061] at e_936_11
  have hr := e_936_11
  linear_combination hr

theorem publicBatchWrapper86_f14979 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 936 51) = a (.wire 78 15) * a (.virt 15065) := by
  have c58062 := (publicBatchWrapper86_copies1814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58063 := (publicBatchWrapper86_copies1814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58064 := (publicBatchWrapper86_copies1814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_936_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row936 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_936_12
  simp only [← c58062, ← c58063, ← c58064] at e_936_12
  have hr := e_936_12
  linear_combination hr

theorem publicBatchWrapper86_f14980 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 936 55) = a (.wire 78 15) * a (.virt 15066) := by
  have c58065 := (publicBatchWrapper86_copies1814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58066 := (publicBatchWrapper86_copies1814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58067 := (publicBatchWrapper86_copies1814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_936_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row936 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_936_13
  simp only [← c58065, ← c58066, ← c58067] at e_936_13
  have hr := e_936_13
  linear_combination hr

theorem publicBatchWrapper86_f14981 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 936 59) = a (.wire 78 15) * a (.virt 15067) := by
  have c58068 := (publicBatchWrapper86_copies1814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58069 := (publicBatchWrapper86_copies1814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58070 := (publicBatchWrapper86_copies1814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_936_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row936 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_936_14
  simp only [← c58068, ← c58069, ← c58070] at e_936_14
  have hr := e_936_14
  linear_combination hr

theorem publicBatchWrapper86_f14982 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 936 63) = a (.wire 78 15) * a (.virt 15068) := by
  have c58071 := (publicBatchWrapper86_copies1814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58072 := (publicBatchWrapper86_copies1814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58073 := (publicBatchWrapper86_copies1814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_936_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row936 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_936_15
  simp only [← c58071, ← c58072, ← c58073] at e_936_15
  have hr := e_936_15
  linear_combination hr

theorem publicBatchWrapper86_f14983 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 936 67) = a (.wire 78 15) * a (.virt 15069) := by
  have c58074 := (publicBatchWrapper86_copies1814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58075 := (publicBatchWrapper86_copies1814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58076 := (publicBatchWrapper86_copies1814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_936_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row936 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_936_16
  simp only [← c58074, ← c58075, ← c58076] at e_936_16
  have hr := e_936_16
  linear_combination hr

theorem publicBatchWrapper86_f14984 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 936 71) = a (.wire 78 15) * a (.virt 15070) := by
  have c58077 := (publicBatchWrapper86_copies1814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58078 := (publicBatchWrapper86_copies1814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58079 := (publicBatchWrapper86_copies1814 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_936_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row936 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_936_17
  simp only [← c58077, ← c58078, ← c58079] at e_936_17
  have hr := e_936_17
  linear_combination hr

theorem publicBatchWrapper86_f14985 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 936 75) = a (.wire 78 15) * a (.virt 15071) := by
  have c58080 := (publicBatchWrapper86_copies1815 a h).1
  have c58081 := (publicBatchWrapper86_copies1815 a h).2.1
  have c58082 := (publicBatchWrapper86_copies1815 a h).2.2.1
  have e_936_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row936 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_936_18
  simp only [← c58080, ← c58081, ← c58082] at e_936_18
  have hr := e_936_18
  linear_combination hr

theorem publicBatchWrapper86_f14986 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 936 79) = a (.wire 78 15) * a (.virt 15072) := by
  have c58083 := (publicBatchWrapper86_copies1815 a h).2.2.2.1
  have c58084 := (publicBatchWrapper86_copies1815 a h).2.2.2.2.1
  have c58085 := (publicBatchWrapper86_copies1815 a h).2.2.2.2.2.1
  have e_936_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row936 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_936_19
  simp only [← c58083, ← c58084, ← c58085] at e_936_19
  have hr := e_936_19
  linear_combination hr

theorem publicBatchWrapper86_f14987 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 937 3) = a (.wire 78 15) * a (.virt 15073) := by
  have c58086 := (publicBatchWrapper86_copies1815 a h).2.2.2.2.2.2.1
  have c58087 := (publicBatchWrapper86_copies1815 a h).2.2.2.2.2.2.2.1
  have c58088 := (publicBatchWrapper86_copies1815 a h).2.2.2.2.2.2.2.2.1
  have e_937_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row937 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_937_0
  simp only [← c58086, ← c58087, ← c58088] at e_937_0
  have hr := e_937_0
  linear_combination hr

theorem publicBatchWrapper86_f14988 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 937 7) = a (.wire 78 15) * a (.virt 15074) := by
  have c58089 := (publicBatchWrapper86_copies1815 a h).2.2.2.2.2.2.2.2.2.1
  have c58090 := (publicBatchWrapper86_copies1815 a h).2.2.2.2.2.2.2.2.2.2.1
  have c58091 := (publicBatchWrapper86_copies1815 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_937_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row937 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_937_1
  simp only [← c58089, ← c58090, ← c58091] at e_937_1
  have hr := e_937_1
  linear_combination hr

theorem publicBatchWrapper86_f14989 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 937 11) = a (.wire 78 15) * a (.virt 15075) := by
  have c58092 := (publicBatchWrapper86_copies1815 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58093 := (publicBatchWrapper86_copies1815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58094 := (publicBatchWrapper86_copies1815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_937_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row937 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_937_2
  simp only [← c58092, ← c58093, ← c58094] at e_937_2
  have hr := e_937_2
  linear_combination hr

theorem publicBatchWrapper86_f14990 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 937 15) = a (.wire 78 15) * a (.virt 15076) := by
  have c58095 := (publicBatchWrapper86_copies1815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58096 := (publicBatchWrapper86_copies1815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58097 := (publicBatchWrapper86_copies1815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_937_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row937 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_937_3
  simp only [← c58095, ← c58096, ← c58097] at e_937_3
  have hr := e_937_3
  linear_combination hr

theorem publicBatchWrapper86_f14991 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 937 19) = a (.wire 78 15) * a (.virt 15077) := by
  have c58098 := (publicBatchWrapper86_copies1815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58099 := (publicBatchWrapper86_copies1815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58100 := (publicBatchWrapper86_copies1815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_937_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row937 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_937_4
  simp only [← c58098, ← c58099, ← c58100] at e_937_4
  have hr := e_937_4
  linear_combination hr

theorem publicBatchWrapper86_f14992 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 937 23) = a (.wire 78 15) * a (.virt 15078) := by
  have c58101 := (publicBatchWrapper86_copies1815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58102 := (publicBatchWrapper86_copies1815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58103 := (publicBatchWrapper86_copies1815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_937_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row937 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_937_5
  simp only [← c58101, ← c58102, ← c58103] at e_937_5
  have hr := e_937_5
  linear_combination hr

theorem publicBatchWrapper86_f14993 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 937 27) = a (.wire 78 15) * a (.virt 15079) := by
  have c58104 := (publicBatchWrapper86_copies1815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58105 := (publicBatchWrapper86_copies1815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58106 := (publicBatchWrapper86_copies1815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_937_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row937 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_937_6
  simp only [← c58104, ← c58105, ← c58106] at e_937_6
  have hr := e_937_6
  linear_combination hr

theorem publicBatchWrapper86_f14994 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 937 31) = a (.wire 78 15) * a (.virt 15080) := by
  have c58107 := (publicBatchWrapper86_copies1815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58108 := (publicBatchWrapper86_copies1815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58109 := (publicBatchWrapper86_copies1815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_937_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row937 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_937_7
  simp only [← c58107, ← c58108, ← c58109] at e_937_7
  have hr := e_937_7
  linear_combination hr

theorem publicBatchWrapper86_f14995 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 937 35) = a (.wire 78 15) * a (.virt 15081) := by
  have c58110 := (publicBatchWrapper86_copies1815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58111 := (publicBatchWrapper86_copies1815 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c58112 := (publicBatchWrapper86_copies1816 a h).1
  have e_937_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row937 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_937_8
  simp only [← c58110, ← c58111, ← c58112] at e_937_8
  have hr := e_937_8
  linear_combination hr

theorem publicBatchWrapper86_f14996 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 937 39) = a (.wire 78 15) * a (.virt 15082) := by
  have c58113 := (publicBatchWrapper86_copies1816 a h).2.1
  have c58114 := (publicBatchWrapper86_copies1816 a h).2.2.1
  have c58115 := (publicBatchWrapper86_copies1816 a h).2.2.2.1
  have e_937_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row937 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_937_9
  simp only [← c58113, ← c58114, ← c58115] at e_937_9
  have hr := e_937_9
  linear_combination hr

theorem publicBatchWrapper86_f14997 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 937 43) = a (.wire 78 15) * a (.virt 15083) := by
  have c58116 := (publicBatchWrapper86_copies1816 a h).2.2.2.2.1
  have c58117 := (publicBatchWrapper86_copies1816 a h).2.2.2.2.2.1
  have c58118 := (publicBatchWrapper86_copies1816 a h).2.2.2.2.2.2.1
  have e_937_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row937 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_937_10
  simp only [← c58116, ← c58117, ← c58118] at e_937_10
  have hr := e_937_10
  linear_combination hr

theorem publicBatchWrapper86_f14998 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 937 47) = a (.wire 78 15) * a (.virt 15084) := by
  have c58119 := (publicBatchWrapper86_copies1816 a h).2.2.2.2.2.2.2.1
  have c58120 := (publicBatchWrapper86_copies1816 a h).2.2.2.2.2.2.2.2.1
  have c58121 := (publicBatchWrapper86_copies1816 a h).2.2.2.2.2.2.2.2.2.1
  have e_937_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row937 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_937_11
  simp only [← c58119, ← c58120, ← c58121] at e_937_11
  have hr := e_937_11
  linear_combination hr

theorem publicBatchWrapper86_f14999 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 937 51) = a (.wire 78 15) * a (.virt 15085) := by
  have c58122 := (publicBatchWrapper86_copies1816 a h).2.2.2.2.2.2.2.2.2.2.1
  have c58123 := (publicBatchWrapper86_copies1816 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c58124 := (publicBatchWrapper86_copies1816 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_937_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row937 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_937_12
  simp only [← c58122, ← c58123, ← c58124] at e_937_12
  have hr := e_937_12
  linear_combination hr

theorem publicBatchWrapper86_f15000 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 937 55) = a (.wire 78 15) * a (.virt 15086) := by
  have c58125 := (publicBatchWrapper86_copies1816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58126 := (publicBatchWrapper86_copies1816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58127 := (publicBatchWrapper86_copies1816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_937_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row937 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_937_13
  simp only [← c58125, ← c58126, ← c58127] at e_937_13
  have hr := e_937_13
  linear_combination hr

theorem publicBatchWrapper86_f15001 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 937 59) = a (.wire 78 15) * a (.virt 15087) := by
  have c58128 := (publicBatchWrapper86_copies1816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58129 := (publicBatchWrapper86_copies1816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58130 := (publicBatchWrapper86_copies1816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_937_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row937 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_937_14
  simp only [← c58128, ← c58129, ← c58130] at e_937_14
  have hr := e_937_14
  linear_combination hr

theorem publicBatchWrapper86_f15002 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 937 63) = a (.wire 78 15) * a (.virt 15088) := by
  have c58131 := (publicBatchWrapper86_copies1816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58132 := (publicBatchWrapper86_copies1816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58133 := (publicBatchWrapper86_copies1816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_937_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row937 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_937_15
  simp only [← c58131, ← c58132, ← c58133] at e_937_15
  have hr := e_937_15
  linear_combination hr

theorem publicBatchWrapper86_f15003 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 937 67) = a (.wire 78 15) * a (.virt 15089) := by
  have c58134 := (publicBatchWrapper86_copies1816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58135 := (publicBatchWrapper86_copies1816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58136 := (publicBatchWrapper86_copies1816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_937_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row937 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_937_16
  simp only [← c58134, ← c58135, ← c58136] at e_937_16
  have hr := e_937_16
  linear_combination hr

theorem publicBatchWrapper86_f15004 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 937 71) = a (.wire 78 15) * a (.virt 15090) := by
  have c58137 := (publicBatchWrapper86_copies1816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58138 := (publicBatchWrapper86_copies1816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58139 := (publicBatchWrapper86_copies1816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_937_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row937 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_937_17
  simp only [← c58137, ← c58138, ← c58139] at e_937_17
  have hr := e_937_17
  linear_combination hr

theorem publicBatchWrapper86_f15005 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 937 75) = a (.wire 78 15) * a (.virt 15091) := by
  have c58140 := (publicBatchWrapper86_copies1816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58141 := (publicBatchWrapper86_copies1816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58142 := (publicBatchWrapper86_copies1816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_937_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row937 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_937_18
  simp only [← c58140, ← c58141, ← c58142] at e_937_18
  have hr := e_937_18
  linear_combination hr

theorem publicBatchWrapper86_f15006 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 937 79) = a (.wire 78 15) * a (.virt 15092) := by
  have c58143 := (publicBatchWrapper86_copies1816 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c58144 := (publicBatchWrapper86_copies1817 a h).1
  have c58145 := (publicBatchWrapper86_copies1817 a h).2.1
  have e_937_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row937 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_937_19
  simp only [← c58143, ← c58144, ← c58145] at e_937_19
  have hr := e_937_19
  linear_combination hr

theorem publicBatchWrapper86_f15007 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 938 3) = a (.wire 78 15) * a (.virt 15093) := by
  have c58146 := (publicBatchWrapper86_copies1817 a h).2.2.1
  have c58147 := (publicBatchWrapper86_copies1817 a h).2.2.2.1
  have c58148 := (publicBatchWrapper86_copies1817 a h).2.2.2.2.1
  have e_938_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row938 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_938_0
  simp only [← c58146, ← c58147, ← c58148] at e_938_0
  have hr := e_938_0
  linear_combination hr

theorem publicBatchWrapper86_f15008 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 938 7) = a (.wire 78 15) * a (.virt 15094) := by
  have c58149 := (publicBatchWrapper86_copies1817 a h).2.2.2.2.2.1
  have c58150 := (publicBatchWrapper86_copies1817 a h).2.2.2.2.2.2.1
  have c58151 := (publicBatchWrapper86_copies1817 a h).2.2.2.2.2.2.2.1
  have e_938_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row938 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_938_1
  simp only [← c58149, ← c58150, ← c58151] at e_938_1
  have hr := e_938_1
  linear_combination hr

theorem publicBatchWrapper86_f15009 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 938 11) = a (.wire 78 15) * a (.virt 15095) := by
  have c58152 := (publicBatchWrapper86_copies1817 a h).2.2.2.2.2.2.2.2.1
  have c58153 := (publicBatchWrapper86_copies1817 a h).2.2.2.2.2.2.2.2.2.1
  have c58154 := (publicBatchWrapper86_copies1817 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_938_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row938 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_938_2
  simp only [← c58152, ← c58153, ← c58154] at e_938_2
  have hr := e_938_2
  linear_combination hr

theorem publicBatchWrapper86_f15010 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 938 15) = a (.wire 78 15) * a (.virt 15096) := by
  have c58155 := (publicBatchWrapper86_copies1817 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c58156 := (publicBatchWrapper86_copies1817 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58157 := (publicBatchWrapper86_copies1817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_938_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row938 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_938_3
  simp only [← c58155, ← c58156, ← c58157] at e_938_3
  have hr := e_938_3
  linear_combination hr

theorem publicBatchWrapper86_f15011 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 938 19) = a (.wire 78 15) * a (.virt 15097) := by
  have c58158 := (publicBatchWrapper86_copies1817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58159 := (publicBatchWrapper86_copies1817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58160 := (publicBatchWrapper86_copies1817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_938_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row938 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_938_4
  simp only [← c58158, ← c58159, ← c58160] at e_938_4
  have hr := e_938_4
  linear_combination hr

theorem publicBatchWrapper86_f15012 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 938 23) = a (.wire 78 15) * a (.virt 15098) := by
  have c58161 := (publicBatchWrapper86_copies1817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58162 := (publicBatchWrapper86_copies1817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58163 := (publicBatchWrapper86_copies1817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_938_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row938 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_938_5
  simp only [← c58161, ← c58162, ← c58163] at e_938_5
  have hr := e_938_5
  linear_combination hr

theorem publicBatchWrapper86_f15013 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 938 27) = a (.wire 78 15) * a (.virt 15099) := by
  have c58164 := (publicBatchWrapper86_copies1817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58165 := (publicBatchWrapper86_copies1817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58166 := (publicBatchWrapper86_copies1817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_938_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row938 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_938_6
  simp only [← c58164, ← c58165, ← c58166] at e_938_6
  have hr := e_938_6
  linear_combination hr

theorem publicBatchWrapper86_f15014 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 938 31) = a (.wire 78 15) * a (.virt 15100) := by
  have c58167 := (publicBatchWrapper86_copies1817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58168 := (publicBatchWrapper86_copies1817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58169 := (publicBatchWrapper86_copies1817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_938_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row938 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_938_7
  simp only [← c58167, ← c58168, ← c58169] at e_938_7
  have hr := e_938_7
  linear_combination hr

theorem publicBatchWrapper86_f15015 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 938 35) = a (.wire 78 15) * a (.virt 15101) := by
  have c58170 := (publicBatchWrapper86_copies1817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58171 := (publicBatchWrapper86_copies1817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58172 := (publicBatchWrapper86_copies1817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_938_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row938 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_938_8
  simp only [← c58170, ← c58171, ← c58172] at e_938_8
  have hr := e_938_8
  linear_combination hr

theorem publicBatchWrapper86_f15016 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 938 39) = a (.wire 78 15) * a (.virt 15102) := by
  have c58173 := (publicBatchWrapper86_copies1817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58174 := (publicBatchWrapper86_copies1817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58175 := (publicBatchWrapper86_copies1817 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_938_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row938 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_938_9
  simp only [← c58173, ← c58174, ← c58175] at e_938_9
  have hr := e_938_9
  linear_combination hr

theorem publicBatchWrapper86_f15017 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 938 43) = a (.wire 78 15) * a (.virt 15103) := by
  have c58176 := (publicBatchWrapper86_copies1818 a h).1
  have c58177 := (publicBatchWrapper86_copies1818 a h).2.1
  have c58178 := (publicBatchWrapper86_copies1818 a h).2.2.1
  have e_938_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row938 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_938_10
  simp only [← c58176, ← c58177, ← c58178] at e_938_10
  have hr := e_938_10
  linear_combination hr

theorem publicBatchWrapper86_f15018 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 938 47) = a (.wire 78 15) * a (.virt 15104) := by
  have c58179 := (publicBatchWrapper86_copies1818 a h).2.2.2.1
  have c58180 := (publicBatchWrapper86_copies1818 a h).2.2.2.2.1
  have c58181 := (publicBatchWrapper86_copies1818 a h).2.2.2.2.2.1
  have e_938_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row938 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_938_11
  simp only [← c58179, ← c58180, ← c58181] at e_938_11
  have hr := e_938_11
  linear_combination hr

theorem publicBatchWrapper86_f15019 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 938 51) = a (.wire 78 15) * a (.virt 15105) := by
  have c58182 := (publicBatchWrapper86_copies1818 a h).2.2.2.2.2.2.1
  have c58183 := (publicBatchWrapper86_copies1818 a h).2.2.2.2.2.2.2.1
  have c58184 := (publicBatchWrapper86_copies1818 a h).2.2.2.2.2.2.2.2.1
  have e_938_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row938 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_938_12
  simp only [← c58182, ← c58183, ← c58184] at e_938_12
  have hr := e_938_12
  linear_combination hr

theorem publicBatchWrapper86_f15020 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 938 55) = a (.wire 78 15) * a (.virt 15106) := by
  have c58185 := (publicBatchWrapper86_copies1818 a h).2.2.2.2.2.2.2.2.2.1
  have c58186 := (publicBatchWrapper86_copies1818 a h).2.2.2.2.2.2.2.2.2.2.1
  have c58187 := (publicBatchWrapper86_copies1818 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_938_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row938 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_938_13
  simp only [← c58185, ← c58186, ← c58187] at e_938_13
  have hr := e_938_13
  linear_combination hr

theorem publicBatchWrapper86_f15021 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 938 59) = a (.wire 78 15) * a (.virt 15107) := by
  have c58188 := (publicBatchWrapper86_copies1818 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58189 := (publicBatchWrapper86_copies1818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58190 := (publicBatchWrapper86_copies1818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_938_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row938 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_938_14
  simp only [← c58188, ← c58189, ← c58190] at e_938_14
  have hr := e_938_14
  linear_combination hr

theorem publicBatchWrapper86_f15022 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 938 63) = a (.wire 78 15) * a (.virt 15108) := by
  have c58191 := (publicBatchWrapper86_copies1818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58192 := (publicBatchWrapper86_copies1818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58193 := (publicBatchWrapper86_copies1818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_938_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row938 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_938_15
  simp only [← c58191, ← c58192, ← c58193] at e_938_15
  have hr := e_938_15
  linear_combination hr

theorem publicBatchWrapper86_f15023 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 938 67) = a (.wire 78 15) * a (.virt 15109) := by
  have c58194 := (publicBatchWrapper86_copies1818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58195 := (publicBatchWrapper86_copies1818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58196 := (publicBatchWrapper86_copies1818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_938_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row938 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_938_16
  simp only [← c58194, ← c58195, ← c58196] at e_938_16
  have hr := e_938_16
  linear_combination hr

theorem publicBatchWrapper86_f15024 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 938 71) = a (.wire 78 15) * a (.virt 15110) := by
  have c58197 := (publicBatchWrapper86_copies1818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58198 := (publicBatchWrapper86_copies1818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58199 := (publicBatchWrapper86_copies1818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_938_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row938 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_938_17
  simp only [← c58197, ← c58198, ← c58199] at e_938_17
  have hr := e_938_17
  linear_combination hr

theorem publicBatchWrapper86_f15025 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 938 75) = a (.wire 78 15) * a (.virt 15111) := by
  have c58200 := (publicBatchWrapper86_copies1818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58201 := (publicBatchWrapper86_copies1818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58202 := (publicBatchWrapper86_copies1818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_938_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row938 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_938_18
  simp only [← c58200, ← c58201, ← c58202] at e_938_18
  have hr := e_938_18
  linear_combination hr

theorem publicBatchWrapper86_f15026 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 938 79) = a (.wire 78 15) * a (.virt 15112) := by
  have c58203 := (publicBatchWrapper86_copies1818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58204 := (publicBatchWrapper86_copies1818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58205 := (publicBatchWrapper86_copies1818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_938_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row938 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_938_19
  simp only [← c58203, ← c58204, ← c58205] at e_938_19
  have hr := e_938_19
  linear_combination hr

theorem publicBatchWrapper86_f15027 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 939 3) = a (.wire 78 15) * a (.virt 15113) := by
  have c58206 := (publicBatchWrapper86_copies1818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58207 := (publicBatchWrapper86_copies1818 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c58208 := (publicBatchWrapper86_copies1819 a h).1
  have e_939_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row939 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_939_0
  simp only [← c58206, ← c58207, ← c58208] at e_939_0
  have hr := e_939_0
  linear_combination hr

theorem publicBatchWrapper86_f15028 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 939 7) = a (.wire 78 15) * a (.virt 15114) := by
  have c58209 := (publicBatchWrapper86_copies1819 a h).2.1
  have c58210 := (publicBatchWrapper86_copies1819 a h).2.2.1
  have c58211 := (publicBatchWrapper86_copies1819 a h).2.2.2.1
  have e_939_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row939 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_939_1
  simp only [← c58209, ← c58210, ← c58211] at e_939_1
  have hr := e_939_1
  linear_combination hr

theorem publicBatchWrapper86_f15029 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 939 11) = a (.wire 78 15) * a (.virt 15115) := by
  have c58212 := (publicBatchWrapper86_copies1819 a h).2.2.2.2.1
  have c58213 := (publicBatchWrapper86_copies1819 a h).2.2.2.2.2.1
  have c58214 := (publicBatchWrapper86_copies1819 a h).2.2.2.2.2.2.1
  have e_939_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row939 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_939_2
  simp only [← c58212, ← c58213, ← c58214] at e_939_2
  have hr := e_939_2
  linear_combination hr

theorem publicBatchWrapper86_f15030 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 939 15) = a (.wire 78 15) * a (.virt 15116) := by
  have c58215 := (publicBatchWrapper86_copies1819 a h).2.2.2.2.2.2.2.1
  have c58216 := (publicBatchWrapper86_copies1819 a h).2.2.2.2.2.2.2.2.1
  have c58217 := (publicBatchWrapper86_copies1819 a h).2.2.2.2.2.2.2.2.2.1
  have e_939_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row939 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_939_3
  simp only [← c58215, ← c58216, ← c58217] at e_939_3
  have hr := e_939_3
  linear_combination hr

theorem publicBatchWrapper86_f15031 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 939 19) = a (.wire 78 15) * a (.virt 15117) := by
  have c58218 := (publicBatchWrapper86_copies1819 a h).2.2.2.2.2.2.2.2.2.2.1
  have c58219 := (publicBatchWrapper86_copies1819 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c58220 := (publicBatchWrapper86_copies1819 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_939_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row939 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_939_4
  simp only [← c58218, ← c58219, ← c58220] at e_939_4
  have hr := e_939_4
  linear_combination hr

theorem publicBatchWrapper86_f15032 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 939 23) = a (.wire 78 15) * a (.virt 15118) := by
  have c58221 := (publicBatchWrapper86_copies1819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58222 := (publicBatchWrapper86_copies1819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58223 := (publicBatchWrapper86_copies1819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_939_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row939 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_939_5
  simp only [← c58221, ← c58222, ← c58223] at e_939_5
  have hr := e_939_5
  linear_combination hr

theorem publicBatchWrapper86_f15033 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 939 27) = a (.wire 78 15) * a (.virt 15119) := by
  have c58224 := (publicBatchWrapper86_copies1819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58225 := (publicBatchWrapper86_copies1819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58226 := (publicBatchWrapper86_copies1819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_939_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row939 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_939_6
  simp only [← c58224, ← c58225, ← c58226] at e_939_6
  have hr := e_939_6
  linear_combination hr

theorem publicBatchWrapper86_f15034 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 939 31) = a (.wire 78 15) * a (.virt 15120) := by
  have c58227 := (publicBatchWrapper86_copies1819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58228 := (publicBatchWrapper86_copies1819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58229 := (publicBatchWrapper86_copies1819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_939_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row939 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_939_7
  simp only [← c58227, ← c58228, ← c58229] at e_939_7
  have hr := e_939_7
  linear_combination hr

theorem publicBatchWrapper86_f15035 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 939 35) = a (.wire 78 15) * a (.virt 15121) := by
  have c58230 := (publicBatchWrapper86_copies1819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58231 := (publicBatchWrapper86_copies1819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58232 := (publicBatchWrapper86_copies1819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_939_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row939 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_939_8
  simp only [← c58230, ← c58231, ← c58232] at e_939_8
  have hr := e_939_8
  linear_combination hr

theorem publicBatchWrapper86_f15036 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 939 39) = a (.wire 78 15) * a (.virt 15122) := by
  have c58233 := (publicBatchWrapper86_copies1819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58234 := (publicBatchWrapper86_copies1819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58235 := (publicBatchWrapper86_copies1819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_939_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row939 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_939_9
  simp only [← c58233, ← c58234, ← c58235] at e_939_9
  have hr := e_939_9
  linear_combination hr

theorem publicBatchWrapper86_f15037 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 939 43) = a (.wire 78 15) * a (.virt 15123) := by
  have c58236 := (publicBatchWrapper86_copies1819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58237 := (publicBatchWrapper86_copies1819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58238 := (publicBatchWrapper86_copies1819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_939_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row939 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_939_10
  simp only [← c58236, ← c58237, ← c58238] at e_939_10
  have hr := e_939_10
  linear_combination hr

theorem publicBatchWrapper86_f15038 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 939 47) = a (.wire 78 15) * a (.virt 15124) := by
  have c58239 := (publicBatchWrapper86_copies1819 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c58240 := (publicBatchWrapper86_copies1820 a h).1
  have c58241 := (publicBatchWrapper86_copies1820 a h).2.1
  have e_939_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row939 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_939_11
  simp only [← c58239, ← c58240, ← c58241] at e_939_11
  have hr := e_939_11
  linear_combination hr

theorem publicBatchWrapper86_f15039 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 939 51) = a (.wire 78 15) * a (.virt 15125) := by
  have c58242 := (publicBatchWrapper86_copies1820 a h).2.2.1
  have c58243 := (publicBatchWrapper86_copies1820 a h).2.2.2.1
  have c58244 := (publicBatchWrapper86_copies1820 a h).2.2.2.2.1
  have e_939_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row939 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_939_12
  simp only [← c58242, ← c58243, ← c58244] at e_939_12
  have hr := e_939_12
  linear_combination hr

theorem publicBatchWrapper86_f15040 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 939 55) = a (.wire 78 15) * a (.virt 15126) := by
  have c58245 := (publicBatchWrapper86_copies1820 a h).2.2.2.2.2.1
  have c58246 := (publicBatchWrapper86_copies1820 a h).2.2.2.2.2.2.1
  have c58247 := (publicBatchWrapper86_copies1820 a h).2.2.2.2.2.2.2.1
  have e_939_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row939 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_939_13
  simp only [← c58245, ← c58246, ← c58247] at e_939_13
  have hr := e_939_13
  linear_combination hr

theorem publicBatchWrapper86_f15041 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 939 59) = a (.wire 78 15) * a (.virt 15127) := by
  have c58248 := (publicBatchWrapper86_copies1820 a h).2.2.2.2.2.2.2.2.1
  have c58249 := (publicBatchWrapper86_copies1820 a h).2.2.2.2.2.2.2.2.2.1
  have c58250 := (publicBatchWrapper86_copies1820 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_939_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row939 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_939_14
  simp only [← c58248, ← c58249, ← c58250] at e_939_14
  have hr := e_939_14
  linear_combination hr

theorem publicBatchWrapper86_f15042 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 939 63) = a (.wire 78 15) * a (.virt 15128) := by
  have c58251 := (publicBatchWrapper86_copies1820 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c58252 := (publicBatchWrapper86_copies1820 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58253 := (publicBatchWrapper86_copies1820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_939_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row939 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_939_15
  simp only [← c58251, ← c58252, ← c58253] at e_939_15
  have hr := e_939_15
  linear_combination hr

theorem publicBatchWrapper86_f15043 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 939 67) = a (.wire 78 15) * a (.virt 15129) := by
  have c58254 := (publicBatchWrapper86_copies1820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58255 := (publicBatchWrapper86_copies1820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58256 := (publicBatchWrapper86_copies1820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_939_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row939 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_939_16
  simp only [← c58254, ← c58255, ← c58256] at e_939_16
  have hr := e_939_16
  linear_combination hr

theorem publicBatchWrapper86_f15044 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 939 71) = a (.wire 78 15) * a (.virt 15130) := by
  have c58257 := (publicBatchWrapper86_copies1820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58258 := (publicBatchWrapper86_copies1820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58259 := (publicBatchWrapper86_copies1820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_939_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row939 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_939_17
  simp only [← c58257, ← c58258, ← c58259] at e_939_17
  have hr := e_939_17
  linear_combination hr

theorem publicBatchWrapper86_f15045 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 939 75) = a (.wire 78 15) * a (.virt 15131) := by
  have c58260 := (publicBatchWrapper86_copies1820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58261 := (publicBatchWrapper86_copies1820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58262 := (publicBatchWrapper86_copies1820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_939_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row939 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_939_18
  simp only [← c58260, ← c58261, ← c58262] at e_939_18
  have hr := e_939_18
  linear_combination hr

theorem publicBatchWrapper86_f15046 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 939 79) = a (.wire 78 15) * a (.virt 15132) := by
  have c58263 := (publicBatchWrapper86_copies1820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58264 := (publicBatchWrapper86_copies1820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58265 := (publicBatchWrapper86_copies1820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_939_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row939 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_939_19
  simp only [← c58263, ← c58264, ← c58265] at e_939_19
  have hr := e_939_19
  linear_combination hr

theorem publicBatchWrapper86_f15047 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 940 3) = a (.wire 78 15) * a (.virt 15133) := by
  have c58266 := (publicBatchWrapper86_copies1820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58267 := (publicBatchWrapper86_copies1820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58268 := (publicBatchWrapper86_copies1820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_940_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row940 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_940_0
  simp only [← c58266, ← c58267, ← c58268] at e_940_0
  have hr := e_940_0
  linear_combination hr

theorem publicBatchWrapper86_f15048 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 940 7) = a (.wire 78 15) * a (.virt 15134) := by
  have c58269 := (publicBatchWrapper86_copies1820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58270 := (publicBatchWrapper86_copies1820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58271 := (publicBatchWrapper86_copies1820 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_940_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row940 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_940_1
  simp only [← c58269, ← c58270, ← c58271] at e_940_1
  have hr := e_940_1
  linear_combination hr

theorem publicBatchWrapper86_f15049 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 940 11) = a (.wire 78 15) * a (.virt 15135) := by
  have c58272 := (publicBatchWrapper86_copies1821 a h).1
  have c58273 := (publicBatchWrapper86_copies1821 a h).2.1
  have c58274 := (publicBatchWrapper86_copies1821 a h).2.2.1
  have e_940_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row940 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_940_2
  simp only [← c58272, ← c58273, ← c58274] at e_940_2
  have hr := e_940_2
  linear_combination hr

theorem publicBatchWrapper86_f15050 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 940 15) = a (.wire 78 15) * a (.virt 15136) := by
  have c58275 := (publicBatchWrapper86_copies1821 a h).2.2.2.1
  have c58276 := (publicBatchWrapper86_copies1821 a h).2.2.2.2.1
  have c58277 := (publicBatchWrapper86_copies1821 a h).2.2.2.2.2.1
  have e_940_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row940 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_940_3
  simp only [← c58275, ← c58276, ← c58277] at e_940_3
  have hr := e_940_3
  linear_combination hr

theorem publicBatchWrapper86_f15051 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 940 19) = a (.wire 78 15) * a (.virt 15137) := by
  have c58278 := (publicBatchWrapper86_copies1821 a h).2.2.2.2.2.2.1
  have c58279 := (publicBatchWrapper86_copies1821 a h).2.2.2.2.2.2.2.1
  have c58280 := (publicBatchWrapper86_copies1821 a h).2.2.2.2.2.2.2.2.1
  have e_940_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row940 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_940_4
  simp only [← c58278, ← c58279, ← c58280] at e_940_4
  have hr := e_940_4
  linear_combination hr

theorem publicBatchWrapper86_f15052 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 940 23) = a (.wire 78 15) * a (.virt 15138) := by
  have c58281 := (publicBatchWrapper86_copies1821 a h).2.2.2.2.2.2.2.2.2.1
  have c58282 := (publicBatchWrapper86_copies1821 a h).2.2.2.2.2.2.2.2.2.2.1
  have c58283 := (publicBatchWrapper86_copies1821 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_940_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row940 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_940_5
  simp only [← c58281, ← c58282, ← c58283] at e_940_5
  have hr := e_940_5
  linear_combination hr

theorem publicBatchWrapper86_f15053 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 940 27) = a (.wire 78 15) * a (.virt 15139) := by
  have c58284 := (publicBatchWrapper86_copies1821 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58285 := (publicBatchWrapper86_copies1821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58286 := (publicBatchWrapper86_copies1821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_940_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row940 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_940_6
  simp only [← c58284, ← c58285, ← c58286] at e_940_6
  have hr := e_940_6
  linear_combination hr

theorem publicBatchWrapper86_f15054 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 940 31) = a (.wire 78 15) * a (.virt 15140) := by
  have c58287 := (publicBatchWrapper86_copies1821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58288 := (publicBatchWrapper86_copies1821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58289 := (publicBatchWrapper86_copies1821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_940_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row940 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_940_7
  simp only [← c58287, ← c58288, ← c58289] at e_940_7
  have hr := e_940_7
  linear_combination hr

theorem publicBatchWrapper86_f15055 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 940 35) = a (.wire 78 15) * a (.virt 15141) := by
  have c58290 := (publicBatchWrapper86_copies1821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58291 := (publicBatchWrapper86_copies1821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58292 := (publicBatchWrapper86_copies1821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_940_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row940 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_940_8
  simp only [← c58290, ← c58291, ← c58292] at e_940_8
  have hr := e_940_8
  linear_combination hr

theorem publicBatchWrapper86_f15056 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 940 39) = a (.wire 78 15) * a (.virt 15142) := by
  have c58293 := (publicBatchWrapper86_copies1821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58294 := (publicBatchWrapper86_copies1821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58295 := (publicBatchWrapper86_copies1821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_940_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row940 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_940_9
  simp only [← c58293, ← c58294, ← c58295] at e_940_9
  have hr := e_940_9
  linear_combination hr

theorem publicBatchWrapper86_f15057 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 940 43) = a (.wire 78 15) * a (.virt 15143) := by
  have c58296 := (publicBatchWrapper86_copies1821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58297 := (publicBatchWrapper86_copies1821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58298 := (publicBatchWrapper86_copies1821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_940_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row940 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_940_10
  simp only [← c58296, ← c58297, ← c58298] at e_940_10
  have hr := e_940_10
  linear_combination hr

theorem publicBatchWrapper86_f15058 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 940 47) = a (.wire 78 15) * a (.virt 15144) := by
  have c58299 := (publicBatchWrapper86_copies1821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58300 := (publicBatchWrapper86_copies1821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58301 := (publicBatchWrapper86_copies1821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_940_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row940 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_940_11
  simp only [← c58299, ← c58300, ← c58301] at e_940_11
  have hr := e_940_11
  linear_combination hr

theorem publicBatchWrapper86_f15059 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 940 51) = a (.wire 78 15) * a (.virt 15145) := by
  have c58302 := (publicBatchWrapper86_copies1821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58303 := (publicBatchWrapper86_copies1821 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c58304 := (publicBatchWrapper86_copies1822 a h).1
  have e_940_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row940 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_940_12
  simp only [← c58302, ← c58303, ← c58304] at e_940_12
  have hr := e_940_12
  linear_combination hr

theorem publicBatchWrapper86_f15060 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 940 55) = a (.wire 78 15) * a (.virt 15146) := by
  have c58305 := (publicBatchWrapper86_copies1822 a h).2.1
  have c58306 := (publicBatchWrapper86_copies1822 a h).2.2.1
  have c58307 := (publicBatchWrapper86_copies1822 a h).2.2.2.1
  have e_940_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row940 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_940_13
  simp only [← c58305, ← c58306, ← c58307] at e_940_13
  have hr := e_940_13
  linear_combination hr

theorem publicBatchWrapper86_f15061 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 940 59) = a (.wire 78 15) * a (.virt 15147) := by
  have c58308 := (publicBatchWrapper86_copies1822 a h).2.2.2.2.1
  have c58309 := (publicBatchWrapper86_copies1822 a h).2.2.2.2.2.1
  have c58310 := (publicBatchWrapper86_copies1822 a h).2.2.2.2.2.2.1
  have e_940_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row940 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_940_14
  simp only [← c58308, ← c58309, ← c58310] at e_940_14
  have hr := e_940_14
  linear_combination hr

theorem publicBatchWrapper86_f15062 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 940 63) = a (.wire 78 15) * a (.virt 15148) := by
  have c58311 := (publicBatchWrapper86_copies1822 a h).2.2.2.2.2.2.2.1
  have c58312 := (publicBatchWrapper86_copies1822 a h).2.2.2.2.2.2.2.2.1
  have c58313 := (publicBatchWrapper86_copies1822 a h).2.2.2.2.2.2.2.2.2.1
  have e_940_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row940 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_940_15
  simp only [← c58311, ← c58312, ← c58313] at e_940_15
  have hr := e_940_15
  linear_combination hr

theorem publicBatchWrapper86_f15063 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 940 67) = a (.wire 78 15) * a (.virt 15149) := by
  have c58314 := (publicBatchWrapper86_copies1822 a h).2.2.2.2.2.2.2.2.2.2.1
  have c58315 := (publicBatchWrapper86_copies1822 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c58316 := (publicBatchWrapper86_copies1822 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_940_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row940 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_940_16
  simp only [← c58314, ← c58315, ← c58316] at e_940_16
  have hr := e_940_16
  linear_combination hr

theorem publicBatchWrapper86_f15064 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 940 71) = a (.wire 78 15) * a (.virt 15150) := by
  have c58317 := (publicBatchWrapper86_copies1822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58318 := (publicBatchWrapper86_copies1822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58319 := (publicBatchWrapper86_copies1822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_940_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row940 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_940_17
  simp only [← c58317, ← c58318, ← c58319] at e_940_17
  have hr := e_940_17
  linear_combination hr

theorem publicBatchWrapper86_f15065 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 940 75) = a (.wire 78 15) * a (.virt 15151) := by
  have c58320 := (publicBatchWrapper86_copies1822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58321 := (publicBatchWrapper86_copies1822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58322 := (publicBatchWrapper86_copies1822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_940_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row940 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_940_18
  simp only [← c58320, ← c58321, ← c58322] at e_940_18
  have hr := e_940_18
  linear_combination hr

theorem publicBatchWrapper86_f15066 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 940 79) = a (.wire 78 15) * a (.virt 15152) := by
  have c58323 := (publicBatchWrapper86_copies1822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58324 := (publicBatchWrapper86_copies1822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58325 := (publicBatchWrapper86_copies1822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_940_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row940 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_940_19
  simp only [← c58323, ← c58324, ← c58325] at e_940_19
  have hr := e_940_19
  linear_combination hr

theorem publicBatchWrapper86_f15067 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 941 3) = a (.wire 78 15) * a (.virt 15153) := by
  have c58326 := (publicBatchWrapper86_copies1822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58327 := (publicBatchWrapper86_copies1822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58328 := (publicBatchWrapper86_copies1822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_941_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row941 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_941_0
  simp only [← c58326, ← c58327, ← c58328] at e_941_0
  have hr := e_941_0
  linear_combination hr

theorem publicBatchWrapper86_f15068 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 941 7) = a (.wire 78 15) * a (.virt 15154) := by
  have c58329 := (publicBatchWrapper86_copies1822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58330 := (publicBatchWrapper86_copies1822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58331 := (publicBatchWrapper86_copies1822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_941_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row941 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_941_1
  simp only [← c58329, ← c58330, ← c58331] at e_941_1
  have hr := e_941_1
  linear_combination hr

theorem publicBatchWrapper86_f15069 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 941 11) = a (.wire 78 15) * a (.virt 15155) := by
  have c58332 := (publicBatchWrapper86_copies1822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58333 := (publicBatchWrapper86_copies1822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58334 := (publicBatchWrapper86_copies1822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_941_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row941 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_941_2
  simp only [← c58332, ← c58333, ← c58334] at e_941_2
  have hr := e_941_2
  linear_combination hr

theorem publicBatchWrapper86_f15070 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 941 15) = a (.wire 78 15) * a (.virt 15156) := by
  have c58335 := (publicBatchWrapper86_copies1822 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c58336 := (publicBatchWrapper86_copies1823 a h).1
  have c58337 := (publicBatchWrapper86_copies1823 a h).2.1
  have e_941_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row941 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_941_3
  simp only [← c58335, ← c58336, ← c58337] at e_941_3
  have hr := e_941_3
  linear_combination hr

theorem publicBatchWrapper86_f15071 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 941 19) = a (.wire 78 15) * a (.virt 15157) := by
  have c58338 := (publicBatchWrapper86_copies1823 a h).2.2.1
  have c58339 := (publicBatchWrapper86_copies1823 a h).2.2.2.1
  have c58340 := (publicBatchWrapper86_copies1823 a h).2.2.2.2.1
  have e_941_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row941 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_941_4
  simp only [← c58338, ← c58339, ← c58340] at e_941_4
  have hr := e_941_4
  linear_combination hr

theorem publicBatchWrapper86_f15072 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 941 23) = a (.wire 78 15) * a (.virt 15158) := by
  have c58341 := (publicBatchWrapper86_copies1823 a h).2.2.2.2.2.1
  have c58342 := (publicBatchWrapper86_copies1823 a h).2.2.2.2.2.2.1
  have c58343 := (publicBatchWrapper86_copies1823 a h).2.2.2.2.2.2.2.1
  have e_941_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row941 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_941_5
  simp only [← c58341, ← c58342, ← c58343] at e_941_5
  have hr := e_941_5
  linear_combination hr

theorem publicBatchWrapper86_f15073 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 941 27) = a (.wire 78 15) * a (.virt 15159) := by
  have c58344 := (publicBatchWrapper86_copies1823 a h).2.2.2.2.2.2.2.2.1
  have c58345 := (publicBatchWrapper86_copies1823 a h).2.2.2.2.2.2.2.2.2.1
  have c58346 := (publicBatchWrapper86_copies1823 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_941_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row941 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_941_6
  simp only [← c58344, ← c58345, ← c58346] at e_941_6
  have hr := e_941_6
  linear_combination hr

theorem publicBatchWrapper86_f15074 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 941 31) = a (.wire 78 15) * a (.virt 15160) := by
  have c58347 := (publicBatchWrapper86_copies1823 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c58348 := (publicBatchWrapper86_copies1823 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58349 := (publicBatchWrapper86_copies1823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_941_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row941 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_941_7
  simp only [← c58347, ← c58348, ← c58349] at e_941_7
  have hr := e_941_7
  linear_combination hr

theorem publicBatchWrapper86_f15075 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 941 35) = a (.wire 78 15) * a (.virt 15161) := by
  have c58350 := (publicBatchWrapper86_copies1823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58351 := (publicBatchWrapper86_copies1823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58352 := (publicBatchWrapper86_copies1823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_941_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row941 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_941_8
  simp only [← c58350, ← c58351, ← c58352] at e_941_8
  have hr := e_941_8
  linear_combination hr

theorem publicBatchWrapper86_f15076 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 941 39) = a (.wire 78 15) * a (.virt 15162) := by
  have c58353 := (publicBatchWrapper86_copies1823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58354 := (publicBatchWrapper86_copies1823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58355 := (publicBatchWrapper86_copies1823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_941_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row941 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_941_9
  simp only [← c58353, ← c58354, ← c58355] at e_941_9
  have hr := e_941_9
  linear_combination hr

theorem publicBatchWrapper86_f15077 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 941 43) = a (.wire 78 15) * a (.virt 15163) := by
  have c58356 := (publicBatchWrapper86_copies1823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58357 := (publicBatchWrapper86_copies1823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58358 := (publicBatchWrapper86_copies1823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_941_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row941 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_941_10
  simp only [← c58356, ← c58357, ← c58358] at e_941_10
  have hr := e_941_10
  linear_combination hr

theorem publicBatchWrapper86_f15078 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 941 47) = a (.wire 78 15) * a (.virt 15164) := by
  have c58359 := (publicBatchWrapper86_copies1823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58360 := (publicBatchWrapper86_copies1823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58361 := (publicBatchWrapper86_copies1823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_941_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row941 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_941_11
  simp only [← c58359, ← c58360, ← c58361] at e_941_11
  have hr := e_941_11
  linear_combination hr

theorem publicBatchWrapper86_f15079 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 941 51) = a (.wire 78 15) * a (.virt 15165) := by
  have c58362 := (publicBatchWrapper86_copies1823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58363 := (publicBatchWrapper86_copies1823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58364 := (publicBatchWrapper86_copies1823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_941_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row941 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_941_12
  simp only [← c58362, ← c58363, ← c58364] at e_941_12
  have hr := e_941_12
  linear_combination hr

theorem publicBatchWrapper86_f15080 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 941 55) = a (.wire 78 15) * a (.virt 15166) := by
  have c58365 := (publicBatchWrapper86_copies1823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58366 := (publicBatchWrapper86_copies1823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58367 := (publicBatchWrapper86_copies1823 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_941_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row941 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_941_13
  simp only [← c58365, ← c58366, ← c58367] at e_941_13
  have hr := e_941_13
  linear_combination hr

theorem publicBatchWrapper86_f15081 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 941 59) = a (.wire 78 15) * a (.virt 15167) := by
  have c58368 := (publicBatchWrapper86_copies1824 a h).1
  have c58369 := (publicBatchWrapper86_copies1824 a h).2.1
  have c58370 := (publicBatchWrapper86_copies1824 a h).2.2.1
  have e_941_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row941 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_941_14
  simp only [← c58368, ← c58369, ← c58370] at e_941_14
  have hr := e_941_14
  linear_combination hr

theorem publicBatchWrapper86_f15082 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 941 63) = a (.wire 78 15) * a (.virt 15168) := by
  have c58371 := (publicBatchWrapper86_copies1824 a h).2.2.2.1
  have c58372 := (publicBatchWrapper86_copies1824 a h).2.2.2.2.1
  have c58373 := (publicBatchWrapper86_copies1824 a h).2.2.2.2.2.1
  have e_941_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row941 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_941_15
  simp only [← c58371, ← c58372, ← c58373] at e_941_15
  have hr := e_941_15
  linear_combination hr

theorem publicBatchWrapper86_f15083 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 941 67) = a (.wire 78 15) * a (.virt 15169) := by
  have c58374 := (publicBatchWrapper86_copies1824 a h).2.2.2.2.2.2.1
  have c58375 := (publicBatchWrapper86_copies1824 a h).2.2.2.2.2.2.2.1
  have c58376 := (publicBatchWrapper86_copies1824 a h).2.2.2.2.2.2.2.2.1
  have e_941_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row941 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_941_16
  simp only [← c58374, ← c58375, ← c58376] at e_941_16
  have hr := e_941_16
  linear_combination hr

theorem publicBatchWrapper86_f15084 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 941 71) = a (.wire 78 51) * a (.virt 15210) := by
  have c58377 := (publicBatchWrapper86_copies1824 a h).2.2.2.2.2.2.2.2.2.1
  have c58378 := (publicBatchWrapper86_copies1824 a h).2.2.2.2.2.2.2.2.2.2.1
  have c58379 := (publicBatchWrapper86_copies1824 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_941_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row941 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_941_17
  simp only [← c58377, ← c58378, ← c58379] at e_941_17
  have hr := e_941_17
  linear_combination hr

theorem publicBatchWrapper86_f15085 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 941 75) = a (.wire 78 51) * a (.virt 15211) := by
  have c58380 := (publicBatchWrapper86_copies1824 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58381 := (publicBatchWrapper86_copies1824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58382 := (publicBatchWrapper86_copies1824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_941_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row941 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_941_18
  simp only [← c58380, ← c58381, ← c58382] at e_941_18
  have hr := e_941_18
  linear_combination hr

theorem publicBatchWrapper86_f15086 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 941 79) = a (.wire 78 51) * a (.virt 15212) := by
  have c58383 := (publicBatchWrapper86_copies1824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58384 := (publicBatchWrapper86_copies1824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58385 := (publicBatchWrapper86_copies1824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_941_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row941 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_941_19
  simp only [← c58383, ← c58384, ← c58385] at e_941_19
  have hr := e_941_19
  linear_combination hr

theorem publicBatchWrapper86_f15087 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 942 3) = a (.wire 78 51) * a (.virt 15213) := by
  have c58386 := (publicBatchWrapper86_copies1824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58387 := (publicBatchWrapper86_copies1824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58388 := (publicBatchWrapper86_copies1824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_942_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row942 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_942_0
  simp only [← c58386, ← c58387, ← c58388] at e_942_0
  have hr := e_942_0
  linear_combination hr

theorem publicBatchWrapper86_f15088 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 942 7) = a (.wire 78 51) * a (.virt 15214) := by
  have c58389 := (publicBatchWrapper86_copies1824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58390 := (publicBatchWrapper86_copies1824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58391 := (publicBatchWrapper86_copies1824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_942_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row942 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_942_1
  simp only [← c58389, ← c58390, ← c58391] at e_942_1
  have hr := e_942_1
  linear_combination hr

theorem publicBatchWrapper86_f15089 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 942 11) = a (.wire 78 51) * a (.virt 15215) := by
  have c58392 := (publicBatchWrapper86_copies1824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58393 := (publicBatchWrapper86_copies1824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58394 := (publicBatchWrapper86_copies1824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_942_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row942 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_942_2
  simp only [← c58392, ← c58393, ← c58394] at e_942_2
  have hr := e_942_2
  linear_combination hr

theorem publicBatchWrapper86_f15090 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 942 15) = a (.wire 78 51) * a (.virt 15216) := by
  have c58395 := (publicBatchWrapper86_copies1824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58396 := (publicBatchWrapper86_copies1824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58397 := (publicBatchWrapper86_copies1824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_942_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row942 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_942_3
  simp only [← c58395, ← c58396, ← c58397] at e_942_3
  have hr := e_942_3
  linear_combination hr

theorem publicBatchWrapper86_f15091 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 942 19) = a (.wire 78 51) * a (.virt 15217) := by
  have c58398 := (publicBatchWrapper86_copies1824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58399 := (publicBatchWrapper86_copies1824 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c58400 := (publicBatchWrapper86_copies1825 a h).1
  have e_942_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row942 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_942_4
  simp only [← c58398, ← c58399, ← c58400] at e_942_4
  have hr := e_942_4
  linear_combination hr

theorem publicBatchWrapper86_f15092 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 942 23) = a (.wire 78 51) * a (.virt 15218) := by
  have c58401 := (publicBatchWrapper86_copies1825 a h).2.1
  have c58402 := (publicBatchWrapper86_copies1825 a h).2.2.1
  have c58403 := (publicBatchWrapper86_copies1825 a h).2.2.2.1
  have e_942_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row942 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_942_5
  simp only [← c58401, ← c58402, ← c58403] at e_942_5
  have hr := e_942_5
  linear_combination hr

theorem publicBatchWrapper86_f15093 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 942 27) = a (.wire 78 51) * a (.virt 15219) := by
  have c58404 := (publicBatchWrapper86_copies1825 a h).2.2.2.2.1
  have c58405 := (publicBatchWrapper86_copies1825 a h).2.2.2.2.2.1
  have c58406 := (publicBatchWrapper86_copies1825 a h).2.2.2.2.2.2.1
  have e_942_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row942 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_942_6
  simp only [← c58404, ← c58405, ← c58406] at e_942_6
  have hr := e_942_6
  linear_combination hr

theorem publicBatchWrapper86_f15094 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 942 31) = a (.wire 78 51) * a (.virt 15220) := by
  have c58407 := (publicBatchWrapper86_copies1825 a h).2.2.2.2.2.2.2.1
  have c58408 := (publicBatchWrapper86_copies1825 a h).2.2.2.2.2.2.2.2.1
  have c58409 := (publicBatchWrapper86_copies1825 a h).2.2.2.2.2.2.2.2.2.1
  have e_942_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row942 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_942_7
  simp only [← c58407, ← c58408, ← c58409] at e_942_7
  have hr := e_942_7
  linear_combination hr

theorem publicBatchWrapper86_f15095 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 942 35) = a (.wire 78 51) * a (.virt 15221) := by
  have c58410 := (publicBatchWrapper86_copies1825 a h).2.2.2.2.2.2.2.2.2.2.1
  have c58411 := (publicBatchWrapper86_copies1825 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c58412 := (publicBatchWrapper86_copies1825 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_942_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row942 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_942_8
  simp only [← c58410, ← c58411, ← c58412] at e_942_8
  have hr := e_942_8
  linear_combination hr

theorem publicBatchWrapper86_f15096 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 942 39) = a (.wire 78 51) * a (.virt 15222) := by
  have c58413 := (publicBatchWrapper86_copies1825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58414 := (publicBatchWrapper86_copies1825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58415 := (publicBatchWrapper86_copies1825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_942_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row942 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_942_9
  simp only [← c58413, ← c58414, ← c58415] at e_942_9
  have hr := e_942_9
  linear_combination hr

theorem publicBatchWrapper86_f15097 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 942 43) = a (.wire 78 51) * a (.virt 15223) := by
  have c58416 := (publicBatchWrapper86_copies1825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58417 := (publicBatchWrapper86_copies1825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58418 := (publicBatchWrapper86_copies1825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_942_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row942 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_942_10
  simp only [← c58416, ← c58417, ← c58418] at e_942_10
  have hr := e_942_10
  linear_combination hr

theorem publicBatchWrapper86_f15098 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 942 47) = a (.wire 78 51) * a (.virt 15224) := by
  have c58419 := (publicBatchWrapper86_copies1825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58420 := (publicBatchWrapper86_copies1825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58421 := (publicBatchWrapper86_copies1825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_942_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row942 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_942_11
  simp only [← c58419, ← c58420, ← c58421] at e_942_11
  have hr := e_942_11
  linear_combination hr

theorem publicBatchWrapper86_f15099 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 942 51) = a (.wire 78 51) * a (.virt 15225) := by
  have c58422 := (publicBatchWrapper86_copies1825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58423 := (publicBatchWrapper86_copies1825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58424 := (publicBatchWrapper86_copies1825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_942_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row942 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_942_12
  simp only [← c58422, ← c58423, ← c58424] at e_942_12
  have hr := e_942_12
  linear_combination hr

theorem publicBatchWrapper86_f15100 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 942 55) = a (.wire 78 51) * a (.virt 15226) := by
  have c58425 := (publicBatchWrapper86_copies1825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58426 := (publicBatchWrapper86_copies1825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58427 := (publicBatchWrapper86_copies1825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_942_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row942 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_942_13
  simp only [← c58425, ← c58426, ← c58427] at e_942_13
  have hr := e_942_13
  linear_combination hr

theorem publicBatchWrapper86_f15101 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 942 59) = a (.wire 78 51) * a (.virt 15227) := by
  have c58428 := (publicBatchWrapper86_copies1825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58429 := (publicBatchWrapper86_copies1825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58430 := (publicBatchWrapper86_copies1825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_942_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row942 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_942_14
  simp only [← c58428, ← c58429, ← c58430] at e_942_14
  have hr := e_942_14
  linear_combination hr

theorem publicBatchWrapper86_f15102 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 942 63) = a (.wire 78 51) * a (.virt 15228) := by
  have c58431 := (publicBatchWrapper86_copies1825 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c58432 := (publicBatchWrapper86_copies1826 a h).1
  have c58433 := (publicBatchWrapper86_copies1826 a h).2.1
  have e_942_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row942 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_942_15
  simp only [← c58431, ← c58432, ← c58433] at e_942_15
  have hr := e_942_15
  linear_combination hr

theorem publicBatchWrapper86_f15103 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 942 67) = a (.wire 78 51) * a (.virt 15229) := by
  have c58434 := (publicBatchWrapper86_copies1826 a h).2.2.1
  have c58435 := (publicBatchWrapper86_copies1826 a h).2.2.2.1
  have c58436 := (publicBatchWrapper86_copies1826 a h).2.2.2.2.1
  have e_942_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row942 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_942_16
  simp only [← c58434, ← c58435, ← c58436] at e_942_16
  have hr := e_942_16
  linear_combination hr

theorem publicBatchWrapper86_f15104 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 942 71) = a (.wire 78 51) * a (.virt 15230) := by
  have c58437 := (publicBatchWrapper86_copies1826 a h).2.2.2.2.2.1
  have c58438 := (publicBatchWrapper86_copies1826 a h).2.2.2.2.2.2.1
  have c58439 := (publicBatchWrapper86_copies1826 a h).2.2.2.2.2.2.2.1
  have e_942_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row942 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_942_17
  simp only [← c58437, ← c58438, ← c58439] at e_942_17
  have hr := e_942_17
  linear_combination hr

theorem publicBatchWrapper86_f15105 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 942 75) = a (.wire 78 51) * a (.virt 15231) := by
  have c58440 := (publicBatchWrapper86_copies1826 a h).2.2.2.2.2.2.2.2.1
  have c58441 := (publicBatchWrapper86_copies1826 a h).2.2.2.2.2.2.2.2.2.1
  have c58442 := (publicBatchWrapper86_copies1826 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_942_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row942 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_942_18
  simp only [← c58440, ← c58441, ← c58442] at e_942_18
  have hr := e_942_18
  linear_combination hr

theorem publicBatchWrapper86_f15106 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 942 79) = a (.wire 78 51) * a (.virt 15232) := by
  have c58443 := (publicBatchWrapper86_copies1826 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c58444 := (publicBatchWrapper86_copies1826 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58445 := (publicBatchWrapper86_copies1826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_942_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row942 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_942_19
  simp only [← c58443, ← c58444, ← c58445] at e_942_19
  have hr := e_942_19
  linear_combination hr

theorem publicBatchWrapper86_f15107 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 943 3) = a (.wire 78 51) * a (.virt 15233) := by
  have c58446 := (publicBatchWrapper86_copies1826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58447 := (publicBatchWrapper86_copies1826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58448 := (publicBatchWrapper86_copies1826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_943_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row943 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_943_0
  simp only [← c58446, ← c58447, ← c58448] at e_943_0
  have hr := e_943_0
  linear_combination hr

theorem publicBatchWrapper86_f15108 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 943 7) = a (.wire 78 51) * a (.virt 15234) := by
  have c58449 := (publicBatchWrapper86_copies1826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58450 := (publicBatchWrapper86_copies1826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58451 := (publicBatchWrapper86_copies1826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_943_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row943 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_943_1
  simp only [← c58449, ← c58450, ← c58451] at e_943_1
  have hr := e_943_1
  linear_combination hr

theorem publicBatchWrapper86_f15109 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 943 11) = a (.wire 78 51) * a (.virt 15235) := by
  have c58452 := (publicBatchWrapper86_copies1826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58453 := (publicBatchWrapper86_copies1826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58454 := (publicBatchWrapper86_copies1826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_943_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row943 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_943_2
  simp only [← c58452, ← c58453, ← c58454] at e_943_2
  have hr := e_943_2
  linear_combination hr

theorem publicBatchWrapper86_f15110 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 943 15) = a (.wire 78 51) * a (.virt 15236) := by
  have c58455 := (publicBatchWrapper86_copies1826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58456 := (publicBatchWrapper86_copies1826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58457 := (publicBatchWrapper86_copies1826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_943_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row943 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_943_3
  simp only [← c58455, ← c58456, ← c58457] at e_943_3
  have hr := e_943_3
  linear_combination hr

theorem publicBatchWrapper86_f15111 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 943 19) = a (.wire 78 51) * a (.virt 15237) := by
  have c58458 := (publicBatchWrapper86_copies1826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58459 := (publicBatchWrapper86_copies1826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58460 := (publicBatchWrapper86_copies1826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_943_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row943 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_943_4
  simp only [← c58458, ← c58459, ← c58460] at e_943_4
  have hr := e_943_4
  linear_combination hr

theorem publicBatchWrapper86_f15112 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 943 23) = a (.wire 78 51) * a (.virt 15238) := by
  have c58461 := (publicBatchWrapper86_copies1826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58462 := (publicBatchWrapper86_copies1826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58463 := (publicBatchWrapper86_copies1826 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_943_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row943 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_943_5
  simp only [← c58461, ← c58462, ← c58463] at e_943_5
  have hr := e_943_5
  linear_combination hr

theorem publicBatchWrapper86_f15113 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 943 27) = a (.wire 78 51) * a (.virt 15239) := by
  have c58464 := (publicBatchWrapper86_copies1827 a h).1
  have c58465 := (publicBatchWrapper86_copies1827 a h).2.1
  have c58466 := (publicBatchWrapper86_copies1827 a h).2.2.1
  have e_943_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row943 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_943_6
  simp only [← c58464, ← c58465, ← c58466] at e_943_6
  have hr := e_943_6
  linear_combination hr

theorem publicBatchWrapper86_f15114 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 943 31) = a (.wire 78 51) * a (.virt 15240) := by
  have c58467 := (publicBatchWrapper86_copies1827 a h).2.2.2.1
  have c58468 := (publicBatchWrapper86_copies1827 a h).2.2.2.2.1
  have c58469 := (publicBatchWrapper86_copies1827 a h).2.2.2.2.2.1
  have e_943_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row943 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_943_7
  simp only [← c58467, ← c58468, ← c58469] at e_943_7
  have hr := e_943_7
  linear_combination hr

theorem publicBatchWrapper86_f15115 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 943 35) = a (.wire 78 51) * a (.virt 15241) := by
  have c58470 := (publicBatchWrapper86_copies1827 a h).2.2.2.2.2.2.1
  have c58471 := (publicBatchWrapper86_copies1827 a h).2.2.2.2.2.2.2.1
  have c58472 := (publicBatchWrapper86_copies1827 a h).2.2.2.2.2.2.2.2.1
  have e_943_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row943 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_943_8
  simp only [← c58470, ← c58471, ← c58472] at e_943_8
  have hr := e_943_8
  linear_combination hr

theorem publicBatchWrapper86_f15116 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 943 39) = a (.wire 78 51) * a (.virt 15242) := by
  have c58473 := (publicBatchWrapper86_copies1827 a h).2.2.2.2.2.2.2.2.2.1
  have c58474 := (publicBatchWrapper86_copies1827 a h).2.2.2.2.2.2.2.2.2.2.1
  have c58475 := (publicBatchWrapper86_copies1827 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_943_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row943 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_943_9
  simp only [← c58473, ← c58474, ← c58475] at e_943_9
  have hr := e_943_9
  linear_combination hr

theorem publicBatchWrapper86_f15117 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 943 43) = a (.wire 78 51) * a (.virt 15243) := by
  have c58476 := (publicBatchWrapper86_copies1827 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58477 := (publicBatchWrapper86_copies1827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58478 := (publicBatchWrapper86_copies1827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_943_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row943 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_943_10
  simp only [← c58476, ← c58477, ← c58478] at e_943_10
  have hr := e_943_10
  linear_combination hr

theorem publicBatchWrapper86_f15118 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 943 47) = a (.wire 78 51) * a (.virt 15244) := by
  have c58479 := (publicBatchWrapper86_copies1827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58480 := (publicBatchWrapper86_copies1827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58481 := (publicBatchWrapper86_copies1827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_943_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row943 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_943_11
  simp only [← c58479, ← c58480, ← c58481] at e_943_11
  have hr := e_943_11
  linear_combination hr

theorem publicBatchWrapper86_f15119 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 943 51) = a (.wire 78 51) * a (.virt 15245) := by
  have c58482 := (publicBatchWrapper86_copies1827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58483 := (publicBatchWrapper86_copies1827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58484 := (publicBatchWrapper86_copies1827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_943_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row943 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_943_12
  simp only [← c58482, ← c58483, ← c58484] at e_943_12
  have hr := e_943_12
  linear_combination hr

theorem publicBatchWrapper86_f15120 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 943 55) = a (.wire 78 51) * a (.virt 15246) := by
  have c58485 := (publicBatchWrapper86_copies1827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58486 := (publicBatchWrapper86_copies1827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58487 := (publicBatchWrapper86_copies1827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_943_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row943 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_943_13
  simp only [← c58485, ← c58486, ← c58487] at e_943_13
  have hr := e_943_13
  linear_combination hr

theorem publicBatchWrapper86_f15121 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 943 59) = a (.wire 78 51) * a (.virt 15247) := by
  have c58488 := (publicBatchWrapper86_copies1827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58489 := (publicBatchWrapper86_copies1827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58490 := (publicBatchWrapper86_copies1827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_943_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row943 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_943_14
  simp only [← c58488, ← c58489, ← c58490] at e_943_14
  have hr := e_943_14
  linear_combination hr

theorem publicBatchWrapper86_f15122 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 943 63) = a (.wire 78 51) * a (.virt 15248) := by
  have c58491 := (publicBatchWrapper86_copies1827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58492 := (publicBatchWrapper86_copies1827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58493 := (publicBatchWrapper86_copies1827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_943_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row943 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_943_15
  simp only [← c58491, ← c58492, ← c58493] at e_943_15
  have hr := e_943_15
  linear_combination hr

theorem publicBatchWrapper86_f15123 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 943 67) = a (.wire 78 51) * a (.virt 15249) := by
  have c58494 := (publicBatchWrapper86_copies1827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58495 := (publicBatchWrapper86_copies1827 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c58496 := (publicBatchWrapper86_copies1828 a h).1
  have e_943_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row943 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_943_16
  simp only [← c58494, ← c58495, ← c58496] at e_943_16
  have hr := e_943_16
  linear_combination hr

theorem publicBatchWrapper86_f15124 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 943 71) = a (.wire 78 51) * a (.virt 15250) := by
  have c58497 := (publicBatchWrapper86_copies1828 a h).2.1
  have c58498 := (publicBatchWrapper86_copies1828 a h).2.2.1
  have c58499 := (publicBatchWrapper86_copies1828 a h).2.2.2.1
  have e_943_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row943 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_943_17
  simp only [← c58497, ← c58498, ← c58499] at e_943_17
  have hr := e_943_17
  linear_combination hr

theorem publicBatchWrapper86_f15125 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 943 75) = a (.wire 78 51) * a (.virt 15251) := by
  have c58500 := (publicBatchWrapper86_copies1828 a h).2.2.2.2.1
  have c58501 := (publicBatchWrapper86_copies1828 a h).2.2.2.2.2.1
  have c58502 := (publicBatchWrapper86_copies1828 a h).2.2.2.2.2.2.1
  have e_943_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row943 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_943_18
  simp only [← c58500, ← c58501, ← c58502] at e_943_18
  have hr := e_943_18
  linear_combination hr

theorem publicBatchWrapper86_f15126 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 943 79) = a (.wire 78 51) * a (.virt 15252) := by
  have c58503 := (publicBatchWrapper86_copies1828 a h).2.2.2.2.2.2.2.1
  have c58504 := (publicBatchWrapper86_copies1828 a h).2.2.2.2.2.2.2.2.1
  have c58505 := (publicBatchWrapper86_copies1828 a h).2.2.2.2.2.2.2.2.2.1
  have e_943_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row943 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_943_19
  simp only [← c58503, ← c58504, ← c58505] at e_943_19
  have hr := e_943_19
  linear_combination hr

theorem publicBatchWrapper86_f15127 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 944 3) = a (.wire 78 51) * a (.virt 15253) := by
  have c58506 := (publicBatchWrapper86_copies1828 a h).2.2.2.2.2.2.2.2.2.2.1
  have c58507 := (publicBatchWrapper86_copies1828 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c58508 := (publicBatchWrapper86_copies1828 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_944_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row944 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_944_0
  simp only [← c58506, ← c58507, ← c58508] at e_944_0
  have hr := e_944_0
  linear_combination hr

theorem publicBatchWrapper86_f15128 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 944 7) = a (.wire 78 51) * a (.virt 15254) := by
  have c58509 := (publicBatchWrapper86_copies1828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58510 := (publicBatchWrapper86_copies1828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58511 := (publicBatchWrapper86_copies1828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_944_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row944 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_944_1
  simp only [← c58509, ← c58510, ← c58511] at e_944_1
  have hr := e_944_1
  linear_combination hr

theorem publicBatchWrapper86_f15129 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 944 11) = a (.wire 78 51) * a (.virt 15255) := by
  have c58512 := (publicBatchWrapper86_copies1828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58513 := (publicBatchWrapper86_copies1828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58514 := (publicBatchWrapper86_copies1828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_944_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row944 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_944_2
  simp only [← c58512, ← c58513, ← c58514] at e_944_2
  have hr := e_944_2
  linear_combination hr

theorem publicBatchWrapper86_f15130 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 944 15) = a (.wire 78 51) * a (.virt 15256) := by
  have c58515 := (publicBatchWrapper86_copies1828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58516 := (publicBatchWrapper86_copies1828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58517 := (publicBatchWrapper86_copies1828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_944_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row944 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_944_3
  simp only [← c58515, ← c58516, ← c58517] at e_944_3
  have hr := e_944_3
  linear_combination hr

theorem publicBatchWrapper86_f15131 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 944 19) = a (.wire 78 51) * a (.virt 15257) := by
  have c58518 := (publicBatchWrapper86_copies1828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58519 := (publicBatchWrapper86_copies1828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58520 := (publicBatchWrapper86_copies1828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_944_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row944 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_944_4
  simp only [← c58518, ← c58519, ← c58520] at e_944_4
  have hr := e_944_4
  linear_combination hr

theorem publicBatchWrapper86_f15132 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 944 23) = a (.wire 78 51) * a (.virt 15258) := by
  have c58521 := (publicBatchWrapper86_copies1828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58522 := (publicBatchWrapper86_copies1828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58523 := (publicBatchWrapper86_copies1828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_944_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row944 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_944_5
  simp only [← c58521, ← c58522, ← c58523] at e_944_5
  have hr := e_944_5
  linear_combination hr

theorem publicBatchWrapper86_f15133 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 944 27) = a (.wire 78 51) * a (.virt 15259) := by
  have c58524 := (publicBatchWrapper86_copies1828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58525 := (publicBatchWrapper86_copies1828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58526 := (publicBatchWrapper86_copies1828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_944_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row944 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_944_6
  simp only [← c58524, ← c58525, ← c58526] at e_944_6
  have hr := e_944_6
  linear_combination hr

theorem publicBatchWrapper86_f15134 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 944 31) = a (.wire 78 51) * a (.virt 15260) := by
  have c58527 := (publicBatchWrapper86_copies1828 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c58528 := (publicBatchWrapper86_copies1829 a h).1
  have c58529 := (publicBatchWrapper86_copies1829 a h).2.1
  have e_944_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row944 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_944_7
  simp only [← c58527, ← c58528, ← c58529] at e_944_7
  have hr := e_944_7
  linear_combination hr

theorem publicBatchWrapper86_f15135 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 944 35) = a (.wire 78 51) * a (.virt 15261) := by
  have c58530 := (publicBatchWrapper86_copies1829 a h).2.2.1
  have c58531 := (publicBatchWrapper86_copies1829 a h).2.2.2.1
  have c58532 := (publicBatchWrapper86_copies1829 a h).2.2.2.2.1
  have e_944_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row944 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_944_8
  simp only [← c58530, ← c58531, ← c58532] at e_944_8
  have hr := e_944_8
  linear_combination hr

theorem publicBatchWrapper86_f15136 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 944 39) = a (.wire 78 51) * a (.virt 15262) := by
  have c58533 := (publicBatchWrapper86_copies1829 a h).2.2.2.2.2.1
  have c58534 := (publicBatchWrapper86_copies1829 a h).2.2.2.2.2.2.1
  have c58535 := (publicBatchWrapper86_copies1829 a h).2.2.2.2.2.2.2.1
  have e_944_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row944 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_944_9
  simp only [← c58533, ← c58534, ← c58535] at e_944_9
  have hr := e_944_9
  linear_combination hr

theorem publicBatchWrapper86_f15137 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 944 43) = a (.wire 78 51) * a (.virt 15263) := by
  have c58536 := (publicBatchWrapper86_copies1829 a h).2.2.2.2.2.2.2.2.1
  have c58537 := (publicBatchWrapper86_copies1829 a h).2.2.2.2.2.2.2.2.2.1
  have c58538 := (publicBatchWrapper86_copies1829 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_944_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row944 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_944_10
  simp only [← c58536, ← c58537, ← c58538] at e_944_10
  have hr := e_944_10
  linear_combination hr

theorem publicBatchWrapper86_f15138 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 944 47) = a (.wire 78 51) * a (.virt 15264) := by
  have c58539 := (publicBatchWrapper86_copies1829 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c58540 := (publicBatchWrapper86_copies1829 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58541 := (publicBatchWrapper86_copies1829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_944_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row944 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_944_11
  simp only [← c58539, ← c58540, ← c58541] at e_944_11
  have hr := e_944_11
  linear_combination hr

theorem publicBatchWrapper86_f15139 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 944 51) = a (.wire 78 51) * a (.virt 15265) := by
  have c58542 := (publicBatchWrapper86_copies1829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58543 := (publicBatchWrapper86_copies1829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58544 := (publicBatchWrapper86_copies1829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_944_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row944 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_944_12
  simp only [← c58542, ← c58543, ← c58544] at e_944_12
  have hr := e_944_12
  linear_combination hr

theorem publicBatchWrapper86_f15140 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 944 55) = a (.wire 78 51) * a (.virt 15266) := by
  have c58545 := (publicBatchWrapper86_copies1829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58546 := (publicBatchWrapper86_copies1829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58547 := (publicBatchWrapper86_copies1829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_944_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row944 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_944_13
  simp only [← c58545, ← c58546, ← c58547] at e_944_13
  have hr := e_944_13
  linear_combination hr

theorem publicBatchWrapper86_f15141 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 944 59) = a (.wire 78 51) * a (.virt 15267) := by
  have c58548 := (publicBatchWrapper86_copies1829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58549 := (publicBatchWrapper86_copies1829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58550 := (publicBatchWrapper86_copies1829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_944_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row944 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_944_14
  simp only [← c58548, ← c58549, ← c58550] at e_944_14
  have hr := e_944_14
  linear_combination hr

theorem publicBatchWrapper86_f15142 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 944 63) = a (.wire 78 51) * a (.virt 15268) := by
  have c58551 := (publicBatchWrapper86_copies1829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58552 := (publicBatchWrapper86_copies1829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58553 := (publicBatchWrapper86_copies1829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_944_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row944 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_944_15
  simp only [← c58551, ← c58552, ← c58553] at e_944_15
  have hr := e_944_15
  linear_combination hr

theorem publicBatchWrapper86_f15143 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 944 67) = a (.wire 78 51) * a (.virt 15269) := by
  have c58554 := (publicBatchWrapper86_copies1829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58555 := (publicBatchWrapper86_copies1829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58556 := (publicBatchWrapper86_copies1829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_944_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row944 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_944_16
  simp only [← c58554, ← c58555, ← c58556] at e_944_16
  have hr := e_944_16
  linear_combination hr

theorem publicBatchWrapper86_f15144 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 944 71) = a (.wire 78 51) * a (.virt 15270) := by
  have c58557 := (publicBatchWrapper86_copies1829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58558 := (publicBatchWrapper86_copies1829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58559 := (publicBatchWrapper86_copies1829 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_944_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row944 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_944_17
  simp only [← c58557, ← c58558, ← c58559] at e_944_17
  have hr := e_944_17
  linear_combination hr

theorem publicBatchWrapper86_f15145 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 944 75) = a (.wire 78 51) * a (.virt 15271) := by
  have c58560 := (publicBatchWrapper86_copies1830 a h).1
  have c58561 := (publicBatchWrapper86_copies1830 a h).2.1
  have c58562 := (publicBatchWrapper86_copies1830 a h).2.2.1
  have e_944_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row944 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_944_18
  simp only [← c58560, ← c58561, ← c58562] at e_944_18
  have hr := e_944_18
  linear_combination hr

theorem publicBatchWrapper86_f15146 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 944 79) = a (.wire 78 51) * a (.virt 15272) := by
  have c58563 := (publicBatchWrapper86_copies1830 a h).2.2.2.1
  have c58564 := (publicBatchWrapper86_copies1830 a h).2.2.2.2.1
  have c58565 := (publicBatchWrapper86_copies1830 a h).2.2.2.2.2.1
  have e_944_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row944 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_944_19
  simp only [← c58563, ← c58564, ← c58565] at e_944_19
  have hr := e_944_19
  linear_combination hr

theorem publicBatchWrapper86_f15147 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 945 3) = a (.wire 78 51) * a (.virt 15273) := by
  have c58566 := (publicBatchWrapper86_copies1830 a h).2.2.2.2.2.2.1
  have c58567 := (publicBatchWrapper86_copies1830 a h).2.2.2.2.2.2.2.1
  have c58568 := (publicBatchWrapper86_copies1830 a h).2.2.2.2.2.2.2.2.1
  have e_945_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row945 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_945_0
  simp only [← c58566, ← c58567, ← c58568] at e_945_0
  have hr := e_945_0
  linear_combination hr

theorem publicBatchWrapper86_f15148 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 945 7) = a (.wire 78 51) * a (.virt 15274) := by
  have c58569 := (publicBatchWrapper86_copies1830 a h).2.2.2.2.2.2.2.2.2.1
  have c58570 := (publicBatchWrapper86_copies1830 a h).2.2.2.2.2.2.2.2.2.2.1
  have c58571 := (publicBatchWrapper86_copies1830 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_945_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row945 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_945_1
  simp only [← c58569, ← c58570, ← c58571] at e_945_1
  have hr := e_945_1
  linear_combination hr

theorem publicBatchWrapper86_f15149 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 945 11) = a (.wire 78 51) * a (.virt 15275) := by
  have c58572 := (publicBatchWrapper86_copies1830 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58573 := (publicBatchWrapper86_copies1830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58574 := (publicBatchWrapper86_copies1830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_945_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row945 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_945_2
  simp only [← c58572, ← c58573, ← c58574] at e_945_2
  have hr := e_945_2
  linear_combination hr

theorem publicBatchWrapper86_f15150 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 945 15) = a (.wire 78 51) * a (.virt 15276) := by
  have c58575 := (publicBatchWrapper86_copies1830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58576 := (publicBatchWrapper86_copies1830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58577 := (publicBatchWrapper86_copies1830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_945_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row945 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_945_3
  simp only [← c58575, ← c58576, ← c58577] at e_945_3
  have hr := e_945_3
  linear_combination hr

theorem publicBatchWrapper86_f15151 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 945 19) = a (.wire 78 51) * a (.virt 15277) := by
  have c58578 := (publicBatchWrapper86_copies1830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58579 := (publicBatchWrapper86_copies1830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58580 := (publicBatchWrapper86_copies1830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_945_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row945 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_945_4
  simp only [← c58578, ← c58579, ← c58580] at e_945_4
  have hr := e_945_4
  linear_combination hr

theorem publicBatchWrapper86_f15152 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 945 23) = a (.wire 78 51) * a (.virt 15278) := by
  have c58581 := (publicBatchWrapper86_copies1830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58582 := (publicBatchWrapper86_copies1830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58583 := (publicBatchWrapper86_copies1830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_945_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row945 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_945_5
  simp only [← c58581, ← c58582, ← c58583] at e_945_5
  have hr := e_945_5
  linear_combination hr

theorem publicBatchWrapper86_f15153 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 945 27) = a (.wire 78 51) * a (.virt 15279) := by
  have c58584 := (publicBatchWrapper86_copies1830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58585 := (publicBatchWrapper86_copies1830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58586 := (publicBatchWrapper86_copies1830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_945_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row945 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_945_6
  simp only [← c58584, ← c58585, ← c58586] at e_945_6
  have hr := e_945_6
  linear_combination hr

theorem publicBatchWrapper86_f15154 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 945 31) = a (.wire 78 51) * a (.virt 15280) := by
  have c58587 := (publicBatchWrapper86_copies1830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58588 := (publicBatchWrapper86_copies1830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58589 := (publicBatchWrapper86_copies1830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_945_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row945 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_945_7
  simp only [← c58587, ← c58588, ← c58589] at e_945_7
  have hr := e_945_7
  linear_combination hr

theorem publicBatchWrapper86_f15155 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 945 35) = a (.wire 78 51) * a (.virt 15281) := by
  have c58590 := (publicBatchWrapper86_copies1830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58591 := (publicBatchWrapper86_copies1830 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c58592 := (publicBatchWrapper86_copies1831 a h).1
  have e_945_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row945 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_945_8
  simp only [← c58590, ← c58591, ← c58592] at e_945_8
  have hr := e_945_8
  linear_combination hr

theorem publicBatchWrapper86_f15156 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 945 39) = a (.wire 78 51) * a (.virt 15282) := by
  have c58593 := (publicBatchWrapper86_copies1831 a h).2.1
  have c58594 := (publicBatchWrapper86_copies1831 a h).2.2.1
  have c58595 := (publicBatchWrapper86_copies1831 a h).2.2.2.1
  have e_945_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row945 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_945_9
  simp only [← c58593, ← c58594, ← c58595] at e_945_9
  have hr := e_945_9
  linear_combination hr

theorem publicBatchWrapper86_f15157 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 945 43) = a (.wire 78 51) * a (.virt 15283) := by
  have c58596 := (publicBatchWrapper86_copies1831 a h).2.2.2.2.1
  have c58597 := (publicBatchWrapper86_copies1831 a h).2.2.2.2.2.1
  have c58598 := (publicBatchWrapper86_copies1831 a h).2.2.2.2.2.2.1
  have e_945_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row945 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_945_10
  simp only [← c58596, ← c58597, ← c58598] at e_945_10
  have hr := e_945_10
  linear_combination hr

theorem publicBatchWrapper86_f15158 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 945 47) = a (.wire 78 51) * a (.virt 15284) := by
  have c58599 := (publicBatchWrapper86_copies1831 a h).2.2.2.2.2.2.2.1
  have c58600 := (publicBatchWrapper86_copies1831 a h).2.2.2.2.2.2.2.2.1
  have c58601 := (publicBatchWrapper86_copies1831 a h).2.2.2.2.2.2.2.2.2.1
  have e_945_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row945 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_945_11
  simp only [← c58599, ← c58600, ← c58601] at e_945_11
  have hr := e_945_11
  linear_combination hr

theorem publicBatchWrapper86_f15159 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 945 51) = a (.wire 78 51) * a (.virt 15285) := by
  have c58602 := (publicBatchWrapper86_copies1831 a h).2.2.2.2.2.2.2.2.2.2.1
  have c58603 := (publicBatchWrapper86_copies1831 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c58604 := (publicBatchWrapper86_copies1831 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_945_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row945 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_945_12
  simp only [← c58602, ← c58603, ← c58604] at e_945_12
  have hr := e_945_12
  linear_combination hr

theorem publicBatchWrapper86_f15160 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 945 55) = a (.wire 78 51) * a (.virt 15286) := by
  have c58605 := (publicBatchWrapper86_copies1831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58606 := (publicBatchWrapper86_copies1831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58607 := (publicBatchWrapper86_copies1831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_945_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row945 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_945_13
  simp only [← c58605, ← c58606, ← c58607] at e_945_13
  have hr := e_945_13
  linear_combination hr

theorem publicBatchWrapper86_f15161 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 945 59) = a (.wire 78 51) * a (.virt 15287) := by
  have c58608 := (publicBatchWrapper86_copies1831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58609 := (publicBatchWrapper86_copies1831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58610 := (publicBatchWrapper86_copies1831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_945_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row945 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_945_14
  simp only [← c58608, ← c58609, ← c58610] at e_945_14
  have hr := e_945_14
  linear_combination hr

theorem publicBatchWrapper86_f15162 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 945 63) = a (.wire 78 51) * a (.virt 15288) := by
  have c58611 := (publicBatchWrapper86_copies1831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58612 := (publicBatchWrapper86_copies1831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58613 := (publicBatchWrapper86_copies1831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_945_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row945 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_945_15
  simp only [← c58611, ← c58612, ← c58613] at e_945_15
  have hr := e_945_15
  linear_combination hr

theorem publicBatchWrapper86_f15163 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 945 67) = a (.wire 78 51) * a (.virt 15289) := by
  have c58614 := (publicBatchWrapper86_copies1831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58615 := (publicBatchWrapper86_copies1831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58616 := (publicBatchWrapper86_copies1831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_945_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row945 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_945_16
  simp only [← c58614, ← c58615, ← c58616] at e_945_16
  have hr := e_945_16
  linear_combination hr

theorem publicBatchWrapper86_f15164 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 945 71) = a (.wire 78 51) * a (.virt 15290) := by
  have c58617 := (publicBatchWrapper86_copies1831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58618 := (publicBatchWrapper86_copies1831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58619 := (publicBatchWrapper86_copies1831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_945_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row945 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_945_17
  simp only [← c58617, ← c58618, ← c58619] at e_945_17
  have hr := e_945_17
  linear_combination hr

theorem publicBatchWrapper86_f15165 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 945 75) = a (.wire 78 51) * a (.virt 15291) := by
  have c58620 := (publicBatchWrapper86_copies1831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58621 := (publicBatchWrapper86_copies1831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58622 := (publicBatchWrapper86_copies1831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_945_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row945 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_945_18
  simp only [← c58620, ← c58621, ← c58622] at e_945_18
  have hr := e_945_18
  linear_combination hr

theorem publicBatchWrapper86_f15166 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 945 79) = a (.wire 78 51) * a (.virt 15292) := by
  have c58623 := (publicBatchWrapper86_copies1831 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c58624 := (publicBatchWrapper86_copies1832 a h).1
  have c58625 := (publicBatchWrapper86_copies1832 a h).2.1
  have e_945_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row945 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_945_19
  simp only [← c58623, ← c58624, ← c58625] at e_945_19
  have hr := e_945_19
  linear_combination hr

theorem publicBatchWrapper86_f15167 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 946 3) = a (.wire 78 51) * a (.virt 15293) := by
  have c58626 := (publicBatchWrapper86_copies1832 a h).2.2.1
  have c58627 := (publicBatchWrapper86_copies1832 a h).2.2.2.1
  have c58628 := (publicBatchWrapper86_copies1832 a h).2.2.2.2.1
  have e_946_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row946 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_946_0
  simp only [← c58626, ← c58627, ← c58628] at e_946_0
  have hr := e_946_0
  linear_combination hr

theorem publicBatchWrapper86_f15168 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 946 7) = a (.wire 78 51) * a (.virt 15294) := by
  have c58629 := (publicBatchWrapper86_copies1832 a h).2.2.2.2.2.1
  have c58630 := (publicBatchWrapper86_copies1832 a h).2.2.2.2.2.2.1
  have c58631 := (publicBatchWrapper86_copies1832 a h).2.2.2.2.2.2.2.1
  have e_946_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row946 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_946_1
  simp only [← c58629, ← c58630, ← c58631] at e_946_1
  have hr := e_946_1
  linear_combination hr

theorem publicBatchWrapper86_f15169 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 946 11) = a (.wire 78 51) * a (.virt 15295) := by
  have c58632 := (publicBatchWrapper86_copies1832 a h).2.2.2.2.2.2.2.2.1
  have c58633 := (publicBatchWrapper86_copies1832 a h).2.2.2.2.2.2.2.2.2.1
  have c58634 := (publicBatchWrapper86_copies1832 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_946_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row946 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_946_2
  simp only [← c58632, ← c58633, ← c58634] at e_946_2
  have hr := e_946_2
  linear_combination hr

theorem publicBatchWrapper86_f15170 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 946 15) = a (.wire 78 51) * a (.virt 15296) := by
  have c58635 := (publicBatchWrapper86_copies1832 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c58636 := (publicBatchWrapper86_copies1832 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58637 := (publicBatchWrapper86_copies1832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_946_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row946 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_946_3
  simp only [← c58635, ← c58636, ← c58637] at e_946_3
  have hr := e_946_3
  linear_combination hr

theorem publicBatchWrapper86_f15171 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 946 19) = a (.wire 78 51) * a (.virt 15297) := by
  have c58638 := (publicBatchWrapper86_copies1832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58639 := (publicBatchWrapper86_copies1832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58640 := (publicBatchWrapper86_copies1832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_946_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row946 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_946_4
  simp only [← c58638, ← c58639, ← c58640] at e_946_4
  have hr := e_946_4
  linear_combination hr

theorem publicBatchWrapper86_f15172 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 946 23) = a (.wire 78 51) * a (.virt 15298) := by
  have c58641 := (publicBatchWrapper86_copies1832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58642 := (publicBatchWrapper86_copies1832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58643 := (publicBatchWrapper86_copies1832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_946_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row946 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_946_5
  simp only [← c58641, ← c58642, ← c58643] at e_946_5
  have hr := e_946_5
  linear_combination hr

theorem publicBatchWrapper86_f15173 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 946 27) = a (.wire 78 51) * a (.virt 15299) := by
  have c58644 := (publicBatchWrapper86_copies1832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58645 := (publicBatchWrapper86_copies1832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58646 := (publicBatchWrapper86_copies1832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_946_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row946 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_946_6
  simp only [← c58644, ← c58645, ← c58646] at e_946_6
  have hr := e_946_6
  linear_combination hr

theorem publicBatchWrapper86_f15174 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 946 31) = a (.wire 78 51) * a (.virt 15300) := by
  have c58647 := (publicBatchWrapper86_copies1832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58648 := (publicBatchWrapper86_copies1832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58649 := (publicBatchWrapper86_copies1832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_946_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row946 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_946_7
  simp only [← c58647, ← c58648, ← c58649] at e_946_7
  have hr := e_946_7
  linear_combination hr

theorem publicBatchWrapper86_f15175 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 946 35) = a (.wire 78 51) * a (.virt 15301) := by
  have c58650 := (publicBatchWrapper86_copies1832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58651 := (publicBatchWrapper86_copies1832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58652 := (publicBatchWrapper86_copies1832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_946_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row946 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_946_8
  simp only [← c58650, ← c58651, ← c58652] at e_946_8
  have hr := e_946_8
  linear_combination hr

theorem publicBatchWrapper86_f15176 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 946 39) = a (.wire 78 51) * a (.virt 15302) := by
  have c58653 := (publicBatchWrapper86_copies1832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58654 := (publicBatchWrapper86_copies1832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58655 := (publicBatchWrapper86_copies1832 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_946_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row946 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_946_9
  simp only [← c58653, ← c58654, ← c58655] at e_946_9
  have hr := e_946_9
  linear_combination hr

theorem publicBatchWrapper86_f15177 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 946 43) = a (.wire 78 51) * a (.virt 15303) := by
  have c58656 := (publicBatchWrapper86_copies1833 a h).1
  have c58657 := (publicBatchWrapper86_copies1833 a h).2.1
  have c58658 := (publicBatchWrapper86_copies1833 a h).2.2.1
  have e_946_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row946 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_946_10
  simp only [← c58656, ← c58657, ← c58658] at e_946_10
  have hr := e_946_10
  linear_combination hr

theorem publicBatchWrapper86_f15178 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 946 47) = a (.wire 78 51) * a (.virt 15304) := by
  have c58659 := (publicBatchWrapper86_copies1833 a h).2.2.2.1
  have c58660 := (publicBatchWrapper86_copies1833 a h).2.2.2.2.1
  have c58661 := (publicBatchWrapper86_copies1833 a h).2.2.2.2.2.1
  have e_946_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row946 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_946_11
  simp only [← c58659, ← c58660, ← c58661] at e_946_11
  have hr := e_946_11
  linear_combination hr

theorem publicBatchWrapper86_f15179 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 946 51) = a (.wire 78 51) * a (.virt 15305) := by
  have c58662 := (publicBatchWrapper86_copies1833 a h).2.2.2.2.2.2.1
  have c58663 := (publicBatchWrapper86_copies1833 a h).2.2.2.2.2.2.2.1
  have c58664 := (publicBatchWrapper86_copies1833 a h).2.2.2.2.2.2.2.2.1
  have e_946_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row946 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_946_12
  simp only [← c58662, ← c58663, ← c58664] at e_946_12
  have hr := e_946_12
  linear_combination hr

theorem publicBatchWrapper86_f15180 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 946 55) = a (.wire 78 51) * a (.virt 15306) := by
  have c58665 := (publicBatchWrapper86_copies1833 a h).2.2.2.2.2.2.2.2.2.1
  have c58666 := (publicBatchWrapper86_copies1833 a h).2.2.2.2.2.2.2.2.2.2.1
  have c58667 := (publicBatchWrapper86_copies1833 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_946_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row946 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_946_13
  simp only [← c58665, ← c58666, ← c58667] at e_946_13
  have hr := e_946_13
  linear_combination hr

theorem publicBatchWrapper86_f15181 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 946 59) = a (.wire 78 51) * a (.virt 15307) := by
  have c58668 := (publicBatchWrapper86_copies1833 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58669 := (publicBatchWrapper86_copies1833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58670 := (publicBatchWrapper86_copies1833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_946_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row946 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_946_14
  simp only [← c58668, ← c58669, ← c58670] at e_946_14
  have hr := e_946_14
  linear_combination hr

theorem publicBatchWrapper86_f15182 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 946 63) = a (.wire 78 51) * a (.virt 15308) := by
  have c58671 := (publicBatchWrapper86_copies1833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58672 := (publicBatchWrapper86_copies1833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58673 := (publicBatchWrapper86_copies1833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_946_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row946 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_946_15
  simp only [← c58671, ← c58672, ← c58673] at e_946_15
  have hr := e_946_15
  linear_combination hr

theorem publicBatchWrapper86_f15183 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 946 67) = a (.wire 78 51) * a (.virt 15309) := by
  have c58674 := (publicBatchWrapper86_copies1833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58675 := (publicBatchWrapper86_copies1833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58676 := (publicBatchWrapper86_copies1833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_946_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row946 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_946_16
  simp only [← c58674, ← c58675, ← c58676] at e_946_16
  have hr := e_946_16
  linear_combination hr

theorem publicBatchWrapper86_f15184 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 946 71) = a (.wire 78 51) * a (.virt 15310) := by
  have c58677 := (publicBatchWrapper86_copies1833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58678 := (publicBatchWrapper86_copies1833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58679 := (publicBatchWrapper86_copies1833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_946_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row946 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_946_17
  simp only [← c58677, ← c58678, ← c58679] at e_946_17
  have hr := e_946_17
  linear_combination hr

theorem publicBatchWrapper86_f15185 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 946 75) = a (.wire 78 51) * a (.virt 15311) := by
  have c58680 := (publicBatchWrapper86_copies1833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58681 := (publicBatchWrapper86_copies1833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58682 := (publicBatchWrapper86_copies1833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_946_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row946 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_946_18
  simp only [← c58680, ← c58681, ← c58682] at e_946_18
  have hr := e_946_18
  linear_combination hr

theorem publicBatchWrapper86_f15186 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 946 79) = a (.wire 78 51) * a (.virt 15312) := by
  have c58683 := (publicBatchWrapper86_copies1833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58684 := (publicBatchWrapper86_copies1833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58685 := (publicBatchWrapper86_copies1833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_946_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row946 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_946_19
  simp only [← c58683, ← c58684, ← c58685] at e_946_19
  have hr := e_946_19
  linear_combination hr

theorem publicBatchWrapper86_f15187 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 947 3) = a (.wire 78 51) * a (.virt 15313) := by
  have c58686 := (publicBatchWrapper86_copies1833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58687 := (publicBatchWrapper86_copies1833 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c58688 := (publicBatchWrapper86_copies1834 a h).1
  have e_947_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row947 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_947_0
  simp only [← c58686, ← c58687, ← c58688] at e_947_0
  have hr := e_947_0
  linear_combination hr

theorem publicBatchWrapper86_f15188 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 947 7) = a (.wire 78 51) * a (.virt 15314) := by
  have c58689 := (publicBatchWrapper86_copies1834 a h).2.1
  have c58690 := (publicBatchWrapper86_copies1834 a h).2.2.1
  have c58691 := (publicBatchWrapper86_copies1834 a h).2.2.2.1
  have e_947_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row947 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_947_1
  simp only [← c58689, ← c58690, ← c58691] at e_947_1
  have hr := e_947_1
  linear_combination hr

theorem publicBatchWrapper86_f15189 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 947 11) = a (.wire 78 51) * a (.virt 15315) := by
  have c58692 := (publicBatchWrapper86_copies1834 a h).2.2.2.2.1
  have c58693 := (publicBatchWrapper86_copies1834 a h).2.2.2.2.2.1
  have c58694 := (publicBatchWrapper86_copies1834 a h).2.2.2.2.2.2.1
  have e_947_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row947 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_947_2
  simp only [← c58692, ← c58693, ← c58694] at e_947_2
  have hr := e_947_2
  linear_combination hr

theorem publicBatchWrapper86_f15190 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 947 15) = a (.wire 78 51) * a (.virt 15316) := by
  have c58695 := (publicBatchWrapper86_copies1834 a h).2.2.2.2.2.2.2.1
  have c58696 := (publicBatchWrapper86_copies1834 a h).2.2.2.2.2.2.2.2.1
  have c58697 := (publicBatchWrapper86_copies1834 a h).2.2.2.2.2.2.2.2.2.1
  have e_947_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row947 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_947_3
  simp only [← c58695, ← c58696, ← c58697] at e_947_3
  have hr := e_947_3
  linear_combination hr

theorem publicBatchWrapper86_f15191 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 947 19) = a (.wire 78 51) * a (.virt 15317) := by
  have c58698 := (publicBatchWrapper86_copies1834 a h).2.2.2.2.2.2.2.2.2.2.1
  have c58699 := (publicBatchWrapper86_copies1834 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c58700 := (publicBatchWrapper86_copies1834 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_947_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row947 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_947_4
  simp only [← c58698, ← c58699, ← c58700] at e_947_4
  have hr := e_947_4
  linear_combination hr

theorem publicBatchWrapper86_f15192 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 947 23) = a (.wire 78 51) * a (.virt 15318) := by
  have c58701 := (publicBatchWrapper86_copies1834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58702 := (publicBatchWrapper86_copies1834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58703 := (publicBatchWrapper86_copies1834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_947_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row947 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_947_5
  simp only [← c58701, ← c58702, ← c58703] at e_947_5
  have hr := e_947_5
  linear_combination hr

theorem publicBatchWrapper86_f15193 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 947 27) = a (.wire 78 51) * a (.virt 15319) := by
  have c58704 := (publicBatchWrapper86_copies1834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58705 := (publicBatchWrapper86_copies1834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58706 := (publicBatchWrapper86_copies1834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_947_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row947 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_947_6
  simp only [← c58704, ← c58705, ← c58706] at e_947_6
  have hr := e_947_6
  linear_combination hr

theorem publicBatchWrapper86_f15194 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 947 31) = a (.wire 78 51) * a (.virt 15320) := by
  have c58707 := (publicBatchWrapper86_copies1834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58708 := (publicBatchWrapper86_copies1834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58709 := (publicBatchWrapper86_copies1834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_947_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row947 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_947_7
  simp only [← c58707, ← c58708, ← c58709] at e_947_7
  have hr := e_947_7
  linear_combination hr

theorem publicBatchWrapper86_f15195 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 947 35) = a (.wire 78 51) * a (.virt 15321) := by
  have c58710 := (publicBatchWrapper86_copies1834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58711 := (publicBatchWrapper86_copies1834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58712 := (publicBatchWrapper86_copies1834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_947_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row947 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_947_8
  simp only [← c58710, ← c58711, ← c58712] at e_947_8
  have hr := e_947_8
  linear_combination hr

theorem publicBatchWrapper86_f15196 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 947 39) = a (.wire 78 51) * a (.virt 15322) := by
  have c58713 := (publicBatchWrapper86_copies1834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58714 := (publicBatchWrapper86_copies1834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58715 := (publicBatchWrapper86_copies1834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_947_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row947 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_947_9
  simp only [← c58713, ← c58714, ← c58715] at e_947_9
  have hr := e_947_9
  linear_combination hr

theorem publicBatchWrapper86_f15197 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 947 43) = a (.wire 78 51) * a (.virt 15323) := by
  have c58716 := (publicBatchWrapper86_copies1834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58717 := (publicBatchWrapper86_copies1834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58718 := (publicBatchWrapper86_copies1834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_947_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row947 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_947_10
  simp only [← c58716, ← c58717, ← c58718] at e_947_10
  have hr := e_947_10
  linear_combination hr

theorem publicBatchWrapper86_f15198 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 947 47) = a (.wire 78 51) * a (.virt 15324) := by
  have c58719 := (publicBatchWrapper86_copies1834 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c58720 := (publicBatchWrapper86_copies1835 a h).1
  have c58721 := (publicBatchWrapper86_copies1835 a h).2.1
  have e_947_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row947 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_947_11
  simp only [← c58719, ← c58720, ← c58721] at e_947_11
  have hr := e_947_11
  linear_combination hr

theorem publicBatchWrapper86_f15199 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 947 51) = a (.wire 78 51) * a (.virt 15325) := by
  have c58722 := (publicBatchWrapper86_copies1835 a h).2.2.1
  have c58723 := (publicBatchWrapper86_copies1835 a h).2.2.2.1
  have c58724 := (publicBatchWrapper86_copies1835 a h).2.2.2.2.1
  have e_947_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row947 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_947_12
  simp only [← c58722, ← c58723, ← c58724] at e_947_12
  have hr := e_947_12
  linear_combination hr

theorem publicBatchWrapper86_f15200 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 947 55) = a (.wire 78 51) * a (.virt 15326) := by
  have c58725 := (publicBatchWrapper86_copies1835 a h).2.2.2.2.2.1
  have c58726 := (publicBatchWrapper86_copies1835 a h).2.2.2.2.2.2.1
  have c58727 := (publicBatchWrapper86_copies1835 a h).2.2.2.2.2.2.2.1
  have e_947_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row947 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_947_13
  simp only [← c58725, ← c58726, ← c58727] at e_947_13
  have hr := e_947_13
  linear_combination hr

theorem publicBatchWrapper86_f15201 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 947 59) = a (.wire 78 51) * a (.virt 15327) := by
  have c58728 := (publicBatchWrapper86_copies1835 a h).2.2.2.2.2.2.2.2.1
  have c58729 := (publicBatchWrapper86_copies1835 a h).2.2.2.2.2.2.2.2.2.1
  have c58730 := (publicBatchWrapper86_copies1835 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_947_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row947 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_947_14
  simp only [← c58728, ← c58729, ← c58730] at e_947_14
  have hr := e_947_14
  linear_combination hr

theorem publicBatchWrapper86_f15202 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 947 63) = a (.wire 78 51) * a (.virt 15328) := by
  have c58731 := (publicBatchWrapper86_copies1835 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c58732 := (publicBatchWrapper86_copies1835 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58733 := (publicBatchWrapper86_copies1835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_947_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row947 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_947_15
  simp only [← c58731, ← c58732, ← c58733] at e_947_15
  have hr := e_947_15
  linear_combination hr

theorem publicBatchWrapper86_f15203 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 947 67) = a (.wire 78 51) * a (.virt 15329) := by
  have c58734 := (publicBatchWrapper86_copies1835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58735 := (publicBatchWrapper86_copies1835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58736 := (publicBatchWrapper86_copies1835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_947_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row947 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_947_16
  simp only [← c58734, ← c58735, ← c58736] at e_947_16
  have hr := e_947_16
  linear_combination hr

theorem publicBatchWrapper86_f15204 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 947 71) = a (.wire 78 51) * a (.virt 15330) := by
  have c58737 := (publicBatchWrapper86_copies1835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58738 := (publicBatchWrapper86_copies1835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58739 := (publicBatchWrapper86_copies1835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_947_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row947 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_947_17
  simp only [← c58737, ← c58738, ← c58739] at e_947_17
  have hr := e_947_17
  linear_combination hr

theorem publicBatchWrapper86_f15205 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 947 75) = a (.wire 78 51) * a (.virt 15331) := by
  have c58740 := (publicBatchWrapper86_copies1835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58741 := (publicBatchWrapper86_copies1835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58742 := (publicBatchWrapper86_copies1835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_947_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row947 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_947_18
  simp only [← c58740, ← c58741, ← c58742] at e_947_18
  have hr := e_947_18
  linear_combination hr

theorem publicBatchWrapper86_f15206 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 947 79) = a (.wire 78 51) * a (.virt 15332) := by
  have c58743 := (publicBatchWrapper86_copies1835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58744 := (publicBatchWrapper86_copies1835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58745 := (publicBatchWrapper86_copies1835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_947_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row947 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_947_19
  simp only [← c58743, ← c58744, ← c58745] at e_947_19
  have hr := e_947_19
  linear_combination hr

theorem publicBatchWrapper86_f15207 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 948 3) = a (.wire 78 51) * a (.virt 15333) := by
  have c58746 := (publicBatchWrapper86_copies1835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58747 := (publicBatchWrapper86_copies1835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58748 := (publicBatchWrapper86_copies1835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_948_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row948 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_948_0
  simp only [← c58746, ← c58747, ← c58748] at e_948_0
  have hr := e_948_0
  linear_combination hr

theorem publicBatchWrapper86_f15208 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 948 7) = a (.wire 78 51) * a (.virt 15334) := by
  have c58749 := (publicBatchWrapper86_copies1835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58750 := (publicBatchWrapper86_copies1835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58751 := (publicBatchWrapper86_copies1835 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_948_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row948 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_948_1
  simp only [← c58749, ← c58750, ← c58751] at e_948_1
  have hr := e_948_1
  linear_combination hr

theorem publicBatchWrapper86_f15209 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 948 11) = a (.wire 78 51) * a (.virt 15335) := by
  have c58752 := (publicBatchWrapper86_copies1836 a h).1
  have c58753 := (publicBatchWrapper86_copies1836 a h).2.1
  have c58754 := (publicBatchWrapper86_copies1836 a h).2.2.1
  have e_948_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row948 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_948_2
  simp only [← c58752, ← c58753, ← c58754] at e_948_2
  have hr := e_948_2
  linear_combination hr

theorem publicBatchWrapper86_f15210 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 948 15) = a (.wire 78 51) * a (.virt 15336) := by
  have c58755 := (publicBatchWrapper86_copies1836 a h).2.2.2.1
  have c58756 := (publicBatchWrapper86_copies1836 a h).2.2.2.2.1
  have c58757 := (publicBatchWrapper86_copies1836 a h).2.2.2.2.2.1
  have e_948_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row948 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_948_3
  simp only [← c58755, ← c58756, ← c58757] at e_948_3
  have hr := e_948_3
  linear_combination hr

theorem publicBatchWrapper86_f15211 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 948 19) = a (.wire 78 51) * a (.virt 15337) := by
  have c58758 := (publicBatchWrapper86_copies1836 a h).2.2.2.2.2.2.1
  have c58759 := (publicBatchWrapper86_copies1836 a h).2.2.2.2.2.2.2.1
  have c58760 := (publicBatchWrapper86_copies1836 a h).2.2.2.2.2.2.2.2.1
  have e_948_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row948 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_948_4
  simp only [← c58758, ← c58759, ← c58760] at e_948_4
  have hr := e_948_4
  linear_combination hr

theorem publicBatchWrapper86_f15212 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 948 23) = a (.wire 78 51) * a (.virt 15338) := by
  have c58761 := (publicBatchWrapper86_copies1836 a h).2.2.2.2.2.2.2.2.2.1
  have c58762 := (publicBatchWrapper86_copies1836 a h).2.2.2.2.2.2.2.2.2.2.1
  have c58763 := (publicBatchWrapper86_copies1836 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_948_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row948 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_948_5
  simp only [← c58761, ← c58762, ← c58763] at e_948_5
  have hr := e_948_5
  linear_combination hr

theorem publicBatchWrapper86_f15213 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 948 27) = a (.wire 78 51) * a (.virt 15339) := by
  have c58764 := (publicBatchWrapper86_copies1836 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58765 := (publicBatchWrapper86_copies1836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58766 := (publicBatchWrapper86_copies1836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_948_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row948 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_948_6
  simp only [← c58764, ← c58765, ← c58766] at e_948_6
  have hr := e_948_6
  linear_combination hr

theorem publicBatchWrapper86_f15214 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 948 31) = a (.wire 78 51) * a (.virt 15340) := by
  have c58767 := (publicBatchWrapper86_copies1836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58768 := (publicBatchWrapper86_copies1836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58769 := (publicBatchWrapper86_copies1836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_948_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row948 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_948_7
  simp only [← c58767, ← c58768, ← c58769] at e_948_7
  have hr := e_948_7
  linear_combination hr

theorem publicBatchWrapper86_f15215 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 948 35) = a (.wire 78 51) * a (.virt 15341) := by
  have c58770 := (publicBatchWrapper86_copies1836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58771 := (publicBatchWrapper86_copies1836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58772 := (publicBatchWrapper86_copies1836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_948_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row948 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_948_8
  simp only [← c58770, ← c58771, ← c58772] at e_948_8
  have hr := e_948_8
  linear_combination hr

theorem publicBatchWrapper86_f15216 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 948 39) = a (.wire 78 51) * a (.virt 15342) := by
  have c58773 := (publicBatchWrapper86_copies1836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58774 := (publicBatchWrapper86_copies1836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58775 := (publicBatchWrapper86_copies1836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_948_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row948 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_948_9
  simp only [← c58773, ← c58774, ← c58775] at e_948_9
  have hr := e_948_9
  linear_combination hr

theorem publicBatchWrapper86_f15217 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 948 43) = a (.wire 78 51) * a (.virt 15343) := by
  have c58776 := (publicBatchWrapper86_copies1836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58777 := (publicBatchWrapper86_copies1836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58778 := (publicBatchWrapper86_copies1836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_948_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row948 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_948_10
  simp only [← c58776, ← c58777, ← c58778] at e_948_10
  have hr := e_948_10
  linear_combination hr

theorem publicBatchWrapper86_f15218 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 948 47) = a (.wire 78 51) * a (.virt 15344) := by
  have c58779 := (publicBatchWrapper86_copies1836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58780 := (publicBatchWrapper86_copies1836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58781 := (publicBatchWrapper86_copies1836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_948_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row948 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_948_11
  simp only [← c58779, ← c58780, ← c58781] at e_948_11
  have hr := e_948_11
  linear_combination hr

theorem publicBatchWrapper86_f15219 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 948 51) = a (.wire 78 51) * a (.virt 15345) := by
  have c58782 := (publicBatchWrapper86_copies1836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58783 := (publicBatchWrapper86_copies1836 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c58784 := (publicBatchWrapper86_copies1837 a h).1
  have e_948_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row948 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_948_12
  simp only [← c58782, ← c58783, ← c58784] at e_948_12
  have hr := e_948_12
  linear_combination hr

theorem publicBatchWrapper86_f15220 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 948 55) = a (.wire 78 51) * a (.virt 15346) := by
  have c58785 := (publicBatchWrapper86_copies1837 a h).2.1
  have c58786 := (publicBatchWrapper86_copies1837 a h).2.2.1
  have c58787 := (publicBatchWrapper86_copies1837 a h).2.2.2.1
  have e_948_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row948 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_948_13
  simp only [← c58785, ← c58786, ← c58787] at e_948_13
  have hr := e_948_13
  linear_combination hr

theorem publicBatchWrapper86_f15221 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 948 59) = a (.wire 78 51) * a (.virt 15347) := by
  have c58788 := (publicBatchWrapper86_copies1837 a h).2.2.2.2.1
  have c58789 := (publicBatchWrapper86_copies1837 a h).2.2.2.2.2.1
  have c58790 := (publicBatchWrapper86_copies1837 a h).2.2.2.2.2.2.1
  have e_948_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row948 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_948_14
  simp only [← c58788, ← c58789, ← c58790] at e_948_14
  have hr := e_948_14
  linear_combination hr

theorem publicBatchWrapper86_f15222 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 948 63) = a (.wire 78 51) * a (.virt 15348) := by
  have c58791 := (publicBatchWrapper86_copies1837 a h).2.2.2.2.2.2.2.1
  have c58792 := (publicBatchWrapper86_copies1837 a h).2.2.2.2.2.2.2.2.1
  have c58793 := (publicBatchWrapper86_copies1837 a h).2.2.2.2.2.2.2.2.2.1
  have e_948_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row948 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_948_15
  simp only [← c58791, ← c58792, ← c58793] at e_948_15
  have hr := e_948_15
  linear_combination hr

theorem publicBatchWrapper86_f15223 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 948 67) = a (.wire 78 51) * a (.virt 15349) := by
  have c58794 := (publicBatchWrapper86_copies1837 a h).2.2.2.2.2.2.2.2.2.2.1
  have c58795 := (publicBatchWrapper86_copies1837 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c58796 := (publicBatchWrapper86_copies1837 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_948_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row948 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_948_16
  simp only [← c58794, ← c58795, ← c58796] at e_948_16
  have hr := e_948_16
  linear_combination hr

theorem publicBatchWrapper86_f15224 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 948 71) = a (.wire 78 51) * a (.virt 15350) := by
  have c58797 := (publicBatchWrapper86_copies1837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58798 := (publicBatchWrapper86_copies1837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58799 := (publicBatchWrapper86_copies1837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_948_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row948 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_948_17
  simp only [← c58797, ← c58798, ← c58799] at e_948_17
  have hr := e_948_17
  linear_combination hr

theorem publicBatchWrapper86_f15225 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 948 75) = a (.wire 78 51) * a (.virt 15351) := by
  have c58800 := (publicBatchWrapper86_copies1837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58801 := (publicBatchWrapper86_copies1837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58802 := (publicBatchWrapper86_copies1837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_948_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row948 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_948_18
  simp only [← c58800, ← c58801, ← c58802] at e_948_18
  have hr := e_948_18
  linear_combination hr

theorem publicBatchWrapper86_f15226 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 948 79) = a (.wire 78 51) * a (.virt 15352) := by
  have c58803 := (publicBatchWrapper86_copies1837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58804 := (publicBatchWrapper86_copies1837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58805 := (publicBatchWrapper86_copies1837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_948_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row948 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_948_19
  simp only [← c58803, ← c58804, ← c58805] at e_948_19
  have hr := e_948_19
  linear_combination hr

theorem publicBatchWrapper86_f15227 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 949 3) = a (.wire 78 51) * a (.virt 15353) := by
  have c58806 := (publicBatchWrapper86_copies1837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58807 := (publicBatchWrapper86_copies1837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58808 := (publicBatchWrapper86_copies1837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_949_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row949 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_949_0
  simp only [← c58806, ← c58807, ← c58808] at e_949_0
  have hr := e_949_0
  linear_combination hr

theorem publicBatchWrapper86_f15228 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 949 7) = a (.wire 78 51) * a (.virt 15354) := by
  have c58809 := (publicBatchWrapper86_copies1837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58810 := (publicBatchWrapper86_copies1837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58811 := (publicBatchWrapper86_copies1837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_949_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row949 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_949_1
  simp only [← c58809, ← c58810, ← c58811] at e_949_1
  have hr := e_949_1
  linear_combination hr

theorem publicBatchWrapper86_f15229 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 949 11) = a (.wire 78 51) * a (.virt 15355) := by
  have c58812 := (publicBatchWrapper86_copies1837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58813 := (publicBatchWrapper86_copies1837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58814 := (publicBatchWrapper86_copies1837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_949_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row949 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_949_2
  simp only [← c58812, ← c58813, ← c58814] at e_949_2
  have hr := e_949_2
  linear_combination hr

theorem publicBatchWrapper86_f15230 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 949 15) = a (.wire 78 51) * a (.virt 15356) := by
  have c58815 := (publicBatchWrapper86_copies1837 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c58816 := (publicBatchWrapper86_copies1838 a h).1
  have c58817 := (publicBatchWrapper86_copies1838 a h).2.1
  have e_949_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row949 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_949_3
  simp only [← c58815, ← c58816, ← c58817] at e_949_3
  have hr := e_949_3
  linear_combination hr

theorem publicBatchWrapper86_f15231 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 949 19) = a (.wire 78 51) * a (.virt 15357) := by
  have c58818 := (publicBatchWrapper86_copies1838 a h).2.2.1
  have c58819 := (publicBatchWrapper86_copies1838 a h).2.2.2.1
  have c58820 := (publicBatchWrapper86_copies1838 a h).2.2.2.2.1
  have e_949_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row949 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_949_4
  simp only [← c58818, ← c58819, ← c58820] at e_949_4
  have hr := e_949_4
  linear_combination hr

theorem publicBatchWrapper86_f15232 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 949 23) = a (.wire 78 51) * a (.virt 15358) := by
  have c58821 := (publicBatchWrapper86_copies1838 a h).2.2.2.2.2.1
  have c58822 := (publicBatchWrapper86_copies1838 a h).2.2.2.2.2.2.1
  have c58823 := (publicBatchWrapper86_copies1838 a h).2.2.2.2.2.2.2.1
  have e_949_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row949 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_949_5
  simp only [← c58821, ← c58822, ← c58823] at e_949_5
  have hr := e_949_5
  linear_combination hr

theorem publicBatchWrapper86_f15233 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 949 27) = a (.wire 78 51) * a (.virt 15359) := by
  have c58824 := (publicBatchWrapper86_copies1838 a h).2.2.2.2.2.2.2.2.1
  have c58825 := (publicBatchWrapper86_copies1838 a h).2.2.2.2.2.2.2.2.2.1
  have c58826 := (publicBatchWrapper86_copies1838 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_949_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row949 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_949_6
  simp only [← c58824, ← c58825, ← c58826] at e_949_6
  have hr := e_949_6
  linear_combination hr

theorem publicBatchWrapper86_f15234 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 949 31) = a (.wire 78 51) * a (.virt 15360) := by
  have c58827 := (publicBatchWrapper86_copies1838 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c58828 := (publicBatchWrapper86_copies1838 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58829 := (publicBatchWrapper86_copies1838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_949_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row949 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_949_7
  simp only [← c58827, ← c58828, ← c58829] at e_949_7
  have hr := e_949_7
  linear_combination hr

theorem publicBatchWrapper86_f15235 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 949 35) = a (.wire 78 51) * a (.virt 15361) := by
  have c58830 := (publicBatchWrapper86_copies1838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58831 := (publicBatchWrapper86_copies1838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58832 := (publicBatchWrapper86_copies1838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_949_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row949 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_949_8
  simp only [← c58830, ← c58831, ← c58832] at e_949_8
  have hr := e_949_8
  linear_combination hr

theorem publicBatchWrapper86_f15236 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 949 39) = a (.wire 78 51) * a (.virt 15362) := by
  have c58833 := (publicBatchWrapper86_copies1838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58834 := (publicBatchWrapper86_copies1838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58835 := (publicBatchWrapper86_copies1838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_949_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row949 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_949_9
  simp only [← c58833, ← c58834, ← c58835] at e_949_9
  have hr := e_949_9
  linear_combination hr

theorem publicBatchWrapper86_f15237 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 949 43) = a (.wire 78 51) * a (.virt 15363) := by
  have c58836 := (publicBatchWrapper86_copies1838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58837 := (publicBatchWrapper86_copies1838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58838 := (publicBatchWrapper86_copies1838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_949_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row949 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_949_10
  simp only [← c58836, ← c58837, ← c58838] at e_949_10
  have hr := e_949_10
  linear_combination hr

theorem publicBatchWrapper86_f15238 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 949 47) = a (.wire 78 51) * a (.virt 15364) := by
  have c58839 := (publicBatchWrapper86_copies1838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58840 := (publicBatchWrapper86_copies1838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58841 := (publicBatchWrapper86_copies1838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_949_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row949 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_949_11
  simp only [← c58839, ← c58840, ← c58841] at e_949_11
  have hr := e_949_11
  linear_combination hr

theorem publicBatchWrapper86_f15239 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 949 51) = a (.wire 78 51) * a (.virt 15365) := by
  have c58842 := (publicBatchWrapper86_copies1838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58843 := (publicBatchWrapper86_copies1838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58844 := (publicBatchWrapper86_copies1838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_949_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row949 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_949_12
  simp only [← c58842, ← c58843, ← c58844] at e_949_12
  have hr := e_949_12
  linear_combination hr

theorem publicBatchWrapper86_f15240 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 949 55) = a (.wire 78 51) * a (.virt 15366) := by
  have c58845 := (publicBatchWrapper86_copies1838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58846 := (publicBatchWrapper86_copies1838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58847 := (publicBatchWrapper86_copies1838 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_949_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row949 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_949_13
  simp only [← c58845, ← c58846, ← c58847] at e_949_13
  have hr := e_949_13
  linear_combination hr

theorem publicBatchWrapper86_f15241 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 949 59) = a (.wire 78 51) * a (.virt 15367) := by
  have c58848 := (publicBatchWrapper86_copies1839 a h).1
  have c58849 := (publicBatchWrapper86_copies1839 a h).2.1
  have c58850 := (publicBatchWrapper86_copies1839 a h).2.2.1
  have e_949_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row949 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_949_14
  simp only [← c58848, ← c58849, ← c58850] at e_949_14
  have hr := e_949_14
  linear_combination hr

theorem publicBatchWrapper86_f15242 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 949 63) = a (.wire 78 51) * a (.virt 15368) := by
  have c58851 := (publicBatchWrapper86_copies1839 a h).2.2.2.1
  have c58852 := (publicBatchWrapper86_copies1839 a h).2.2.2.2.1
  have c58853 := (publicBatchWrapper86_copies1839 a h).2.2.2.2.2.1
  have e_949_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row949 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_949_15
  simp only [← c58851, ← c58852, ← c58853] at e_949_15
  have hr := e_949_15
  linear_combination hr

theorem publicBatchWrapper86_f15243 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 949 67) = a (.wire 78 51) * a (.virt 15369) := by
  have c58854 := (publicBatchWrapper86_copies1839 a h).2.2.2.2.2.2.1
  have c58855 := (publicBatchWrapper86_copies1839 a h).2.2.2.2.2.2.2.1
  have c58856 := (publicBatchWrapper86_copies1839 a h).2.2.2.2.2.2.2.2.1
  have e_949_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row949 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_949_16
  simp only [← c58854, ← c58855, ← c58856] at e_949_16
  have hr := e_949_16
  linear_combination hr

theorem publicBatchWrapper86_f15244 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 949 71) = a (.wire 80 7) * a (.virt 15410) := by
  have c58857 := (publicBatchWrapper86_copies1839 a h).2.2.2.2.2.2.2.2.2.1
  have c58858 := (publicBatchWrapper86_copies1839 a h).2.2.2.2.2.2.2.2.2.2.1
  have c58859 := (publicBatchWrapper86_copies1839 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_949_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row949 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_949_17
  simp only [← c58857, ← c58858, ← c58859] at e_949_17
  have hr := e_949_17
  linear_combination hr

theorem publicBatchWrapper86_f15245 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 949 75) = a (.wire 80 7) * a (.virt 15411) := by
  have c58860 := (publicBatchWrapper86_copies1839 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58861 := (publicBatchWrapper86_copies1839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58862 := (publicBatchWrapper86_copies1839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_949_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row949 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_949_18
  simp only [← c58860, ← c58861, ← c58862] at e_949_18
  have hr := e_949_18
  linear_combination hr

theorem publicBatchWrapper86_f15246 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 949 79) = a (.wire 80 7) * a (.virt 15412) := by
  have c58863 := (publicBatchWrapper86_copies1839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58864 := (publicBatchWrapper86_copies1839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58865 := (publicBatchWrapper86_copies1839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_949_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row949 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_949_19
  simp only [← c58863, ← c58864, ← c58865] at e_949_19
  have hr := e_949_19
  linear_combination hr

theorem publicBatchWrapper86_f15247 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 950 3) = a (.wire 80 7) * a (.virt 15413) := by
  have c58866 := (publicBatchWrapper86_copies1839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58867 := (publicBatchWrapper86_copies1839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58868 := (publicBatchWrapper86_copies1839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_950_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row950 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_950_0
  simp only [← c58866, ← c58867, ← c58868] at e_950_0
  have hr := e_950_0
  linear_combination hr

theorem publicBatchWrapper86_f15248 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 950 7) = a (.wire 80 7) * a (.virt 15414) := by
  have c58869 := (publicBatchWrapper86_copies1839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58870 := (publicBatchWrapper86_copies1839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58871 := (publicBatchWrapper86_copies1839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_950_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row950 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_950_1
  simp only [← c58869, ← c58870, ← c58871] at e_950_1
  have hr := e_950_1
  linear_combination hr

theorem publicBatchWrapper86_f15249 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 950 11) = a (.wire 80 7) * a (.virt 15415) := by
  have c58872 := (publicBatchWrapper86_copies1839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58873 := (publicBatchWrapper86_copies1839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58874 := (publicBatchWrapper86_copies1839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_950_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row950 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_950_2
  simp only [← c58872, ← c58873, ← c58874] at e_950_2
  have hr := e_950_2
  linear_combination hr

theorem publicBatchWrapper86_f15250 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 950 15) = a (.wire 80 7) * a (.virt 15416) := by
  have c58875 := (publicBatchWrapper86_copies1839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58876 := (publicBatchWrapper86_copies1839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58877 := (publicBatchWrapper86_copies1839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_950_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row950 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_950_3
  simp only [← c58875, ← c58876, ← c58877] at e_950_3
  have hr := e_950_3
  linear_combination hr

theorem publicBatchWrapper86_f15251 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 950 19) = a (.wire 80 7) * a (.virt 15417) := by
  have c58878 := (publicBatchWrapper86_copies1839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58879 := (publicBatchWrapper86_copies1839 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c58880 := (publicBatchWrapper86_copies1840 a h).1
  have e_950_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row950 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_950_4
  simp only [← c58878, ← c58879, ← c58880] at e_950_4
  have hr := e_950_4
  linear_combination hr

theorem publicBatchWrapper86_f15252 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 950 23) = a (.wire 80 7) * a (.virt 15418) := by
  have c58881 := (publicBatchWrapper86_copies1840 a h).2.1
  have c58882 := (publicBatchWrapper86_copies1840 a h).2.2.1
  have c58883 := (publicBatchWrapper86_copies1840 a h).2.2.2.1
  have e_950_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row950 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_950_5
  simp only [← c58881, ← c58882, ← c58883] at e_950_5
  have hr := e_950_5
  linear_combination hr

theorem publicBatchWrapper86_f15253 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 950 27) = a (.wire 80 7) * a (.virt 15419) := by
  have c58884 := (publicBatchWrapper86_copies1840 a h).2.2.2.2.1
  have c58885 := (publicBatchWrapper86_copies1840 a h).2.2.2.2.2.1
  have c58886 := (publicBatchWrapper86_copies1840 a h).2.2.2.2.2.2.1
  have e_950_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row950 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_950_6
  simp only [← c58884, ← c58885, ← c58886] at e_950_6
  have hr := e_950_6
  linear_combination hr

theorem publicBatchWrapper86_f15254 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 950 31) = a (.wire 80 7) * a (.virt 15420) := by
  have c58887 := (publicBatchWrapper86_copies1840 a h).2.2.2.2.2.2.2.1
  have c58888 := (publicBatchWrapper86_copies1840 a h).2.2.2.2.2.2.2.2.1
  have c58889 := (publicBatchWrapper86_copies1840 a h).2.2.2.2.2.2.2.2.2.1
  have e_950_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row950 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_950_7
  simp only [← c58887, ← c58888, ← c58889] at e_950_7
  have hr := e_950_7
  linear_combination hr

theorem publicBatchWrapper86_f15255 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 950 35) = a (.wire 80 7) * a (.virt 15421) := by
  have c58890 := (publicBatchWrapper86_copies1840 a h).2.2.2.2.2.2.2.2.2.2.1
  have c58891 := (publicBatchWrapper86_copies1840 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c58892 := (publicBatchWrapper86_copies1840 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_950_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row950 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_950_8
  simp only [← c58890, ← c58891, ← c58892] at e_950_8
  have hr := e_950_8
  linear_combination hr

theorem publicBatchWrapper86_f15256 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 950 39) = a (.wire 80 7) * a (.virt 15422) := by
  have c58893 := (publicBatchWrapper86_copies1840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58894 := (publicBatchWrapper86_copies1840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58895 := (publicBatchWrapper86_copies1840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_950_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row950 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_950_9
  simp only [← c58893, ← c58894, ← c58895] at e_950_9
  have hr := e_950_9
  linear_combination hr

theorem publicBatchWrapper86_f15257 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 950 43) = a (.wire 80 7) * a (.virt 15423) := by
  have c58896 := (publicBatchWrapper86_copies1840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58897 := (publicBatchWrapper86_copies1840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58898 := (publicBatchWrapper86_copies1840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_950_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row950 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_950_10
  simp only [← c58896, ← c58897, ← c58898] at e_950_10
  have hr := e_950_10
  linear_combination hr

theorem publicBatchWrapper86_f15258 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 950 47) = a (.wire 80 7) * a (.virt 15424) := by
  have c58899 := (publicBatchWrapper86_copies1840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58900 := (publicBatchWrapper86_copies1840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58901 := (publicBatchWrapper86_copies1840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_950_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row950 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_950_11
  simp only [← c58899, ← c58900, ← c58901] at e_950_11
  have hr := e_950_11
  linear_combination hr

theorem publicBatchWrapper86_f15259 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 950 51) = a (.wire 80 7) * a (.virt 15425) := by
  have c58902 := (publicBatchWrapper86_copies1840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58903 := (publicBatchWrapper86_copies1840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58904 := (publicBatchWrapper86_copies1840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_950_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row950 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_950_12
  simp only [← c58902, ← c58903, ← c58904] at e_950_12
  have hr := e_950_12
  linear_combination hr

theorem publicBatchWrapper86_f15260 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 950 55) = a (.wire 80 7) * a (.virt 15426) := by
  have c58905 := (publicBatchWrapper86_copies1840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58906 := (publicBatchWrapper86_copies1840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58907 := (publicBatchWrapper86_copies1840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_950_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row950 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_950_13
  simp only [← c58905, ← c58906, ← c58907] at e_950_13
  have hr := e_950_13
  linear_combination hr

theorem publicBatchWrapper86_f15261 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 950 59) = a (.wire 80 7) * a (.virt 15427) := by
  have c58908 := (publicBatchWrapper86_copies1840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58909 := (publicBatchWrapper86_copies1840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58910 := (publicBatchWrapper86_copies1840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_950_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row950 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_950_14
  simp only [← c58908, ← c58909, ← c58910] at e_950_14
  have hr := e_950_14
  linear_combination hr

theorem publicBatchWrapper86_f15262 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 950 63) = a (.wire 80 7) * a (.virt 15428) := by
  have c58911 := (publicBatchWrapper86_copies1840 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c58912 := (publicBatchWrapper86_copies1841 a h).1
  have c58913 := (publicBatchWrapper86_copies1841 a h).2.1
  have e_950_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row950 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_950_15
  simp only [← c58911, ← c58912, ← c58913] at e_950_15
  have hr := e_950_15
  linear_combination hr

theorem publicBatchWrapper86_f15263 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 950 67) = a (.wire 80 7) * a (.virt 15429) := by
  have c58914 := (publicBatchWrapper86_copies1841 a h).2.2.1
  have c58915 := (publicBatchWrapper86_copies1841 a h).2.2.2.1
  have c58916 := (publicBatchWrapper86_copies1841 a h).2.2.2.2.1
  have e_950_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row950 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_950_16
  simp only [← c58914, ← c58915, ← c58916] at e_950_16
  have hr := e_950_16
  linear_combination hr

theorem publicBatchWrapper86_f15264 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 950 71) = a (.wire 80 7) * a (.virt 15430) := by
  have c58917 := (publicBatchWrapper86_copies1841 a h).2.2.2.2.2.1
  have c58918 := (publicBatchWrapper86_copies1841 a h).2.2.2.2.2.2.1
  have c58919 := (publicBatchWrapper86_copies1841 a h).2.2.2.2.2.2.2.1
  have e_950_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row950 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_950_17
  simp only [← c58917, ← c58918, ← c58919] at e_950_17
  have hr := e_950_17
  linear_combination hr

theorem publicBatchWrapper86_f15265 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 950 75) = a (.wire 80 7) * a (.virt 15431) := by
  have c58920 := (publicBatchWrapper86_copies1841 a h).2.2.2.2.2.2.2.2.1
  have c58921 := (publicBatchWrapper86_copies1841 a h).2.2.2.2.2.2.2.2.2.1
  have c58922 := (publicBatchWrapper86_copies1841 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_950_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row950 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_950_18
  simp only [← c58920, ← c58921, ← c58922] at e_950_18
  have hr := e_950_18
  linear_combination hr

theorem publicBatchWrapper86_f15266 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 950 79) = a (.wire 80 7) * a (.virt 15432) := by
  have c58923 := (publicBatchWrapper86_copies1841 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c58924 := (publicBatchWrapper86_copies1841 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58925 := (publicBatchWrapper86_copies1841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_950_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row950 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_950_19
  simp only [← c58923, ← c58924, ← c58925] at e_950_19
  have hr := e_950_19
  linear_combination hr

theorem publicBatchWrapper86_f15267 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 951 3) = a (.wire 80 7) * a (.virt 15433) := by
  have c58926 := (publicBatchWrapper86_copies1841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58927 := (publicBatchWrapper86_copies1841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58928 := (publicBatchWrapper86_copies1841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_951_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row951 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_951_0
  simp only [← c58926, ← c58927, ← c58928] at e_951_0
  have hr := e_951_0
  linear_combination hr

theorem publicBatchWrapper86_f15268 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 951 7) = a (.wire 80 7) * a (.virt 15434) := by
  have c58929 := (publicBatchWrapper86_copies1841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58930 := (publicBatchWrapper86_copies1841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58931 := (publicBatchWrapper86_copies1841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_951_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row951 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_951_1
  simp only [← c58929, ← c58930, ← c58931] at e_951_1
  have hr := e_951_1
  linear_combination hr

theorem publicBatchWrapper86_f15269 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 951 11) = a (.wire 80 7) * a (.virt 15435) := by
  have c58932 := (publicBatchWrapper86_copies1841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58933 := (publicBatchWrapper86_copies1841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58934 := (publicBatchWrapper86_copies1841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_951_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row951 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_951_2
  simp only [← c58932, ← c58933, ← c58934] at e_951_2
  have hr := e_951_2
  linear_combination hr

theorem publicBatchWrapper86_f15270 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 951 15) = a (.wire 80 7) * a (.virt 15436) := by
  have c58935 := (publicBatchWrapper86_copies1841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58936 := (publicBatchWrapper86_copies1841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58937 := (publicBatchWrapper86_copies1841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_951_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row951 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_951_3
  simp only [← c58935, ← c58936, ← c58937] at e_951_3
  have hr := e_951_3
  linear_combination hr

theorem publicBatchWrapper86_f15271 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 951 19) = a (.wire 80 7) * a (.virt 15437) := by
  have c58938 := (publicBatchWrapper86_copies1841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58939 := (publicBatchWrapper86_copies1841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58940 := (publicBatchWrapper86_copies1841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_951_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row951 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_951_4
  simp only [← c58938, ← c58939, ← c58940] at e_951_4
  have hr := e_951_4
  linear_combination hr

theorem publicBatchWrapper86_f15272 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 951 23) = a (.wire 80 7) * a (.virt 15438) := by
  have c58941 := (publicBatchWrapper86_copies1841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58942 := (publicBatchWrapper86_copies1841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58943 := (publicBatchWrapper86_copies1841 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_951_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row951 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_951_5
  simp only [← c58941, ← c58942, ← c58943] at e_951_5
  have hr := e_951_5
  linear_combination hr

theorem publicBatchWrapper86_f15273 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 951 27) = a (.wire 80 7) * a (.virt 15439) := by
  have c58944 := (publicBatchWrapper86_copies1842 a h).1
  have c58945 := (publicBatchWrapper86_copies1842 a h).2.1
  have c58946 := (publicBatchWrapper86_copies1842 a h).2.2.1
  have e_951_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row951 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_951_6
  simp only [← c58944, ← c58945, ← c58946] at e_951_6
  have hr := e_951_6
  linear_combination hr

theorem publicBatchWrapper86_f15274 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 951 31) = a (.wire 80 7) * a (.virt 15440) := by
  have c58947 := (publicBatchWrapper86_copies1842 a h).2.2.2.1
  have c58948 := (publicBatchWrapper86_copies1842 a h).2.2.2.2.1
  have c58949 := (publicBatchWrapper86_copies1842 a h).2.2.2.2.2.1
  have e_951_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row951 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_951_7
  simp only [← c58947, ← c58948, ← c58949] at e_951_7
  have hr := e_951_7
  linear_combination hr

theorem publicBatchWrapper86_f15275 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 951 35) = a (.wire 80 7) * a (.virt 15441) := by
  have c58950 := (publicBatchWrapper86_copies1842 a h).2.2.2.2.2.2.1
  have c58951 := (publicBatchWrapper86_copies1842 a h).2.2.2.2.2.2.2.1
  have c58952 := (publicBatchWrapper86_copies1842 a h).2.2.2.2.2.2.2.2.1
  have e_951_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row951 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_951_8
  simp only [← c58950, ← c58951, ← c58952] at e_951_8
  have hr := e_951_8
  linear_combination hr

theorem publicBatchWrapper86_f15276 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 951 39) = a (.wire 80 7) * a (.virt 15442) := by
  have c58953 := (publicBatchWrapper86_copies1842 a h).2.2.2.2.2.2.2.2.2.1
  have c58954 := (publicBatchWrapper86_copies1842 a h).2.2.2.2.2.2.2.2.2.2.1
  have c58955 := (publicBatchWrapper86_copies1842 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_951_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row951 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_951_9
  simp only [← c58953, ← c58954, ← c58955] at e_951_9
  have hr := e_951_9
  linear_combination hr

theorem publicBatchWrapper86_f15277 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 951 43) = a (.wire 80 7) * a (.virt 15443) := by
  have c58956 := (publicBatchWrapper86_copies1842 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58957 := (publicBatchWrapper86_copies1842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58958 := (publicBatchWrapper86_copies1842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_951_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row951 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_951_10
  simp only [← c58956, ← c58957, ← c58958] at e_951_10
  have hr := e_951_10
  linear_combination hr

theorem publicBatchWrapper86_f15278 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 951 47) = a (.wire 80 7) * a (.virt 15444) := by
  have c58959 := (publicBatchWrapper86_copies1842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58960 := (publicBatchWrapper86_copies1842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58961 := (publicBatchWrapper86_copies1842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_951_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row951 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_951_11
  simp only [← c58959, ← c58960, ← c58961] at e_951_11
  have hr := e_951_11
  linear_combination hr

theorem publicBatchWrapper86_f15279 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 951 51) = a (.wire 80 7) * a (.virt 15445) := by
  have c58962 := (publicBatchWrapper86_copies1842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58963 := (publicBatchWrapper86_copies1842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58964 := (publicBatchWrapper86_copies1842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_951_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row951 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_951_12
  simp only [← c58962, ← c58963, ← c58964] at e_951_12
  have hr := e_951_12
  linear_combination hr

theorem publicBatchWrapper86_f15280 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 951 55) = a (.wire 80 7) * a (.virt 15446) := by
  have c58965 := (publicBatchWrapper86_copies1842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58966 := (publicBatchWrapper86_copies1842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58967 := (publicBatchWrapper86_copies1842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_951_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row951 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_951_13
  simp only [← c58965, ← c58966, ← c58967] at e_951_13
  have hr := e_951_13
  linear_combination hr

theorem publicBatchWrapper86_f15281 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 951 59) = a (.wire 80 7) * a (.virt 15447) := by
  have c58968 := (publicBatchWrapper86_copies1842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58969 := (publicBatchWrapper86_copies1842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58970 := (publicBatchWrapper86_copies1842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_951_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row951 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_951_14
  simp only [← c58968, ← c58969, ← c58970] at e_951_14
  have hr := e_951_14
  linear_combination hr

theorem publicBatchWrapper86_f15282 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 951 63) = a (.wire 80 7) * a (.virt 15448) := by
  have c58971 := (publicBatchWrapper86_copies1842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58972 := (publicBatchWrapper86_copies1842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58973 := (publicBatchWrapper86_copies1842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_951_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row951 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_951_15
  simp only [← c58971, ← c58972, ← c58973] at e_951_15
  have hr := e_951_15
  linear_combination hr

theorem publicBatchWrapper86_f15283 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 951 67) = a (.wire 80 7) * a (.virt 15449) := by
  have c58974 := (publicBatchWrapper86_copies1842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58975 := (publicBatchWrapper86_copies1842 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c58976 := (publicBatchWrapper86_copies1843 a h).1
  have e_951_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row951 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_951_16
  simp only [← c58974, ← c58975, ← c58976] at e_951_16
  have hr := e_951_16
  linear_combination hr

theorem publicBatchWrapper86_f15284 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 951 71) = a (.wire 80 7) * a (.virt 15450) := by
  have c58977 := (publicBatchWrapper86_copies1843 a h).2.1
  have c58978 := (publicBatchWrapper86_copies1843 a h).2.2.1
  have c58979 := (publicBatchWrapper86_copies1843 a h).2.2.2.1
  have e_951_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row951 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_951_17
  simp only [← c58977, ← c58978, ← c58979] at e_951_17
  have hr := e_951_17
  linear_combination hr

theorem publicBatchWrapper86_f15285 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 951 75) = a (.wire 80 7) * a (.virt 15451) := by
  have c58980 := (publicBatchWrapper86_copies1843 a h).2.2.2.2.1
  have c58981 := (publicBatchWrapper86_copies1843 a h).2.2.2.2.2.1
  have c58982 := (publicBatchWrapper86_copies1843 a h).2.2.2.2.2.2.1
  have e_951_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row951 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_951_18
  simp only [← c58980, ← c58981, ← c58982] at e_951_18
  have hr := e_951_18
  linear_combination hr

theorem publicBatchWrapper86_f15286 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 951 79) = a (.wire 80 7) * a (.virt 15452) := by
  have c58983 := (publicBatchWrapper86_copies1843 a h).2.2.2.2.2.2.2.1
  have c58984 := (publicBatchWrapper86_copies1843 a h).2.2.2.2.2.2.2.2.1
  have c58985 := (publicBatchWrapper86_copies1843 a h).2.2.2.2.2.2.2.2.2.1
  have e_951_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row951 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_951_19
  simp only [← c58983, ← c58984, ← c58985] at e_951_19
  have hr := e_951_19
  linear_combination hr

theorem publicBatchWrapper86_f15287 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 952 3) = a (.wire 80 7) * a (.virt 15453) := by
  have c58986 := (publicBatchWrapper86_copies1843 a h).2.2.2.2.2.2.2.2.2.2.1
  have c58987 := (publicBatchWrapper86_copies1843 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c58988 := (publicBatchWrapper86_copies1843 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_952_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row952 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_952_0
  simp only [← c58986, ← c58987, ← c58988] at e_952_0
  have hr := e_952_0
  linear_combination hr

theorem publicBatchWrapper86_f15288 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 952 7) = a (.wire 80 7) * a (.virt 15454) := by
  have c58989 := (publicBatchWrapper86_copies1843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58990 := (publicBatchWrapper86_copies1843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58991 := (publicBatchWrapper86_copies1843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_952_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row952 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_952_1
  simp only [← c58989, ← c58990, ← c58991] at e_952_1
  have hr := e_952_1
  linear_combination hr

theorem publicBatchWrapper86_f15289 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 952 11) = a (.wire 80 7) * a (.virt 15455) := by
  have c58992 := (publicBatchWrapper86_copies1843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58993 := (publicBatchWrapper86_copies1843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58994 := (publicBatchWrapper86_copies1843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_952_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row952 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_952_2
  simp only [← c58992, ← c58993, ← c58994] at e_952_2
  have hr := e_952_2
  linear_combination hr

theorem publicBatchWrapper86_f15290 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 952 15) = a (.wire 80 7) * a (.virt 15456) := by
  have c58995 := (publicBatchWrapper86_copies1843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58996 := (publicBatchWrapper86_copies1843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58997 := (publicBatchWrapper86_copies1843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_952_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row952 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_952_3
  simp only [← c58995, ← c58996, ← c58997] at e_952_3
  have hr := e_952_3
  linear_combination hr

theorem publicBatchWrapper86_f15291 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 952 19) = a (.wire 80 7) * a (.virt 15457) := by
  have c58998 := (publicBatchWrapper86_copies1843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c58999 := (publicBatchWrapper86_copies1843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59000 := (publicBatchWrapper86_copies1843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_952_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row952 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_952_4
  simp only [← c58998, ← c58999, ← c59000] at e_952_4
  have hr := e_952_4
  linear_combination hr

theorem publicBatchWrapper86_f15292 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 952 23) = a (.wire 80 7) * a (.virt 15458) := by
  have c59001 := (publicBatchWrapper86_copies1843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59002 := (publicBatchWrapper86_copies1843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59003 := (publicBatchWrapper86_copies1843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_952_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row952 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_952_5
  simp only [← c59001, ← c59002, ← c59003] at e_952_5
  have hr := e_952_5
  linear_combination hr

theorem publicBatchWrapper86_f15293 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 952 27) = a (.wire 80 7) * a (.virt 15459) := by
  have c59004 := (publicBatchWrapper86_copies1843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59005 := (publicBatchWrapper86_copies1843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59006 := (publicBatchWrapper86_copies1843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_952_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row952 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_952_6
  simp only [← c59004, ← c59005, ← c59006] at e_952_6
  have hr := e_952_6
  linear_combination hr

theorem publicBatchWrapper86_f15294 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 952 31) = a (.wire 80 7) * a (.virt 15460) := by
  have c59007 := (publicBatchWrapper86_copies1843 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c59008 := (publicBatchWrapper86_copies1844 a h).1
  have c59009 := (publicBatchWrapper86_copies1844 a h).2.1
  have e_952_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row952 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_952_7
  simp only [← c59007, ← c59008, ← c59009] at e_952_7
  have hr := e_952_7
  linear_combination hr

theorem publicBatchWrapper86_f15295 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 952 35) = a (.wire 80 7) * a (.virt 15461) := by
  have c59010 := (publicBatchWrapper86_copies1844 a h).2.2.1
  have c59011 := (publicBatchWrapper86_copies1844 a h).2.2.2.1
  have c59012 := (publicBatchWrapper86_copies1844 a h).2.2.2.2.1
  have e_952_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row952 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_952_8
  simp only [← c59010, ← c59011, ← c59012] at e_952_8
  have hr := e_952_8
  linear_combination hr

theorem publicBatchWrapper86_f15296 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 952 39) = a (.wire 80 7) * a (.virt 15462) := by
  have c59013 := (publicBatchWrapper86_copies1844 a h).2.2.2.2.2.1
  have c59014 := (publicBatchWrapper86_copies1844 a h).2.2.2.2.2.2.1
  have c59015 := (publicBatchWrapper86_copies1844 a h).2.2.2.2.2.2.2.1
  have e_952_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row952 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_952_9
  simp only [← c59013, ← c59014, ← c59015] at e_952_9
  have hr := e_952_9
  linear_combination hr

theorem publicBatchWrapper86_f15297 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 952 43) = a (.wire 80 7) * a (.virt 15463) := by
  have c59016 := (publicBatchWrapper86_copies1844 a h).2.2.2.2.2.2.2.2.1
  have c59017 := (publicBatchWrapper86_copies1844 a h).2.2.2.2.2.2.2.2.2.1
  have c59018 := (publicBatchWrapper86_copies1844 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_952_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row952 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_952_10
  simp only [← c59016, ← c59017, ← c59018] at e_952_10
  have hr := e_952_10
  linear_combination hr

theorem publicBatchWrapper86_f15298 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 952 47) = a (.wire 80 7) * a (.virt 15464) := by
  have c59019 := (publicBatchWrapper86_copies1844 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c59020 := (publicBatchWrapper86_copies1844 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59021 := (publicBatchWrapper86_copies1844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_952_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row952 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_952_11
  simp only [← c59019, ← c59020, ← c59021] at e_952_11
  have hr := e_952_11
  linear_combination hr

theorem publicBatchWrapper86_f15299 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 952 51) = a (.wire 80 7) * a (.virt 15465) := by
  have c59022 := (publicBatchWrapper86_copies1844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59023 := (publicBatchWrapper86_copies1844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59024 := (publicBatchWrapper86_copies1844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_952_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row952 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_952_12
  simp only [← c59022, ← c59023, ← c59024] at e_952_12
  have hr := e_952_12
  linear_combination hr

theorem publicBatchWrapper86_f15300 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 952 55) = a (.wire 80 7) * a (.virt 15466) := by
  have c59025 := (publicBatchWrapper86_copies1844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59026 := (publicBatchWrapper86_copies1844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59027 := (publicBatchWrapper86_copies1844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_952_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row952 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_952_13
  simp only [← c59025, ← c59026, ← c59027] at e_952_13
  have hr := e_952_13
  linear_combination hr

theorem publicBatchWrapper86_f15301 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 952 59) = a (.wire 80 7) * a (.virt 15467) := by
  have c59028 := (publicBatchWrapper86_copies1844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59029 := (publicBatchWrapper86_copies1844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59030 := (publicBatchWrapper86_copies1844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_952_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row952 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_952_14
  simp only [← c59028, ← c59029, ← c59030] at e_952_14
  have hr := e_952_14
  linear_combination hr

theorem publicBatchWrapper86_f15302 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 952 63) = a (.wire 80 7) * a (.virt 15468) := by
  have c59031 := (publicBatchWrapper86_copies1844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59032 := (publicBatchWrapper86_copies1844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59033 := (publicBatchWrapper86_copies1844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_952_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row952 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_952_15
  simp only [← c59031, ← c59032, ← c59033] at e_952_15
  have hr := e_952_15
  linear_combination hr

theorem publicBatchWrapper86_f15303 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 952 67) = a (.wire 80 7) * a (.virt 15469) := by
  have c59034 := (publicBatchWrapper86_copies1844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59035 := (publicBatchWrapper86_copies1844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59036 := (publicBatchWrapper86_copies1844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_952_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row952 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_952_16
  simp only [← c59034, ← c59035, ← c59036] at e_952_16
  have hr := e_952_16
  linear_combination hr

theorem publicBatchWrapper86_f15304 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 952 71) = a (.wire 80 7) * a (.virt 15470) := by
  have c59037 := (publicBatchWrapper86_copies1844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59038 := (publicBatchWrapper86_copies1844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59039 := (publicBatchWrapper86_copies1844 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_952_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row952 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_952_17
  simp only [← c59037, ← c59038, ← c59039] at e_952_17
  have hr := e_952_17
  linear_combination hr

theorem publicBatchWrapper86_f15305 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 952 75) = a (.wire 80 7) * a (.virt 15471) := by
  have c59040 := (publicBatchWrapper86_copies1845 a h).1
  have c59041 := (publicBatchWrapper86_copies1845 a h).2.1
  have c59042 := (publicBatchWrapper86_copies1845 a h).2.2.1
  have e_952_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row952 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_952_18
  simp only [← c59040, ← c59041, ← c59042] at e_952_18
  have hr := e_952_18
  linear_combination hr

theorem publicBatchWrapper86_f15306 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 952 79) = a (.wire 80 7) * a (.virt 15472) := by
  have c59043 := (publicBatchWrapper86_copies1845 a h).2.2.2.1
  have c59044 := (publicBatchWrapper86_copies1845 a h).2.2.2.2.1
  have c59045 := (publicBatchWrapper86_copies1845 a h).2.2.2.2.2.1
  have e_952_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row952 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_952_19
  simp only [← c59043, ← c59044, ← c59045] at e_952_19
  have hr := e_952_19
  linear_combination hr

theorem publicBatchWrapper86_f15307 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 953 3) = a (.wire 80 7) * a (.virt 15473) := by
  have c59046 := (publicBatchWrapper86_copies1845 a h).2.2.2.2.2.2.1
  have c59047 := (publicBatchWrapper86_copies1845 a h).2.2.2.2.2.2.2.1
  have c59048 := (publicBatchWrapper86_copies1845 a h).2.2.2.2.2.2.2.2.1
  have e_953_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row953 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_953_0
  simp only [← c59046, ← c59047, ← c59048] at e_953_0
  have hr := e_953_0
  linear_combination hr

theorem publicBatchWrapper86_f15308 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 953 7) = a (.wire 80 7) * a (.virt 15474) := by
  have c59049 := (publicBatchWrapper86_copies1845 a h).2.2.2.2.2.2.2.2.2.1
  have c59050 := (publicBatchWrapper86_copies1845 a h).2.2.2.2.2.2.2.2.2.2.1
  have c59051 := (publicBatchWrapper86_copies1845 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_953_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row953 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_953_1
  simp only [← c59049, ← c59050, ← c59051] at e_953_1
  have hr := e_953_1
  linear_combination hr

theorem publicBatchWrapper86_f15309 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 953 11) = a (.wire 80 7) * a (.virt 15475) := by
  have c59052 := (publicBatchWrapper86_copies1845 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59053 := (publicBatchWrapper86_copies1845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59054 := (publicBatchWrapper86_copies1845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_953_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row953 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_953_2
  simp only [← c59052, ← c59053, ← c59054] at e_953_2
  have hr := e_953_2
  linear_combination hr

theorem publicBatchWrapper86_f15310 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 953 15) = a (.wire 80 7) * a (.virt 15476) := by
  have c59055 := (publicBatchWrapper86_copies1845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59056 := (publicBatchWrapper86_copies1845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59057 := (publicBatchWrapper86_copies1845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_953_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row953 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_953_3
  simp only [← c59055, ← c59056, ← c59057] at e_953_3
  have hr := e_953_3
  linear_combination hr

theorem publicBatchWrapper86_f15311 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 953 19) = a (.wire 80 7) * a (.virt 15477) := by
  have c59058 := (publicBatchWrapper86_copies1845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59059 := (publicBatchWrapper86_copies1845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59060 := (publicBatchWrapper86_copies1845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_953_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row953 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_953_4
  simp only [← c59058, ← c59059, ← c59060] at e_953_4
  have hr := e_953_4
  linear_combination hr

theorem publicBatchWrapper86_f15312 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 953 23) = a (.wire 80 7) * a (.virt 15478) := by
  have c59061 := (publicBatchWrapper86_copies1845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59062 := (publicBatchWrapper86_copies1845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59063 := (publicBatchWrapper86_copies1845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_953_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row953 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_953_5
  simp only [← c59061, ← c59062, ← c59063] at e_953_5
  have hr := e_953_5
  linear_combination hr

theorem publicBatchWrapper86_f15313 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 953 27) = a (.wire 80 7) * a (.virt 15479) := by
  have c59064 := (publicBatchWrapper86_copies1845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59065 := (publicBatchWrapper86_copies1845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59066 := (publicBatchWrapper86_copies1845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_953_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row953 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_953_6
  simp only [← c59064, ← c59065, ← c59066] at e_953_6
  have hr := e_953_6
  linear_combination hr

theorem publicBatchWrapper86_f15314 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 953 31) = a (.wire 80 7) * a (.virt 15480) := by
  have c59067 := (publicBatchWrapper86_copies1845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59068 := (publicBatchWrapper86_copies1845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59069 := (publicBatchWrapper86_copies1845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_953_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row953 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_953_7
  simp only [← c59067, ← c59068, ← c59069] at e_953_7
  have hr := e_953_7
  linear_combination hr

theorem publicBatchWrapper86_f15315 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 953 35) = a (.wire 80 7) * a (.virt 15481) := by
  have c59070 := (publicBatchWrapper86_copies1845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59071 := (publicBatchWrapper86_copies1845 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c59072 := (publicBatchWrapper86_copies1846 a h).1
  have e_953_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row953 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_953_8
  simp only [← c59070, ← c59071, ← c59072] at e_953_8
  have hr := e_953_8
  linear_combination hr

theorem publicBatchWrapper86_f15316 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 953 39) = a (.wire 80 7) * a (.virt 15482) := by
  have c59073 := (publicBatchWrapper86_copies1846 a h).2.1
  have c59074 := (publicBatchWrapper86_copies1846 a h).2.2.1
  have c59075 := (publicBatchWrapper86_copies1846 a h).2.2.2.1
  have e_953_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row953 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_953_9
  simp only [← c59073, ← c59074, ← c59075] at e_953_9
  have hr := e_953_9
  linear_combination hr

theorem publicBatchWrapper86_f15317 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 953 43) = a (.wire 80 7) * a (.virt 15483) := by
  have c59076 := (publicBatchWrapper86_copies1846 a h).2.2.2.2.1
  have c59077 := (publicBatchWrapper86_copies1846 a h).2.2.2.2.2.1
  have c59078 := (publicBatchWrapper86_copies1846 a h).2.2.2.2.2.2.1
  have e_953_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row953 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_953_10
  simp only [← c59076, ← c59077, ← c59078] at e_953_10
  have hr := e_953_10
  linear_combination hr

theorem publicBatchWrapper86_f15318 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 953 47) = a (.wire 80 7) * a (.virt 15484) := by
  have c59079 := (publicBatchWrapper86_copies1846 a h).2.2.2.2.2.2.2.1
  have c59080 := (publicBatchWrapper86_copies1846 a h).2.2.2.2.2.2.2.2.1
  have c59081 := (publicBatchWrapper86_copies1846 a h).2.2.2.2.2.2.2.2.2.1
  have e_953_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row953 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_953_11
  simp only [← c59079, ← c59080, ← c59081] at e_953_11
  have hr := e_953_11
  linear_combination hr

theorem publicBatchWrapper86_f15319 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 953 51) = a (.wire 80 7) * a (.virt 15485) := by
  have c59082 := (publicBatchWrapper86_copies1846 a h).2.2.2.2.2.2.2.2.2.2.1
  have c59083 := (publicBatchWrapper86_copies1846 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c59084 := (publicBatchWrapper86_copies1846 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_953_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row953 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_953_12
  simp only [← c59082, ← c59083, ← c59084] at e_953_12
  have hr := e_953_12
  linear_combination hr

theorem publicBatchWrapper86_f15320 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 953 55) = a (.wire 80 7) * a (.virt 15486) := by
  have c59085 := (publicBatchWrapper86_copies1846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59086 := (publicBatchWrapper86_copies1846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59087 := (publicBatchWrapper86_copies1846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_953_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row953 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_953_13
  simp only [← c59085, ← c59086, ← c59087] at e_953_13
  have hr := e_953_13
  linear_combination hr

theorem publicBatchWrapper86_f15321 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 953 59) = a (.wire 80 7) * a (.virt 15487) := by
  have c59088 := (publicBatchWrapper86_copies1846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59089 := (publicBatchWrapper86_copies1846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59090 := (publicBatchWrapper86_copies1846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_953_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row953 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_953_14
  simp only [← c59088, ← c59089, ← c59090] at e_953_14
  have hr := e_953_14
  linear_combination hr

theorem publicBatchWrapper86_f15322 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 953 63) = a (.wire 80 7) * a (.virt 15488) := by
  have c59091 := (publicBatchWrapper86_copies1846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59092 := (publicBatchWrapper86_copies1846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59093 := (publicBatchWrapper86_copies1846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_953_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row953 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_953_15
  simp only [← c59091, ← c59092, ← c59093] at e_953_15
  have hr := e_953_15
  linear_combination hr

theorem publicBatchWrapper86_f15323 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 953 67) = a (.wire 80 7) * a (.virt 15489) := by
  have c59094 := (publicBatchWrapper86_copies1846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59095 := (publicBatchWrapper86_copies1846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59096 := (publicBatchWrapper86_copies1846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_953_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row953 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_953_16
  simp only [← c59094, ← c59095, ← c59096] at e_953_16
  have hr := e_953_16
  linear_combination hr

theorem publicBatchWrapper86_f15324 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 953 71) = a (.wire 80 7) * a (.virt 15490) := by
  have c59097 := (publicBatchWrapper86_copies1846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59098 := (publicBatchWrapper86_copies1846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59099 := (publicBatchWrapper86_copies1846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_953_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row953 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_953_17
  simp only [← c59097, ← c59098, ← c59099] at e_953_17
  have hr := e_953_17
  linear_combination hr

theorem publicBatchWrapper86_f15325 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 953 75) = a (.wire 80 7) * a (.virt 15491) := by
  have c59100 := (publicBatchWrapper86_copies1846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59101 := (publicBatchWrapper86_copies1846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59102 := (publicBatchWrapper86_copies1846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_953_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row953 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_953_18
  simp only [← c59100, ← c59101, ← c59102] at e_953_18
  have hr := e_953_18
  linear_combination hr

theorem publicBatchWrapper86_f15326 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 953 79) = a (.wire 80 7) * a (.virt 15492) := by
  have c59103 := (publicBatchWrapper86_copies1846 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c59104 := (publicBatchWrapper86_copies1847 a h).1
  have c59105 := (publicBatchWrapper86_copies1847 a h).2.1
  have e_953_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row953 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_953_19
  simp only [← c59103, ← c59104, ← c59105] at e_953_19
  have hr := e_953_19
  linear_combination hr

theorem publicBatchWrapper86_f15327 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 954 3) = a (.wire 80 7) * a (.virt 15493) := by
  have c59106 := (publicBatchWrapper86_copies1847 a h).2.2.1
  have c59107 := (publicBatchWrapper86_copies1847 a h).2.2.2.1
  have c59108 := (publicBatchWrapper86_copies1847 a h).2.2.2.2.1
  have e_954_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row954 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_954_0
  simp only [← c59106, ← c59107, ← c59108] at e_954_0
  have hr := e_954_0
  linear_combination hr

theorem publicBatchWrapper86_f15328 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 954 7) = a (.wire 80 7) * a (.virt 15494) := by
  have c59109 := (publicBatchWrapper86_copies1847 a h).2.2.2.2.2.1
  have c59110 := (publicBatchWrapper86_copies1847 a h).2.2.2.2.2.2.1
  have c59111 := (publicBatchWrapper86_copies1847 a h).2.2.2.2.2.2.2.1
  have e_954_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row954 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_954_1
  simp only [← c59109, ← c59110, ← c59111] at e_954_1
  have hr := e_954_1
  linear_combination hr

theorem publicBatchWrapper86_f15329 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 954 11) = a (.wire 80 7) * a (.virt 15495) := by
  have c59112 := (publicBatchWrapper86_copies1847 a h).2.2.2.2.2.2.2.2.1
  have c59113 := (publicBatchWrapper86_copies1847 a h).2.2.2.2.2.2.2.2.2.1
  have c59114 := (publicBatchWrapper86_copies1847 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_954_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row954 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_954_2
  simp only [← c59112, ← c59113, ← c59114] at e_954_2
  have hr := e_954_2
  linear_combination hr

theorem publicBatchWrapper86_f15330 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 954 15) = a (.wire 80 7) * a (.virt 15496) := by
  have c59115 := (publicBatchWrapper86_copies1847 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c59116 := (publicBatchWrapper86_copies1847 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59117 := (publicBatchWrapper86_copies1847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_954_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row954 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_954_3
  simp only [← c59115, ← c59116, ← c59117] at e_954_3
  have hr := e_954_3
  linear_combination hr

theorem publicBatchWrapper86_f15331 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 954 19) = a (.wire 80 7) * a (.virt 15497) := by
  have c59118 := (publicBatchWrapper86_copies1847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59119 := (publicBatchWrapper86_copies1847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59120 := (publicBatchWrapper86_copies1847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_954_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row954 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_954_4
  simp only [← c59118, ← c59119, ← c59120] at e_954_4
  have hr := e_954_4
  linear_combination hr

theorem publicBatchWrapper86_f15332 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 954 23) = a (.wire 80 7) * a (.virt 15498) := by
  have c59121 := (publicBatchWrapper86_copies1847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59122 := (publicBatchWrapper86_copies1847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59123 := (publicBatchWrapper86_copies1847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_954_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row954 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_954_5
  simp only [← c59121, ← c59122, ← c59123] at e_954_5
  have hr := e_954_5
  linear_combination hr

theorem publicBatchWrapper86_f15333 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 954 27) = a (.wire 80 7) * a (.virt 15499) := by
  have c59124 := (publicBatchWrapper86_copies1847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59125 := (publicBatchWrapper86_copies1847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59126 := (publicBatchWrapper86_copies1847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_954_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row954 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_954_6
  simp only [← c59124, ← c59125, ← c59126] at e_954_6
  have hr := e_954_6
  linear_combination hr

theorem publicBatchWrapper86_f15334 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 954 31) = a (.wire 80 7) * a (.virt 15500) := by
  have c59127 := (publicBatchWrapper86_copies1847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59128 := (publicBatchWrapper86_copies1847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59129 := (publicBatchWrapper86_copies1847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_954_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row954 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_954_7
  simp only [← c59127, ← c59128, ← c59129] at e_954_7
  have hr := e_954_7
  linear_combination hr

theorem publicBatchWrapper86_f15335 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 954 35) = a (.wire 80 7) * a (.virt 15501) := by
  have c59130 := (publicBatchWrapper86_copies1847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59131 := (publicBatchWrapper86_copies1847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59132 := (publicBatchWrapper86_copies1847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_954_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row954 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_954_8
  simp only [← c59130, ← c59131, ← c59132] at e_954_8
  have hr := e_954_8
  linear_combination hr

theorem publicBatchWrapper86_f15336 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 954 39) = a (.wire 80 7) * a (.virt 15502) := by
  have c59133 := (publicBatchWrapper86_copies1847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59134 := (publicBatchWrapper86_copies1847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59135 := (publicBatchWrapper86_copies1847 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_954_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row954 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_954_9
  simp only [← c59133, ← c59134, ← c59135] at e_954_9
  have hr := e_954_9
  linear_combination hr

theorem publicBatchWrapper86_f15337 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 954 43) = a (.wire 80 7) * a (.virt 15503) := by
  have c59136 := (publicBatchWrapper86_copies1848 a h).1
  have c59137 := (publicBatchWrapper86_copies1848 a h).2.1
  have c59138 := (publicBatchWrapper86_copies1848 a h).2.2.1
  have e_954_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row954 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_954_10
  simp only [← c59136, ← c59137, ← c59138] at e_954_10
  have hr := e_954_10
  linear_combination hr

theorem publicBatchWrapper86_f15338 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 954 47) = a (.wire 80 7) * a (.virt 15504) := by
  have c59139 := (publicBatchWrapper86_copies1848 a h).2.2.2.1
  have c59140 := (publicBatchWrapper86_copies1848 a h).2.2.2.2.1
  have c59141 := (publicBatchWrapper86_copies1848 a h).2.2.2.2.2.1
  have e_954_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row954 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_954_11
  simp only [← c59139, ← c59140, ← c59141] at e_954_11
  have hr := e_954_11
  linear_combination hr

theorem publicBatchWrapper86_f15339 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 954 51) = a (.wire 80 7) * a (.virt 15505) := by
  have c59142 := (publicBatchWrapper86_copies1848 a h).2.2.2.2.2.2.1
  have c59143 := (publicBatchWrapper86_copies1848 a h).2.2.2.2.2.2.2.1
  have c59144 := (publicBatchWrapper86_copies1848 a h).2.2.2.2.2.2.2.2.1
  have e_954_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row954 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_954_12
  simp only [← c59142, ← c59143, ← c59144] at e_954_12
  have hr := e_954_12
  linear_combination hr

theorem publicBatchWrapper86_f15340 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 954 55) = a (.wire 80 7) * a (.virt 15506) := by
  have c59145 := (publicBatchWrapper86_copies1848 a h).2.2.2.2.2.2.2.2.2.1
  have c59146 := (publicBatchWrapper86_copies1848 a h).2.2.2.2.2.2.2.2.2.2.1
  have c59147 := (publicBatchWrapper86_copies1848 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_954_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row954 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_954_13
  simp only [← c59145, ← c59146, ← c59147] at e_954_13
  have hr := e_954_13
  linear_combination hr

theorem publicBatchWrapper86_f15341 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 954 59) = a (.wire 80 7) * a (.virt 15507) := by
  have c59148 := (publicBatchWrapper86_copies1848 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59149 := (publicBatchWrapper86_copies1848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59150 := (publicBatchWrapper86_copies1848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_954_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row954 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_954_14
  simp only [← c59148, ← c59149, ← c59150] at e_954_14
  have hr := e_954_14
  linear_combination hr

theorem publicBatchWrapper86_f15342 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 954 63) = a (.wire 80 7) * a (.virt 15508) := by
  have c59151 := (publicBatchWrapper86_copies1848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59152 := (publicBatchWrapper86_copies1848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59153 := (publicBatchWrapper86_copies1848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_954_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row954 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_954_15
  simp only [← c59151, ← c59152, ← c59153] at e_954_15
  have hr := e_954_15
  linear_combination hr

theorem publicBatchWrapper86_f15343 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 954 67) = a (.wire 80 7) * a (.virt 15509) := by
  have c59154 := (publicBatchWrapper86_copies1848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59155 := (publicBatchWrapper86_copies1848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59156 := (publicBatchWrapper86_copies1848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_954_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row954 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_954_16
  simp only [← c59154, ← c59155, ← c59156] at e_954_16
  have hr := e_954_16
  linear_combination hr

theorem publicBatchWrapper86_f15344 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 954 71) = a (.wire 80 7) * a (.virt 15510) := by
  have c59157 := (publicBatchWrapper86_copies1848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59158 := (publicBatchWrapper86_copies1848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59159 := (publicBatchWrapper86_copies1848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_954_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row954 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_954_17
  simp only [← c59157, ← c59158, ← c59159] at e_954_17
  have hr := e_954_17
  linear_combination hr

theorem publicBatchWrapper86_f15345 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 954 75) = a (.wire 80 7) * a (.virt 15511) := by
  have c59160 := (publicBatchWrapper86_copies1848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59161 := (publicBatchWrapper86_copies1848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59162 := (publicBatchWrapper86_copies1848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_954_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row954 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_954_18
  simp only [← c59160, ← c59161, ← c59162] at e_954_18
  have hr := e_954_18
  linear_combination hr

theorem publicBatchWrapper86_f15346 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 954 79) = a (.wire 80 7) * a (.virt 15512) := by
  have c59163 := (publicBatchWrapper86_copies1848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59164 := (publicBatchWrapper86_copies1848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59165 := (publicBatchWrapper86_copies1848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_954_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row954 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_954_19
  simp only [← c59163, ← c59164, ← c59165] at e_954_19
  have hr := e_954_19
  linear_combination hr

theorem publicBatchWrapper86_f15347 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 955 3) = a (.wire 80 7) * a (.virt 15513) := by
  have c59166 := (publicBatchWrapper86_copies1848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59167 := (publicBatchWrapper86_copies1848 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c59168 := (publicBatchWrapper86_copies1849 a h).1
  have e_955_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row955 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_955_0
  simp only [← c59166, ← c59167, ← c59168] at e_955_0
  have hr := e_955_0
  linear_combination hr

theorem publicBatchWrapper86_f15348 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 955 7) = a (.wire 80 7) * a (.virt 15514) := by
  have c59169 := (publicBatchWrapper86_copies1849 a h).2.1
  have c59170 := (publicBatchWrapper86_copies1849 a h).2.2.1
  have c59171 := (publicBatchWrapper86_copies1849 a h).2.2.2.1
  have e_955_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row955 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_955_1
  simp only [← c59169, ← c59170, ← c59171] at e_955_1
  have hr := e_955_1
  linear_combination hr

theorem publicBatchWrapper86_f15349 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 955 11) = a (.wire 80 7) * a (.virt 15515) := by
  have c59172 := (publicBatchWrapper86_copies1849 a h).2.2.2.2.1
  have c59173 := (publicBatchWrapper86_copies1849 a h).2.2.2.2.2.1
  have c59174 := (publicBatchWrapper86_copies1849 a h).2.2.2.2.2.2.1
  have e_955_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row955 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_955_2
  simp only [← c59172, ← c59173, ← c59174] at e_955_2
  have hr := e_955_2
  linear_combination hr

theorem publicBatchWrapper86_f15350 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 955 15) = a (.wire 80 7) * a (.virt 15516) := by
  have c59175 := (publicBatchWrapper86_copies1849 a h).2.2.2.2.2.2.2.1
  have c59176 := (publicBatchWrapper86_copies1849 a h).2.2.2.2.2.2.2.2.1
  have c59177 := (publicBatchWrapper86_copies1849 a h).2.2.2.2.2.2.2.2.2.1
  have e_955_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row955 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_955_3
  simp only [← c59175, ← c59176, ← c59177] at e_955_3
  have hr := e_955_3
  linear_combination hr

theorem publicBatchWrapper86_f15351 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 955 19) = a (.wire 80 7) * a (.virt 15517) := by
  have c59178 := (publicBatchWrapper86_copies1849 a h).2.2.2.2.2.2.2.2.2.2.1
  have c59179 := (publicBatchWrapper86_copies1849 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c59180 := (publicBatchWrapper86_copies1849 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_955_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row955 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_955_4
  simp only [← c59178, ← c59179, ← c59180] at e_955_4
  have hr := e_955_4
  linear_combination hr

theorem publicBatchWrapper86_f15352 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 955 23) = a (.wire 80 7) * a (.virt 15518) := by
  have c59181 := (publicBatchWrapper86_copies1849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59182 := (publicBatchWrapper86_copies1849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59183 := (publicBatchWrapper86_copies1849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_955_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row955 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_955_5
  simp only [← c59181, ← c59182, ← c59183] at e_955_5
  have hr := e_955_5
  linear_combination hr

theorem publicBatchWrapper86_f15353 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 955 27) = a (.wire 80 7) * a (.virt 15519) := by
  have c59184 := (publicBatchWrapper86_copies1849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59185 := (publicBatchWrapper86_copies1849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59186 := (publicBatchWrapper86_copies1849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_955_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row955 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_955_6
  simp only [← c59184, ← c59185, ← c59186] at e_955_6
  have hr := e_955_6
  linear_combination hr

theorem publicBatchWrapper86_f15354 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 955 31) = a (.wire 80 7) * a (.virt 15520) := by
  have c59187 := (publicBatchWrapper86_copies1849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59188 := (publicBatchWrapper86_copies1849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59189 := (publicBatchWrapper86_copies1849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_955_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row955 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_955_7
  simp only [← c59187, ← c59188, ← c59189] at e_955_7
  have hr := e_955_7
  linear_combination hr

theorem publicBatchWrapper86_f15355 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 955 35) = a (.wire 80 7) * a (.virt 15521) := by
  have c59190 := (publicBatchWrapper86_copies1849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59191 := (publicBatchWrapper86_copies1849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59192 := (publicBatchWrapper86_copies1849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_955_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row955 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_955_8
  simp only [← c59190, ← c59191, ← c59192] at e_955_8
  have hr := e_955_8
  linear_combination hr

theorem publicBatchWrapper86_f15356 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 955 39) = a (.wire 80 7) * a (.virt 15522) := by
  have c59193 := (publicBatchWrapper86_copies1849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59194 := (publicBatchWrapper86_copies1849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59195 := (publicBatchWrapper86_copies1849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_955_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row955 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_955_9
  simp only [← c59193, ← c59194, ← c59195] at e_955_9
  have hr := e_955_9
  linear_combination hr

theorem publicBatchWrapper86_f15357 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 955 43) = a (.wire 80 7) * a (.virt 15523) := by
  have c59196 := (publicBatchWrapper86_copies1849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59197 := (publicBatchWrapper86_copies1849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59198 := (publicBatchWrapper86_copies1849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_955_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row955 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_955_10
  simp only [← c59196, ← c59197, ← c59198] at e_955_10
  have hr := e_955_10
  linear_combination hr

theorem publicBatchWrapper86_f15358 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 955 47) = a (.wire 80 7) * a (.virt 15524) := by
  have c59199 := (publicBatchWrapper86_copies1849 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c59200 := (publicBatchWrapper86_copies1850 a h).1
  have c59201 := (publicBatchWrapper86_copies1850 a h).2.1
  have e_955_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row955 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_955_11
  simp only [← c59199, ← c59200, ← c59201] at e_955_11
  have hr := e_955_11
  linear_combination hr

theorem publicBatchWrapper86_f15359 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 955 51) = a (.wire 80 7) * a (.virt 15525) := by
  have c59202 := (publicBatchWrapper86_copies1850 a h).2.2.1
  have c59203 := (publicBatchWrapper86_copies1850 a h).2.2.2.1
  have c59204 := (publicBatchWrapper86_copies1850 a h).2.2.2.2.1
  have e_955_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row955 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_955_12
  simp only [← c59202, ← c59203, ← c59204] at e_955_12
  have hr := e_955_12
  linear_combination hr

theorem publicBatchWrapper86_f15360 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 955 55) = a (.wire 80 7) * a (.virt 15526) := by
  have c59205 := (publicBatchWrapper86_copies1850 a h).2.2.2.2.2.1
  have c59206 := (publicBatchWrapper86_copies1850 a h).2.2.2.2.2.2.1
  have c59207 := (publicBatchWrapper86_copies1850 a h).2.2.2.2.2.2.2.1
  have e_955_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row955 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_955_13
  simp only [← c59205, ← c59206, ← c59207] at e_955_13
  have hr := e_955_13
  linear_combination hr

theorem publicBatchWrapper86_f15361 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 955 59) = a (.wire 80 7) * a (.virt 15527) := by
  have c59208 := (publicBatchWrapper86_copies1850 a h).2.2.2.2.2.2.2.2.1
  have c59209 := (publicBatchWrapper86_copies1850 a h).2.2.2.2.2.2.2.2.2.1
  have c59210 := (publicBatchWrapper86_copies1850 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_955_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row955 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_955_14
  simp only [← c59208, ← c59209, ← c59210] at e_955_14
  have hr := e_955_14
  linear_combination hr

theorem publicBatchWrapper86_f15362 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 955 63) = a (.wire 80 7) * a (.virt 15528) := by
  have c59211 := (publicBatchWrapper86_copies1850 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c59212 := (publicBatchWrapper86_copies1850 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59213 := (publicBatchWrapper86_copies1850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_955_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row955 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_955_15
  simp only [← c59211, ← c59212, ← c59213] at e_955_15
  have hr := e_955_15
  linear_combination hr

theorem publicBatchWrapper86_f15363 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 955 67) = a (.wire 80 7) * a (.virt 15529) := by
  have c59214 := (publicBatchWrapper86_copies1850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59215 := (publicBatchWrapper86_copies1850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59216 := (publicBatchWrapper86_copies1850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_955_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row955 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_955_16
  simp only [← c59214, ← c59215, ← c59216] at e_955_16
  have hr := e_955_16
  linear_combination hr

theorem publicBatchWrapper86_f15364 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 955 71) = a (.wire 80 7) * a (.virt 15530) := by
  have c59217 := (publicBatchWrapper86_copies1850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59218 := (publicBatchWrapper86_copies1850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59219 := (publicBatchWrapper86_copies1850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_955_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row955 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_955_17
  simp only [← c59217, ← c59218, ← c59219] at e_955_17
  have hr := e_955_17
  linear_combination hr

theorem publicBatchWrapper86_f15365 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 955 75) = a (.wire 80 7) * a (.virt 15531) := by
  have c59220 := (publicBatchWrapper86_copies1850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59221 := (publicBatchWrapper86_copies1850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59222 := (publicBatchWrapper86_copies1850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_955_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row955 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_955_18
  simp only [← c59220, ← c59221, ← c59222] at e_955_18
  have hr := e_955_18
  linear_combination hr

theorem publicBatchWrapper86_f15366 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 955 79) = a (.wire 80 7) * a (.virt 15532) := by
  have c59223 := (publicBatchWrapper86_copies1850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59224 := (publicBatchWrapper86_copies1850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59225 := (publicBatchWrapper86_copies1850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_955_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row955 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_955_19
  simp only [← c59223, ← c59224, ← c59225] at e_955_19
  have hr := e_955_19
  linear_combination hr

theorem publicBatchWrapper86_f15367 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 956 3) = a (.wire 80 7) * a (.virt 15533) := by
  have c59226 := (publicBatchWrapper86_copies1850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59227 := (publicBatchWrapper86_copies1850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59228 := (publicBatchWrapper86_copies1850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_956_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row956 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_956_0
  simp only [← c59226, ← c59227, ← c59228] at e_956_0
  have hr := e_956_0
  linear_combination hr

theorem publicBatchWrapper86_f15368 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 956 7) = a (.wire 80 7) * a (.virt 15534) := by
  have c59229 := (publicBatchWrapper86_copies1850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59230 := (publicBatchWrapper86_copies1850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59231 := (publicBatchWrapper86_copies1850 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_956_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row956 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_956_1
  simp only [← c59229, ← c59230, ← c59231] at e_956_1
  have hr := e_956_1
  linear_combination hr

theorem publicBatchWrapper86_f15369 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 956 11) = a (.wire 80 7) * a (.virt 15535) := by
  have c59232 := (publicBatchWrapper86_copies1851 a h).1
  have c59233 := (publicBatchWrapper86_copies1851 a h).2.1
  have c59234 := (publicBatchWrapper86_copies1851 a h).2.2.1
  have e_956_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row956 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_956_2
  simp only [← c59232, ← c59233, ← c59234] at e_956_2
  have hr := e_956_2
  linear_combination hr

theorem publicBatchWrapper86_f15370 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 956 15) = a (.wire 80 7) * a (.virt 15536) := by
  have c59235 := (publicBatchWrapper86_copies1851 a h).2.2.2.1
  have c59236 := (publicBatchWrapper86_copies1851 a h).2.2.2.2.1
  have c59237 := (publicBatchWrapper86_copies1851 a h).2.2.2.2.2.1
  have e_956_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row956 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_956_3
  simp only [← c59235, ← c59236, ← c59237] at e_956_3
  have hr := e_956_3
  linear_combination hr

theorem publicBatchWrapper86_f15371 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 956 19) = a (.wire 80 7) * a (.virt 15537) := by
  have c59238 := (publicBatchWrapper86_copies1851 a h).2.2.2.2.2.2.1
  have c59239 := (publicBatchWrapper86_copies1851 a h).2.2.2.2.2.2.2.1
  have c59240 := (publicBatchWrapper86_copies1851 a h).2.2.2.2.2.2.2.2.1
  have e_956_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row956 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_956_4
  simp only [← c59238, ← c59239, ← c59240] at e_956_4
  have hr := e_956_4
  linear_combination hr

theorem publicBatchWrapper86_f15372 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 956 23) = a (.wire 80 7) * a (.virt 15538) := by
  have c59241 := (publicBatchWrapper86_copies1851 a h).2.2.2.2.2.2.2.2.2.1
  have c59242 := (publicBatchWrapper86_copies1851 a h).2.2.2.2.2.2.2.2.2.2.1
  have c59243 := (publicBatchWrapper86_copies1851 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_956_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row956 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_956_5
  simp only [← c59241, ← c59242, ← c59243] at e_956_5
  have hr := e_956_5
  linear_combination hr

theorem publicBatchWrapper86_f15373 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 956 27) = a (.wire 80 7) * a (.virt 15539) := by
  have c59244 := (publicBatchWrapper86_copies1851 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59245 := (publicBatchWrapper86_copies1851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59246 := (publicBatchWrapper86_copies1851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_956_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row956 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_956_6
  simp only [← c59244, ← c59245, ← c59246] at e_956_6
  have hr := e_956_6
  linear_combination hr

theorem publicBatchWrapper86_f15374 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 956 31) = a (.wire 80 7) * a (.virt 15540) := by
  have c59247 := (publicBatchWrapper86_copies1851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59248 := (publicBatchWrapper86_copies1851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59249 := (publicBatchWrapper86_copies1851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_956_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row956 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_956_7
  simp only [← c59247, ← c59248, ← c59249] at e_956_7
  have hr := e_956_7
  linear_combination hr

theorem publicBatchWrapper86_f15375 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 956 35) = a (.wire 80 7) * a (.virt 15541) := by
  have c59250 := (publicBatchWrapper86_copies1851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59251 := (publicBatchWrapper86_copies1851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59252 := (publicBatchWrapper86_copies1851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_956_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row956 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_956_8
  simp only [← c59250, ← c59251, ← c59252] at e_956_8
  have hr := e_956_8
  linear_combination hr

theorem publicBatchWrapper86_f15376 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 956 39) = a (.wire 80 7) * a (.virt 15542) := by
  have c59253 := (publicBatchWrapper86_copies1851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59254 := (publicBatchWrapper86_copies1851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59255 := (publicBatchWrapper86_copies1851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_956_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row956 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_956_9
  simp only [← c59253, ← c59254, ← c59255] at e_956_9
  have hr := e_956_9
  linear_combination hr

theorem publicBatchWrapper86_f15377 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 956 43) = a (.wire 80 7) * a (.virt 15543) := by
  have c59256 := (publicBatchWrapper86_copies1851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59257 := (publicBatchWrapper86_copies1851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59258 := (publicBatchWrapper86_copies1851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_956_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row956 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_956_10
  simp only [← c59256, ← c59257, ← c59258] at e_956_10
  have hr := e_956_10
  linear_combination hr

theorem publicBatchWrapper86_f15378 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 956 47) = a (.wire 80 7) * a (.virt 15544) := by
  have c59259 := (publicBatchWrapper86_copies1851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59260 := (publicBatchWrapper86_copies1851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59261 := (publicBatchWrapper86_copies1851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_956_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row956 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_956_11
  simp only [← c59259, ← c59260, ← c59261] at e_956_11
  have hr := e_956_11
  linear_combination hr

theorem publicBatchWrapper86_f15379 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 956 51) = a (.wire 80 7) * a (.virt 15545) := by
  have c59262 := (publicBatchWrapper86_copies1851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59263 := (publicBatchWrapper86_copies1851 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c59264 := (publicBatchWrapper86_copies1852 a h).1
  have e_956_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row956 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_956_12
  simp only [← c59262, ← c59263, ← c59264] at e_956_12
  have hr := e_956_12
  linear_combination hr

theorem publicBatchWrapper86_f15380 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 956 55) = a (.wire 80 7) * a (.virt 15546) := by
  have c59265 := (publicBatchWrapper86_copies1852 a h).2.1
  have c59266 := (publicBatchWrapper86_copies1852 a h).2.2.1
  have c59267 := (publicBatchWrapper86_copies1852 a h).2.2.2.1
  have e_956_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row956 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_956_13
  simp only [← c59265, ← c59266, ← c59267] at e_956_13
  have hr := e_956_13
  linear_combination hr

theorem publicBatchWrapper86_f15381 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 956 59) = a (.wire 80 7) * a (.virt 15547) := by
  have c59268 := (publicBatchWrapper86_copies1852 a h).2.2.2.2.1
  have c59269 := (publicBatchWrapper86_copies1852 a h).2.2.2.2.2.1
  have c59270 := (publicBatchWrapper86_copies1852 a h).2.2.2.2.2.2.1
  have e_956_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row956 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_956_14
  simp only [← c59268, ← c59269, ← c59270] at e_956_14
  have hr := e_956_14
  linear_combination hr

theorem publicBatchWrapper86_f15382 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 956 63) = a (.wire 80 7) * a (.virt 15548) := by
  have c59271 := (publicBatchWrapper86_copies1852 a h).2.2.2.2.2.2.2.1
  have c59272 := (publicBatchWrapper86_copies1852 a h).2.2.2.2.2.2.2.2.1
  have c59273 := (publicBatchWrapper86_copies1852 a h).2.2.2.2.2.2.2.2.2.1
  have e_956_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row956 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_956_15
  simp only [← c59271, ← c59272, ← c59273] at e_956_15
  have hr := e_956_15
  linear_combination hr

theorem publicBatchWrapper86_f15383 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 956 67) = a (.wire 80 7) * a (.virt 15549) := by
  have c59274 := (publicBatchWrapper86_copies1852 a h).2.2.2.2.2.2.2.2.2.2.1
  have c59275 := (publicBatchWrapper86_copies1852 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c59276 := (publicBatchWrapper86_copies1852 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_956_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row956 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_956_16
  simp only [← c59274, ← c59275, ← c59276] at e_956_16
  have hr := e_956_16
  linear_combination hr

theorem publicBatchWrapper86_f15384 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 956 71) = a (.wire 80 7) * a (.virt 15550) := by
  have c59277 := (publicBatchWrapper86_copies1852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59278 := (publicBatchWrapper86_copies1852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59279 := (publicBatchWrapper86_copies1852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_956_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row956 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_956_17
  simp only [← c59277, ← c59278, ← c59279] at e_956_17
  have hr := e_956_17
  linear_combination hr

theorem publicBatchWrapper86_f15385 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 956 75) = a (.wire 80 7) * a (.virt 15551) := by
  have c59280 := (publicBatchWrapper86_copies1852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59281 := (publicBatchWrapper86_copies1852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59282 := (publicBatchWrapper86_copies1852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_956_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row956 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_956_18
  simp only [← c59280, ← c59281, ← c59282] at e_956_18
  have hr := e_956_18
  linear_combination hr

theorem publicBatchWrapper86_f15386 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 956 79) = a (.wire 80 7) * a (.virt 15552) := by
  have c59283 := (publicBatchWrapper86_copies1852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59284 := (publicBatchWrapper86_copies1852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59285 := (publicBatchWrapper86_copies1852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_956_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row956 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_956_19
  simp only [← c59283, ← c59284, ← c59285] at e_956_19
  have hr := e_956_19
  linear_combination hr

theorem publicBatchWrapper86_f15387 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 957 3) = a (.wire 80 7) * a (.virt 15553) := by
  have c59286 := (publicBatchWrapper86_copies1852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59287 := (publicBatchWrapper86_copies1852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59288 := (publicBatchWrapper86_copies1852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_957_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row957 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_957_0
  simp only [← c59286, ← c59287, ← c59288] at e_957_0
  have hr := e_957_0
  linear_combination hr

theorem publicBatchWrapper86_f15388 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 957 7) = a (.wire 80 7) * a (.virt 15554) := by
  have c59289 := (publicBatchWrapper86_copies1852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59290 := (publicBatchWrapper86_copies1852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59291 := (publicBatchWrapper86_copies1852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_957_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row957 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_957_1
  simp only [← c59289, ← c59290, ← c59291] at e_957_1
  have hr := e_957_1
  linear_combination hr

theorem publicBatchWrapper86_f15389 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 957 11) = a (.wire 80 7) * a (.virt 15555) := by
  have c59292 := (publicBatchWrapper86_copies1852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59293 := (publicBatchWrapper86_copies1852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59294 := (publicBatchWrapper86_copies1852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_957_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row957 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_957_2
  simp only [← c59292, ← c59293, ← c59294] at e_957_2
  have hr := e_957_2
  linear_combination hr

theorem publicBatchWrapper86_f15390 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 957 15) = a (.wire 80 7) * a (.virt 15556) := by
  have c59295 := (publicBatchWrapper86_copies1852 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c59296 := (publicBatchWrapper86_copies1853 a h).1
  have c59297 := (publicBatchWrapper86_copies1853 a h).2.1
  have e_957_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row957 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_957_3
  simp only [← c59295, ← c59296, ← c59297] at e_957_3
  have hr := e_957_3
  linear_combination hr

theorem publicBatchWrapper86_f15391 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 957 19) = a (.wire 80 7) * a (.virt 15557) := by
  have c59298 := (publicBatchWrapper86_copies1853 a h).2.2.1
  have c59299 := (publicBatchWrapper86_copies1853 a h).2.2.2.1
  have c59300 := (publicBatchWrapper86_copies1853 a h).2.2.2.2.1
  have e_957_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row957 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_957_4
  simp only [← c59298, ← c59299, ← c59300] at e_957_4
  have hr := e_957_4
  linear_combination hr

theorem publicBatchWrapper86_f15392 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 957 23) = a (.wire 80 7) * a (.virt 15558) := by
  have c59301 := (publicBatchWrapper86_copies1853 a h).2.2.2.2.2.1
  have c59302 := (publicBatchWrapper86_copies1853 a h).2.2.2.2.2.2.1
  have c59303 := (publicBatchWrapper86_copies1853 a h).2.2.2.2.2.2.2.1
  have e_957_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row957 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_957_5
  simp only [← c59301, ← c59302, ← c59303] at e_957_5
  have hr := e_957_5
  linear_combination hr

theorem publicBatchWrapper86_f15393 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 957 27) = a (.wire 80 7) * a (.virt 15559) := by
  have c59304 := (publicBatchWrapper86_copies1853 a h).2.2.2.2.2.2.2.2.1
  have c59305 := (publicBatchWrapper86_copies1853 a h).2.2.2.2.2.2.2.2.2.1
  have c59306 := (publicBatchWrapper86_copies1853 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_957_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row957 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_957_6
  simp only [← c59304, ← c59305, ← c59306] at e_957_6
  have hr := e_957_6
  linear_combination hr

theorem publicBatchWrapper86_f15394 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 957 31) = a (.wire 80 7) * a (.virt 15560) := by
  have c59307 := (publicBatchWrapper86_copies1853 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c59308 := (publicBatchWrapper86_copies1853 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59309 := (publicBatchWrapper86_copies1853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_957_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row957 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_957_7
  simp only [← c59307, ← c59308, ← c59309] at e_957_7
  have hr := e_957_7
  linear_combination hr

theorem publicBatchWrapper86_f15395 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 957 35) = a (.wire 80 7) * a (.virt 15561) := by
  have c59310 := (publicBatchWrapper86_copies1853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59311 := (publicBatchWrapper86_copies1853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59312 := (publicBatchWrapper86_copies1853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_957_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row957 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_957_8
  simp only [← c59310, ← c59311, ← c59312] at e_957_8
  have hr := e_957_8
  linear_combination hr

theorem publicBatchWrapper86_f15396 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 957 39) = a (.wire 80 7) * a (.virt 15562) := by
  have c59313 := (publicBatchWrapper86_copies1853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59314 := (publicBatchWrapper86_copies1853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59315 := (publicBatchWrapper86_copies1853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_957_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row957 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_957_9
  simp only [← c59313, ← c59314, ← c59315] at e_957_9
  have hr := e_957_9
  linear_combination hr

theorem publicBatchWrapper86_f15397 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 957 43) = a (.wire 80 7) * a (.virt 15563) := by
  have c59316 := (publicBatchWrapper86_copies1853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59317 := (publicBatchWrapper86_copies1853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59318 := (publicBatchWrapper86_copies1853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_957_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row957 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_957_10
  simp only [← c59316, ← c59317, ← c59318] at e_957_10
  have hr := e_957_10
  linear_combination hr

theorem publicBatchWrapper86_f15398 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 957 47) = a (.wire 80 7) * a (.virt 15564) := by
  have c59319 := (publicBatchWrapper86_copies1853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59320 := (publicBatchWrapper86_copies1853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59321 := (publicBatchWrapper86_copies1853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_957_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row957 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_957_11
  simp only [← c59319, ← c59320, ← c59321] at e_957_11
  have hr := e_957_11
  linear_combination hr

theorem publicBatchWrapper86_f15399 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 957 51) = a (.wire 80 7) * a (.virt 15565) := by
  have c59322 := (publicBatchWrapper86_copies1853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59323 := (publicBatchWrapper86_copies1853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59324 := (publicBatchWrapper86_copies1853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_957_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row957 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_957_12
  simp only [← c59322, ← c59323, ← c59324] at e_957_12
  have hr := e_957_12
  linear_combination hr

theorem publicBatchWrapper86_f15400 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 957 55) = a (.wire 80 7) * a (.virt 15566) := by
  have c59325 := (publicBatchWrapper86_copies1853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59326 := (publicBatchWrapper86_copies1853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59327 := (publicBatchWrapper86_copies1853 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_957_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row957 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_957_13
  simp only [← c59325, ← c59326, ← c59327] at e_957_13
  have hr := e_957_13
  linear_combination hr

theorem publicBatchWrapper86_f15401 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 957 59) = a (.wire 80 7) * a (.virt 15567) := by
  have c59328 := (publicBatchWrapper86_copies1854 a h).1
  have c59329 := (publicBatchWrapper86_copies1854 a h).2.1
  have c59330 := (publicBatchWrapper86_copies1854 a h).2.2.1
  have e_957_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row957 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_957_14
  simp only [← c59328, ← c59329, ← c59330] at e_957_14
  have hr := e_957_14
  linear_combination hr

theorem publicBatchWrapper86_f15402 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 957 63) = a (.wire 80 7) * a (.virt 15568) := by
  have c59331 := (publicBatchWrapper86_copies1854 a h).2.2.2.1
  have c59332 := (publicBatchWrapper86_copies1854 a h).2.2.2.2.1
  have c59333 := (publicBatchWrapper86_copies1854 a h).2.2.2.2.2.1
  have e_957_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row957 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_957_15
  simp only [← c59331, ← c59332, ← c59333] at e_957_15
  have hr := e_957_15
  linear_combination hr

theorem publicBatchWrapper86_f15403 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 957 67) = a (.wire 80 7) * a (.virt 15569) := by
  have c59334 := (publicBatchWrapper86_copies1854 a h).2.2.2.2.2.2.1
  have c59335 := (publicBatchWrapper86_copies1854 a h).2.2.2.2.2.2.2.1
  have c59336 := (publicBatchWrapper86_copies1854 a h).2.2.2.2.2.2.2.2.1
  have e_957_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row957 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_957_16
  simp only [← c59334, ← c59335, ← c59336] at e_957_16
  have hr := e_957_16
  linear_combination hr

theorem publicBatchWrapper86_f15404 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 957 71) = a (.wire 80 43) * a (.virt 15610) := by
  have c59337 := (publicBatchWrapper86_copies1854 a h).2.2.2.2.2.2.2.2.2.1
  have c59338 := (publicBatchWrapper86_copies1854 a h).2.2.2.2.2.2.2.2.2.2.1
  have c59339 := (publicBatchWrapper86_copies1854 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_957_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row957 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_957_17
  simp only [← c59337, ← c59338, ← c59339] at e_957_17
  have hr := e_957_17
  linear_combination hr

theorem publicBatchWrapper86_f15405 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 957 75) = a (.wire 80 43) * a (.virt 15611) := by
  have c59340 := (publicBatchWrapper86_copies1854 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59341 := (publicBatchWrapper86_copies1854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59342 := (publicBatchWrapper86_copies1854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_957_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row957 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_957_18
  simp only [← c59340, ← c59341, ← c59342] at e_957_18
  have hr := e_957_18
  linear_combination hr

theorem publicBatchWrapper86_f15406 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 957 79) = a (.wire 80 43) * a (.virt 15612) := by
  have c59343 := (publicBatchWrapper86_copies1854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59344 := (publicBatchWrapper86_copies1854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59345 := (publicBatchWrapper86_copies1854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_957_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row957 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_957_19
  simp only [← c59343, ← c59344, ← c59345] at e_957_19
  have hr := e_957_19
  linear_combination hr

theorem publicBatchWrapper86_f15407 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 958 3) = a (.wire 80 43) * a (.virt 15613) := by
  have c59346 := (publicBatchWrapper86_copies1854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59347 := (publicBatchWrapper86_copies1854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59348 := (publicBatchWrapper86_copies1854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_958_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row958 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_958_0
  simp only [← c59346, ← c59347, ← c59348] at e_958_0
  have hr := e_958_0
  linear_combination hr

theorem publicBatchWrapper86_f15408 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 958 7) = a (.wire 80 43) * a (.virt 15614) := by
  have c59349 := (publicBatchWrapper86_copies1854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59350 := (publicBatchWrapper86_copies1854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59351 := (publicBatchWrapper86_copies1854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_958_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row958 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_958_1
  simp only [← c59349, ← c59350, ← c59351] at e_958_1
  have hr := e_958_1
  linear_combination hr

theorem publicBatchWrapper86_f15409 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 958 11) = a (.wire 80 43) * a (.virt 15615) := by
  have c59352 := (publicBatchWrapper86_copies1854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59353 := (publicBatchWrapper86_copies1854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59354 := (publicBatchWrapper86_copies1854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_958_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row958 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_958_2
  simp only [← c59352, ← c59353, ← c59354] at e_958_2
  have hr := e_958_2
  linear_combination hr

theorem publicBatchWrapper86_f15410 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 958 15) = a (.wire 80 43) * a (.virt 15616) := by
  have c59355 := (publicBatchWrapper86_copies1854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59356 := (publicBatchWrapper86_copies1854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59357 := (publicBatchWrapper86_copies1854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_958_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row958 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_958_3
  simp only [← c59355, ← c59356, ← c59357] at e_958_3
  have hr := e_958_3
  linear_combination hr

theorem publicBatchWrapper86_f15411 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 958 19) = a (.wire 80 43) * a (.virt 15617) := by
  have c59358 := (publicBatchWrapper86_copies1854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59359 := (publicBatchWrapper86_copies1854 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c59360 := (publicBatchWrapper86_copies1855 a h).1
  have e_958_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row958 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_958_4
  simp only [← c59358, ← c59359, ← c59360] at e_958_4
  have hr := e_958_4
  linear_combination hr

theorem publicBatchWrapper86_f15412 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 958 23) = a (.wire 80 43) * a (.virt 15618) := by
  have c59361 := (publicBatchWrapper86_copies1855 a h).2.1
  have c59362 := (publicBatchWrapper86_copies1855 a h).2.2.1
  have c59363 := (publicBatchWrapper86_copies1855 a h).2.2.2.1
  have e_958_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row958 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_958_5
  simp only [← c59361, ← c59362, ← c59363] at e_958_5
  have hr := e_958_5
  linear_combination hr

theorem publicBatchWrapper86_f15413 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 958 27) = a (.wire 80 43) * a (.virt 15619) := by
  have c59364 := (publicBatchWrapper86_copies1855 a h).2.2.2.2.1
  have c59365 := (publicBatchWrapper86_copies1855 a h).2.2.2.2.2.1
  have c59366 := (publicBatchWrapper86_copies1855 a h).2.2.2.2.2.2.1
  have e_958_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row958 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_958_6
  simp only [← c59364, ← c59365, ← c59366] at e_958_6
  have hr := e_958_6
  linear_combination hr

theorem publicBatchWrapper86_f15414 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 958 31) = a (.wire 80 43) * a (.virt 15620) := by
  have c59367 := (publicBatchWrapper86_copies1855 a h).2.2.2.2.2.2.2.1
  have c59368 := (publicBatchWrapper86_copies1855 a h).2.2.2.2.2.2.2.2.1
  have c59369 := (publicBatchWrapper86_copies1855 a h).2.2.2.2.2.2.2.2.2.1
  have e_958_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row958 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_958_7
  simp only [← c59367, ← c59368, ← c59369] at e_958_7
  have hr := e_958_7
  linear_combination hr

theorem publicBatchWrapper86_f15415 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 958 35) = a (.wire 80 43) * a (.virt 15621) := by
  have c59370 := (publicBatchWrapper86_copies1855 a h).2.2.2.2.2.2.2.2.2.2.1
  have c59371 := (publicBatchWrapper86_copies1855 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c59372 := (publicBatchWrapper86_copies1855 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_958_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row958 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_958_8
  simp only [← c59370, ← c59371, ← c59372] at e_958_8
  have hr := e_958_8
  linear_combination hr

theorem publicBatchWrapper86_f15416 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 958 39) = a (.wire 80 43) * a (.virt 15622) := by
  have c59373 := (publicBatchWrapper86_copies1855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59374 := (publicBatchWrapper86_copies1855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59375 := (publicBatchWrapper86_copies1855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_958_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row958 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_958_9
  simp only [← c59373, ← c59374, ← c59375] at e_958_9
  have hr := e_958_9
  linear_combination hr

theorem publicBatchWrapper86_f15417 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 958 43) = a (.wire 80 43) * a (.virt 15623) := by
  have c59376 := (publicBatchWrapper86_copies1855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59377 := (publicBatchWrapper86_copies1855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59378 := (publicBatchWrapper86_copies1855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_958_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row958 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_958_10
  simp only [← c59376, ← c59377, ← c59378] at e_958_10
  have hr := e_958_10
  linear_combination hr

theorem publicBatchWrapper86_f15418 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 958 47) = a (.wire 80 43) * a (.virt 15624) := by
  have c59379 := (publicBatchWrapper86_copies1855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59380 := (publicBatchWrapper86_copies1855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59381 := (publicBatchWrapper86_copies1855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_958_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row958 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_958_11
  simp only [← c59379, ← c59380, ← c59381] at e_958_11
  have hr := e_958_11
  linear_combination hr

theorem publicBatchWrapper86_f15419 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 958 51) = a (.wire 80 43) * a (.virt 15625) := by
  have c59382 := (publicBatchWrapper86_copies1855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59383 := (publicBatchWrapper86_copies1855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59384 := (publicBatchWrapper86_copies1855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_958_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row958 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_958_12
  simp only [← c59382, ← c59383, ← c59384] at e_958_12
  have hr := e_958_12
  linear_combination hr

theorem publicBatchWrapper86_f15420 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 958 55) = a (.wire 80 43) * a (.virt 15626) := by
  have c59385 := (publicBatchWrapper86_copies1855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59386 := (publicBatchWrapper86_copies1855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59387 := (publicBatchWrapper86_copies1855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_958_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row958 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_958_13
  simp only [← c59385, ← c59386, ← c59387] at e_958_13
  have hr := e_958_13
  linear_combination hr

theorem publicBatchWrapper86_f15421 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 958 59) = a (.wire 80 43) * a (.virt 15627) := by
  have c59388 := (publicBatchWrapper86_copies1855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59389 := (publicBatchWrapper86_copies1855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59390 := (publicBatchWrapper86_copies1855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_958_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row958 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_958_14
  simp only [← c59388, ← c59389, ← c59390] at e_958_14
  have hr := e_958_14
  linear_combination hr

theorem publicBatchWrapper86_f15422 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 958 63) = a (.wire 80 43) * a (.virt 15628) := by
  have c59391 := (publicBatchWrapper86_copies1855 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c59392 := (publicBatchWrapper86_copies1856 a h).1
  have c59393 := (publicBatchWrapper86_copies1856 a h).2.1
  have e_958_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row958 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_958_15
  simp only [← c59391, ← c59392, ← c59393] at e_958_15
  have hr := e_958_15
  linear_combination hr

theorem publicBatchWrapper86_f15423 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 958 67) = a (.wire 80 43) * a (.virt 15629) := by
  have c59394 := (publicBatchWrapper86_copies1856 a h).2.2.1
  have c59395 := (publicBatchWrapper86_copies1856 a h).2.2.2.1
  have c59396 := (publicBatchWrapper86_copies1856 a h).2.2.2.2.1
  have e_958_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row958 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_958_16
  simp only [← c59394, ← c59395, ← c59396] at e_958_16
  have hr := e_958_16
  linear_combination hr

theorem publicBatchWrapper86_f15424 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 958 71) = a (.wire 80 43) * a (.virt 15630) := by
  have c59397 := (publicBatchWrapper86_copies1856 a h).2.2.2.2.2.1
  have c59398 := (publicBatchWrapper86_copies1856 a h).2.2.2.2.2.2.1
  have c59399 := (publicBatchWrapper86_copies1856 a h).2.2.2.2.2.2.2.1
  have e_958_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row958 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_958_17
  simp only [← c59397, ← c59398, ← c59399] at e_958_17
  have hr := e_958_17
  linear_combination hr

theorem publicBatchWrapper86_f15425 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 958 75) = a (.wire 80 43) * a (.virt 15631) := by
  have c59400 := (publicBatchWrapper86_copies1856 a h).2.2.2.2.2.2.2.2.1
  have c59401 := (publicBatchWrapper86_copies1856 a h).2.2.2.2.2.2.2.2.2.1
  have c59402 := (publicBatchWrapper86_copies1856 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_958_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row958 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_958_18
  simp only [← c59400, ← c59401, ← c59402] at e_958_18
  have hr := e_958_18
  linear_combination hr

theorem publicBatchWrapper86_f15426 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 958 79) = a (.wire 80 43) * a (.virt 15632) := by
  have c59403 := (publicBatchWrapper86_copies1856 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c59404 := (publicBatchWrapper86_copies1856 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59405 := (publicBatchWrapper86_copies1856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_958_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row958 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_958_19
  simp only [← c59403, ← c59404, ← c59405] at e_958_19
  have hr := e_958_19
  linear_combination hr

theorem publicBatchWrapper86_f15427 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 959 3) = a (.wire 80 43) * a (.virt 15633) := by
  have c59406 := (publicBatchWrapper86_copies1856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59407 := (publicBatchWrapper86_copies1856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59408 := (publicBatchWrapper86_copies1856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_959_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row959 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_959_0
  simp only [← c59406, ← c59407, ← c59408] at e_959_0
  have hr := e_959_0
  linear_combination hr

theorem publicBatchWrapper86_f15428 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 959 7) = a (.wire 80 43) * a (.virt 15634) := by
  have c59409 := (publicBatchWrapper86_copies1856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59410 := (publicBatchWrapper86_copies1856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59411 := (publicBatchWrapper86_copies1856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_959_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row959 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_959_1
  simp only [← c59409, ← c59410, ← c59411] at e_959_1
  have hr := e_959_1
  linear_combination hr

theorem publicBatchWrapper86_f15429 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 959 11) = a (.wire 80 43) * a (.virt 15635) := by
  have c59412 := (publicBatchWrapper86_copies1856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59413 := (publicBatchWrapper86_copies1856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59414 := (publicBatchWrapper86_copies1856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_959_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row959 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_959_2
  simp only [← c59412, ← c59413, ← c59414] at e_959_2
  have hr := e_959_2
  linear_combination hr

theorem publicBatchWrapper86_f15430 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 959 15) = a (.wire 80 43) * a (.virt 15636) := by
  have c59415 := (publicBatchWrapper86_copies1856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59416 := (publicBatchWrapper86_copies1856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59417 := (publicBatchWrapper86_copies1856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_959_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row959 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_959_3
  simp only [← c59415, ← c59416, ← c59417] at e_959_3
  have hr := e_959_3
  linear_combination hr

theorem publicBatchWrapper86_f15431 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 959 19) = a (.wire 80 43) * a (.virt 15637) := by
  have c59418 := (publicBatchWrapper86_copies1856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59419 := (publicBatchWrapper86_copies1856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59420 := (publicBatchWrapper86_copies1856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_959_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row959 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_959_4
  simp only [← c59418, ← c59419, ← c59420] at e_959_4
  have hr := e_959_4
  linear_combination hr

theorem publicBatchWrapper86_f15432 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 959 23) = a (.wire 80 43) * a (.virt 15638) := by
  have c59421 := (publicBatchWrapper86_copies1856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59422 := (publicBatchWrapper86_copies1856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59423 := (publicBatchWrapper86_copies1856 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_959_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row959 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_959_5
  simp only [← c59421, ← c59422, ← c59423] at e_959_5
  have hr := e_959_5
  linear_combination hr

theorem publicBatchWrapper86_f15433 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 959 27) = a (.wire 80 43) * a (.virt 15639) := by
  have c59424 := (publicBatchWrapper86_copies1857 a h).1
  have c59425 := (publicBatchWrapper86_copies1857 a h).2.1
  have c59426 := (publicBatchWrapper86_copies1857 a h).2.2.1
  have e_959_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row959 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_959_6
  simp only [← c59424, ← c59425, ← c59426] at e_959_6
  have hr := e_959_6
  linear_combination hr

theorem publicBatchWrapper86_f15434 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 959 31) = a (.wire 80 43) * a (.virt 15640) := by
  have c59427 := (publicBatchWrapper86_copies1857 a h).2.2.2.1
  have c59428 := (publicBatchWrapper86_copies1857 a h).2.2.2.2.1
  have c59429 := (publicBatchWrapper86_copies1857 a h).2.2.2.2.2.1
  have e_959_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row959 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_959_7
  simp only [← c59427, ← c59428, ← c59429] at e_959_7
  have hr := e_959_7
  linear_combination hr

theorem publicBatchWrapper86_f15435 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 959 35) = a (.wire 80 43) * a (.virt 15641) := by
  have c59430 := (publicBatchWrapper86_copies1857 a h).2.2.2.2.2.2.1
  have c59431 := (publicBatchWrapper86_copies1857 a h).2.2.2.2.2.2.2.1
  have c59432 := (publicBatchWrapper86_copies1857 a h).2.2.2.2.2.2.2.2.1
  have e_959_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row959 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_959_8
  simp only [← c59430, ← c59431, ← c59432] at e_959_8
  have hr := e_959_8
  linear_combination hr

theorem publicBatchWrapper86_f15436 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 959 39) = a (.wire 80 43) * a (.virt 15642) := by
  have c59433 := (publicBatchWrapper86_copies1857 a h).2.2.2.2.2.2.2.2.2.1
  have c59434 := (publicBatchWrapper86_copies1857 a h).2.2.2.2.2.2.2.2.2.2.1
  have c59435 := (publicBatchWrapper86_copies1857 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_959_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row959 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_959_9
  simp only [← c59433, ← c59434, ← c59435] at e_959_9
  have hr := e_959_9
  linear_combination hr

theorem publicBatchWrapper86_f15437 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 959 43) = a (.wire 80 43) * a (.virt 15643) := by
  have c59436 := (publicBatchWrapper86_copies1857 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59437 := (publicBatchWrapper86_copies1857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59438 := (publicBatchWrapper86_copies1857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_959_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row959 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_959_10
  simp only [← c59436, ← c59437, ← c59438] at e_959_10
  have hr := e_959_10
  linear_combination hr

theorem publicBatchWrapper86_f15438 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 959 47) = a (.wire 80 43) * a (.virt 15644) := by
  have c59439 := (publicBatchWrapper86_copies1857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59440 := (publicBatchWrapper86_copies1857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59441 := (publicBatchWrapper86_copies1857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_959_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row959 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_959_11
  simp only [← c59439, ← c59440, ← c59441] at e_959_11
  have hr := e_959_11
  linear_combination hr

theorem publicBatchWrapper86_f15439 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 959 51) = a (.wire 80 43) * a (.virt 15645) := by
  have c59442 := (publicBatchWrapper86_copies1857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59443 := (publicBatchWrapper86_copies1857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59444 := (publicBatchWrapper86_copies1857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_959_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row959 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_959_12
  simp only [← c59442, ← c59443, ← c59444] at e_959_12
  have hr := e_959_12
  linear_combination hr

theorem publicBatchWrapper86_f15440 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 959 55) = a (.wire 80 43) * a (.virt 15646) := by
  have c59445 := (publicBatchWrapper86_copies1857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59446 := (publicBatchWrapper86_copies1857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59447 := (publicBatchWrapper86_copies1857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_959_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row959 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_959_13
  simp only [← c59445, ← c59446, ← c59447] at e_959_13
  have hr := e_959_13
  linear_combination hr

theorem publicBatchWrapper86_f15441 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 959 59) = a (.wire 80 43) * a (.virt 15647) := by
  have c59448 := (publicBatchWrapper86_copies1857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59449 := (publicBatchWrapper86_copies1857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59450 := (publicBatchWrapper86_copies1857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_959_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row959 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_959_14
  simp only [← c59448, ← c59449, ← c59450] at e_959_14
  have hr := e_959_14
  linear_combination hr

theorem publicBatchWrapper86_f15442 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 959 63) = a (.wire 80 43) * a (.virt 15648) := by
  have c59451 := (publicBatchWrapper86_copies1857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59452 := (publicBatchWrapper86_copies1857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59453 := (publicBatchWrapper86_copies1857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_959_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row959 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_959_15
  simp only [← c59451, ← c59452, ← c59453] at e_959_15
  have hr := e_959_15
  linear_combination hr

theorem publicBatchWrapper86_f15443 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 959 67) = a (.wire 80 43) * a (.virt 15649) := by
  have c59454 := (publicBatchWrapper86_copies1857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59455 := (publicBatchWrapper86_copies1857 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c59456 := (publicBatchWrapper86_copies1858 a h).1
  have e_959_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row959 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_959_16
  simp only [← c59454, ← c59455, ← c59456] at e_959_16
  have hr := e_959_16
  linear_combination hr

theorem publicBatchWrapper86_f15444 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 959 71) = a (.wire 80 43) * a (.virt 15650) := by
  have c59457 := (publicBatchWrapper86_copies1858 a h).2.1
  have c59458 := (publicBatchWrapper86_copies1858 a h).2.2.1
  have c59459 := (publicBatchWrapper86_copies1858 a h).2.2.2.1
  have e_959_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row959 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_959_17
  simp only [← c59457, ← c59458, ← c59459] at e_959_17
  have hr := e_959_17
  linear_combination hr

theorem publicBatchWrapper86_f15445 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 959 75) = a (.wire 80 43) * a (.virt 15651) := by
  have c59460 := (publicBatchWrapper86_copies1858 a h).2.2.2.2.1
  have c59461 := (publicBatchWrapper86_copies1858 a h).2.2.2.2.2.1
  have c59462 := (publicBatchWrapper86_copies1858 a h).2.2.2.2.2.2.1
  have e_959_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row959 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_959_18
  simp only [← c59460, ← c59461, ← c59462] at e_959_18
  have hr := e_959_18
  linear_combination hr

theorem publicBatchWrapper86_f15446 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 959 79) = a (.wire 80 43) * a (.virt 15652) := by
  have c59463 := (publicBatchWrapper86_copies1858 a h).2.2.2.2.2.2.2.1
  have c59464 := (publicBatchWrapper86_copies1858 a h).2.2.2.2.2.2.2.2.1
  have c59465 := (publicBatchWrapper86_copies1858 a h).2.2.2.2.2.2.2.2.2.1
  have e_959_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row959 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_959_19
  simp only [← c59463, ← c59464, ← c59465] at e_959_19
  have hr := e_959_19
  linear_combination hr

theorem publicBatchWrapper86_f15447 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 960 3) = a (.wire 80 43) * a (.virt 15653) := by
  have c59466 := (publicBatchWrapper86_copies1858 a h).2.2.2.2.2.2.2.2.2.2.1
  have c59467 := (publicBatchWrapper86_copies1858 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c59468 := (publicBatchWrapper86_copies1858 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_960_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row960 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_960_0
  simp only [← c59466, ← c59467, ← c59468] at e_960_0
  have hr := e_960_0
  linear_combination hr

theorem publicBatchWrapper86_f15448 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 960 7) = a (.wire 80 43) * a (.virt 15654) := by
  have c59469 := (publicBatchWrapper86_copies1858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59470 := (publicBatchWrapper86_copies1858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59471 := (publicBatchWrapper86_copies1858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_960_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row960 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_960_1
  simp only [← c59469, ← c59470, ← c59471] at e_960_1
  have hr := e_960_1
  linear_combination hr

theorem publicBatchWrapper86_f15449 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 960 11) = a (.wire 80 43) * a (.virt 15655) := by
  have c59472 := (publicBatchWrapper86_copies1858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59473 := (publicBatchWrapper86_copies1858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59474 := (publicBatchWrapper86_copies1858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_960_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row960 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_960_2
  simp only [← c59472, ← c59473, ← c59474] at e_960_2
  have hr := e_960_2
  linear_combination hr

theorem publicBatchWrapper86_f15450 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 960 15) = a (.wire 80 43) * a (.virt 15656) := by
  have c59475 := (publicBatchWrapper86_copies1858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59476 := (publicBatchWrapper86_copies1858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59477 := (publicBatchWrapper86_copies1858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_960_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row960 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_960_3
  simp only [← c59475, ← c59476, ← c59477] at e_960_3
  have hr := e_960_3
  linear_combination hr

theorem publicBatchWrapper86_f15451 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 960 19) = a (.wire 80 43) * a (.virt 15657) := by
  have c59478 := (publicBatchWrapper86_copies1858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59479 := (publicBatchWrapper86_copies1858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59480 := (publicBatchWrapper86_copies1858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_960_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row960 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_960_4
  simp only [← c59478, ← c59479, ← c59480] at e_960_4
  have hr := e_960_4
  linear_combination hr

theorem publicBatchWrapper86_f15452 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 960 23) = a (.wire 80 43) * a (.virt 15658) := by
  have c59481 := (publicBatchWrapper86_copies1858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59482 := (publicBatchWrapper86_copies1858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59483 := (publicBatchWrapper86_copies1858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_960_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row960 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_960_5
  simp only [← c59481, ← c59482, ← c59483] at e_960_5
  have hr := e_960_5
  linear_combination hr

theorem publicBatchWrapper86_f15453 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 960 27) = a (.wire 80 43) * a (.virt 15659) := by
  have c59484 := (publicBatchWrapper86_copies1858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59485 := (publicBatchWrapper86_copies1858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59486 := (publicBatchWrapper86_copies1858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_960_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row960 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_960_6
  simp only [← c59484, ← c59485, ← c59486] at e_960_6
  have hr := e_960_6
  linear_combination hr

theorem publicBatchWrapper86_f15454 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 960 31) = a (.wire 80 43) * a (.virt 15660) := by
  have c59487 := (publicBatchWrapper86_copies1858 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c59488 := (publicBatchWrapper86_copies1859 a h).1
  have c59489 := (publicBatchWrapper86_copies1859 a h).2.1
  have e_960_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row960 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_960_7
  simp only [← c59487, ← c59488, ← c59489] at e_960_7
  have hr := e_960_7
  linear_combination hr

theorem publicBatchWrapper86_f15455 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 960 35) = a (.wire 80 43) * a (.virt 15661) := by
  have c59490 := (publicBatchWrapper86_copies1859 a h).2.2.1
  have c59491 := (publicBatchWrapper86_copies1859 a h).2.2.2.1
  have c59492 := (publicBatchWrapper86_copies1859 a h).2.2.2.2.1
  have e_960_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row960 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_960_8
  simp only [← c59490, ← c59491, ← c59492] at e_960_8
  have hr := e_960_8
  linear_combination hr

theorem publicBatchWrapper86_f15456 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 960 39) = a (.wire 80 43) * a (.virt 15662) := by
  have c59493 := (publicBatchWrapper86_copies1859 a h).2.2.2.2.2.1
  have c59494 := (publicBatchWrapper86_copies1859 a h).2.2.2.2.2.2.1
  have c59495 := (publicBatchWrapper86_copies1859 a h).2.2.2.2.2.2.2.1
  have e_960_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row960 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_960_9
  simp only [← c59493, ← c59494, ← c59495] at e_960_9
  have hr := e_960_9
  linear_combination hr

theorem publicBatchWrapper86_f15457 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 960 43) = a (.wire 80 43) * a (.virt 15663) := by
  have c59496 := (publicBatchWrapper86_copies1859 a h).2.2.2.2.2.2.2.2.1
  have c59497 := (publicBatchWrapper86_copies1859 a h).2.2.2.2.2.2.2.2.2.1
  have c59498 := (publicBatchWrapper86_copies1859 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_960_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row960 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_960_10
  simp only [← c59496, ← c59497, ← c59498] at e_960_10
  have hr := e_960_10
  linear_combination hr

theorem publicBatchWrapper86_f15458 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 960 47) = a (.wire 80 43) * a (.virt 15664) := by
  have c59499 := (publicBatchWrapper86_copies1859 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c59500 := (publicBatchWrapper86_copies1859 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59501 := (publicBatchWrapper86_copies1859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_960_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row960 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_960_11
  simp only [← c59499, ← c59500, ← c59501] at e_960_11
  have hr := e_960_11
  linear_combination hr

theorem publicBatchWrapper86_f15459 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 960 51) = a (.wire 80 43) * a (.virt 15665) := by
  have c59502 := (publicBatchWrapper86_copies1859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59503 := (publicBatchWrapper86_copies1859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59504 := (publicBatchWrapper86_copies1859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_960_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row960 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_960_12
  simp only [← c59502, ← c59503, ← c59504] at e_960_12
  have hr := e_960_12
  linear_combination hr

theorem publicBatchWrapper86_f15460 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 960 55) = a (.wire 80 43) * a (.virt 15666) := by
  have c59505 := (publicBatchWrapper86_copies1859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59506 := (publicBatchWrapper86_copies1859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59507 := (publicBatchWrapper86_copies1859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_960_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row960 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_960_13
  simp only [← c59505, ← c59506, ← c59507] at e_960_13
  have hr := e_960_13
  linear_combination hr

theorem publicBatchWrapper86_f15461 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 960 59) = a (.wire 80 43) * a (.virt 15667) := by
  have c59508 := (publicBatchWrapper86_copies1859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59509 := (publicBatchWrapper86_copies1859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59510 := (publicBatchWrapper86_copies1859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_960_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row960 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_960_14
  simp only [← c59508, ← c59509, ← c59510] at e_960_14
  have hr := e_960_14
  linear_combination hr

theorem publicBatchWrapper86_f15462 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 960 63) = a (.wire 80 43) * a (.virt 15668) := by
  have c59511 := (publicBatchWrapper86_copies1859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59512 := (publicBatchWrapper86_copies1859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59513 := (publicBatchWrapper86_copies1859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_960_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row960 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_960_15
  simp only [← c59511, ← c59512, ← c59513] at e_960_15
  have hr := e_960_15
  linear_combination hr

theorem publicBatchWrapper86_f15463 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 960 67) = a (.wire 80 43) * a (.virt 15669) := by
  have c59514 := (publicBatchWrapper86_copies1859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59515 := (publicBatchWrapper86_copies1859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59516 := (publicBatchWrapper86_copies1859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_960_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row960 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_960_16
  simp only [← c59514, ← c59515, ← c59516] at e_960_16
  have hr := e_960_16
  linear_combination hr

theorem publicBatchWrapper86_f15464 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 960 71) = a (.wire 80 43) * a (.virt 15670) := by
  have c59517 := (publicBatchWrapper86_copies1859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59518 := (publicBatchWrapper86_copies1859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59519 := (publicBatchWrapper86_copies1859 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_960_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row960 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_960_17
  simp only [← c59517, ← c59518, ← c59519] at e_960_17
  have hr := e_960_17
  linear_combination hr

theorem publicBatchWrapper86_f15465 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 960 75) = a (.wire 80 43) * a (.virt 15671) := by
  have c59520 := (publicBatchWrapper86_copies1860 a h).1
  have c59521 := (publicBatchWrapper86_copies1860 a h).2.1
  have c59522 := (publicBatchWrapper86_copies1860 a h).2.2.1
  have e_960_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row960 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_960_18
  simp only [← c59520, ← c59521, ← c59522] at e_960_18
  have hr := e_960_18
  linear_combination hr

theorem publicBatchWrapper86_f15466 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 960 79) = a (.wire 80 43) * a (.virt 15672) := by
  have c59523 := (publicBatchWrapper86_copies1860 a h).2.2.2.1
  have c59524 := (publicBatchWrapper86_copies1860 a h).2.2.2.2.1
  have c59525 := (publicBatchWrapper86_copies1860 a h).2.2.2.2.2.1
  have e_960_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row960 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_960_19
  simp only [← c59523, ← c59524, ← c59525] at e_960_19
  have hr := e_960_19
  linear_combination hr

theorem publicBatchWrapper86_f15467 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 961 3) = a (.wire 80 43) * a (.virt 15673) := by
  have c59526 := (publicBatchWrapper86_copies1860 a h).2.2.2.2.2.2.1
  have c59527 := (publicBatchWrapper86_copies1860 a h).2.2.2.2.2.2.2.1
  have c59528 := (publicBatchWrapper86_copies1860 a h).2.2.2.2.2.2.2.2.1
  have e_961_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row961 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_961_0
  simp only [← c59526, ← c59527, ← c59528] at e_961_0
  have hr := e_961_0
  linear_combination hr

theorem publicBatchWrapper86_f15468 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 961 7) = a (.wire 80 43) * a (.virt 15674) := by
  have c59529 := (publicBatchWrapper86_copies1860 a h).2.2.2.2.2.2.2.2.2.1
  have c59530 := (publicBatchWrapper86_copies1860 a h).2.2.2.2.2.2.2.2.2.2.1
  have c59531 := (publicBatchWrapper86_copies1860 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_961_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row961 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_961_1
  simp only [← c59529, ← c59530, ← c59531] at e_961_1
  have hr := e_961_1
  linear_combination hr

theorem publicBatchWrapper86_f15469 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 961 11) = a (.wire 80 43) * a (.virt 15675) := by
  have c59532 := (publicBatchWrapper86_copies1860 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59533 := (publicBatchWrapper86_copies1860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59534 := (publicBatchWrapper86_copies1860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_961_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row961 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_961_2
  simp only [← c59532, ← c59533, ← c59534] at e_961_2
  have hr := e_961_2
  linear_combination hr

theorem publicBatchWrapper86_f15470 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 961 15) = a (.wire 80 43) * a (.virt 15676) := by
  have c59535 := (publicBatchWrapper86_copies1860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59536 := (publicBatchWrapper86_copies1860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59537 := (publicBatchWrapper86_copies1860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_961_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row961 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_961_3
  simp only [← c59535, ← c59536, ← c59537] at e_961_3
  have hr := e_961_3
  linear_combination hr

theorem publicBatchWrapper86_f15471 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 961 19) = a (.wire 80 43) * a (.virt 15677) := by
  have c59538 := (publicBatchWrapper86_copies1860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59539 := (publicBatchWrapper86_copies1860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59540 := (publicBatchWrapper86_copies1860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_961_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row961 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_961_4
  simp only [← c59538, ← c59539, ← c59540] at e_961_4
  have hr := e_961_4
  linear_combination hr

theorem publicBatchWrapper86_f15472 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 961 23) = a (.wire 80 43) * a (.virt 15678) := by
  have c59541 := (publicBatchWrapper86_copies1860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59542 := (publicBatchWrapper86_copies1860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59543 := (publicBatchWrapper86_copies1860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_961_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row961 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_961_5
  simp only [← c59541, ← c59542, ← c59543] at e_961_5
  have hr := e_961_5
  linear_combination hr

theorem publicBatchWrapper86_f15473 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 961 27) = a (.wire 80 43) * a (.virt 15679) := by
  have c59544 := (publicBatchWrapper86_copies1860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59545 := (publicBatchWrapper86_copies1860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59546 := (publicBatchWrapper86_copies1860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_961_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row961 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_961_6
  simp only [← c59544, ← c59545, ← c59546] at e_961_6
  have hr := e_961_6
  linear_combination hr

theorem publicBatchWrapper86_f15474 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 961 31) = a (.wire 80 43) * a (.virt 15680) := by
  have c59547 := (publicBatchWrapper86_copies1860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59548 := (publicBatchWrapper86_copies1860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59549 := (publicBatchWrapper86_copies1860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_961_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row961 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_961_7
  simp only [← c59547, ← c59548, ← c59549] at e_961_7
  have hr := e_961_7
  linear_combination hr

theorem publicBatchWrapper86_f15475 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 961 35) = a (.wire 80 43) * a (.virt 15681) := by
  have c59550 := (publicBatchWrapper86_copies1860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59551 := (publicBatchWrapper86_copies1860 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c59552 := (publicBatchWrapper86_copies1861 a h).1
  have e_961_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row961 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_961_8
  simp only [← c59550, ← c59551, ← c59552] at e_961_8
  have hr := e_961_8
  linear_combination hr

theorem publicBatchWrapper86_f15476 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 961 39) = a (.wire 80 43) * a (.virt 15682) := by
  have c59553 := (publicBatchWrapper86_copies1861 a h).2.1
  have c59554 := (publicBatchWrapper86_copies1861 a h).2.2.1
  have c59555 := (publicBatchWrapper86_copies1861 a h).2.2.2.1
  have e_961_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row961 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_961_9
  simp only [← c59553, ← c59554, ← c59555] at e_961_9
  have hr := e_961_9
  linear_combination hr

theorem publicBatchWrapper86_f15477 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 961 43) = a (.wire 80 43) * a (.virt 15683) := by
  have c59556 := (publicBatchWrapper86_copies1861 a h).2.2.2.2.1
  have c59557 := (publicBatchWrapper86_copies1861 a h).2.2.2.2.2.1
  have c59558 := (publicBatchWrapper86_copies1861 a h).2.2.2.2.2.2.1
  have e_961_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row961 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_961_10
  simp only [← c59556, ← c59557, ← c59558] at e_961_10
  have hr := e_961_10
  linear_combination hr

theorem publicBatchWrapper86_f15478 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 961 47) = a (.wire 80 43) * a (.virt 15684) := by
  have c59559 := (publicBatchWrapper86_copies1861 a h).2.2.2.2.2.2.2.1
  have c59560 := (publicBatchWrapper86_copies1861 a h).2.2.2.2.2.2.2.2.1
  have c59561 := (publicBatchWrapper86_copies1861 a h).2.2.2.2.2.2.2.2.2.1
  have e_961_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row961 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_961_11
  simp only [← c59559, ← c59560, ← c59561] at e_961_11
  have hr := e_961_11
  linear_combination hr

theorem publicBatchWrapper86_f15479 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 961 51) = a (.wire 80 43) * a (.virt 15685) := by
  have c59562 := (publicBatchWrapper86_copies1861 a h).2.2.2.2.2.2.2.2.2.2.1
  have c59563 := (publicBatchWrapper86_copies1861 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c59564 := (publicBatchWrapper86_copies1861 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_961_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row961 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_961_12
  simp only [← c59562, ← c59563, ← c59564] at e_961_12
  have hr := e_961_12
  linear_combination hr

theorem publicBatchWrapper86_f15480 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 961 55) = a (.wire 80 43) * a (.virt 15686) := by
  have c59565 := (publicBatchWrapper86_copies1861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59566 := (publicBatchWrapper86_copies1861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59567 := (publicBatchWrapper86_copies1861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_961_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row961 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_961_13
  simp only [← c59565, ← c59566, ← c59567] at e_961_13
  have hr := e_961_13
  linear_combination hr

theorem publicBatchWrapper86_f15481 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 961 59) = a (.wire 80 43) * a (.virt 15687) := by
  have c59568 := (publicBatchWrapper86_copies1861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59569 := (publicBatchWrapper86_copies1861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59570 := (publicBatchWrapper86_copies1861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_961_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row961 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_961_14
  simp only [← c59568, ← c59569, ← c59570] at e_961_14
  have hr := e_961_14
  linear_combination hr

theorem publicBatchWrapper86_f15482 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 961 63) = a (.wire 80 43) * a (.virt 15688) := by
  have c59571 := (publicBatchWrapper86_copies1861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59572 := (publicBatchWrapper86_copies1861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59573 := (publicBatchWrapper86_copies1861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_961_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row961 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_961_15
  simp only [← c59571, ← c59572, ← c59573] at e_961_15
  have hr := e_961_15
  linear_combination hr

theorem publicBatchWrapper86_f15483 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 961 67) = a (.wire 80 43) * a (.virt 15689) := by
  have c59574 := (publicBatchWrapper86_copies1861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59575 := (publicBatchWrapper86_copies1861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59576 := (publicBatchWrapper86_copies1861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_961_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row961 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_961_16
  simp only [← c59574, ← c59575, ← c59576] at e_961_16
  have hr := e_961_16
  linear_combination hr

theorem publicBatchWrapper86_f15484 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 961 71) = a (.wire 80 43) * a (.virt 15690) := by
  have c59577 := (publicBatchWrapper86_copies1861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59578 := (publicBatchWrapper86_copies1861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59579 := (publicBatchWrapper86_copies1861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_961_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row961 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_961_17
  simp only [← c59577, ← c59578, ← c59579] at e_961_17
  have hr := e_961_17
  linear_combination hr

theorem publicBatchWrapper86_f15485 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 961 75) = a (.wire 80 43) * a (.virt 15691) := by
  have c59580 := (publicBatchWrapper86_copies1861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59581 := (publicBatchWrapper86_copies1861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59582 := (publicBatchWrapper86_copies1861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_961_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row961 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_961_18
  simp only [← c59580, ← c59581, ← c59582] at e_961_18
  have hr := e_961_18
  linear_combination hr

theorem publicBatchWrapper86_f15486 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 961 79) = a (.wire 80 43) * a (.virt 15692) := by
  have c59583 := (publicBatchWrapper86_copies1861 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c59584 := (publicBatchWrapper86_copies1862 a h).1
  have c59585 := (publicBatchWrapper86_copies1862 a h).2.1
  have e_961_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row961 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_961_19
  simp only [← c59583, ← c59584, ← c59585] at e_961_19
  have hr := e_961_19
  linear_combination hr

theorem publicBatchWrapper86_f15487 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 962 3) = a (.wire 80 43) * a (.virt 15693) := by
  have c59586 := (publicBatchWrapper86_copies1862 a h).2.2.1
  have c59587 := (publicBatchWrapper86_copies1862 a h).2.2.2.1
  have c59588 := (publicBatchWrapper86_copies1862 a h).2.2.2.2.1
  have e_962_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row962 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_962_0
  simp only [← c59586, ← c59587, ← c59588] at e_962_0
  have hr := e_962_0
  linear_combination hr

theorem publicBatchWrapper86_f15488 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 962 7) = a (.wire 80 43) * a (.virt 15694) := by
  have c59589 := (publicBatchWrapper86_copies1862 a h).2.2.2.2.2.1
  have c59590 := (publicBatchWrapper86_copies1862 a h).2.2.2.2.2.2.1
  have c59591 := (publicBatchWrapper86_copies1862 a h).2.2.2.2.2.2.2.1
  have e_962_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row962 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_962_1
  simp only [← c59589, ← c59590, ← c59591] at e_962_1
  have hr := e_962_1
  linear_combination hr

theorem publicBatchWrapper86_f15489 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 962 11) = a (.wire 80 43) * a (.virt 15695) := by
  have c59592 := (publicBatchWrapper86_copies1862 a h).2.2.2.2.2.2.2.2.1
  have c59593 := (publicBatchWrapper86_copies1862 a h).2.2.2.2.2.2.2.2.2.1
  have c59594 := (publicBatchWrapper86_copies1862 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_962_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row962 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_962_2
  simp only [← c59592, ← c59593, ← c59594] at e_962_2
  have hr := e_962_2
  linear_combination hr

theorem publicBatchWrapper86_f15490 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 962 15) = a (.wire 80 43) * a (.virt 15696) := by
  have c59595 := (publicBatchWrapper86_copies1862 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c59596 := (publicBatchWrapper86_copies1862 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59597 := (publicBatchWrapper86_copies1862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_962_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row962 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_962_3
  simp only [← c59595, ← c59596, ← c59597] at e_962_3
  have hr := e_962_3
  linear_combination hr

theorem publicBatchWrapper86_f15491 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 962 19) = a (.wire 80 43) * a (.virt 15697) := by
  have c59598 := (publicBatchWrapper86_copies1862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59599 := (publicBatchWrapper86_copies1862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59600 := (publicBatchWrapper86_copies1862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_962_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row962 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_962_4
  simp only [← c59598, ← c59599, ← c59600] at e_962_4
  have hr := e_962_4
  linear_combination hr

theorem publicBatchWrapper86_f15492 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 962 23) = a (.wire 80 43) * a (.virt 15698) := by
  have c59601 := (publicBatchWrapper86_copies1862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59602 := (publicBatchWrapper86_copies1862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59603 := (publicBatchWrapper86_copies1862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_962_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row962 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_962_5
  simp only [← c59601, ← c59602, ← c59603] at e_962_5
  have hr := e_962_5
  linear_combination hr

theorem publicBatchWrapper86_f15493 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 962 27) = a (.wire 80 43) * a (.virt 15699) := by
  have c59604 := (publicBatchWrapper86_copies1862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59605 := (publicBatchWrapper86_copies1862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59606 := (publicBatchWrapper86_copies1862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_962_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row962 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_962_6
  simp only [← c59604, ← c59605, ← c59606] at e_962_6
  have hr := e_962_6
  linear_combination hr

theorem publicBatchWrapper86_f15494 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 962 31) = a (.wire 80 43) * a (.virt 15700) := by
  have c59607 := (publicBatchWrapper86_copies1862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59608 := (publicBatchWrapper86_copies1862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59609 := (publicBatchWrapper86_copies1862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_962_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row962 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_962_7
  simp only [← c59607, ← c59608, ← c59609] at e_962_7
  have hr := e_962_7
  linear_combination hr

theorem publicBatchWrapper86_f15495 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 962 35) = a (.wire 80 43) * a (.virt 15701) := by
  have c59610 := (publicBatchWrapper86_copies1862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59611 := (publicBatchWrapper86_copies1862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59612 := (publicBatchWrapper86_copies1862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_962_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row962 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_962_8
  simp only [← c59610, ← c59611, ← c59612] at e_962_8
  have hr := e_962_8
  linear_combination hr

theorem publicBatchWrapper86_f15496 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 962 39) = a (.wire 80 43) * a (.virt 15702) := by
  have c59613 := (publicBatchWrapper86_copies1862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59614 := (publicBatchWrapper86_copies1862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59615 := (publicBatchWrapper86_copies1862 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_962_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row962 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_962_9
  simp only [← c59613, ← c59614, ← c59615] at e_962_9
  have hr := e_962_9
  linear_combination hr

theorem publicBatchWrapper86_f15497 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 962 43) = a (.wire 80 43) * a (.virt 15703) := by
  have c59616 := (publicBatchWrapper86_copies1863 a h).1
  have c59617 := (publicBatchWrapper86_copies1863 a h).2.1
  have c59618 := (publicBatchWrapper86_copies1863 a h).2.2.1
  have e_962_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row962 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_962_10
  simp only [← c59616, ← c59617, ← c59618] at e_962_10
  have hr := e_962_10
  linear_combination hr

theorem publicBatchWrapper86_f15498 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 962 47) = a (.wire 80 43) * a (.virt 15704) := by
  have c59619 := (publicBatchWrapper86_copies1863 a h).2.2.2.1
  have c59620 := (publicBatchWrapper86_copies1863 a h).2.2.2.2.1
  have c59621 := (publicBatchWrapper86_copies1863 a h).2.2.2.2.2.1
  have e_962_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row962 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_962_11
  simp only [← c59619, ← c59620, ← c59621] at e_962_11
  have hr := e_962_11
  linear_combination hr

theorem publicBatchWrapper86_f15499 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 962 51) = a (.wire 80 43) * a (.virt 15705) := by
  have c59622 := (publicBatchWrapper86_copies1863 a h).2.2.2.2.2.2.1
  have c59623 := (publicBatchWrapper86_copies1863 a h).2.2.2.2.2.2.2.1
  have c59624 := (publicBatchWrapper86_copies1863 a h).2.2.2.2.2.2.2.2.1
  have e_962_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row962 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_962_12
  simp only [← c59622, ← c59623, ← c59624] at e_962_12
  have hr := e_962_12
  linear_combination hr

theorem publicBatchWrapper86_f15500 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 962 55) = a (.wire 80 43) * a (.virt 15706) := by
  have c59625 := (publicBatchWrapper86_copies1863 a h).2.2.2.2.2.2.2.2.2.1
  have c59626 := (publicBatchWrapper86_copies1863 a h).2.2.2.2.2.2.2.2.2.2.1
  have c59627 := (publicBatchWrapper86_copies1863 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_962_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row962 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_962_13
  simp only [← c59625, ← c59626, ← c59627] at e_962_13
  have hr := e_962_13
  linear_combination hr

theorem publicBatchWrapper86_f15501 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 962 59) = a (.wire 80 43) * a (.virt 15707) := by
  have c59628 := (publicBatchWrapper86_copies1863 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59629 := (publicBatchWrapper86_copies1863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59630 := (publicBatchWrapper86_copies1863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_962_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row962 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_962_14
  simp only [← c59628, ← c59629, ← c59630] at e_962_14
  have hr := e_962_14
  linear_combination hr

theorem publicBatchWrapper86_f15502 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 962 63) = a (.wire 80 43) * a (.virt 15708) := by
  have c59631 := (publicBatchWrapper86_copies1863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59632 := (publicBatchWrapper86_copies1863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59633 := (publicBatchWrapper86_copies1863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_962_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row962 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_962_15
  simp only [← c59631, ← c59632, ← c59633] at e_962_15
  have hr := e_962_15
  linear_combination hr

theorem publicBatchWrapper86_f15503 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 962 67) = a (.wire 80 43) * a (.virt 15709) := by
  have c59634 := (publicBatchWrapper86_copies1863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59635 := (publicBatchWrapper86_copies1863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59636 := (publicBatchWrapper86_copies1863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_962_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row962 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_962_16
  simp only [← c59634, ← c59635, ← c59636] at e_962_16
  have hr := e_962_16
  linear_combination hr

theorem publicBatchWrapper86_f15504 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 962 71) = a (.wire 80 43) * a (.virt 15710) := by
  have c59637 := (publicBatchWrapper86_copies1863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59638 := (publicBatchWrapper86_copies1863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59639 := (publicBatchWrapper86_copies1863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_962_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row962 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_962_17
  simp only [← c59637, ← c59638, ← c59639] at e_962_17
  have hr := e_962_17
  linear_combination hr

theorem publicBatchWrapper86_f15505 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 962 75) = a (.wire 80 43) * a (.virt 15711) := by
  have c59640 := (publicBatchWrapper86_copies1863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59641 := (publicBatchWrapper86_copies1863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59642 := (publicBatchWrapper86_copies1863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_962_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row962 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_962_18
  simp only [← c59640, ← c59641, ← c59642] at e_962_18
  have hr := e_962_18
  linear_combination hr

theorem publicBatchWrapper86_f15506 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 962 79) = a (.wire 80 43) * a (.virt 15712) := by
  have c59643 := (publicBatchWrapper86_copies1863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59644 := (publicBatchWrapper86_copies1863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59645 := (publicBatchWrapper86_copies1863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_962_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row962 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_962_19
  simp only [← c59643, ← c59644, ← c59645] at e_962_19
  have hr := e_962_19
  linear_combination hr

theorem publicBatchWrapper86_f15507 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 963 3) = a (.wire 80 43) * a (.virt 15713) := by
  have c59646 := (publicBatchWrapper86_copies1863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59647 := (publicBatchWrapper86_copies1863 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c59648 := (publicBatchWrapper86_copies1864 a h).1
  have e_963_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row963 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_963_0
  simp only [← c59646, ← c59647, ← c59648] at e_963_0
  have hr := e_963_0
  linear_combination hr

theorem publicBatchWrapper86_f15508 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 963 7) = a (.wire 80 43) * a (.virt 15714) := by
  have c59649 := (publicBatchWrapper86_copies1864 a h).2.1
  have c59650 := (publicBatchWrapper86_copies1864 a h).2.2.1
  have c59651 := (publicBatchWrapper86_copies1864 a h).2.2.2.1
  have e_963_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row963 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_963_1
  simp only [← c59649, ← c59650, ← c59651] at e_963_1
  have hr := e_963_1
  linear_combination hr

theorem publicBatchWrapper86_f15509 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 963 11) = a (.wire 80 43) * a (.virt 15715) := by
  have c59652 := (publicBatchWrapper86_copies1864 a h).2.2.2.2.1
  have c59653 := (publicBatchWrapper86_copies1864 a h).2.2.2.2.2.1
  have c59654 := (publicBatchWrapper86_copies1864 a h).2.2.2.2.2.2.1
  have e_963_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row963 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_963_2
  simp only [← c59652, ← c59653, ← c59654] at e_963_2
  have hr := e_963_2
  linear_combination hr

theorem publicBatchWrapper86_f15510 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 963 15) = a (.wire 80 43) * a (.virt 15716) := by
  have c59655 := (publicBatchWrapper86_copies1864 a h).2.2.2.2.2.2.2.1
  have c59656 := (publicBatchWrapper86_copies1864 a h).2.2.2.2.2.2.2.2.1
  have c59657 := (publicBatchWrapper86_copies1864 a h).2.2.2.2.2.2.2.2.2.1
  have e_963_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row963 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_963_3
  simp only [← c59655, ← c59656, ← c59657] at e_963_3
  have hr := e_963_3
  linear_combination hr

theorem publicBatchWrapper86_f15511 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 963 19) = a (.wire 80 43) * a (.virt 15717) := by
  have c59658 := (publicBatchWrapper86_copies1864 a h).2.2.2.2.2.2.2.2.2.2.1
  have c59659 := (publicBatchWrapper86_copies1864 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c59660 := (publicBatchWrapper86_copies1864 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_963_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row963 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_963_4
  simp only [← c59658, ← c59659, ← c59660] at e_963_4
  have hr := e_963_4
  linear_combination hr

theorem publicBatchWrapper86_f15512 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 963 23) = a (.wire 80 43) * a (.virt 15718) := by
  have c59661 := (publicBatchWrapper86_copies1864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59662 := (publicBatchWrapper86_copies1864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59663 := (publicBatchWrapper86_copies1864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_963_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row963 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_963_5
  simp only [← c59661, ← c59662, ← c59663] at e_963_5
  have hr := e_963_5
  linear_combination hr

theorem publicBatchWrapper86_f15513 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 963 27) = a (.wire 80 43) * a (.virt 15719) := by
  have c59664 := (publicBatchWrapper86_copies1864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59665 := (publicBatchWrapper86_copies1864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59666 := (publicBatchWrapper86_copies1864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_963_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row963 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_963_6
  simp only [← c59664, ← c59665, ← c59666] at e_963_6
  have hr := e_963_6
  linear_combination hr

theorem publicBatchWrapper86_f15514 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 963 31) = a (.wire 80 43) * a (.virt 15720) := by
  have c59667 := (publicBatchWrapper86_copies1864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59668 := (publicBatchWrapper86_copies1864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59669 := (publicBatchWrapper86_copies1864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_963_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row963 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_963_7
  simp only [← c59667, ← c59668, ← c59669] at e_963_7
  have hr := e_963_7
  linear_combination hr

theorem publicBatchWrapper86_f15515 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 963 35) = a (.wire 80 43) * a (.virt 15721) := by
  have c59670 := (publicBatchWrapper86_copies1864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59671 := (publicBatchWrapper86_copies1864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59672 := (publicBatchWrapper86_copies1864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_963_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row963 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_963_8
  simp only [← c59670, ← c59671, ← c59672] at e_963_8
  have hr := e_963_8
  linear_combination hr

theorem publicBatchWrapper86_f15516 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 963 39) = a (.wire 80 43) * a (.virt 15722) := by
  have c59673 := (publicBatchWrapper86_copies1864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59674 := (publicBatchWrapper86_copies1864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59675 := (publicBatchWrapper86_copies1864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_963_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row963 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_963_9
  simp only [← c59673, ← c59674, ← c59675] at e_963_9
  have hr := e_963_9
  linear_combination hr

theorem publicBatchWrapper86_f15517 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 963 43) = a (.wire 80 43) * a (.virt 15723) := by
  have c59676 := (publicBatchWrapper86_copies1864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59677 := (publicBatchWrapper86_copies1864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59678 := (publicBatchWrapper86_copies1864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_963_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row963 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_963_10
  simp only [← c59676, ← c59677, ← c59678] at e_963_10
  have hr := e_963_10
  linear_combination hr

theorem publicBatchWrapper86_f15518 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 963 47) = a (.wire 80 43) * a (.virt 15724) := by
  have c59679 := (publicBatchWrapper86_copies1864 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c59680 := (publicBatchWrapper86_copies1865 a h).1
  have c59681 := (publicBatchWrapper86_copies1865 a h).2.1
  have e_963_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row963 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_963_11
  simp only [← c59679, ← c59680, ← c59681] at e_963_11
  have hr := e_963_11
  linear_combination hr

theorem publicBatchWrapper86_f15519 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 963 51) = a (.wire 80 43) * a (.virt 15725) := by
  have c59682 := (publicBatchWrapper86_copies1865 a h).2.2.1
  have c59683 := (publicBatchWrapper86_copies1865 a h).2.2.2.1
  have c59684 := (publicBatchWrapper86_copies1865 a h).2.2.2.2.1
  have e_963_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row963 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_963_12
  simp only [← c59682, ← c59683, ← c59684] at e_963_12
  have hr := e_963_12
  linear_combination hr

theorem publicBatchWrapper86_f15520 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 963 55) = a (.wire 80 43) * a (.virt 15726) := by
  have c59685 := (publicBatchWrapper86_copies1865 a h).2.2.2.2.2.1
  have c59686 := (publicBatchWrapper86_copies1865 a h).2.2.2.2.2.2.1
  have c59687 := (publicBatchWrapper86_copies1865 a h).2.2.2.2.2.2.2.1
  have e_963_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row963 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_963_13
  simp only [← c59685, ← c59686, ← c59687] at e_963_13
  have hr := e_963_13
  linear_combination hr

theorem publicBatchWrapper86_f15521 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 963 59) = a (.wire 80 43) * a (.virt 15727) := by
  have c59688 := (publicBatchWrapper86_copies1865 a h).2.2.2.2.2.2.2.2.1
  have c59689 := (publicBatchWrapper86_copies1865 a h).2.2.2.2.2.2.2.2.2.1
  have c59690 := (publicBatchWrapper86_copies1865 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_963_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row963 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_963_14
  simp only [← c59688, ← c59689, ← c59690] at e_963_14
  have hr := e_963_14
  linear_combination hr

theorem publicBatchWrapper86_f15522 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 963 63) = a (.wire 80 43) * a (.virt 15728) := by
  have c59691 := (publicBatchWrapper86_copies1865 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c59692 := (publicBatchWrapper86_copies1865 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59693 := (publicBatchWrapper86_copies1865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_963_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row963 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_963_15
  simp only [← c59691, ← c59692, ← c59693] at e_963_15
  have hr := e_963_15
  linear_combination hr

theorem publicBatchWrapper86_f15523 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 963 67) = a (.wire 80 43) * a (.virt 15729) := by
  have c59694 := (publicBatchWrapper86_copies1865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59695 := (publicBatchWrapper86_copies1865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59696 := (publicBatchWrapper86_copies1865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_963_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row963 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_963_16
  simp only [← c59694, ← c59695, ← c59696] at e_963_16
  have hr := e_963_16
  linear_combination hr

theorem publicBatchWrapper86_f15524 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 963 71) = a (.wire 80 43) * a (.virt 15730) := by
  have c59697 := (publicBatchWrapper86_copies1865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59698 := (publicBatchWrapper86_copies1865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59699 := (publicBatchWrapper86_copies1865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_963_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row963 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_963_17
  simp only [← c59697, ← c59698, ← c59699] at e_963_17
  have hr := e_963_17
  linear_combination hr

theorem publicBatchWrapper86_f15525 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 963 75) = a (.wire 80 43) * a (.virt 15731) := by
  have c59700 := (publicBatchWrapper86_copies1865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59701 := (publicBatchWrapper86_copies1865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59702 := (publicBatchWrapper86_copies1865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_963_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row963 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_963_18
  simp only [← c59700, ← c59701, ← c59702] at e_963_18
  have hr := e_963_18
  linear_combination hr

theorem publicBatchWrapper86_f15526 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 963 79) = a (.wire 80 43) * a (.virt 15732) := by
  have c59703 := (publicBatchWrapper86_copies1865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59704 := (publicBatchWrapper86_copies1865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59705 := (publicBatchWrapper86_copies1865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_963_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row963 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_963_19
  simp only [← c59703, ← c59704, ← c59705] at e_963_19
  have hr := e_963_19
  linear_combination hr

theorem publicBatchWrapper86_f15527 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 964 3) = a (.wire 80 43) * a (.virt 15733) := by
  have c59706 := (publicBatchWrapper86_copies1865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59707 := (publicBatchWrapper86_copies1865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59708 := (publicBatchWrapper86_copies1865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_964_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row964 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_964_0
  simp only [← c59706, ← c59707, ← c59708] at e_964_0
  have hr := e_964_0
  linear_combination hr

theorem publicBatchWrapper86_f15528 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 964 7) = a (.wire 80 43) * a (.virt 15734) := by
  have c59709 := (publicBatchWrapper86_copies1865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59710 := (publicBatchWrapper86_copies1865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59711 := (publicBatchWrapper86_copies1865 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_964_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row964 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_964_1
  simp only [← c59709, ← c59710, ← c59711] at e_964_1
  have hr := e_964_1
  linear_combination hr

theorem publicBatchWrapper86_f15529 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 964 11) = a (.wire 80 43) * a (.virt 15735) := by
  have c59712 := (publicBatchWrapper86_copies1866 a h).1
  have c59713 := (publicBatchWrapper86_copies1866 a h).2.1
  have c59714 := (publicBatchWrapper86_copies1866 a h).2.2.1
  have e_964_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row964 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_964_2
  simp only [← c59712, ← c59713, ← c59714] at e_964_2
  have hr := e_964_2
  linear_combination hr

theorem publicBatchWrapper86_f15530 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 964 15) = a (.wire 80 43) * a (.virt 15736) := by
  have c59715 := (publicBatchWrapper86_copies1866 a h).2.2.2.1
  have c59716 := (publicBatchWrapper86_copies1866 a h).2.2.2.2.1
  have c59717 := (publicBatchWrapper86_copies1866 a h).2.2.2.2.2.1
  have e_964_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row964 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_964_3
  simp only [← c59715, ← c59716, ← c59717] at e_964_3
  have hr := e_964_3
  linear_combination hr

theorem publicBatchWrapper86_f15531 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 964 19) = a (.wire 80 43) * a (.virt 15737) := by
  have c59718 := (publicBatchWrapper86_copies1866 a h).2.2.2.2.2.2.1
  have c59719 := (publicBatchWrapper86_copies1866 a h).2.2.2.2.2.2.2.1
  have c59720 := (publicBatchWrapper86_copies1866 a h).2.2.2.2.2.2.2.2.1
  have e_964_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row964 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_964_4
  simp only [← c59718, ← c59719, ← c59720] at e_964_4
  have hr := e_964_4
  linear_combination hr

theorem publicBatchWrapper86_f15532 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 964 23) = a (.wire 80 43) * a (.virt 15738) := by
  have c59721 := (publicBatchWrapper86_copies1866 a h).2.2.2.2.2.2.2.2.2.1
  have c59722 := (publicBatchWrapper86_copies1866 a h).2.2.2.2.2.2.2.2.2.2.1
  have c59723 := (publicBatchWrapper86_copies1866 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_964_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row964 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_964_5
  simp only [← c59721, ← c59722, ← c59723] at e_964_5
  have hr := e_964_5
  linear_combination hr

theorem publicBatchWrapper86_f15533 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 964 27) = a (.wire 80 43) * a (.virt 15739) := by
  have c59724 := (publicBatchWrapper86_copies1866 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59725 := (publicBatchWrapper86_copies1866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59726 := (publicBatchWrapper86_copies1866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_964_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row964 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_964_6
  simp only [← c59724, ← c59725, ← c59726] at e_964_6
  have hr := e_964_6
  linear_combination hr

theorem publicBatchWrapper86_f15534 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 964 31) = a (.wire 80 43) * a (.virt 15740) := by
  have c59727 := (publicBatchWrapper86_copies1866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59728 := (publicBatchWrapper86_copies1866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59729 := (publicBatchWrapper86_copies1866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_964_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row964 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_964_7
  simp only [← c59727, ← c59728, ← c59729] at e_964_7
  have hr := e_964_7
  linear_combination hr

theorem publicBatchWrapper86_f15535 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 964 35) = a (.wire 80 43) * a (.virt 15741) := by
  have c59730 := (publicBatchWrapper86_copies1866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59731 := (publicBatchWrapper86_copies1866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59732 := (publicBatchWrapper86_copies1866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_964_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row964 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_964_8
  simp only [← c59730, ← c59731, ← c59732] at e_964_8
  have hr := e_964_8
  linear_combination hr

theorem publicBatchWrapper86_f15536 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 964 39) = a (.wire 80 43) * a (.virt 15742) := by
  have c59733 := (publicBatchWrapper86_copies1866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59734 := (publicBatchWrapper86_copies1866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59735 := (publicBatchWrapper86_copies1866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_964_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row964 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_964_9
  simp only [← c59733, ← c59734, ← c59735] at e_964_9
  have hr := e_964_9
  linear_combination hr

theorem publicBatchWrapper86_f15537 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 964 43) = a (.wire 80 43) * a (.virt 15743) := by
  have c59736 := (publicBatchWrapper86_copies1866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59737 := (publicBatchWrapper86_copies1866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59738 := (publicBatchWrapper86_copies1866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_964_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row964 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_964_10
  simp only [← c59736, ← c59737, ← c59738] at e_964_10
  have hr := e_964_10
  linear_combination hr

theorem publicBatchWrapper86_f15538 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 964 47) = a (.wire 80 43) * a (.virt 15744) := by
  have c59739 := (publicBatchWrapper86_copies1866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59740 := (publicBatchWrapper86_copies1866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59741 := (publicBatchWrapper86_copies1866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_964_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row964 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_964_11
  simp only [← c59739, ← c59740, ← c59741] at e_964_11
  have hr := e_964_11
  linear_combination hr

theorem publicBatchWrapper86_f15539 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 964 51) = a (.wire 80 43) * a (.virt 15745) := by
  have c59742 := (publicBatchWrapper86_copies1866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59743 := (publicBatchWrapper86_copies1866 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c59744 := (publicBatchWrapper86_copies1867 a h).1
  have e_964_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row964 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_964_12
  simp only [← c59742, ← c59743, ← c59744] at e_964_12
  have hr := e_964_12
  linear_combination hr

theorem publicBatchWrapper86_f15540 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 964 55) = a (.wire 80 43) * a (.virt 15746) := by
  have c59745 := (publicBatchWrapper86_copies1867 a h).2.1
  have c59746 := (publicBatchWrapper86_copies1867 a h).2.2.1
  have c59747 := (publicBatchWrapper86_copies1867 a h).2.2.2.1
  have e_964_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row964 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_964_13
  simp only [← c59745, ← c59746, ← c59747] at e_964_13
  have hr := e_964_13
  linear_combination hr

theorem publicBatchWrapper86_f15541 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 964 59) = a (.wire 80 43) * a (.virt 15747) := by
  have c59748 := (publicBatchWrapper86_copies1867 a h).2.2.2.2.1
  have c59749 := (publicBatchWrapper86_copies1867 a h).2.2.2.2.2.1
  have c59750 := (publicBatchWrapper86_copies1867 a h).2.2.2.2.2.2.1
  have e_964_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row964 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_964_14
  simp only [← c59748, ← c59749, ← c59750] at e_964_14
  have hr := e_964_14
  linear_combination hr

theorem publicBatchWrapper86_f15542 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 964 63) = a (.wire 80 43) * a (.virt 15748) := by
  have c59751 := (publicBatchWrapper86_copies1867 a h).2.2.2.2.2.2.2.1
  have c59752 := (publicBatchWrapper86_copies1867 a h).2.2.2.2.2.2.2.2.1
  have c59753 := (publicBatchWrapper86_copies1867 a h).2.2.2.2.2.2.2.2.2.1
  have e_964_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row964 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_964_15
  simp only [← c59751, ← c59752, ← c59753] at e_964_15
  have hr := e_964_15
  linear_combination hr

theorem publicBatchWrapper86_f15543 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 964 67) = a (.wire 80 43) * a (.virt 15749) := by
  have c59754 := (publicBatchWrapper86_copies1867 a h).2.2.2.2.2.2.2.2.2.2.1
  have c59755 := (publicBatchWrapper86_copies1867 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c59756 := (publicBatchWrapper86_copies1867 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_964_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row964 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_964_16
  simp only [← c59754, ← c59755, ← c59756] at e_964_16
  have hr := e_964_16
  linear_combination hr

theorem publicBatchWrapper86_f15544 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 964 71) = a (.wire 80 43) * a (.virt 15750) := by
  have c59757 := (publicBatchWrapper86_copies1867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59758 := (publicBatchWrapper86_copies1867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59759 := (publicBatchWrapper86_copies1867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_964_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row964 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_964_17
  simp only [← c59757, ← c59758, ← c59759] at e_964_17
  have hr := e_964_17
  linear_combination hr

theorem publicBatchWrapper86_f15545 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 964 75) = a (.wire 80 43) * a (.virt 15751) := by
  have c59760 := (publicBatchWrapper86_copies1867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59761 := (publicBatchWrapper86_copies1867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59762 := (publicBatchWrapper86_copies1867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_964_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row964 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_964_18
  simp only [← c59760, ← c59761, ← c59762] at e_964_18
  have hr := e_964_18
  linear_combination hr

theorem publicBatchWrapper86_f15546 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 964 79) = a (.wire 80 43) * a (.virt 15752) := by
  have c59763 := (publicBatchWrapper86_copies1867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59764 := (publicBatchWrapper86_copies1867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59765 := (publicBatchWrapper86_copies1867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_964_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row964 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_964_19
  simp only [← c59763, ← c59764, ← c59765] at e_964_19
  have hr := e_964_19
  linear_combination hr

theorem publicBatchWrapper86_f15547 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 965 3) = a (.wire 80 43) * a (.virt 15753) := by
  have c59766 := (publicBatchWrapper86_copies1867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59767 := (publicBatchWrapper86_copies1867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59768 := (publicBatchWrapper86_copies1867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_965_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row965 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_965_0
  simp only [← c59766, ← c59767, ← c59768] at e_965_0
  have hr := e_965_0
  linear_combination hr

theorem publicBatchWrapper86_f15548 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 965 7) = a (.wire 80 43) * a (.virt 15754) := by
  have c59769 := (publicBatchWrapper86_copies1867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59770 := (publicBatchWrapper86_copies1867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59771 := (publicBatchWrapper86_copies1867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_965_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row965 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_965_1
  simp only [← c59769, ← c59770, ← c59771] at e_965_1
  have hr := e_965_1
  linear_combination hr

theorem publicBatchWrapper86_f15549 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 965 11) = a (.wire 80 43) * a (.virt 15755) := by
  have c59772 := (publicBatchWrapper86_copies1867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59773 := (publicBatchWrapper86_copies1867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59774 := (publicBatchWrapper86_copies1867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_965_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row965 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_965_2
  simp only [← c59772, ← c59773, ← c59774] at e_965_2
  have hr := e_965_2
  linear_combination hr

theorem publicBatchWrapper86_f15550 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 965 15) = a (.wire 80 43) * a (.virt 15756) := by
  have c59775 := (publicBatchWrapper86_copies1867 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c59776 := (publicBatchWrapper86_copies1868 a h).1
  have c59777 := (publicBatchWrapper86_copies1868 a h).2.1
  have e_965_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row965 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_965_3
  simp only [← c59775, ← c59776, ← c59777] at e_965_3
  have hr := e_965_3
  linear_combination hr

theorem publicBatchWrapper86_f15551 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 965 19) = a (.wire 80 43) * a (.virt 15757) := by
  have c59778 := (publicBatchWrapper86_copies1868 a h).2.2.1
  have c59779 := (publicBatchWrapper86_copies1868 a h).2.2.2.1
  have c59780 := (publicBatchWrapper86_copies1868 a h).2.2.2.2.1
  have e_965_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row965 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_965_4
  simp only [← c59778, ← c59779, ← c59780] at e_965_4
  have hr := e_965_4
  linear_combination hr

theorem publicBatchWrapper86_f15552 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 965 23) = a (.wire 80 43) * a (.virt 15758) := by
  have c59781 := (publicBatchWrapper86_copies1868 a h).2.2.2.2.2.1
  have c59782 := (publicBatchWrapper86_copies1868 a h).2.2.2.2.2.2.1
  have c59783 := (publicBatchWrapper86_copies1868 a h).2.2.2.2.2.2.2.1
  have e_965_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row965 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_965_5
  simp only [← c59781, ← c59782, ← c59783] at e_965_5
  have hr := e_965_5
  linear_combination hr

theorem publicBatchWrapper86_f15553 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 965 27) = a (.wire 80 43) * a (.virt 15759) := by
  have c59784 := (publicBatchWrapper86_copies1868 a h).2.2.2.2.2.2.2.2.1
  have c59785 := (publicBatchWrapper86_copies1868 a h).2.2.2.2.2.2.2.2.2.1
  have c59786 := (publicBatchWrapper86_copies1868 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_965_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row965 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_965_6
  simp only [← c59784, ← c59785, ← c59786] at e_965_6
  have hr := e_965_6
  linear_combination hr

theorem publicBatchWrapper86_f15554 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 965 31) = a (.wire 80 43) * a (.virt 15760) := by
  have c59787 := (publicBatchWrapper86_copies1868 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c59788 := (publicBatchWrapper86_copies1868 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59789 := (publicBatchWrapper86_copies1868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_965_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row965 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_965_7
  simp only [← c59787, ← c59788, ← c59789] at e_965_7
  have hr := e_965_7
  linear_combination hr

theorem publicBatchWrapper86_f15555 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 965 35) = a (.wire 80 43) * a (.virt 15761) := by
  have c59790 := (publicBatchWrapper86_copies1868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59791 := (publicBatchWrapper86_copies1868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59792 := (publicBatchWrapper86_copies1868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_965_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row965 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_965_8
  simp only [← c59790, ← c59791, ← c59792] at e_965_8
  have hr := e_965_8
  linear_combination hr

theorem publicBatchWrapper86_f15556 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 965 39) = a (.wire 80 43) * a (.virt 15762) := by
  have c59793 := (publicBatchWrapper86_copies1868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59794 := (publicBatchWrapper86_copies1868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59795 := (publicBatchWrapper86_copies1868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_965_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row965 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_965_9
  simp only [← c59793, ← c59794, ← c59795] at e_965_9
  have hr := e_965_9
  linear_combination hr

theorem publicBatchWrapper86_f15557 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 965 43) = a (.wire 80 43) * a (.virt 15763) := by
  have c59796 := (publicBatchWrapper86_copies1868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59797 := (publicBatchWrapper86_copies1868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59798 := (publicBatchWrapper86_copies1868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_965_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row965 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_965_10
  simp only [← c59796, ← c59797, ← c59798] at e_965_10
  have hr := e_965_10
  linear_combination hr

theorem publicBatchWrapper86_f15558 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 965 47) = a (.wire 80 43) * a (.virt 15764) := by
  have c59799 := (publicBatchWrapper86_copies1868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59800 := (publicBatchWrapper86_copies1868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59801 := (publicBatchWrapper86_copies1868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_965_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row965 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_965_11
  simp only [← c59799, ← c59800, ← c59801] at e_965_11
  have hr := e_965_11
  linear_combination hr

theorem publicBatchWrapper86_f15559 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 965 51) = a (.wire 80 43) * a (.virt 15765) := by
  have c59802 := (publicBatchWrapper86_copies1868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59803 := (publicBatchWrapper86_copies1868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59804 := (publicBatchWrapper86_copies1868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_965_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row965 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_965_12
  simp only [← c59802, ← c59803, ← c59804] at e_965_12
  have hr := e_965_12
  linear_combination hr

theorem publicBatchWrapper86_f15560 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 965 55) = a (.wire 80 43) * a (.virt 15766) := by
  have c59805 := (publicBatchWrapper86_copies1868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59806 := (publicBatchWrapper86_copies1868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59807 := (publicBatchWrapper86_copies1868 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_965_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row965 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_965_13
  simp only [← c59805, ← c59806, ← c59807] at e_965_13
  have hr := e_965_13
  linear_combination hr

theorem publicBatchWrapper86_f15561 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 965 59) = a (.wire 80 43) * a (.virt 15767) := by
  have c59808 := (publicBatchWrapper86_copies1869 a h).1
  have c59809 := (publicBatchWrapper86_copies1869 a h).2.1
  have c59810 := (publicBatchWrapper86_copies1869 a h).2.2.1
  have e_965_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row965 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_965_14
  simp only [← c59808, ← c59809, ← c59810] at e_965_14
  have hr := e_965_14
  linear_combination hr

theorem publicBatchWrapper86_f15562 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 965 63) = a (.wire 80 43) * a (.virt 15768) := by
  have c59811 := (publicBatchWrapper86_copies1869 a h).2.2.2.1
  have c59812 := (publicBatchWrapper86_copies1869 a h).2.2.2.2.1
  have c59813 := (publicBatchWrapper86_copies1869 a h).2.2.2.2.2.1
  have e_965_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row965 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_965_15
  simp only [← c59811, ← c59812, ← c59813] at e_965_15
  have hr := e_965_15
  linear_combination hr

theorem publicBatchWrapper86_f15563 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 965 67) = a (.wire 80 43) * a (.virt 15769) := by
  have c59814 := (publicBatchWrapper86_copies1869 a h).2.2.2.2.2.2.1
  have c59815 := (publicBatchWrapper86_copies1869 a h).2.2.2.2.2.2.2.1
  have c59816 := (publicBatchWrapper86_copies1869 a h).2.2.2.2.2.2.2.2.1
  have e_965_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row965 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_965_16
  simp only [← c59814, ← c59815, ← c59816] at e_965_16
  have hr := e_965_16
  linear_combination hr

theorem publicBatchWrapper86_f15564 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 965 71) = a (.wire 80 79) * a (.virt 15810) := by
  have c59817 := (publicBatchWrapper86_copies1869 a h).2.2.2.2.2.2.2.2.2.1
  have c59818 := (publicBatchWrapper86_copies1869 a h).2.2.2.2.2.2.2.2.2.2.1
  have c59819 := (publicBatchWrapper86_copies1869 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_965_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row965 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_965_17
  simp only [← c59817, ← c59818, ← c59819] at e_965_17
  have hr := e_965_17
  linear_combination hr

theorem publicBatchWrapper86_f15565 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 965 75) = a (.wire 80 79) * a (.virt 15811) := by
  have c59820 := (publicBatchWrapper86_copies1869 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59821 := (publicBatchWrapper86_copies1869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59822 := (publicBatchWrapper86_copies1869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_965_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row965 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_965_18
  simp only [← c59820, ← c59821, ← c59822] at e_965_18
  have hr := e_965_18
  linear_combination hr

theorem publicBatchWrapper86_f15566 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 965 79) = a (.wire 80 79) * a (.virt 15812) := by
  have c59823 := (publicBatchWrapper86_copies1869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59824 := (publicBatchWrapper86_copies1869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59825 := (publicBatchWrapper86_copies1869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_965_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row965 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_965_19
  simp only [← c59823, ← c59824, ← c59825] at e_965_19
  have hr := e_965_19
  linear_combination hr

theorem publicBatchWrapper86_f15567 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 966 3) = a (.wire 80 79) * a (.virt 15813) := by
  have c59826 := (publicBatchWrapper86_copies1869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59827 := (publicBatchWrapper86_copies1869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59828 := (publicBatchWrapper86_copies1869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_966_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row966 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_966_0
  simp only [← c59826, ← c59827, ← c59828] at e_966_0
  have hr := e_966_0
  linear_combination hr

theorem publicBatchWrapper86_f15568 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 966 7) = a (.wire 80 79) * a (.virt 15814) := by
  have c59829 := (publicBatchWrapper86_copies1869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59830 := (publicBatchWrapper86_copies1869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59831 := (publicBatchWrapper86_copies1869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_966_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row966 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_966_1
  simp only [← c59829, ← c59830, ← c59831] at e_966_1
  have hr := e_966_1
  linear_combination hr

theorem publicBatchWrapper86_f15569 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 966 11) = a (.wire 80 79) * a (.virt 15815) := by
  have c59832 := (publicBatchWrapper86_copies1869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59833 := (publicBatchWrapper86_copies1869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59834 := (publicBatchWrapper86_copies1869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_966_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row966 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_966_2
  simp only [← c59832, ← c59833, ← c59834] at e_966_2
  have hr := e_966_2
  linear_combination hr

theorem publicBatchWrapper86_f15570 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 966 15) = a (.wire 80 79) * a (.virt 15816) := by
  have c59835 := (publicBatchWrapper86_copies1869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59836 := (publicBatchWrapper86_copies1869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59837 := (publicBatchWrapper86_copies1869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_966_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row966 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_966_3
  simp only [← c59835, ← c59836, ← c59837] at e_966_3
  have hr := e_966_3
  linear_combination hr

theorem publicBatchWrapper86_f15571 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 966 19) = a (.wire 80 79) * a (.virt 15817) := by
  have c59838 := (publicBatchWrapper86_copies1869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59839 := (publicBatchWrapper86_copies1869 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c59840 := (publicBatchWrapper86_copies1870 a h).1
  have e_966_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row966 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_966_4
  simp only [← c59838, ← c59839, ← c59840] at e_966_4
  have hr := e_966_4
  linear_combination hr

theorem publicBatchWrapper86_f15572 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 966 23) = a (.wire 80 79) * a (.virt 15818) := by
  have c59841 := (publicBatchWrapper86_copies1870 a h).2.1
  have c59842 := (publicBatchWrapper86_copies1870 a h).2.2.1
  have c59843 := (publicBatchWrapper86_copies1870 a h).2.2.2.1
  have e_966_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row966 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_966_5
  simp only [← c59841, ← c59842, ← c59843] at e_966_5
  have hr := e_966_5
  linear_combination hr

theorem publicBatchWrapper86_f15573 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 966 27) = a (.wire 80 79) * a (.virt 15819) := by
  have c59844 := (publicBatchWrapper86_copies1870 a h).2.2.2.2.1
  have c59845 := (publicBatchWrapper86_copies1870 a h).2.2.2.2.2.1
  have c59846 := (publicBatchWrapper86_copies1870 a h).2.2.2.2.2.2.1
  have e_966_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row966 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_966_6
  simp only [← c59844, ← c59845, ← c59846] at e_966_6
  have hr := e_966_6
  linear_combination hr

theorem publicBatchWrapper86_f15574 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 966 31) = a (.wire 80 79) * a (.virt 15820) := by
  have c59847 := (publicBatchWrapper86_copies1870 a h).2.2.2.2.2.2.2.1
  have c59848 := (publicBatchWrapper86_copies1870 a h).2.2.2.2.2.2.2.2.1
  have c59849 := (publicBatchWrapper86_copies1870 a h).2.2.2.2.2.2.2.2.2.1
  have e_966_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row966 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_966_7
  simp only [← c59847, ← c59848, ← c59849] at e_966_7
  have hr := e_966_7
  linear_combination hr

theorem publicBatchWrapper86_f15575 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 966 35) = a (.wire 80 79) * a (.virt 15821) := by
  have c59850 := (publicBatchWrapper86_copies1870 a h).2.2.2.2.2.2.2.2.2.2.1
  have c59851 := (publicBatchWrapper86_copies1870 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c59852 := (publicBatchWrapper86_copies1870 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_966_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row966 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_966_8
  simp only [← c59850, ← c59851, ← c59852] at e_966_8
  have hr := e_966_8
  linear_combination hr

theorem publicBatchWrapper86_f15576 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 966 39) = a (.wire 80 79) * a (.virt 15822) := by
  have c59853 := (publicBatchWrapper86_copies1870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59854 := (publicBatchWrapper86_copies1870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59855 := (publicBatchWrapper86_copies1870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_966_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row966 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_966_9
  simp only [← c59853, ← c59854, ← c59855] at e_966_9
  have hr := e_966_9
  linear_combination hr

theorem publicBatchWrapper86_f15577 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 966 43) = a (.wire 80 79) * a (.virt 15823) := by
  have c59856 := (publicBatchWrapper86_copies1870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59857 := (publicBatchWrapper86_copies1870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59858 := (publicBatchWrapper86_copies1870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_966_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row966 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_966_10
  simp only [← c59856, ← c59857, ← c59858] at e_966_10
  have hr := e_966_10
  linear_combination hr

theorem publicBatchWrapper86_f15578 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 966 47) = a (.wire 80 79) * a (.virt 15824) := by
  have c59859 := (publicBatchWrapper86_copies1870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59860 := (publicBatchWrapper86_copies1870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59861 := (publicBatchWrapper86_copies1870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_966_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row966 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_966_11
  simp only [← c59859, ← c59860, ← c59861] at e_966_11
  have hr := e_966_11
  linear_combination hr

theorem publicBatchWrapper86_f15579 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 966 51) = a (.wire 80 79) * a (.virt 15825) := by
  have c59862 := (publicBatchWrapper86_copies1870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59863 := (publicBatchWrapper86_copies1870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59864 := (publicBatchWrapper86_copies1870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_966_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row966 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_966_12
  simp only [← c59862, ← c59863, ← c59864] at e_966_12
  have hr := e_966_12
  linear_combination hr

theorem publicBatchWrapper86_f15580 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 966 55) = a (.wire 80 79) * a (.virt 15826) := by
  have c59865 := (publicBatchWrapper86_copies1870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59866 := (publicBatchWrapper86_copies1870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59867 := (publicBatchWrapper86_copies1870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_966_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row966 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_966_13
  simp only [← c59865, ← c59866, ← c59867] at e_966_13
  have hr := e_966_13
  linear_combination hr

theorem publicBatchWrapper86_f15581 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 966 59) = a (.wire 80 79) * a (.virt 15827) := by
  have c59868 := (publicBatchWrapper86_copies1870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59869 := (publicBatchWrapper86_copies1870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59870 := (publicBatchWrapper86_copies1870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_966_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row966 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_966_14
  simp only [← c59868, ← c59869, ← c59870] at e_966_14
  have hr := e_966_14
  linear_combination hr

theorem publicBatchWrapper86_f15582 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 966 63) = a (.wire 80 79) * a (.virt 15828) := by
  have c59871 := (publicBatchWrapper86_copies1870 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c59872 := (publicBatchWrapper86_copies1871 a h).1
  have c59873 := (publicBatchWrapper86_copies1871 a h).2.1
  have e_966_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row966 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_966_15
  simp only [← c59871, ← c59872, ← c59873] at e_966_15
  have hr := e_966_15
  linear_combination hr

theorem publicBatchWrapper86_f15583 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 966 67) = a (.wire 80 79) * a (.virt 15829) := by
  have c59874 := (publicBatchWrapper86_copies1871 a h).2.2.1
  have c59875 := (publicBatchWrapper86_copies1871 a h).2.2.2.1
  have c59876 := (publicBatchWrapper86_copies1871 a h).2.2.2.2.1
  have e_966_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row966 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_966_16
  simp only [← c59874, ← c59875, ← c59876] at e_966_16
  have hr := e_966_16
  linear_combination hr

theorem publicBatchWrapper86_f15584 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 966 71) = a (.wire 80 79) * a (.virt 15830) := by
  have c59877 := (publicBatchWrapper86_copies1871 a h).2.2.2.2.2.1
  have c59878 := (publicBatchWrapper86_copies1871 a h).2.2.2.2.2.2.1
  have c59879 := (publicBatchWrapper86_copies1871 a h).2.2.2.2.2.2.2.1
  have e_966_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row966 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_966_17
  simp only [← c59877, ← c59878, ← c59879] at e_966_17
  have hr := e_966_17
  linear_combination hr

theorem publicBatchWrapper86_f15585 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 966 75) = a (.wire 80 79) * a (.virt 15831) := by
  have c59880 := (publicBatchWrapper86_copies1871 a h).2.2.2.2.2.2.2.2.1
  have c59881 := (publicBatchWrapper86_copies1871 a h).2.2.2.2.2.2.2.2.2.1
  have c59882 := (publicBatchWrapper86_copies1871 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_966_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row966 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_966_18
  simp only [← c59880, ← c59881, ← c59882] at e_966_18
  have hr := e_966_18
  linear_combination hr

theorem publicBatchWrapper86_f15586 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 966 79) = a (.wire 80 79) * a (.virt 15832) := by
  have c59883 := (publicBatchWrapper86_copies1871 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c59884 := (publicBatchWrapper86_copies1871 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59885 := (publicBatchWrapper86_copies1871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_966_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row966 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_966_19
  simp only [← c59883, ← c59884, ← c59885] at e_966_19
  have hr := e_966_19
  linear_combination hr

theorem publicBatchWrapper86_f15587 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 967 3) = a (.wire 80 79) * a (.virt 15833) := by
  have c59886 := (publicBatchWrapper86_copies1871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59887 := (publicBatchWrapper86_copies1871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59888 := (publicBatchWrapper86_copies1871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_967_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row967 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_967_0
  simp only [← c59886, ← c59887, ← c59888] at e_967_0
  have hr := e_967_0
  linear_combination hr

theorem publicBatchWrapper86_f15588 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 967 7) = a (.wire 80 79) * a (.virt 15834) := by
  have c59889 := (publicBatchWrapper86_copies1871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59890 := (publicBatchWrapper86_copies1871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59891 := (publicBatchWrapper86_copies1871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_967_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row967 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_967_1
  simp only [← c59889, ← c59890, ← c59891] at e_967_1
  have hr := e_967_1
  linear_combination hr

theorem publicBatchWrapper86_f15589 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 967 11) = a (.wire 80 79) * a (.virt 15835) := by
  have c59892 := (publicBatchWrapper86_copies1871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59893 := (publicBatchWrapper86_copies1871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59894 := (publicBatchWrapper86_copies1871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_967_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row967 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_967_2
  simp only [← c59892, ← c59893, ← c59894] at e_967_2
  have hr := e_967_2
  linear_combination hr

theorem publicBatchWrapper86_f15590 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 967 15) = a (.wire 80 79) * a (.virt 15836) := by
  have c59895 := (publicBatchWrapper86_copies1871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59896 := (publicBatchWrapper86_copies1871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59897 := (publicBatchWrapper86_copies1871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_967_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row967 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_967_3
  simp only [← c59895, ← c59896, ← c59897] at e_967_3
  have hr := e_967_3
  linear_combination hr

theorem publicBatchWrapper86_f15591 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 967 19) = a (.wire 80 79) * a (.virt 15837) := by
  have c59898 := (publicBatchWrapper86_copies1871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59899 := (publicBatchWrapper86_copies1871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59900 := (publicBatchWrapper86_copies1871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_967_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row967 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_967_4
  simp only [← c59898, ← c59899, ← c59900] at e_967_4
  have hr := e_967_4
  linear_combination hr

theorem publicBatchWrapper86_f15592 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 967 23) = a (.wire 80 79) * a (.virt 15838) := by
  have c59901 := (publicBatchWrapper86_copies1871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59902 := (publicBatchWrapper86_copies1871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59903 := (publicBatchWrapper86_copies1871 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_967_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row967 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_967_5
  simp only [← c59901, ← c59902, ← c59903] at e_967_5
  have hr := e_967_5
  linear_combination hr

theorem publicBatchWrapper86_f15593 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 967 27) = a (.wire 80 79) * a (.virt 15839) := by
  have c59904 := (publicBatchWrapper86_copies1872 a h).1
  have c59905 := (publicBatchWrapper86_copies1872 a h).2.1
  have c59906 := (publicBatchWrapper86_copies1872 a h).2.2.1
  have e_967_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row967 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_967_6
  simp only [← c59904, ← c59905, ← c59906] at e_967_6
  have hr := e_967_6
  linear_combination hr

theorem publicBatchWrapper86_f15594 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 967 31) = a (.wire 80 79) * a (.virt 15840) := by
  have c59907 := (publicBatchWrapper86_copies1872 a h).2.2.2.1
  have c59908 := (publicBatchWrapper86_copies1872 a h).2.2.2.2.1
  have c59909 := (publicBatchWrapper86_copies1872 a h).2.2.2.2.2.1
  have e_967_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row967 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_967_7
  simp only [← c59907, ← c59908, ← c59909] at e_967_7
  have hr := e_967_7
  linear_combination hr

theorem publicBatchWrapper86_f15595 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 967 35) = a (.wire 80 79) * a (.virt 15841) := by
  have c59910 := (publicBatchWrapper86_copies1872 a h).2.2.2.2.2.2.1
  have c59911 := (publicBatchWrapper86_copies1872 a h).2.2.2.2.2.2.2.1
  have c59912 := (publicBatchWrapper86_copies1872 a h).2.2.2.2.2.2.2.2.1
  have e_967_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row967 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_967_8
  simp only [← c59910, ← c59911, ← c59912] at e_967_8
  have hr := e_967_8
  linear_combination hr

theorem publicBatchWrapper86_f15596 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 967 39) = a (.wire 80 79) * a (.virt 15842) := by
  have c59913 := (publicBatchWrapper86_copies1872 a h).2.2.2.2.2.2.2.2.2.1
  have c59914 := (publicBatchWrapper86_copies1872 a h).2.2.2.2.2.2.2.2.2.2.1
  have c59915 := (publicBatchWrapper86_copies1872 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_967_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row967 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_967_9
  simp only [← c59913, ← c59914, ← c59915] at e_967_9
  have hr := e_967_9
  linear_combination hr

theorem publicBatchWrapper86_f15597 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 967 43) = a (.wire 80 79) * a (.virt 15843) := by
  have c59916 := (publicBatchWrapper86_copies1872 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59917 := (publicBatchWrapper86_copies1872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59918 := (publicBatchWrapper86_copies1872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_967_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row967 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_967_10
  simp only [← c59916, ← c59917, ← c59918] at e_967_10
  have hr := e_967_10
  linear_combination hr

theorem publicBatchWrapper86_f15598 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 967 47) = a (.wire 80 79) * a (.virt 15844) := by
  have c59919 := (publicBatchWrapper86_copies1872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59920 := (publicBatchWrapper86_copies1872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59921 := (publicBatchWrapper86_copies1872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_967_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row967 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_967_11
  simp only [← c59919, ← c59920, ← c59921] at e_967_11
  have hr := e_967_11
  linear_combination hr

theorem publicBatchWrapper86_f15599 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 967 51) = a (.wire 80 79) * a (.virt 15845) := by
  have c59922 := (publicBatchWrapper86_copies1872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59923 := (publicBatchWrapper86_copies1872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59924 := (publicBatchWrapper86_copies1872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_967_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row967 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_967_12
  simp only [← c59922, ← c59923, ← c59924] at e_967_12
  have hr := e_967_12
  linear_combination hr

theorem publicBatchWrapper86_f15600 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 967 55) = a (.wire 80 79) * a (.virt 15846) := by
  have c59925 := (publicBatchWrapper86_copies1872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59926 := (publicBatchWrapper86_copies1872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59927 := (publicBatchWrapper86_copies1872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_967_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row967 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_967_13
  simp only [← c59925, ← c59926, ← c59927] at e_967_13
  have hr := e_967_13
  linear_combination hr

theorem publicBatchWrapper86_f15601 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 967 59) = a (.wire 80 79) * a (.virt 15847) := by
  have c59928 := (publicBatchWrapper86_copies1872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59929 := (publicBatchWrapper86_copies1872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59930 := (publicBatchWrapper86_copies1872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_967_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row967 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_967_14
  simp only [← c59928, ← c59929, ← c59930] at e_967_14
  have hr := e_967_14
  linear_combination hr

theorem publicBatchWrapper86_f15602 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 967 63) = a (.wire 80 79) * a (.virt 15848) := by
  have c59931 := (publicBatchWrapper86_copies1872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59932 := (publicBatchWrapper86_copies1872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59933 := (publicBatchWrapper86_copies1872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_967_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row967 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_967_15
  simp only [← c59931, ← c59932, ← c59933] at e_967_15
  have hr := e_967_15
  linear_combination hr

theorem publicBatchWrapper86_f15603 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 967 67) = a (.wire 80 79) * a (.virt 15849) := by
  have c59934 := (publicBatchWrapper86_copies1872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59935 := (publicBatchWrapper86_copies1872 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c59936 := (publicBatchWrapper86_copies1873 a h).1
  have e_967_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row967 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_967_16
  simp only [← c59934, ← c59935, ← c59936] at e_967_16
  have hr := e_967_16
  linear_combination hr

theorem publicBatchWrapper86_f15604 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 967 71) = a (.wire 80 79) * a (.virt 15850) := by
  have c59937 := (publicBatchWrapper86_copies1873 a h).2.1
  have c59938 := (publicBatchWrapper86_copies1873 a h).2.2.1
  have c59939 := (publicBatchWrapper86_copies1873 a h).2.2.2.1
  have e_967_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row967 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_967_17
  simp only [← c59937, ← c59938, ← c59939] at e_967_17
  have hr := e_967_17
  linear_combination hr

theorem publicBatchWrapper86_f15605 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 967 75) = a (.wire 80 79) * a (.virt 15851) := by
  have c59940 := (publicBatchWrapper86_copies1873 a h).2.2.2.2.1
  have c59941 := (publicBatchWrapper86_copies1873 a h).2.2.2.2.2.1
  have c59942 := (publicBatchWrapper86_copies1873 a h).2.2.2.2.2.2.1
  have e_967_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row967 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_967_18
  simp only [← c59940, ← c59941, ← c59942] at e_967_18
  have hr := e_967_18
  linear_combination hr

theorem publicBatchWrapper86_f15606 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 967 79) = a (.wire 80 79) * a (.virt 15852) := by
  have c59943 := (publicBatchWrapper86_copies1873 a h).2.2.2.2.2.2.2.1
  have c59944 := (publicBatchWrapper86_copies1873 a h).2.2.2.2.2.2.2.2.1
  have c59945 := (publicBatchWrapper86_copies1873 a h).2.2.2.2.2.2.2.2.2.1
  have e_967_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row967 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_967_19
  simp only [← c59943, ← c59944, ← c59945] at e_967_19
  have hr := e_967_19
  linear_combination hr

theorem publicBatchWrapper86_f15607 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 968 3) = a (.wire 80 79) * a (.virt 15853) := by
  have c59946 := (publicBatchWrapper86_copies1873 a h).2.2.2.2.2.2.2.2.2.2.1
  have c59947 := (publicBatchWrapper86_copies1873 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c59948 := (publicBatchWrapper86_copies1873 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_968_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row968 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_968_0
  simp only [← c59946, ← c59947, ← c59948] at e_968_0
  have hr := e_968_0
  linear_combination hr

theorem publicBatchWrapper86_f15608 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 968 7) = a (.wire 80 79) * a (.virt 15854) := by
  have c59949 := (publicBatchWrapper86_copies1873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59950 := (publicBatchWrapper86_copies1873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59951 := (publicBatchWrapper86_copies1873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_968_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row968 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_968_1
  simp only [← c59949, ← c59950, ← c59951] at e_968_1
  have hr := e_968_1
  linear_combination hr

theorem publicBatchWrapper86_f15609 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 968 11) = a (.wire 80 79) * a (.virt 15855) := by
  have c59952 := (publicBatchWrapper86_copies1873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59953 := (publicBatchWrapper86_copies1873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59954 := (publicBatchWrapper86_copies1873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_968_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row968 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_968_2
  simp only [← c59952, ← c59953, ← c59954] at e_968_2
  have hr := e_968_2
  linear_combination hr

theorem publicBatchWrapper86_f15610 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 968 15) = a (.wire 80 79) * a (.virt 15856) := by
  have c59955 := (publicBatchWrapper86_copies1873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59956 := (publicBatchWrapper86_copies1873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59957 := (publicBatchWrapper86_copies1873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_968_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row968 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_968_3
  simp only [← c59955, ← c59956, ← c59957] at e_968_3
  have hr := e_968_3
  linear_combination hr

theorem publicBatchWrapper86_f15611 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 968 19) = a (.wire 80 79) * a (.virt 15857) := by
  have c59958 := (publicBatchWrapper86_copies1873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59959 := (publicBatchWrapper86_copies1873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59960 := (publicBatchWrapper86_copies1873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_968_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row968 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_968_4
  simp only [← c59958, ← c59959, ← c59960] at e_968_4
  have hr := e_968_4
  linear_combination hr

theorem publicBatchWrapper86_f15612 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 968 23) = a (.wire 80 79) * a (.virt 15858) := by
  have c59961 := (publicBatchWrapper86_copies1873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59962 := (publicBatchWrapper86_copies1873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59963 := (publicBatchWrapper86_copies1873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_968_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row968 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_968_5
  simp only [← c59961, ← c59962, ← c59963] at e_968_5
  have hr := e_968_5
  linear_combination hr

theorem publicBatchWrapper86_f15613 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 968 27) = a (.wire 80 79) * a (.virt 15859) := by
  have c59964 := (publicBatchWrapper86_copies1873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59965 := (publicBatchWrapper86_copies1873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59966 := (publicBatchWrapper86_copies1873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_968_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row968 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_968_6
  simp only [← c59964, ← c59965, ← c59966] at e_968_6
  have hr := e_968_6
  linear_combination hr

theorem publicBatchWrapper86_f15614 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 968 31) = a (.wire 80 79) * a (.virt 15860) := by
  have c59967 := (publicBatchWrapper86_copies1873 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c59968 := (publicBatchWrapper86_copies1874 a h).1
  have c59969 := (publicBatchWrapper86_copies1874 a h).2.1
  have e_968_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row968 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_968_7
  simp only [← c59967, ← c59968, ← c59969] at e_968_7
  have hr := e_968_7
  linear_combination hr

theorem publicBatchWrapper86_f15615 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 968 35) = a (.wire 80 79) * a (.virt 15861) := by
  have c59970 := (publicBatchWrapper86_copies1874 a h).2.2.1
  have c59971 := (publicBatchWrapper86_copies1874 a h).2.2.2.1
  have c59972 := (publicBatchWrapper86_copies1874 a h).2.2.2.2.1
  have e_968_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row968 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_968_8
  simp only [← c59970, ← c59971, ← c59972] at e_968_8
  have hr := e_968_8
  linear_combination hr

theorem publicBatchWrapper86_f15616 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 968 39) = a (.wire 80 79) * a (.virt 15862) := by
  have c59973 := (publicBatchWrapper86_copies1874 a h).2.2.2.2.2.1
  have c59974 := (publicBatchWrapper86_copies1874 a h).2.2.2.2.2.2.1
  have c59975 := (publicBatchWrapper86_copies1874 a h).2.2.2.2.2.2.2.1
  have e_968_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row968 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_968_9
  simp only [← c59973, ← c59974, ← c59975] at e_968_9
  have hr := e_968_9
  linear_combination hr

theorem publicBatchWrapper86_f15617 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 968 43) = a (.wire 80 79) * a (.virt 15863) := by
  have c59976 := (publicBatchWrapper86_copies1874 a h).2.2.2.2.2.2.2.2.1
  have c59977 := (publicBatchWrapper86_copies1874 a h).2.2.2.2.2.2.2.2.2.1
  have c59978 := (publicBatchWrapper86_copies1874 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_968_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row968 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_968_10
  simp only [← c59976, ← c59977, ← c59978] at e_968_10
  have hr := e_968_10
  linear_combination hr

theorem publicBatchWrapper86_f15618 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 968 47) = a (.wire 80 79) * a (.virt 15864) := by
  have c59979 := (publicBatchWrapper86_copies1874 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c59980 := (publicBatchWrapper86_copies1874 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59981 := (publicBatchWrapper86_copies1874 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_968_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row968 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_968_11
  simp only [← c59979, ← c59980, ← c59981] at e_968_11
  have hr := e_968_11
  linear_combination hr

theorem publicBatchWrapper86_f15619 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 968 51) = a (.wire 80 79) * a (.virt 15865) := by
  have c59982 := (publicBatchWrapper86_copies1874 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59983 := (publicBatchWrapper86_copies1874 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59984 := (publicBatchWrapper86_copies1874 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_968_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row968 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_968_12
  simp only [← c59982, ← c59983, ← c59984] at e_968_12
  have hr := e_968_12
  linear_combination hr

theorem publicBatchWrapper86_f15620 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 968 55) = a (.wire 80 79) * a (.virt 15866) := by
  have c59985 := (publicBatchWrapper86_copies1874 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59986 := (publicBatchWrapper86_copies1874 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59987 := (publicBatchWrapper86_copies1874 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_968_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row968 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_968_13
  simp only [← c59985, ← c59986, ← c59987] at e_968_13
  have hr := e_968_13
  linear_combination hr

theorem publicBatchWrapper86_f15621 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 968 59) = a (.wire 80 79) * a (.virt 15867) := by
  have c59988 := (publicBatchWrapper86_copies1874 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59989 := (publicBatchWrapper86_copies1874 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59990 := (publicBatchWrapper86_copies1874 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_968_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row968 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_968_14
  simp only [← c59988, ← c59989, ← c59990] at e_968_14
  have hr := e_968_14
  linear_combination hr

theorem publicBatchWrapper86_f15622 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 968 63) = a (.wire 80 79) * a (.virt 15868) := by
  have c59991 := (publicBatchWrapper86_copies1874 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59992 := (publicBatchWrapper86_copies1874 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59993 := (publicBatchWrapper86_copies1874 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_968_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row968 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_968_15
  simp only [← c59991, ← c59992, ← c59993] at e_968_15
  have hr := e_968_15
  linear_combination hr

theorem publicBatchWrapper86_f15623 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 968 67) = a (.wire 80 79) * a (.virt 15869) := by
  have c59994 := (publicBatchWrapper86_copies1874 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59995 := (publicBatchWrapper86_copies1874 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59996 := (publicBatchWrapper86_copies1874 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_968_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row968 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_968_16
  simp only [← c59994, ← c59995, ← c59996] at e_968_16
  have hr := e_968_16
  linear_combination hr

theorem publicBatchWrapper86_f15624 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 968 71) = a (.wire 80 79) * a (.virt 15870) := by
  have c59997 := (publicBatchWrapper86_copies1874 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59998 := (publicBatchWrapper86_copies1874 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c59999 := (publicBatchWrapper86_copies1874 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_968_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row968 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_968_17
  simp only [← c59997, ← c59998, ← c59999] at e_968_17
  have hr := e_968_17
  linear_combination hr

theorem publicBatchWrapper86_f15625 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 968 75) = a (.wire 80 79) * a (.virt 15871) := by
  have c60000 := (publicBatchWrapper86_copies1875 a h).1
  have c60001 := (publicBatchWrapper86_copies1875 a h).2.1
  have c60002 := (publicBatchWrapper86_copies1875 a h).2.2.1
  have e_968_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row968 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_968_18
  simp only [← c60000, ← c60001, ← c60002] at e_968_18
  have hr := e_968_18
  linear_combination hr

theorem publicBatchWrapper86_f15626 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 968 79) = a (.wire 80 79) * a (.virt 15872) := by
  have c60003 := (publicBatchWrapper86_copies1875 a h).2.2.2.1
  have c60004 := (publicBatchWrapper86_copies1875 a h).2.2.2.2.1
  have c60005 := (publicBatchWrapper86_copies1875 a h).2.2.2.2.2.1
  have e_968_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row968 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_968_19
  simp only [← c60003, ← c60004, ← c60005] at e_968_19
  have hr := e_968_19
  linear_combination hr

theorem publicBatchWrapper86_f15627 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 969 3) = a (.wire 80 79) * a (.virt 15873) := by
  have c60006 := (publicBatchWrapper86_copies1875 a h).2.2.2.2.2.2.1
  have c60007 := (publicBatchWrapper86_copies1875 a h).2.2.2.2.2.2.2.1
  have c60008 := (publicBatchWrapper86_copies1875 a h).2.2.2.2.2.2.2.2.1
  have e_969_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row969 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_969_0
  simp only [← c60006, ← c60007, ← c60008] at e_969_0
  have hr := e_969_0
  linear_combination hr

theorem publicBatchWrapper86_f15628 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 969 7) = a (.wire 80 79) * a (.virt 15874) := by
  have c60009 := (publicBatchWrapper86_copies1875 a h).2.2.2.2.2.2.2.2.2.1
  have c60010 := (publicBatchWrapper86_copies1875 a h).2.2.2.2.2.2.2.2.2.2.1
  have c60011 := (publicBatchWrapper86_copies1875 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_969_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row969 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_969_1
  simp only [← c60009, ← c60010, ← c60011] at e_969_1
  have hr := e_969_1
  linear_combination hr

theorem publicBatchWrapper86_f15629 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 969 11) = a (.wire 80 79) * a (.virt 15875) := by
  have c60012 := (publicBatchWrapper86_copies1875 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60013 := (publicBatchWrapper86_copies1875 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60014 := (publicBatchWrapper86_copies1875 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_969_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row969 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_969_2
  simp only [← c60012, ← c60013, ← c60014] at e_969_2
  have hr := e_969_2
  linear_combination hr

theorem publicBatchWrapper86_f15630 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 969 15) = a (.wire 80 79) * a (.virt 15876) := by
  have c60015 := (publicBatchWrapper86_copies1875 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60016 := (publicBatchWrapper86_copies1875 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60017 := (publicBatchWrapper86_copies1875 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_969_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row969 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_969_3
  simp only [← c60015, ← c60016, ← c60017] at e_969_3
  have hr := e_969_3
  linear_combination hr

theorem publicBatchWrapper86_f15631 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 969 19) = a (.wire 80 79) * a (.virt 15877) := by
  have c60018 := (publicBatchWrapper86_copies1875 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60019 := (publicBatchWrapper86_copies1875 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60020 := (publicBatchWrapper86_copies1875 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_969_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row969 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_969_4
  simp only [← c60018, ← c60019, ← c60020] at e_969_4
  have hr := e_969_4
  linear_combination hr

theorem publicBatchWrapper86_f15632 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 969 23) = a (.wire 80 79) * a (.virt 15878) := by
  have c60021 := (publicBatchWrapper86_copies1875 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60022 := (publicBatchWrapper86_copies1875 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60023 := (publicBatchWrapper86_copies1875 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_969_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row969 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_969_5
  simp only [← c60021, ← c60022, ← c60023] at e_969_5
  have hr := e_969_5
  linear_combination hr

theorem publicBatchWrapper86_f15633 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 969 27) = a (.wire 80 79) * a (.virt 15879) := by
  have c60024 := (publicBatchWrapper86_copies1875 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60025 := (publicBatchWrapper86_copies1875 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60026 := (publicBatchWrapper86_copies1875 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_969_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row969 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_969_6
  simp only [← c60024, ← c60025, ← c60026] at e_969_6
  have hr := e_969_6
  linear_combination hr

theorem publicBatchWrapper86_f15634 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 969 31) = a (.wire 80 79) * a (.virt 15880) := by
  have c60027 := (publicBatchWrapper86_copies1875 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60028 := (publicBatchWrapper86_copies1875 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60029 := (publicBatchWrapper86_copies1875 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_969_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row969 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_969_7
  simp only [← c60027, ← c60028, ← c60029] at e_969_7
  have hr := e_969_7
  linear_combination hr

theorem publicBatchWrapper86_f15635 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 969 35) = a (.wire 80 79) * a (.virt 15881) := by
  have c60030 := (publicBatchWrapper86_copies1875 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60031 := (publicBatchWrapper86_copies1875 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c60032 := (publicBatchWrapper86_copies1876 a h).1
  have e_969_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row969 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_969_8
  simp only [← c60030, ← c60031, ← c60032] at e_969_8
  have hr := e_969_8
  linear_combination hr

theorem publicBatchWrapper86_f15636 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 969 39) = a (.wire 80 79) * a (.virt 15882) := by
  have c60033 := (publicBatchWrapper86_copies1876 a h).2.1
  have c60034 := (publicBatchWrapper86_copies1876 a h).2.2.1
  have c60035 := (publicBatchWrapper86_copies1876 a h).2.2.2.1
  have e_969_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row969 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_969_9
  simp only [← c60033, ← c60034, ← c60035] at e_969_9
  have hr := e_969_9
  linear_combination hr

theorem publicBatchWrapper86_f15637 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 969 43) = a (.wire 80 79) * a (.virt 15883) := by
  have c60036 := (publicBatchWrapper86_copies1876 a h).2.2.2.2.1
  have c60037 := (publicBatchWrapper86_copies1876 a h).2.2.2.2.2.1
  have c60038 := (publicBatchWrapper86_copies1876 a h).2.2.2.2.2.2.1
  have e_969_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row969 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_969_10
  simp only [← c60036, ← c60037, ← c60038] at e_969_10
  have hr := e_969_10
  linear_combination hr

theorem publicBatchWrapper86_f15638 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 969 47) = a (.wire 80 79) * a (.virt 15884) := by
  have c60039 := (publicBatchWrapper86_copies1876 a h).2.2.2.2.2.2.2.1
  have c60040 := (publicBatchWrapper86_copies1876 a h).2.2.2.2.2.2.2.2.1
  have c60041 := (publicBatchWrapper86_copies1876 a h).2.2.2.2.2.2.2.2.2.1
  have e_969_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row969 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_969_11
  simp only [← c60039, ← c60040, ← c60041] at e_969_11
  have hr := e_969_11
  linear_combination hr

theorem publicBatchWrapper86_f15639 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 969 51) = a (.wire 80 79) * a (.virt 15885) := by
  have c60042 := (publicBatchWrapper86_copies1876 a h).2.2.2.2.2.2.2.2.2.2.1
  have c60043 := (publicBatchWrapper86_copies1876 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c60044 := (publicBatchWrapper86_copies1876 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_969_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row969 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_969_12
  simp only [← c60042, ← c60043, ← c60044] at e_969_12
  have hr := e_969_12
  linear_combination hr

theorem publicBatchWrapper86_f15640 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 969 55) = a (.wire 80 79) * a (.virt 15886) := by
  have c60045 := (publicBatchWrapper86_copies1876 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60046 := (publicBatchWrapper86_copies1876 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60047 := (publicBatchWrapper86_copies1876 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_969_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row969 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_969_13
  simp only [← c60045, ← c60046, ← c60047] at e_969_13
  have hr := e_969_13
  linear_combination hr

theorem publicBatchWrapper86_f15641 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 969 59) = a (.wire 80 79) * a (.virt 15887) := by
  have c60048 := (publicBatchWrapper86_copies1876 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60049 := (publicBatchWrapper86_copies1876 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60050 := (publicBatchWrapper86_copies1876 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_969_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row969 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_969_14
  simp only [← c60048, ← c60049, ← c60050] at e_969_14
  have hr := e_969_14
  linear_combination hr

theorem publicBatchWrapper86_f15642 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 969 63) = a (.wire 80 79) * a (.virt 15888) := by
  have c60051 := (publicBatchWrapper86_copies1876 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60052 := (publicBatchWrapper86_copies1876 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60053 := (publicBatchWrapper86_copies1876 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_969_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row969 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_969_15
  simp only [← c60051, ← c60052, ← c60053] at e_969_15
  have hr := e_969_15
  linear_combination hr

theorem publicBatchWrapper86_f15643 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 969 67) = a (.wire 80 79) * a (.virt 15889) := by
  have c60054 := (publicBatchWrapper86_copies1876 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60055 := (publicBatchWrapper86_copies1876 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60056 := (publicBatchWrapper86_copies1876 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_969_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row969 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_969_16
  simp only [← c60054, ← c60055, ← c60056] at e_969_16
  have hr := e_969_16
  linear_combination hr

theorem publicBatchWrapper86_f15644 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 969 71) = a (.wire 80 79) * a (.virt 15890) := by
  have c60057 := (publicBatchWrapper86_copies1876 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60058 := (publicBatchWrapper86_copies1876 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60059 := (publicBatchWrapper86_copies1876 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_969_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row969 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_969_17
  simp only [← c60057, ← c60058, ← c60059] at e_969_17
  have hr := e_969_17
  linear_combination hr

theorem publicBatchWrapper86_f15645 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 969 75) = a (.wire 80 79) * a (.virt 15891) := by
  have c60060 := (publicBatchWrapper86_copies1876 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60061 := (publicBatchWrapper86_copies1876 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60062 := (publicBatchWrapper86_copies1876 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_969_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row969 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_969_18
  simp only [← c60060, ← c60061, ← c60062] at e_969_18
  have hr := e_969_18
  linear_combination hr

theorem publicBatchWrapper86_f15646 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 969 79) = a (.wire 80 79) * a (.virt 15892) := by
  have c60063 := (publicBatchWrapper86_copies1876 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c60064 := (publicBatchWrapper86_copies1877 a h).1
  have c60065 := (publicBatchWrapper86_copies1877 a h).2.1
  have e_969_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row969 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_969_19
  simp only [← c60063, ← c60064, ← c60065] at e_969_19
  have hr := e_969_19
  linear_combination hr

theorem publicBatchWrapper86_f15647 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 970 3) = a (.wire 80 79) * a (.virt 15893) := by
  have c60066 := (publicBatchWrapper86_copies1877 a h).2.2.1
  have c60067 := (publicBatchWrapper86_copies1877 a h).2.2.2.1
  have c60068 := (publicBatchWrapper86_copies1877 a h).2.2.2.2.1
  have e_970_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row970 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_970_0
  simp only [← c60066, ← c60067, ← c60068] at e_970_0
  have hr := e_970_0
  linear_combination hr

theorem publicBatchWrapper86_f15648 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 970 7) = a (.wire 80 79) * a (.virt 15894) := by
  have c60069 := (publicBatchWrapper86_copies1877 a h).2.2.2.2.2.1
  have c60070 := (publicBatchWrapper86_copies1877 a h).2.2.2.2.2.2.1
  have c60071 := (publicBatchWrapper86_copies1877 a h).2.2.2.2.2.2.2.1
  have e_970_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row970 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_970_1
  simp only [← c60069, ← c60070, ← c60071] at e_970_1
  have hr := e_970_1
  linear_combination hr

theorem publicBatchWrapper86_f15649 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 970 11) = a (.wire 80 79) * a (.virt 15895) := by
  have c60072 := (publicBatchWrapper86_copies1877 a h).2.2.2.2.2.2.2.2.1
  have c60073 := (publicBatchWrapper86_copies1877 a h).2.2.2.2.2.2.2.2.2.1
  have c60074 := (publicBatchWrapper86_copies1877 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_970_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row970 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_970_2
  simp only [← c60072, ← c60073, ← c60074] at e_970_2
  have hr := e_970_2
  linear_combination hr

theorem publicBatchWrapper86_f15650 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 970 15) = a (.wire 80 79) * a (.virt 15896) := by
  have c60075 := (publicBatchWrapper86_copies1877 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c60076 := (publicBatchWrapper86_copies1877 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60077 := (publicBatchWrapper86_copies1877 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_970_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row970 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_970_3
  simp only [← c60075, ← c60076, ← c60077] at e_970_3
  have hr := e_970_3
  linear_combination hr

theorem publicBatchWrapper86_f15651 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 970 19) = a (.wire 80 79) * a (.virt 15897) := by
  have c60078 := (publicBatchWrapper86_copies1877 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60079 := (publicBatchWrapper86_copies1877 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60080 := (publicBatchWrapper86_copies1877 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_970_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row970 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_970_4
  simp only [← c60078, ← c60079, ← c60080] at e_970_4
  have hr := e_970_4
  linear_combination hr

theorem publicBatchWrapper86_f15652 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 970 23) = a (.wire 80 79) * a (.virt 15898) := by
  have c60081 := (publicBatchWrapper86_copies1877 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60082 := (publicBatchWrapper86_copies1877 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60083 := (publicBatchWrapper86_copies1877 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_970_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row970 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_970_5
  simp only [← c60081, ← c60082, ← c60083] at e_970_5
  have hr := e_970_5
  linear_combination hr

theorem publicBatchWrapper86_f15653 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 970 27) = a (.wire 80 79) * a (.virt 15899) := by
  have c60084 := (publicBatchWrapper86_copies1877 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60085 := (publicBatchWrapper86_copies1877 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60086 := (publicBatchWrapper86_copies1877 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_970_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row970 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_970_6
  simp only [← c60084, ← c60085, ← c60086] at e_970_6
  have hr := e_970_6
  linear_combination hr

theorem publicBatchWrapper86_f15654 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 970 31) = a (.wire 80 79) * a (.virt 15900) := by
  have c60087 := (publicBatchWrapper86_copies1877 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60088 := (publicBatchWrapper86_copies1877 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60089 := (publicBatchWrapper86_copies1877 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_970_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row970 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_970_7
  simp only [← c60087, ← c60088, ← c60089] at e_970_7
  have hr := e_970_7
  linear_combination hr

theorem publicBatchWrapper86_f15655 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 970 35) = a (.wire 80 79) * a (.virt 15901) := by
  have c60090 := (publicBatchWrapper86_copies1877 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60091 := (publicBatchWrapper86_copies1877 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60092 := (publicBatchWrapper86_copies1877 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_970_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row970 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_970_8
  simp only [← c60090, ← c60091, ← c60092] at e_970_8
  have hr := e_970_8
  linear_combination hr

theorem publicBatchWrapper86_f15656 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 970 39) = a (.wire 80 79) * a (.virt 15902) := by
  have c60093 := (publicBatchWrapper86_copies1877 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60094 := (publicBatchWrapper86_copies1877 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60095 := (publicBatchWrapper86_copies1877 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_970_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row970 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_970_9
  simp only [← c60093, ← c60094, ← c60095] at e_970_9
  have hr := e_970_9
  linear_combination hr

theorem publicBatchWrapper86_f15657 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 970 43) = a (.wire 80 79) * a (.virt 15903) := by
  have c60096 := (publicBatchWrapper86_copies1878 a h).1
  have c60097 := (publicBatchWrapper86_copies1878 a h).2.1
  have c60098 := (publicBatchWrapper86_copies1878 a h).2.2.1
  have e_970_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row970 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_970_10
  simp only [← c60096, ← c60097, ← c60098] at e_970_10
  have hr := e_970_10
  linear_combination hr

theorem publicBatchWrapper86_f15658 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 970 47) = a (.wire 80 79) * a (.virt 15904) := by
  have c60099 := (publicBatchWrapper86_copies1878 a h).2.2.2.1
  have c60100 := (publicBatchWrapper86_copies1878 a h).2.2.2.2.1
  have c60101 := (publicBatchWrapper86_copies1878 a h).2.2.2.2.2.1
  have e_970_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row970 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_970_11
  simp only [← c60099, ← c60100, ← c60101] at e_970_11
  have hr := e_970_11
  linear_combination hr

theorem publicBatchWrapper86_f15659 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 970 51) = a (.wire 80 79) * a (.virt 15905) := by
  have c60102 := (publicBatchWrapper86_copies1878 a h).2.2.2.2.2.2.1
  have c60103 := (publicBatchWrapper86_copies1878 a h).2.2.2.2.2.2.2.1
  have c60104 := (publicBatchWrapper86_copies1878 a h).2.2.2.2.2.2.2.2.1
  have e_970_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row970 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_970_12
  simp only [← c60102, ← c60103, ← c60104] at e_970_12
  have hr := e_970_12
  linear_combination hr

theorem publicBatchWrapper86_f15660 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 970 55) = a (.wire 80 79) * a (.virt 15906) := by
  have c60105 := (publicBatchWrapper86_copies1878 a h).2.2.2.2.2.2.2.2.2.1
  have c60106 := (publicBatchWrapper86_copies1878 a h).2.2.2.2.2.2.2.2.2.2.1
  have c60107 := (publicBatchWrapper86_copies1878 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_970_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row970 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_970_13
  simp only [← c60105, ← c60106, ← c60107] at e_970_13
  have hr := e_970_13
  linear_combination hr

theorem publicBatchWrapper86_f15661 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 970 59) = a (.wire 80 79) * a (.virt 15907) := by
  have c60108 := (publicBatchWrapper86_copies1878 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60109 := (publicBatchWrapper86_copies1878 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60110 := (publicBatchWrapper86_copies1878 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_970_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row970 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_970_14
  simp only [← c60108, ← c60109, ← c60110] at e_970_14
  have hr := e_970_14
  linear_combination hr

theorem publicBatchWrapper86_f15662 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 970 63) = a (.wire 80 79) * a (.virt 15908) := by
  have c60111 := (publicBatchWrapper86_copies1878 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60112 := (publicBatchWrapper86_copies1878 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60113 := (publicBatchWrapper86_copies1878 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_970_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row970 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_970_15
  simp only [← c60111, ← c60112, ← c60113] at e_970_15
  have hr := e_970_15
  linear_combination hr

theorem publicBatchWrapper86_f15663 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 970 67) = a (.wire 80 79) * a (.virt 15909) := by
  have c60114 := (publicBatchWrapper86_copies1878 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60115 := (publicBatchWrapper86_copies1878 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60116 := (publicBatchWrapper86_copies1878 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_970_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row970 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_970_16
  simp only [← c60114, ← c60115, ← c60116] at e_970_16
  have hr := e_970_16
  linear_combination hr

theorem publicBatchWrapper86_f15664 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 970 71) = a (.wire 80 79) * a (.virt 15910) := by
  have c60117 := (publicBatchWrapper86_copies1878 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60118 := (publicBatchWrapper86_copies1878 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60119 := (publicBatchWrapper86_copies1878 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_970_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row970 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_970_17
  simp only [← c60117, ← c60118, ← c60119] at e_970_17
  have hr := e_970_17
  linear_combination hr

theorem publicBatchWrapper86_f15665 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 970 75) = a (.wire 80 79) * a (.virt 15911) := by
  have c60120 := (publicBatchWrapper86_copies1878 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60121 := (publicBatchWrapper86_copies1878 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60122 := (publicBatchWrapper86_copies1878 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_970_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row970 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_970_18
  simp only [← c60120, ← c60121, ← c60122] at e_970_18
  have hr := e_970_18
  linear_combination hr

theorem publicBatchWrapper86_f15666 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 970 79) = a (.wire 80 79) * a (.virt 15912) := by
  have c60123 := (publicBatchWrapper86_copies1878 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60124 := (publicBatchWrapper86_copies1878 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60125 := (publicBatchWrapper86_copies1878 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_970_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row970 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_970_19
  simp only [← c60123, ← c60124, ← c60125] at e_970_19
  have hr := e_970_19
  linear_combination hr

theorem publicBatchWrapper86_f15667 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 971 3) = a (.wire 80 79) * a (.virt 15913) := by
  have c60126 := (publicBatchWrapper86_copies1878 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60127 := (publicBatchWrapper86_copies1878 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c60128 := (publicBatchWrapper86_copies1879 a h).1
  have e_971_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row971 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_971_0
  simp only [← c60126, ← c60127, ← c60128] at e_971_0
  have hr := e_971_0
  linear_combination hr

theorem publicBatchWrapper86_f15668 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 971 7) = a (.wire 80 79) * a (.virt 15914) := by
  have c60129 := (publicBatchWrapper86_copies1879 a h).2.1
  have c60130 := (publicBatchWrapper86_copies1879 a h).2.2.1
  have c60131 := (publicBatchWrapper86_copies1879 a h).2.2.2.1
  have e_971_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row971 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_971_1
  simp only [← c60129, ← c60130, ← c60131] at e_971_1
  have hr := e_971_1
  linear_combination hr

theorem publicBatchWrapper86_f15669 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 971 11) = a (.wire 80 79) * a (.virt 15915) := by
  have c60132 := (publicBatchWrapper86_copies1879 a h).2.2.2.2.1
  have c60133 := (publicBatchWrapper86_copies1879 a h).2.2.2.2.2.1
  have c60134 := (publicBatchWrapper86_copies1879 a h).2.2.2.2.2.2.1
  have e_971_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row971 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_971_2
  simp only [← c60132, ← c60133, ← c60134] at e_971_2
  have hr := e_971_2
  linear_combination hr

theorem publicBatchWrapper86_f15670 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 971 15) = a (.wire 80 79) * a (.virt 15916) := by
  have c60135 := (publicBatchWrapper86_copies1879 a h).2.2.2.2.2.2.2.1
  have c60136 := (publicBatchWrapper86_copies1879 a h).2.2.2.2.2.2.2.2.1
  have c60137 := (publicBatchWrapper86_copies1879 a h).2.2.2.2.2.2.2.2.2.1
  have e_971_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row971 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_971_3
  simp only [← c60135, ← c60136, ← c60137] at e_971_3
  have hr := e_971_3
  linear_combination hr

theorem publicBatchWrapper86_f15671 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 971 19) = a (.wire 80 79) * a (.virt 15917) := by
  have c60138 := (publicBatchWrapper86_copies1879 a h).2.2.2.2.2.2.2.2.2.2.1
  have c60139 := (publicBatchWrapper86_copies1879 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c60140 := (publicBatchWrapper86_copies1879 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_971_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row971 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_971_4
  simp only [← c60138, ← c60139, ← c60140] at e_971_4
  have hr := e_971_4
  linear_combination hr

theorem publicBatchWrapper86_f15672 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 971 23) = a (.wire 80 79) * a (.virt 15918) := by
  have c60141 := (publicBatchWrapper86_copies1879 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60142 := (publicBatchWrapper86_copies1879 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60143 := (publicBatchWrapper86_copies1879 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_971_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row971 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_971_5
  simp only [← c60141, ← c60142, ← c60143] at e_971_5
  have hr := e_971_5
  linear_combination hr

theorem publicBatchWrapper86_f15673 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 971 27) = a (.wire 80 79) * a (.virt 15919) := by
  have c60144 := (publicBatchWrapper86_copies1879 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60145 := (publicBatchWrapper86_copies1879 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60146 := (publicBatchWrapper86_copies1879 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_971_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row971 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_971_6
  simp only [← c60144, ← c60145, ← c60146] at e_971_6
  have hr := e_971_6
  linear_combination hr

theorem publicBatchWrapper86_f15674 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 971 31) = a (.wire 80 79) * a (.virt 15920) := by
  have c60147 := (publicBatchWrapper86_copies1879 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60148 := (publicBatchWrapper86_copies1879 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60149 := (publicBatchWrapper86_copies1879 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_971_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row971 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_971_7
  simp only [← c60147, ← c60148, ← c60149] at e_971_7
  have hr := e_971_7
  linear_combination hr

theorem publicBatchWrapper86_f15675 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 971 35) = a (.wire 80 79) * a (.virt 15921) := by
  have c60150 := (publicBatchWrapper86_copies1879 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60151 := (publicBatchWrapper86_copies1879 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60152 := (publicBatchWrapper86_copies1879 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_971_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row971 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_971_8
  simp only [← c60150, ← c60151, ← c60152] at e_971_8
  have hr := e_971_8
  linear_combination hr

theorem publicBatchWrapper86_f15676 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 971 39) = a (.wire 80 79) * a (.virt 15922) := by
  have c60153 := (publicBatchWrapper86_copies1879 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60154 := (publicBatchWrapper86_copies1879 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60155 := (publicBatchWrapper86_copies1879 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_971_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row971 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_971_9
  simp only [← c60153, ← c60154, ← c60155] at e_971_9
  have hr := e_971_9
  linear_combination hr

theorem publicBatchWrapper86_f15677 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 971 43) = a (.wire 80 79) * a (.virt 15923) := by
  have c60156 := (publicBatchWrapper86_copies1879 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60157 := (publicBatchWrapper86_copies1879 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60158 := (publicBatchWrapper86_copies1879 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_971_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row971 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_971_10
  simp only [← c60156, ← c60157, ← c60158] at e_971_10
  have hr := e_971_10
  linear_combination hr

theorem publicBatchWrapper86_f15678 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 971 47) = a (.wire 80 79) * a (.virt 15924) := by
  have c60159 := (publicBatchWrapper86_copies1879 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c60160 := (publicBatchWrapper86_copies1880 a h).1
  have c60161 := (publicBatchWrapper86_copies1880 a h).2.1
  have e_971_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row971 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_971_11
  simp only [← c60159, ← c60160, ← c60161] at e_971_11
  have hr := e_971_11
  linear_combination hr

theorem publicBatchWrapper86_f15679 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 971 51) = a (.wire 80 79) * a (.virt 15925) := by
  have c60162 := (publicBatchWrapper86_copies1880 a h).2.2.1
  have c60163 := (publicBatchWrapper86_copies1880 a h).2.2.2.1
  have c60164 := (publicBatchWrapper86_copies1880 a h).2.2.2.2.1
  have e_971_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row971 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_971_12
  simp only [← c60162, ← c60163, ← c60164] at e_971_12
  have hr := e_971_12
  linear_combination hr

theorem publicBatchWrapper86_f15680 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 971 55) = a (.wire 80 79) * a (.virt 15926) := by
  have c60165 := (publicBatchWrapper86_copies1880 a h).2.2.2.2.2.1
  have c60166 := (publicBatchWrapper86_copies1880 a h).2.2.2.2.2.2.1
  have c60167 := (publicBatchWrapper86_copies1880 a h).2.2.2.2.2.2.2.1
  have e_971_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row971 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_971_13
  simp only [← c60165, ← c60166, ← c60167] at e_971_13
  have hr := e_971_13
  linear_combination hr

theorem publicBatchWrapper86_f15681 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 971 59) = a (.wire 80 79) * a (.virt 15927) := by
  have c60168 := (publicBatchWrapper86_copies1880 a h).2.2.2.2.2.2.2.2.1
  have c60169 := (publicBatchWrapper86_copies1880 a h).2.2.2.2.2.2.2.2.2.1
  have c60170 := (publicBatchWrapper86_copies1880 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_971_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row971 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_971_14
  simp only [← c60168, ← c60169, ← c60170] at e_971_14
  have hr := e_971_14
  linear_combination hr

theorem publicBatchWrapper86_f15682 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 971 63) = a (.wire 80 79) * a (.virt 15928) := by
  have c60171 := (publicBatchWrapper86_copies1880 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c60172 := (publicBatchWrapper86_copies1880 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60173 := (publicBatchWrapper86_copies1880 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_971_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row971 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_971_15
  simp only [← c60171, ← c60172, ← c60173] at e_971_15
  have hr := e_971_15
  linear_combination hr

theorem publicBatchWrapper86_f15683 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 971 67) = a (.wire 80 79) * a (.virt 15929) := by
  have c60174 := (publicBatchWrapper86_copies1880 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60175 := (publicBatchWrapper86_copies1880 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60176 := (publicBatchWrapper86_copies1880 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_971_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row971 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_971_16
  simp only [← c60174, ← c60175, ← c60176] at e_971_16
  have hr := e_971_16
  linear_combination hr

theorem publicBatchWrapper86_f15684 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 971 71) = a (.wire 80 79) * a (.virt 15930) := by
  have c60177 := (publicBatchWrapper86_copies1880 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60178 := (publicBatchWrapper86_copies1880 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60179 := (publicBatchWrapper86_copies1880 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_971_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row971 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_971_17
  simp only [← c60177, ← c60178, ← c60179] at e_971_17
  have hr := e_971_17
  linear_combination hr

theorem publicBatchWrapper86_f15685 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 971 75) = a (.wire 80 79) * a (.virt 15931) := by
  have c60180 := (publicBatchWrapper86_copies1880 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60181 := (publicBatchWrapper86_copies1880 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60182 := (publicBatchWrapper86_copies1880 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_971_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row971 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_971_18
  simp only [← c60180, ← c60181, ← c60182] at e_971_18
  have hr := e_971_18
  linear_combination hr

theorem publicBatchWrapper86_f15686 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 971 79) = a (.wire 80 79) * a (.virt 15932) := by
  have c60183 := (publicBatchWrapper86_copies1880 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60184 := (publicBatchWrapper86_copies1880 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60185 := (publicBatchWrapper86_copies1880 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_971_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row971 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_971_19
  simp only [← c60183, ← c60184, ← c60185] at e_971_19
  have hr := e_971_19
  linear_combination hr

theorem publicBatchWrapper86_f15687 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 972 3) = a (.wire 80 79) * a (.virt 15933) := by
  have c60186 := (publicBatchWrapper86_copies1880 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60187 := (publicBatchWrapper86_copies1880 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60188 := (publicBatchWrapper86_copies1880 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_972_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row972 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_972_0
  simp only [← c60186, ← c60187, ← c60188] at e_972_0
  have hr := e_972_0
  linear_combination hr

theorem publicBatchWrapper86_f15688 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 972 7) = a (.wire 80 79) * a (.virt 15934) := by
  have c60189 := (publicBatchWrapper86_copies1880 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60190 := (publicBatchWrapper86_copies1880 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60191 := (publicBatchWrapper86_copies1880 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_972_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row972 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_972_1
  simp only [← c60189, ← c60190, ← c60191] at e_972_1
  have hr := e_972_1
  linear_combination hr

theorem publicBatchWrapper86_f15689 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 972 11) = a (.wire 80 79) * a (.virt 15935) := by
  have c60192 := (publicBatchWrapper86_copies1881 a h).1
  have c60193 := (publicBatchWrapper86_copies1881 a h).2.1
  have c60194 := (publicBatchWrapper86_copies1881 a h).2.2.1
  have e_972_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row972 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_972_2
  simp only [← c60192, ← c60193, ← c60194] at e_972_2
  have hr := e_972_2
  linear_combination hr

theorem publicBatchWrapper86_f15690 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 972 15) = a (.wire 80 79) * a (.virt 15936) := by
  have c60195 := (publicBatchWrapper86_copies1881 a h).2.2.2.1
  have c60196 := (publicBatchWrapper86_copies1881 a h).2.2.2.2.1
  have c60197 := (publicBatchWrapper86_copies1881 a h).2.2.2.2.2.1
  have e_972_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row972 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_972_3
  simp only [← c60195, ← c60196, ← c60197] at e_972_3
  have hr := e_972_3
  linear_combination hr

theorem publicBatchWrapper86_f15691 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 972 19) = a (.wire 80 79) * a (.virt 15937) := by
  have c60198 := (publicBatchWrapper86_copies1881 a h).2.2.2.2.2.2.1
  have c60199 := (publicBatchWrapper86_copies1881 a h).2.2.2.2.2.2.2.1
  have c60200 := (publicBatchWrapper86_copies1881 a h).2.2.2.2.2.2.2.2.1
  have e_972_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row972 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_972_4
  simp only [← c60198, ← c60199, ← c60200] at e_972_4
  have hr := e_972_4
  linear_combination hr

theorem publicBatchWrapper86_f15692 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 972 23) = a (.wire 80 79) * a (.virt 15938) := by
  have c60201 := (publicBatchWrapper86_copies1881 a h).2.2.2.2.2.2.2.2.2.1
  have c60202 := (publicBatchWrapper86_copies1881 a h).2.2.2.2.2.2.2.2.2.2.1
  have c60203 := (publicBatchWrapper86_copies1881 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_972_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row972 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_972_5
  simp only [← c60201, ← c60202, ← c60203] at e_972_5
  have hr := e_972_5
  linear_combination hr

theorem publicBatchWrapper86_f15693 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 972 27) = a (.wire 80 79) * a (.virt 15939) := by
  have c60204 := (publicBatchWrapper86_copies1881 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60205 := (publicBatchWrapper86_copies1881 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60206 := (publicBatchWrapper86_copies1881 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_972_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row972 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_972_6
  simp only [← c60204, ← c60205, ← c60206] at e_972_6
  have hr := e_972_6
  linear_combination hr

theorem publicBatchWrapper86_f15694 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 972 31) = a (.wire 80 79) * a (.virt 15940) := by
  have c60207 := (publicBatchWrapper86_copies1881 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60208 := (publicBatchWrapper86_copies1881 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60209 := (publicBatchWrapper86_copies1881 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_972_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row972 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_972_7
  simp only [← c60207, ← c60208, ← c60209] at e_972_7
  have hr := e_972_7
  linear_combination hr

theorem publicBatchWrapper86_f15695 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 972 35) = a (.wire 80 79) * a (.virt 15941) := by
  have c60210 := (publicBatchWrapper86_copies1881 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60211 := (publicBatchWrapper86_copies1881 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60212 := (publicBatchWrapper86_copies1881 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_972_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row972 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_972_8
  simp only [← c60210, ← c60211, ← c60212] at e_972_8
  have hr := e_972_8
  linear_combination hr

theorem publicBatchWrapper86_f15696 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 972 39) = a (.wire 80 79) * a (.virt 15942) := by
  have c60213 := (publicBatchWrapper86_copies1881 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60214 := (publicBatchWrapper86_copies1881 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60215 := (publicBatchWrapper86_copies1881 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_972_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row972 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_972_9
  simp only [← c60213, ← c60214, ← c60215] at e_972_9
  have hr := e_972_9
  linear_combination hr

theorem publicBatchWrapper86_f15697 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 972 43) = a (.wire 80 79) * a (.virt 15943) := by
  have c60216 := (publicBatchWrapper86_copies1881 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60217 := (publicBatchWrapper86_copies1881 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60218 := (publicBatchWrapper86_copies1881 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_972_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row972 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_972_10
  simp only [← c60216, ← c60217, ← c60218] at e_972_10
  have hr := e_972_10
  linear_combination hr

theorem publicBatchWrapper86_f15698 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 972 47) = a (.wire 80 79) * a (.virt 15944) := by
  have c60219 := (publicBatchWrapper86_copies1881 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60220 := (publicBatchWrapper86_copies1881 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60221 := (publicBatchWrapper86_copies1881 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_972_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row972 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_972_11
  simp only [← c60219, ← c60220, ← c60221] at e_972_11
  have hr := e_972_11
  linear_combination hr

theorem publicBatchWrapper86_f15699 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 972 51) = a (.wire 80 79) * a (.virt 15945) := by
  have c60222 := (publicBatchWrapper86_copies1881 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60223 := (publicBatchWrapper86_copies1881 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c60224 := (publicBatchWrapper86_copies1882 a h).1
  have e_972_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row972 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_972_12
  simp only [← c60222, ← c60223, ← c60224] at e_972_12
  have hr := e_972_12
  linear_combination hr

theorem publicBatchWrapper86_f15700 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 972 55) = a (.wire 80 79) * a (.virt 15946) := by
  have c60225 := (publicBatchWrapper86_copies1882 a h).2.1
  have c60226 := (publicBatchWrapper86_copies1882 a h).2.2.1
  have c60227 := (publicBatchWrapper86_copies1882 a h).2.2.2.1
  have e_972_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row972 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_972_13
  simp only [← c60225, ← c60226, ← c60227] at e_972_13
  have hr := e_972_13
  linear_combination hr

theorem publicBatchWrapper86_f15701 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 972 59) = a (.wire 80 79) * a (.virt 15947) := by
  have c60228 := (publicBatchWrapper86_copies1882 a h).2.2.2.2.1
  have c60229 := (publicBatchWrapper86_copies1882 a h).2.2.2.2.2.1
  have c60230 := (publicBatchWrapper86_copies1882 a h).2.2.2.2.2.2.1
  have e_972_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row972 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_972_14
  simp only [← c60228, ← c60229, ← c60230] at e_972_14
  have hr := e_972_14
  linear_combination hr

theorem publicBatchWrapper86_f15702 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 972 63) = a (.wire 80 79) * a (.virt 15948) := by
  have c60231 := (publicBatchWrapper86_copies1882 a h).2.2.2.2.2.2.2.1
  have c60232 := (publicBatchWrapper86_copies1882 a h).2.2.2.2.2.2.2.2.1
  have c60233 := (publicBatchWrapper86_copies1882 a h).2.2.2.2.2.2.2.2.2.1
  have e_972_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row972 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_972_15
  simp only [← c60231, ← c60232, ← c60233] at e_972_15
  have hr := e_972_15
  linear_combination hr

theorem publicBatchWrapper86_f15703 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 972 67) = a (.wire 80 79) * a (.virt 15949) := by
  have c60234 := (publicBatchWrapper86_copies1882 a h).2.2.2.2.2.2.2.2.2.2.1
  have c60235 := (publicBatchWrapper86_copies1882 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c60236 := (publicBatchWrapper86_copies1882 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_972_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row972 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_972_16
  simp only [← c60234, ← c60235, ← c60236] at e_972_16
  have hr := e_972_16
  linear_combination hr

theorem publicBatchWrapper86_f15704 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 972 71) = a (.wire 80 79) * a (.virt 15950) := by
  have c60237 := (publicBatchWrapper86_copies1882 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60238 := (publicBatchWrapper86_copies1882 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60239 := (publicBatchWrapper86_copies1882 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_972_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row972 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_972_17
  simp only [← c60237, ← c60238, ← c60239] at e_972_17
  have hr := e_972_17
  linear_combination hr

theorem publicBatchWrapper86_f15705 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 972 75) = a (.wire 80 79) * a (.virt 15951) := by
  have c60240 := (publicBatchWrapper86_copies1882 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60241 := (publicBatchWrapper86_copies1882 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60242 := (publicBatchWrapper86_copies1882 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_972_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row972 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_972_18
  simp only [← c60240, ← c60241, ← c60242] at e_972_18
  have hr := e_972_18
  linear_combination hr

theorem publicBatchWrapper86_f15706 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 972 79) = a (.wire 80 79) * a (.virt 15952) := by
  have c60243 := (publicBatchWrapper86_copies1882 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60244 := (publicBatchWrapper86_copies1882 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60245 := (publicBatchWrapper86_copies1882 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_972_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row972 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_972_19
  simp only [← c60243, ← c60244, ← c60245] at e_972_19
  have hr := e_972_19
  linear_combination hr

theorem publicBatchWrapper86_f15707 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 973 3) = a (.wire 80 79) * a (.virt 15953) := by
  have c60246 := (publicBatchWrapper86_copies1882 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60247 := (publicBatchWrapper86_copies1882 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60248 := (publicBatchWrapper86_copies1882 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_973_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row973 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_973_0
  simp only [← c60246, ← c60247, ← c60248] at e_973_0
  have hr := e_973_0
  linear_combination hr

theorem publicBatchWrapper86_f15708 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 973 7) = a (.wire 80 79) * a (.virt 15954) := by
  have c60249 := (publicBatchWrapper86_copies1882 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60250 := (publicBatchWrapper86_copies1882 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60251 := (publicBatchWrapper86_copies1882 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_973_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row973 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_973_1
  simp only [← c60249, ← c60250, ← c60251] at e_973_1
  have hr := e_973_1
  linear_combination hr

theorem publicBatchWrapper86_f15709 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 973 11) = a (.wire 80 79) * a (.virt 15955) := by
  have c60252 := (publicBatchWrapper86_copies1882 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60253 := (publicBatchWrapper86_copies1882 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60254 := (publicBatchWrapper86_copies1882 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_973_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row973 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_973_2
  simp only [← c60252, ← c60253, ← c60254] at e_973_2
  have hr := e_973_2
  linear_combination hr

theorem publicBatchWrapper86_f15710 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 973 15) = a (.wire 80 79) * a (.virt 15956) := by
  have c60255 := (publicBatchWrapper86_copies1882 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c60256 := (publicBatchWrapper86_copies1883 a h).1
  have c60257 := (publicBatchWrapper86_copies1883 a h).2.1
  have e_973_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row973 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_973_3
  simp only [← c60255, ← c60256, ← c60257] at e_973_3
  have hr := e_973_3
  linear_combination hr

theorem publicBatchWrapper86_f15711 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 973 19) = a (.wire 80 79) * a (.virt 15957) := by
  have c60258 := (publicBatchWrapper86_copies1883 a h).2.2.1
  have c60259 := (publicBatchWrapper86_copies1883 a h).2.2.2.1
  have c60260 := (publicBatchWrapper86_copies1883 a h).2.2.2.2.1
  have e_973_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row973 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_973_4
  simp only [← c60258, ← c60259, ← c60260] at e_973_4
  have hr := e_973_4
  linear_combination hr

theorem publicBatchWrapper86_f15712 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 973 23) = a (.wire 80 79) * a (.virt 15958) := by
  have c60261 := (publicBatchWrapper86_copies1883 a h).2.2.2.2.2.1
  have c60262 := (publicBatchWrapper86_copies1883 a h).2.2.2.2.2.2.1
  have c60263 := (publicBatchWrapper86_copies1883 a h).2.2.2.2.2.2.2.1
  have e_973_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row973 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_973_5
  simp only [← c60261, ← c60262, ← c60263] at e_973_5
  have hr := e_973_5
  linear_combination hr

theorem publicBatchWrapper86_f15713 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 973 27) = a (.wire 80 79) * a (.virt 15959) := by
  have c60264 := (publicBatchWrapper86_copies1883 a h).2.2.2.2.2.2.2.2.1
  have c60265 := (publicBatchWrapper86_copies1883 a h).2.2.2.2.2.2.2.2.2.1
  have c60266 := (publicBatchWrapper86_copies1883 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_973_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row973 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_973_6
  simp only [← c60264, ← c60265, ← c60266] at e_973_6
  have hr := e_973_6
  linear_combination hr

theorem publicBatchWrapper86_f15714 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 973 31) = a (.wire 80 79) * a (.virt 15960) := by
  have c60267 := (publicBatchWrapper86_copies1883 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c60268 := (publicBatchWrapper86_copies1883 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60269 := (publicBatchWrapper86_copies1883 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_973_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row973 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_973_7
  simp only [← c60267, ← c60268, ← c60269] at e_973_7
  have hr := e_973_7
  linear_combination hr

theorem publicBatchWrapper86_f15715 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 973 35) = a (.wire 80 79) * a (.virt 15961) := by
  have c60270 := (publicBatchWrapper86_copies1883 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60271 := (publicBatchWrapper86_copies1883 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60272 := (publicBatchWrapper86_copies1883 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_973_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row973 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_973_8
  simp only [← c60270, ← c60271, ← c60272] at e_973_8
  have hr := e_973_8
  linear_combination hr

theorem publicBatchWrapper86_f15716 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 973 39) = a (.wire 80 79) * a (.virt 15962) := by
  have c60273 := (publicBatchWrapper86_copies1883 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60274 := (publicBatchWrapper86_copies1883 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60275 := (publicBatchWrapper86_copies1883 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_973_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row973 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_973_9
  simp only [← c60273, ← c60274, ← c60275] at e_973_9
  have hr := e_973_9
  linear_combination hr

theorem publicBatchWrapper86_f15717 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 973 43) = a (.wire 80 79) * a (.virt 15963) := by
  have c60276 := (publicBatchWrapper86_copies1883 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60277 := (publicBatchWrapper86_copies1883 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60278 := (publicBatchWrapper86_copies1883 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_973_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row973 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_973_10
  simp only [← c60276, ← c60277, ← c60278] at e_973_10
  have hr := e_973_10
  linear_combination hr

theorem publicBatchWrapper86_f15718 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 973 47) = a (.wire 80 79) * a (.virt 15964) := by
  have c60279 := (publicBatchWrapper86_copies1883 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60280 := (publicBatchWrapper86_copies1883 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60281 := (publicBatchWrapper86_copies1883 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_973_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row973 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_973_11
  simp only [← c60279, ← c60280, ← c60281] at e_973_11
  have hr := e_973_11
  linear_combination hr

theorem publicBatchWrapper86_f15719 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 973 51) = a (.wire 80 79) * a (.virt 15965) := by
  have c60282 := (publicBatchWrapper86_copies1883 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60283 := (publicBatchWrapper86_copies1883 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60284 := (publicBatchWrapper86_copies1883 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_973_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row973 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_973_12
  simp only [← c60282, ← c60283, ← c60284] at e_973_12
  have hr := e_973_12
  linear_combination hr

theorem publicBatchWrapper86_f15720 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 973 55) = a (.wire 80 79) * a (.virt 15966) := by
  have c60285 := (publicBatchWrapper86_copies1883 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60286 := (publicBatchWrapper86_copies1883 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60287 := (publicBatchWrapper86_copies1883 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_973_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row973 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_973_13
  simp only [← c60285, ← c60286, ← c60287] at e_973_13
  have hr := e_973_13
  linear_combination hr

theorem publicBatchWrapper86_f15721 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 973 59) = a (.wire 80 79) * a (.virt 15967) := by
  have c60288 := (publicBatchWrapper86_copies1884 a h).1
  have c60289 := (publicBatchWrapper86_copies1884 a h).2.1
  have c60290 := (publicBatchWrapper86_copies1884 a h).2.2.1
  have e_973_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row973 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_973_14
  simp only [← c60288, ← c60289, ← c60290] at e_973_14
  have hr := e_973_14
  linear_combination hr

theorem publicBatchWrapper86_f15722 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 973 63) = a (.wire 80 79) * a (.virt 15968) := by
  have c60291 := (publicBatchWrapper86_copies1884 a h).2.2.2.1
  have c60292 := (publicBatchWrapper86_copies1884 a h).2.2.2.2.1
  have c60293 := (publicBatchWrapper86_copies1884 a h).2.2.2.2.2.1
  have e_973_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row973 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_973_15
  simp only [← c60291, ← c60292, ← c60293] at e_973_15
  have hr := e_973_15
  linear_combination hr

theorem publicBatchWrapper86_f15723 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 973 67) = a (.wire 80 79) * a (.virt 15969) := by
  have c60294 := (publicBatchWrapper86_copies1884 a h).2.2.2.2.2.2.1
  have c60295 := (publicBatchWrapper86_copies1884 a h).2.2.2.2.2.2.2.1
  have c60296 := (publicBatchWrapper86_copies1884 a h).2.2.2.2.2.2.2.2.1
  have e_973_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row973 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_973_16
  simp only [← c60294, ← c60295, ← c60296] at e_973_16
  have hr := e_973_16
  linear_combination hr

theorem publicBatchWrapper86_f15724 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 973 71) = a (.wire 82 35) * a (.virt 16010) := by
  have c60297 := (publicBatchWrapper86_copies1884 a h).2.2.2.2.2.2.2.2.2.1
  have c60298 := (publicBatchWrapper86_copies1884 a h).2.2.2.2.2.2.2.2.2.2.1
  have c60299 := (publicBatchWrapper86_copies1884 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_973_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row973 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_973_17
  simp only [← c60297, ← c60298, ← c60299] at e_973_17
  have hr := e_973_17
  linear_combination hr

theorem publicBatchWrapper86_f15725 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 973 75) = a (.wire 82 35) * a (.virt 16011) := by
  have c60300 := (publicBatchWrapper86_copies1884 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60301 := (publicBatchWrapper86_copies1884 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60302 := (publicBatchWrapper86_copies1884 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_973_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row973 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_973_18
  simp only [← c60300, ← c60301, ← c60302] at e_973_18
  have hr := e_973_18
  linear_combination hr

theorem publicBatchWrapper86_f15726 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 973 79) = a (.wire 82 35) * a (.virt 16012) := by
  have c60303 := (publicBatchWrapper86_copies1884 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60304 := (publicBatchWrapper86_copies1884 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60305 := (publicBatchWrapper86_copies1884 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_973_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row973 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_973_19
  simp only [← c60303, ← c60304, ← c60305] at e_973_19
  have hr := e_973_19
  linear_combination hr

theorem publicBatchWrapper86_f15727 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 974 3) = a (.wire 82 35) * a (.virt 16013) := by
  have c60306 := (publicBatchWrapper86_copies1884 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60307 := (publicBatchWrapper86_copies1884 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60308 := (publicBatchWrapper86_copies1884 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_974_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row974 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_974_0
  simp only [← c60306, ← c60307, ← c60308] at e_974_0
  have hr := e_974_0
  linear_combination hr

theorem publicBatchWrapper86_f15728 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 974 7) = a (.wire 82 35) * a (.virt 16014) := by
  have c60309 := (publicBatchWrapper86_copies1884 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60310 := (publicBatchWrapper86_copies1884 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60311 := (publicBatchWrapper86_copies1884 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_974_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row974 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_974_1
  simp only [← c60309, ← c60310, ← c60311] at e_974_1
  have hr := e_974_1
  linear_combination hr

theorem publicBatchWrapper86_f15729 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 974 11) = a (.wire 82 35) * a (.virt 16015) := by
  have c60312 := (publicBatchWrapper86_copies1884 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60313 := (publicBatchWrapper86_copies1884 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60314 := (publicBatchWrapper86_copies1884 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_974_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row974 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_974_2
  simp only [← c60312, ← c60313, ← c60314] at e_974_2
  have hr := e_974_2
  linear_combination hr

theorem publicBatchWrapper86_f15730 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 974 15) = a (.wire 82 35) * a (.virt 16016) := by
  have c60315 := (publicBatchWrapper86_copies1884 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60316 := (publicBatchWrapper86_copies1884 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60317 := (publicBatchWrapper86_copies1884 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_974_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row974 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_974_3
  simp only [← c60315, ← c60316, ← c60317] at e_974_3
  have hr := e_974_3
  linear_combination hr

theorem publicBatchWrapper86_f15731 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 974 19) = a (.wire 82 35) * a (.virt 16017) := by
  have c60318 := (publicBatchWrapper86_copies1884 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60319 := (publicBatchWrapper86_copies1884 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c60320 := (publicBatchWrapper86_copies1885 a h).1
  have e_974_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row974 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_974_4
  simp only [← c60318, ← c60319, ← c60320] at e_974_4
  have hr := e_974_4
  linear_combination hr

theorem publicBatchWrapper86_f15732 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 974 23) = a (.wire 82 35) * a (.virt 16018) := by
  have c60321 := (publicBatchWrapper86_copies1885 a h).2.1
  have c60322 := (publicBatchWrapper86_copies1885 a h).2.2.1
  have c60323 := (publicBatchWrapper86_copies1885 a h).2.2.2.1
  have e_974_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row974 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_974_5
  simp only [← c60321, ← c60322, ← c60323] at e_974_5
  have hr := e_974_5
  linear_combination hr

theorem publicBatchWrapper86_f15733 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 974 27) = a (.wire 82 35) * a (.virt 16019) := by
  have c60324 := (publicBatchWrapper86_copies1885 a h).2.2.2.2.1
  have c60325 := (publicBatchWrapper86_copies1885 a h).2.2.2.2.2.1
  have c60326 := (publicBatchWrapper86_copies1885 a h).2.2.2.2.2.2.1
  have e_974_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row974 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_974_6
  simp only [← c60324, ← c60325, ← c60326] at e_974_6
  have hr := e_974_6
  linear_combination hr

theorem publicBatchWrapper86_f15734 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 974 31) = a (.wire 82 35) * a (.virt 16020) := by
  have c60327 := (publicBatchWrapper86_copies1885 a h).2.2.2.2.2.2.2.1
  have c60328 := (publicBatchWrapper86_copies1885 a h).2.2.2.2.2.2.2.2.1
  have c60329 := (publicBatchWrapper86_copies1885 a h).2.2.2.2.2.2.2.2.2.1
  have e_974_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row974 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_974_7
  simp only [← c60327, ← c60328, ← c60329] at e_974_7
  have hr := e_974_7
  linear_combination hr

theorem publicBatchWrapper86_f15735 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 974 35) = a (.wire 82 35) * a (.virt 16021) := by
  have c60330 := (publicBatchWrapper86_copies1885 a h).2.2.2.2.2.2.2.2.2.2.1
  have c60331 := (publicBatchWrapper86_copies1885 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c60332 := (publicBatchWrapper86_copies1885 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_974_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row974 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_974_8
  simp only [← c60330, ← c60331, ← c60332] at e_974_8
  have hr := e_974_8
  linear_combination hr

theorem publicBatchWrapper86_f15736 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 974 39) = a (.wire 82 35) * a (.virt 16022) := by
  have c60333 := (publicBatchWrapper86_copies1885 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60334 := (publicBatchWrapper86_copies1885 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60335 := (publicBatchWrapper86_copies1885 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_974_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row974 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_974_9
  simp only [← c60333, ← c60334, ← c60335] at e_974_9
  have hr := e_974_9
  linear_combination hr

theorem publicBatchWrapper86_f15737 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 974 43) = a (.wire 82 35) * a (.virt 16023) := by
  have c60336 := (publicBatchWrapper86_copies1885 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60337 := (publicBatchWrapper86_copies1885 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60338 := (publicBatchWrapper86_copies1885 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_974_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row974 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_974_10
  simp only [← c60336, ← c60337, ← c60338] at e_974_10
  have hr := e_974_10
  linear_combination hr

theorem publicBatchWrapper86_f15738 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 974 47) = a (.wire 82 35) * a (.virt 16024) := by
  have c60339 := (publicBatchWrapper86_copies1885 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60340 := (publicBatchWrapper86_copies1885 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60341 := (publicBatchWrapper86_copies1885 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_974_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row974 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_974_11
  simp only [← c60339, ← c60340, ← c60341] at e_974_11
  have hr := e_974_11
  linear_combination hr

theorem publicBatchWrapper86_f15739 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 974 51) = a (.wire 82 35) * a (.virt 16025) := by
  have c60342 := (publicBatchWrapper86_copies1885 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60343 := (publicBatchWrapper86_copies1885 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60344 := (publicBatchWrapper86_copies1885 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_974_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row974 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_974_12
  simp only [← c60342, ← c60343, ← c60344] at e_974_12
  have hr := e_974_12
  linear_combination hr

theorem publicBatchWrapper86_f15740 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 974 55) = a (.wire 82 35) * a (.virt 16026) := by
  have c60345 := (publicBatchWrapper86_copies1885 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60346 := (publicBatchWrapper86_copies1885 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60347 := (publicBatchWrapper86_copies1885 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_974_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row974 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_974_13
  simp only [← c60345, ← c60346, ← c60347] at e_974_13
  have hr := e_974_13
  linear_combination hr

theorem publicBatchWrapper86_f15741 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 974 59) = a (.wire 82 35) * a (.virt 16027) := by
  have c60348 := (publicBatchWrapper86_copies1885 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60349 := (publicBatchWrapper86_copies1885 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60350 := (publicBatchWrapper86_copies1885 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_974_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row974 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_974_14
  simp only [← c60348, ← c60349, ← c60350] at e_974_14
  have hr := e_974_14
  linear_combination hr

theorem publicBatchWrapper86_f15742 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 974 63) = a (.wire 82 35) * a (.virt 16028) := by
  have c60351 := (publicBatchWrapper86_copies1885 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c60352 := (publicBatchWrapper86_copies1886 a h).1
  have c60353 := (publicBatchWrapper86_copies1886 a h).2.1
  have e_974_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row974 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_974_15
  simp only [← c60351, ← c60352, ← c60353] at e_974_15
  have hr := e_974_15
  linear_combination hr

theorem publicBatchWrapper86_f15743 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 974 67) = a (.wire 82 35) * a (.virt 16029) := by
  have c60354 := (publicBatchWrapper86_copies1886 a h).2.2.1
  have c60355 := (publicBatchWrapper86_copies1886 a h).2.2.2.1
  have c60356 := (publicBatchWrapper86_copies1886 a h).2.2.2.2.1
  have e_974_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row974 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_974_16
  simp only [← c60354, ← c60355, ← c60356] at e_974_16
  have hr := e_974_16
  linear_combination hr

theorem publicBatchWrapper86_f15744 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 974 71) = a (.wire 82 35) * a (.virt 16030) := by
  have c60357 := (publicBatchWrapper86_copies1886 a h).2.2.2.2.2.1
  have c60358 := (publicBatchWrapper86_copies1886 a h).2.2.2.2.2.2.1
  have c60359 := (publicBatchWrapper86_copies1886 a h).2.2.2.2.2.2.2.1
  have e_974_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row974 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_974_17
  simp only [← c60357, ← c60358, ← c60359] at e_974_17
  have hr := e_974_17
  linear_combination hr

theorem publicBatchWrapper86_f15745 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 974 75) = a (.wire 82 35) * a (.virt 16031) := by
  have c60360 := (publicBatchWrapper86_copies1886 a h).2.2.2.2.2.2.2.2.1
  have c60361 := (publicBatchWrapper86_copies1886 a h).2.2.2.2.2.2.2.2.2.1
  have c60362 := (publicBatchWrapper86_copies1886 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_974_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row974 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_974_18
  simp only [← c60360, ← c60361, ← c60362] at e_974_18
  have hr := e_974_18
  linear_combination hr

theorem publicBatchWrapper86_f15746 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 974 79) = a (.wire 82 35) * a (.virt 16032) := by
  have c60363 := (publicBatchWrapper86_copies1886 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c60364 := (publicBatchWrapper86_copies1886 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60365 := (publicBatchWrapper86_copies1886 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_974_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row974 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_974_19
  simp only [← c60363, ← c60364, ← c60365] at e_974_19
  have hr := e_974_19
  linear_combination hr

theorem publicBatchWrapper86_f15747 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 975 3) = a (.wire 82 35) * a (.virt 16033) := by
  have c60366 := (publicBatchWrapper86_copies1886 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60367 := (publicBatchWrapper86_copies1886 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60368 := (publicBatchWrapper86_copies1886 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_975_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row975 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_975_0
  simp only [← c60366, ← c60367, ← c60368] at e_975_0
  have hr := e_975_0
  linear_combination hr

theorem publicBatchWrapper86_f15748 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 975 7) = a (.wire 82 35) * a (.virt 16034) := by
  have c60369 := (publicBatchWrapper86_copies1886 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60370 := (publicBatchWrapper86_copies1886 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60371 := (publicBatchWrapper86_copies1886 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_975_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row975 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_975_1
  simp only [← c60369, ← c60370, ← c60371] at e_975_1
  have hr := e_975_1
  linear_combination hr

theorem publicBatchWrapper86_f15749 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 975 11) = a (.wire 82 35) * a (.virt 16035) := by
  have c60372 := (publicBatchWrapper86_copies1886 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60373 := (publicBatchWrapper86_copies1886 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60374 := (publicBatchWrapper86_copies1886 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_975_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row975 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_975_2
  simp only [← c60372, ← c60373, ← c60374] at e_975_2
  have hr := e_975_2
  linear_combination hr

theorem publicBatchWrapper86_f15750 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 975 15) = a (.wire 82 35) * a (.virt 16036) := by
  have c60375 := (publicBatchWrapper86_copies1886 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60376 := (publicBatchWrapper86_copies1886 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60377 := (publicBatchWrapper86_copies1886 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_975_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row975 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_975_3
  simp only [← c60375, ← c60376, ← c60377] at e_975_3
  have hr := e_975_3
  linear_combination hr

theorem publicBatchWrapper86_f15751 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 975 19) = a (.wire 82 35) * a (.virt 16037) := by
  have c60378 := (publicBatchWrapper86_copies1886 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60379 := (publicBatchWrapper86_copies1886 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60380 := (publicBatchWrapper86_copies1886 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_975_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row975 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_975_4
  simp only [← c60378, ← c60379, ← c60380] at e_975_4
  have hr := e_975_4
  linear_combination hr

theorem publicBatchWrapper86_f15752 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 975 23) = a (.wire 82 35) * a (.virt 16038) := by
  have c60381 := (publicBatchWrapper86_copies1886 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60382 := (publicBatchWrapper86_copies1886 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60383 := (publicBatchWrapper86_copies1886 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_975_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row975 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_975_5
  simp only [← c60381, ← c60382, ← c60383] at e_975_5
  have hr := e_975_5
  linear_combination hr

theorem publicBatchWrapper86_f15753 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 975 27) = a (.wire 82 35) * a (.virt 16039) := by
  have c60384 := (publicBatchWrapper86_copies1887 a h).1
  have c60385 := (publicBatchWrapper86_copies1887 a h).2.1
  have c60386 := (publicBatchWrapper86_copies1887 a h).2.2.1
  have e_975_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row975 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_975_6
  simp only [← c60384, ← c60385, ← c60386] at e_975_6
  have hr := e_975_6
  linear_combination hr

theorem publicBatchWrapper86_f15754 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 975 31) = a (.wire 82 35) * a (.virt 16040) := by
  have c60387 := (publicBatchWrapper86_copies1887 a h).2.2.2.1
  have c60388 := (publicBatchWrapper86_copies1887 a h).2.2.2.2.1
  have c60389 := (publicBatchWrapper86_copies1887 a h).2.2.2.2.2.1
  have e_975_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row975 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_975_7
  simp only [← c60387, ← c60388, ← c60389] at e_975_7
  have hr := e_975_7
  linear_combination hr

theorem publicBatchWrapper86_f15755 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 975 35) = a (.wire 82 35) * a (.virt 16041) := by
  have c60390 := (publicBatchWrapper86_copies1887 a h).2.2.2.2.2.2.1
  have c60391 := (publicBatchWrapper86_copies1887 a h).2.2.2.2.2.2.2.1
  have c60392 := (publicBatchWrapper86_copies1887 a h).2.2.2.2.2.2.2.2.1
  have e_975_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row975 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_975_8
  simp only [← c60390, ← c60391, ← c60392] at e_975_8
  have hr := e_975_8
  linear_combination hr

theorem publicBatchWrapper86_f15756 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 975 39) = a (.wire 82 35) * a (.virt 16042) := by
  have c60393 := (publicBatchWrapper86_copies1887 a h).2.2.2.2.2.2.2.2.2.1
  have c60394 := (publicBatchWrapper86_copies1887 a h).2.2.2.2.2.2.2.2.2.2.1
  have c60395 := (publicBatchWrapper86_copies1887 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_975_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row975 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_975_9
  simp only [← c60393, ← c60394, ← c60395] at e_975_9
  have hr := e_975_9
  linear_combination hr

theorem publicBatchWrapper86_f15757 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 975 43) = a (.wire 82 35) * a (.virt 16043) := by
  have c60396 := (publicBatchWrapper86_copies1887 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60397 := (publicBatchWrapper86_copies1887 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60398 := (publicBatchWrapper86_copies1887 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_975_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row975 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_975_10
  simp only [← c60396, ← c60397, ← c60398] at e_975_10
  have hr := e_975_10
  linear_combination hr

theorem publicBatchWrapper86_f15758 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 975 47) = a (.wire 82 35) * a (.virt 16044) := by
  have c60399 := (publicBatchWrapper86_copies1887 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60400 := (publicBatchWrapper86_copies1887 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60401 := (publicBatchWrapper86_copies1887 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_975_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row975 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_975_11
  simp only [← c60399, ← c60400, ← c60401] at e_975_11
  have hr := e_975_11
  linear_combination hr

theorem publicBatchWrapper86_f15759 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 975 51) = a (.wire 82 35) * a (.virt 16045) := by
  have c60402 := (publicBatchWrapper86_copies1887 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60403 := (publicBatchWrapper86_copies1887 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60404 := (publicBatchWrapper86_copies1887 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_975_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row975 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_975_12
  simp only [← c60402, ← c60403, ← c60404] at e_975_12
  have hr := e_975_12
  linear_combination hr

theorem publicBatchWrapper86_f15760 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 975 55) = a (.wire 82 35) * a (.virt 16046) := by
  have c60405 := (publicBatchWrapper86_copies1887 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60406 := (publicBatchWrapper86_copies1887 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60407 := (publicBatchWrapper86_copies1887 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_975_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row975 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_975_13
  simp only [← c60405, ← c60406, ← c60407] at e_975_13
  have hr := e_975_13
  linear_combination hr

theorem publicBatchWrapper86_f15761 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 975 59) = a (.wire 82 35) * a (.virt 16047) := by
  have c60408 := (publicBatchWrapper86_copies1887 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60409 := (publicBatchWrapper86_copies1887 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60410 := (publicBatchWrapper86_copies1887 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_975_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row975 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_975_14
  simp only [← c60408, ← c60409, ← c60410] at e_975_14
  have hr := e_975_14
  linear_combination hr

theorem publicBatchWrapper86_f15762 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 975 63) = a (.wire 82 35) * a (.virt 16048) := by
  have c60411 := (publicBatchWrapper86_copies1887 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60412 := (publicBatchWrapper86_copies1887 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60413 := (publicBatchWrapper86_copies1887 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_975_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row975 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_975_15
  simp only [← c60411, ← c60412, ← c60413] at e_975_15
  have hr := e_975_15
  linear_combination hr

theorem publicBatchWrapper86_f15763 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 975 67) = a (.wire 82 35) * a (.virt 16049) := by
  have c60414 := (publicBatchWrapper86_copies1887 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60415 := (publicBatchWrapper86_copies1887 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c60416 := (publicBatchWrapper86_copies1888 a h).1
  have e_975_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row975 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_975_16
  simp only [← c60414, ← c60415, ← c60416] at e_975_16
  have hr := e_975_16
  linear_combination hr

theorem publicBatchWrapper86_f15764 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 975 71) = a (.wire 82 35) * a (.virt 16050) := by
  have c60417 := (publicBatchWrapper86_copies1888 a h).2.1
  have c60418 := (publicBatchWrapper86_copies1888 a h).2.2.1
  have c60419 := (publicBatchWrapper86_copies1888 a h).2.2.2.1
  have e_975_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row975 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_975_17
  simp only [← c60417, ← c60418, ← c60419] at e_975_17
  have hr := e_975_17
  linear_combination hr

theorem publicBatchWrapper86_f15765 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 975 75) = a (.wire 82 35) * a (.virt 16051) := by
  have c60420 := (publicBatchWrapper86_copies1888 a h).2.2.2.2.1
  have c60421 := (publicBatchWrapper86_copies1888 a h).2.2.2.2.2.1
  have c60422 := (publicBatchWrapper86_copies1888 a h).2.2.2.2.2.2.1
  have e_975_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row975 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_975_18
  simp only [← c60420, ← c60421, ← c60422] at e_975_18
  have hr := e_975_18
  linear_combination hr

theorem publicBatchWrapper86_f15766 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 975 79) = a (.wire 82 35) * a (.virt 16052) := by
  have c60423 := (publicBatchWrapper86_copies1888 a h).2.2.2.2.2.2.2.1
  have c60424 := (publicBatchWrapper86_copies1888 a h).2.2.2.2.2.2.2.2.1
  have c60425 := (publicBatchWrapper86_copies1888 a h).2.2.2.2.2.2.2.2.2.1
  have e_975_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row975 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_975_19
  simp only [← c60423, ← c60424, ← c60425] at e_975_19
  have hr := e_975_19
  linear_combination hr

theorem publicBatchWrapper86_f15767 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 976 3) = a (.wire 82 35) * a (.virt 16053) := by
  have c60426 := (publicBatchWrapper86_copies1888 a h).2.2.2.2.2.2.2.2.2.2.1
  have c60427 := (publicBatchWrapper86_copies1888 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c60428 := (publicBatchWrapper86_copies1888 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_976_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row976 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_976_0
  simp only [← c60426, ← c60427, ← c60428] at e_976_0
  have hr := e_976_0
  linear_combination hr

theorem publicBatchWrapper86_f15768 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 976 7) = a (.wire 82 35) * a (.virt 16054) := by
  have c60429 := (publicBatchWrapper86_copies1888 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60430 := (publicBatchWrapper86_copies1888 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60431 := (publicBatchWrapper86_copies1888 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_976_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row976 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_976_1
  simp only [← c60429, ← c60430, ← c60431] at e_976_1
  have hr := e_976_1
  linear_combination hr

theorem publicBatchWrapper86_f15769 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 976 11) = a (.wire 82 35) * a (.virt 16055) := by
  have c60432 := (publicBatchWrapper86_copies1888 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60433 := (publicBatchWrapper86_copies1888 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60434 := (publicBatchWrapper86_copies1888 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_976_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row976 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_976_2
  simp only [← c60432, ← c60433, ← c60434] at e_976_2
  have hr := e_976_2
  linear_combination hr

theorem publicBatchWrapper86_f15770 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 976 15) = a (.wire 82 35) * a (.virt 16056) := by
  have c60435 := (publicBatchWrapper86_copies1888 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60436 := (publicBatchWrapper86_copies1888 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60437 := (publicBatchWrapper86_copies1888 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_976_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row976 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_976_3
  simp only [← c60435, ← c60436, ← c60437] at e_976_3
  have hr := e_976_3
  linear_combination hr

theorem publicBatchWrapper86_f15771 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 976 19) = a (.wire 82 35) * a (.virt 16057) := by
  have c60438 := (publicBatchWrapper86_copies1888 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60439 := (publicBatchWrapper86_copies1888 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60440 := (publicBatchWrapper86_copies1888 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_976_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row976 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_976_4
  simp only [← c60438, ← c60439, ← c60440] at e_976_4
  have hr := e_976_4
  linear_combination hr

theorem publicBatchWrapper86_f15772 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 976 23) = a (.wire 82 35) * a (.virt 16058) := by
  have c60441 := (publicBatchWrapper86_copies1888 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60442 := (publicBatchWrapper86_copies1888 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60443 := (publicBatchWrapper86_copies1888 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_976_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row976 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_976_5
  simp only [← c60441, ← c60442, ← c60443] at e_976_5
  have hr := e_976_5
  linear_combination hr

theorem publicBatchWrapper86_f15773 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 976 27) = a (.wire 82 35) * a (.virt 16059) := by
  have c60444 := (publicBatchWrapper86_copies1888 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60445 := (publicBatchWrapper86_copies1888 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60446 := (publicBatchWrapper86_copies1888 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_976_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row976 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_976_6
  simp only [← c60444, ← c60445, ← c60446] at e_976_6
  have hr := e_976_6
  linear_combination hr

theorem publicBatchWrapper86_f15774 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 976 31) = a (.wire 82 35) * a (.virt 16060) := by
  have c60447 := (publicBatchWrapper86_copies1888 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c60448 := (publicBatchWrapper86_copies1889 a h).1
  have c60449 := (publicBatchWrapper86_copies1889 a h).2.1
  have e_976_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row976 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_976_7
  simp only [← c60447, ← c60448, ← c60449] at e_976_7
  have hr := e_976_7
  linear_combination hr

theorem publicBatchWrapper86_f15775 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 976 35) = a (.wire 82 35) * a (.virt 16061) := by
  have c60450 := (publicBatchWrapper86_copies1889 a h).2.2.1
  have c60451 := (publicBatchWrapper86_copies1889 a h).2.2.2.1
  have c60452 := (publicBatchWrapper86_copies1889 a h).2.2.2.2.1
  have e_976_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row976 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_976_8
  simp only [← c60450, ← c60451, ← c60452] at e_976_8
  have hr := e_976_8
  linear_combination hr

theorem publicBatchWrapper86_f15776 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 976 39) = a (.wire 82 35) * a (.virt 16062) := by
  have c60453 := (publicBatchWrapper86_copies1889 a h).2.2.2.2.2.1
  have c60454 := (publicBatchWrapper86_copies1889 a h).2.2.2.2.2.2.1
  have c60455 := (publicBatchWrapper86_copies1889 a h).2.2.2.2.2.2.2.1
  have e_976_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row976 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_976_9
  simp only [← c60453, ← c60454, ← c60455] at e_976_9
  have hr := e_976_9
  linear_combination hr

theorem publicBatchWrapper86_f15777 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 976 43) = a (.wire 82 35) * a (.virt 16063) := by
  have c60456 := (publicBatchWrapper86_copies1889 a h).2.2.2.2.2.2.2.2.1
  have c60457 := (publicBatchWrapper86_copies1889 a h).2.2.2.2.2.2.2.2.2.1
  have c60458 := (publicBatchWrapper86_copies1889 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_976_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row976 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_976_10
  simp only [← c60456, ← c60457, ← c60458] at e_976_10
  have hr := e_976_10
  linear_combination hr

theorem publicBatchWrapper86_f15778 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 976 47) = a (.wire 82 35) * a (.virt 16064) := by
  have c60459 := (publicBatchWrapper86_copies1889 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c60460 := (publicBatchWrapper86_copies1889 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60461 := (publicBatchWrapper86_copies1889 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_976_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row976 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_976_11
  simp only [← c60459, ← c60460, ← c60461] at e_976_11
  have hr := e_976_11
  linear_combination hr

theorem publicBatchWrapper86_f15779 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 976 51) = a (.wire 82 35) * a (.virt 16065) := by
  have c60462 := (publicBatchWrapper86_copies1889 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60463 := (publicBatchWrapper86_copies1889 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60464 := (publicBatchWrapper86_copies1889 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_976_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row976 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_976_12
  simp only [← c60462, ← c60463, ← c60464] at e_976_12
  have hr := e_976_12
  linear_combination hr

theorem publicBatchWrapper86_f15780 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 976 55) = a (.wire 82 35) * a (.virt 16066) := by
  have c60465 := (publicBatchWrapper86_copies1889 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60466 := (publicBatchWrapper86_copies1889 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60467 := (publicBatchWrapper86_copies1889 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_976_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row976 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_976_13
  simp only [← c60465, ← c60466, ← c60467] at e_976_13
  have hr := e_976_13
  linear_combination hr

theorem publicBatchWrapper86_f15781 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 976 59) = a (.wire 82 35) * a (.virt 16067) := by
  have c60468 := (publicBatchWrapper86_copies1889 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60469 := (publicBatchWrapper86_copies1889 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60470 := (publicBatchWrapper86_copies1889 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_976_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row976 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_976_14
  simp only [← c60468, ← c60469, ← c60470] at e_976_14
  have hr := e_976_14
  linear_combination hr

theorem publicBatchWrapper86_f15782 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 976 63) = a (.wire 82 35) * a (.virt 16068) := by
  have c60471 := (publicBatchWrapper86_copies1889 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60472 := (publicBatchWrapper86_copies1889 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60473 := (publicBatchWrapper86_copies1889 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_976_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row976 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_976_15
  simp only [← c60471, ← c60472, ← c60473] at e_976_15
  have hr := e_976_15
  linear_combination hr

theorem publicBatchWrapper86_f15783 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 976 67) = a (.wire 82 35) * a (.virt 16069) := by
  have c60474 := (publicBatchWrapper86_copies1889 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60475 := (publicBatchWrapper86_copies1889 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60476 := (publicBatchWrapper86_copies1889 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_976_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row976 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_976_16
  simp only [← c60474, ← c60475, ← c60476] at e_976_16
  have hr := e_976_16
  linear_combination hr

theorem publicBatchWrapper86_f15784 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 976 71) = a (.wire 82 35) * a (.virt 16070) := by
  have c60477 := (publicBatchWrapper86_copies1889 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60478 := (publicBatchWrapper86_copies1889 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60479 := (publicBatchWrapper86_copies1889 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_976_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row976 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_976_17
  simp only [← c60477, ← c60478, ← c60479] at e_976_17
  have hr := e_976_17
  linear_combination hr

theorem publicBatchWrapper86_f15785 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 976 75) = a (.wire 82 35) * a (.virt 16071) := by
  have c60480 := (publicBatchWrapper86_copies1890 a h).1
  have c60481 := (publicBatchWrapper86_copies1890 a h).2.1
  have c60482 := (publicBatchWrapper86_copies1890 a h).2.2.1
  have e_976_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row976 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_976_18
  simp only [← c60480, ← c60481, ← c60482] at e_976_18
  have hr := e_976_18
  linear_combination hr

theorem publicBatchWrapper86_f15786 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 976 79) = a (.wire 82 35) * a (.virt 16072) := by
  have c60483 := (publicBatchWrapper86_copies1890 a h).2.2.2.1
  have c60484 := (publicBatchWrapper86_copies1890 a h).2.2.2.2.1
  have c60485 := (publicBatchWrapper86_copies1890 a h).2.2.2.2.2.1
  have e_976_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row976 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_976_19
  simp only [← c60483, ← c60484, ← c60485] at e_976_19
  have hr := e_976_19
  linear_combination hr

theorem publicBatchWrapper86_f15787 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 977 3) = a (.wire 82 35) * a (.virt 16073) := by
  have c60486 := (publicBatchWrapper86_copies1890 a h).2.2.2.2.2.2.1
  have c60487 := (publicBatchWrapper86_copies1890 a h).2.2.2.2.2.2.2.1
  have c60488 := (publicBatchWrapper86_copies1890 a h).2.2.2.2.2.2.2.2.1
  have e_977_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row977 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_977_0
  simp only [← c60486, ← c60487, ← c60488] at e_977_0
  have hr := e_977_0
  linear_combination hr

theorem publicBatchWrapper86_f15788 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 977 7) = a (.wire 82 35) * a (.virt 16074) := by
  have c60489 := (publicBatchWrapper86_copies1890 a h).2.2.2.2.2.2.2.2.2.1
  have c60490 := (publicBatchWrapper86_copies1890 a h).2.2.2.2.2.2.2.2.2.2.1
  have c60491 := (publicBatchWrapper86_copies1890 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_977_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row977 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_977_1
  simp only [← c60489, ← c60490, ← c60491] at e_977_1
  have hr := e_977_1
  linear_combination hr

theorem publicBatchWrapper86_f15789 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 977 11) = a (.wire 82 35) * a (.virt 16075) := by
  have c60492 := (publicBatchWrapper86_copies1890 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60493 := (publicBatchWrapper86_copies1890 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60494 := (publicBatchWrapper86_copies1890 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_977_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row977 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_977_2
  simp only [← c60492, ← c60493, ← c60494] at e_977_2
  have hr := e_977_2
  linear_combination hr

theorem publicBatchWrapper86_f15790 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 977 15) = a (.wire 82 35) * a (.virt 16076) := by
  have c60495 := (publicBatchWrapper86_copies1890 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60496 := (publicBatchWrapper86_copies1890 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60497 := (publicBatchWrapper86_copies1890 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_977_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row977 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_977_3
  simp only [← c60495, ← c60496, ← c60497] at e_977_3
  have hr := e_977_3
  linear_combination hr

theorem publicBatchWrapper86_f15791 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 977 19) = a (.wire 82 35) * a (.virt 16077) := by
  have c60498 := (publicBatchWrapper86_copies1890 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60499 := (publicBatchWrapper86_copies1890 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60500 := (publicBatchWrapper86_copies1890 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_977_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row977 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_977_4
  simp only [← c60498, ← c60499, ← c60500] at e_977_4
  have hr := e_977_4
  linear_combination hr

theorem publicBatchWrapper86_f15792 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 977 23) = a (.wire 82 35) * a (.virt 16078) := by
  have c60501 := (publicBatchWrapper86_copies1890 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60502 := (publicBatchWrapper86_copies1890 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60503 := (publicBatchWrapper86_copies1890 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_977_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row977 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_977_5
  simp only [← c60501, ← c60502, ← c60503] at e_977_5
  have hr := e_977_5
  linear_combination hr

theorem publicBatchWrapper86_f15793 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 977 27) = a (.wire 82 35) * a (.virt 16079) := by
  have c60504 := (publicBatchWrapper86_copies1890 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60505 := (publicBatchWrapper86_copies1890 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60506 := (publicBatchWrapper86_copies1890 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_977_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row977 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_977_6
  simp only [← c60504, ← c60505, ← c60506] at e_977_6
  have hr := e_977_6
  linear_combination hr

theorem publicBatchWrapper86_f15794 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 977 31) = a (.wire 82 35) * a (.virt 16080) := by
  have c60507 := (publicBatchWrapper86_copies1890 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60508 := (publicBatchWrapper86_copies1890 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60509 := (publicBatchWrapper86_copies1890 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_977_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row977 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_977_7
  simp only [← c60507, ← c60508, ← c60509] at e_977_7
  have hr := e_977_7
  linear_combination hr

theorem publicBatchWrapper86_f15795 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 977 35) = a (.wire 82 35) * a (.virt 16081) := by
  have c60510 := (publicBatchWrapper86_copies1890 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60511 := (publicBatchWrapper86_copies1890 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c60512 := (publicBatchWrapper86_copies1891 a h).1
  have e_977_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row977 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_977_8
  simp only [← c60510, ← c60511, ← c60512] at e_977_8
  have hr := e_977_8
  linear_combination hr

theorem publicBatchWrapper86_f15796 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 977 39) = a (.wire 82 35) * a (.virt 16082) := by
  have c60513 := (publicBatchWrapper86_copies1891 a h).2.1
  have c60514 := (publicBatchWrapper86_copies1891 a h).2.2.1
  have c60515 := (publicBatchWrapper86_copies1891 a h).2.2.2.1
  have e_977_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row977 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_977_9
  simp only [← c60513, ← c60514, ← c60515] at e_977_9
  have hr := e_977_9
  linear_combination hr

theorem publicBatchWrapper86_f15797 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 977 43) = a (.wire 82 35) * a (.virt 16083) := by
  have c60516 := (publicBatchWrapper86_copies1891 a h).2.2.2.2.1
  have c60517 := (publicBatchWrapper86_copies1891 a h).2.2.2.2.2.1
  have c60518 := (publicBatchWrapper86_copies1891 a h).2.2.2.2.2.2.1
  have e_977_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row977 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_977_10
  simp only [← c60516, ← c60517, ← c60518] at e_977_10
  have hr := e_977_10
  linear_combination hr

theorem publicBatchWrapper86_f15798 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 977 47) = a (.wire 82 35) * a (.virt 16084) := by
  have c60519 := (publicBatchWrapper86_copies1891 a h).2.2.2.2.2.2.2.1
  have c60520 := (publicBatchWrapper86_copies1891 a h).2.2.2.2.2.2.2.2.1
  have c60521 := (publicBatchWrapper86_copies1891 a h).2.2.2.2.2.2.2.2.2.1
  have e_977_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row977 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_977_11
  simp only [← c60519, ← c60520, ← c60521] at e_977_11
  have hr := e_977_11
  linear_combination hr

theorem publicBatchWrapper86_f15799 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 977 51) = a (.wire 82 35) * a (.virt 16085) := by
  have c60522 := (publicBatchWrapper86_copies1891 a h).2.2.2.2.2.2.2.2.2.2.1
  have c60523 := (publicBatchWrapper86_copies1891 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c60524 := (publicBatchWrapper86_copies1891 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_977_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row977 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_977_12
  simp only [← c60522, ← c60523, ← c60524] at e_977_12
  have hr := e_977_12
  linear_combination hr

theorem publicBatchWrapper86_f15800 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 977 55) = a (.wire 82 35) * a (.virt 16086) := by
  have c60525 := (publicBatchWrapper86_copies1891 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60526 := (publicBatchWrapper86_copies1891 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60527 := (publicBatchWrapper86_copies1891 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_977_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row977 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_977_13
  simp only [← c60525, ← c60526, ← c60527] at e_977_13
  have hr := e_977_13
  linear_combination hr

theorem publicBatchWrapper86_f15801 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 977 59) = a (.wire 82 35) * a (.virt 16087) := by
  have c60528 := (publicBatchWrapper86_copies1891 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60529 := (publicBatchWrapper86_copies1891 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60530 := (publicBatchWrapper86_copies1891 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_977_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row977 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_977_14
  simp only [← c60528, ← c60529, ← c60530] at e_977_14
  have hr := e_977_14
  linear_combination hr

theorem publicBatchWrapper86_f15802 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 977 63) = a (.wire 82 35) * a (.virt 16088) := by
  have c60531 := (publicBatchWrapper86_copies1891 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60532 := (publicBatchWrapper86_copies1891 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60533 := (publicBatchWrapper86_copies1891 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_977_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row977 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_977_15
  simp only [← c60531, ← c60532, ← c60533] at e_977_15
  have hr := e_977_15
  linear_combination hr

theorem publicBatchWrapper86_f15803 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 977 67) = a (.wire 82 35) * a (.virt 16089) := by
  have c60534 := (publicBatchWrapper86_copies1891 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60535 := (publicBatchWrapper86_copies1891 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60536 := (publicBatchWrapper86_copies1891 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_977_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row977 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_977_16
  simp only [← c60534, ← c60535, ← c60536] at e_977_16
  have hr := e_977_16
  linear_combination hr

theorem publicBatchWrapper86_f15804 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 977 71) = a (.wire 82 35) * a (.virt 16090) := by
  have c60537 := (publicBatchWrapper86_copies1891 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60538 := (publicBatchWrapper86_copies1891 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60539 := (publicBatchWrapper86_copies1891 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_977_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row977 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_977_17
  simp only [← c60537, ← c60538, ← c60539] at e_977_17
  have hr := e_977_17
  linear_combination hr

theorem publicBatchWrapper86_f15805 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 977 75) = a (.wire 82 35) * a (.virt 16091) := by
  have c60540 := (publicBatchWrapper86_copies1891 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60541 := (publicBatchWrapper86_copies1891 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60542 := (publicBatchWrapper86_copies1891 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_977_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row977 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_977_18
  simp only [← c60540, ← c60541, ← c60542] at e_977_18
  have hr := e_977_18
  linear_combination hr

theorem publicBatchWrapper86_f15806 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 977 79) = a (.wire 82 35) * a (.virt 16092) := by
  have c60543 := (publicBatchWrapper86_copies1891 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c60544 := (publicBatchWrapper86_copies1892 a h).1
  have c60545 := (publicBatchWrapper86_copies1892 a h).2.1
  have e_977_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row977 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_977_19
  simp only [← c60543, ← c60544, ← c60545] at e_977_19
  have hr := e_977_19
  linear_combination hr

theorem publicBatchWrapper86_f15807 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 978 3) = a (.wire 82 35) * a (.virt 16093) := by
  have c60546 := (publicBatchWrapper86_copies1892 a h).2.2.1
  have c60547 := (publicBatchWrapper86_copies1892 a h).2.2.2.1
  have c60548 := (publicBatchWrapper86_copies1892 a h).2.2.2.2.1
  have e_978_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row978 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_978_0
  simp only [← c60546, ← c60547, ← c60548] at e_978_0
  have hr := e_978_0
  linear_combination hr

theorem publicBatchWrapper86_f15808 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 978 7) = a (.wire 82 35) * a (.virt 16094) := by
  have c60549 := (publicBatchWrapper86_copies1892 a h).2.2.2.2.2.1
  have c60550 := (publicBatchWrapper86_copies1892 a h).2.2.2.2.2.2.1
  have c60551 := (publicBatchWrapper86_copies1892 a h).2.2.2.2.2.2.2.1
  have e_978_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row978 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_978_1
  simp only [← c60549, ← c60550, ← c60551] at e_978_1
  have hr := e_978_1
  linear_combination hr

theorem publicBatchWrapper86_f15809 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 978 11) = a (.wire 82 35) * a (.virt 16095) := by
  have c60552 := (publicBatchWrapper86_copies1892 a h).2.2.2.2.2.2.2.2.1
  have c60553 := (publicBatchWrapper86_copies1892 a h).2.2.2.2.2.2.2.2.2.1
  have c60554 := (publicBatchWrapper86_copies1892 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_978_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row978 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_978_2
  simp only [← c60552, ← c60553, ← c60554] at e_978_2
  have hr := e_978_2
  linear_combination hr

theorem publicBatchWrapper86_f15810 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 978 15) = a (.wire 82 35) * a (.virt 16096) := by
  have c60555 := (publicBatchWrapper86_copies1892 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c60556 := (publicBatchWrapper86_copies1892 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60557 := (publicBatchWrapper86_copies1892 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_978_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row978 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_978_3
  simp only [← c60555, ← c60556, ← c60557] at e_978_3
  have hr := e_978_3
  linear_combination hr

theorem publicBatchWrapper86_f15811 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 978 19) = a (.wire 82 35) * a (.virt 16097) := by
  have c60558 := (publicBatchWrapper86_copies1892 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60559 := (publicBatchWrapper86_copies1892 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60560 := (publicBatchWrapper86_copies1892 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_978_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row978 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_978_4
  simp only [← c60558, ← c60559, ← c60560] at e_978_4
  have hr := e_978_4
  linear_combination hr

theorem publicBatchWrapper86_f15812 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 978 23) = a (.wire 82 35) * a (.virt 16098) := by
  have c60561 := (publicBatchWrapper86_copies1892 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60562 := (publicBatchWrapper86_copies1892 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60563 := (publicBatchWrapper86_copies1892 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_978_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row978 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_978_5
  simp only [← c60561, ← c60562, ← c60563] at e_978_5
  have hr := e_978_5
  linear_combination hr

theorem publicBatchWrapper86_f15813 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 978 27) = a (.wire 82 35) * a (.virt 16099) := by
  have c60564 := (publicBatchWrapper86_copies1892 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60565 := (publicBatchWrapper86_copies1892 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60566 := (publicBatchWrapper86_copies1892 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_978_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row978 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_978_6
  simp only [← c60564, ← c60565, ← c60566] at e_978_6
  have hr := e_978_6
  linear_combination hr

theorem publicBatchWrapper86_f15814 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 978 31) = a (.wire 82 35) * a (.virt 16100) := by
  have c60567 := (publicBatchWrapper86_copies1892 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60568 := (publicBatchWrapper86_copies1892 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60569 := (publicBatchWrapper86_copies1892 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_978_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row978 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_978_7
  simp only [← c60567, ← c60568, ← c60569] at e_978_7
  have hr := e_978_7
  linear_combination hr

theorem publicBatchWrapper86_f15815 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 978 35) = a (.wire 82 35) * a (.virt 16101) := by
  have c60570 := (publicBatchWrapper86_copies1892 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60571 := (publicBatchWrapper86_copies1892 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60572 := (publicBatchWrapper86_copies1892 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_978_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row978 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_978_8
  simp only [← c60570, ← c60571, ← c60572] at e_978_8
  have hr := e_978_8
  linear_combination hr

theorem publicBatchWrapper86_f15816 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 978 39) = a (.wire 82 35) * a (.virt 16102) := by
  have c60573 := (publicBatchWrapper86_copies1892 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60574 := (publicBatchWrapper86_copies1892 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60575 := (publicBatchWrapper86_copies1892 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_978_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row978 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_978_9
  simp only [← c60573, ← c60574, ← c60575] at e_978_9
  have hr := e_978_9
  linear_combination hr

theorem publicBatchWrapper86_f15817 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 978 43) = a (.wire 82 35) * a (.virt 16103) := by
  have c60576 := (publicBatchWrapper86_copies1893 a h).1
  have c60577 := (publicBatchWrapper86_copies1893 a h).2.1
  have c60578 := (publicBatchWrapper86_copies1893 a h).2.2.1
  have e_978_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row978 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_978_10
  simp only [← c60576, ← c60577, ← c60578] at e_978_10
  have hr := e_978_10
  linear_combination hr

theorem publicBatchWrapper86_f15818 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 978 47) = a (.wire 82 35) * a (.virt 16104) := by
  have c60579 := (publicBatchWrapper86_copies1893 a h).2.2.2.1
  have c60580 := (publicBatchWrapper86_copies1893 a h).2.2.2.2.1
  have c60581 := (publicBatchWrapper86_copies1893 a h).2.2.2.2.2.1
  have e_978_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row978 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_978_11
  simp only [← c60579, ← c60580, ← c60581] at e_978_11
  have hr := e_978_11
  linear_combination hr

theorem publicBatchWrapper86_f15819 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 978 51) = a (.wire 82 35) * a (.virt 16105) := by
  have c60582 := (publicBatchWrapper86_copies1893 a h).2.2.2.2.2.2.1
  have c60583 := (publicBatchWrapper86_copies1893 a h).2.2.2.2.2.2.2.1
  have c60584 := (publicBatchWrapper86_copies1893 a h).2.2.2.2.2.2.2.2.1
  have e_978_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row978 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_978_12
  simp only [← c60582, ← c60583, ← c60584] at e_978_12
  have hr := e_978_12
  linear_combination hr

theorem publicBatchWrapper86_f15820 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 978 55) = a (.wire 82 35) * a (.virt 16106) := by
  have c60585 := (publicBatchWrapper86_copies1893 a h).2.2.2.2.2.2.2.2.2.1
  have c60586 := (publicBatchWrapper86_copies1893 a h).2.2.2.2.2.2.2.2.2.2.1
  have c60587 := (publicBatchWrapper86_copies1893 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_978_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row978 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_978_13
  simp only [← c60585, ← c60586, ← c60587] at e_978_13
  have hr := e_978_13
  linear_combination hr

theorem publicBatchWrapper86_f15821 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 978 59) = a (.wire 82 35) * a (.virt 16107) := by
  have c60588 := (publicBatchWrapper86_copies1893 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60589 := (publicBatchWrapper86_copies1893 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60590 := (publicBatchWrapper86_copies1893 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_978_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row978 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_978_14
  simp only [← c60588, ← c60589, ← c60590] at e_978_14
  have hr := e_978_14
  linear_combination hr

theorem publicBatchWrapper86_f15822 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 978 63) = a (.wire 82 35) * a (.virt 16108) := by
  have c60591 := (publicBatchWrapper86_copies1893 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60592 := (publicBatchWrapper86_copies1893 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60593 := (publicBatchWrapper86_copies1893 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_978_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row978 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_978_15
  simp only [← c60591, ← c60592, ← c60593] at e_978_15
  have hr := e_978_15
  linear_combination hr

theorem publicBatchWrapper86_f15823 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 978 67) = a (.wire 82 35) * a (.virt 16109) := by
  have c60594 := (publicBatchWrapper86_copies1893 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60595 := (publicBatchWrapper86_copies1893 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60596 := (publicBatchWrapper86_copies1893 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_978_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row978 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_978_16
  simp only [← c60594, ← c60595, ← c60596] at e_978_16
  have hr := e_978_16
  linear_combination hr

theorem publicBatchWrapper86_f15824 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 978 71) = a (.wire 82 35) * a (.virt 16110) := by
  have c60597 := (publicBatchWrapper86_copies1893 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60598 := (publicBatchWrapper86_copies1893 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60599 := (publicBatchWrapper86_copies1893 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_978_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row978 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_978_17
  simp only [← c60597, ← c60598, ← c60599] at e_978_17
  have hr := e_978_17
  linear_combination hr

theorem publicBatchWrapper86_f15825 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 978 75) = a (.wire 82 35) * a (.virt 16111) := by
  have c60600 := (publicBatchWrapper86_copies1893 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60601 := (publicBatchWrapper86_copies1893 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60602 := (publicBatchWrapper86_copies1893 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_978_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row978 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_978_18
  simp only [← c60600, ← c60601, ← c60602] at e_978_18
  have hr := e_978_18
  linear_combination hr

end Plonky2Spec.Generated
