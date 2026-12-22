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

theorem publicBatchWrapper86_f13826 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 878 79) = a (.wire 71 3) * a (.virt 13632) := by
  have c54603 := (publicBatchWrapper86_copies1706 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c54604 := (publicBatchWrapper86_copies1706 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54605 := (publicBatchWrapper86_copies1706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_878_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row878 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_878_19
  simp only [← c54603, ← c54604, ← c54605] at e_878_19
  have hr := e_878_19
  linear_combination hr

theorem publicBatchWrapper86_f13827 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 879 3) = a (.wire 71 3) * a (.virt 13633) := by
  have c54606 := (publicBatchWrapper86_copies1706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54607 := (publicBatchWrapper86_copies1706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54608 := (publicBatchWrapper86_copies1706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_879_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row879 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_879_0
  simp only [← c54606, ← c54607, ← c54608] at e_879_0
  have hr := e_879_0
  linear_combination hr

theorem publicBatchWrapper86_f13828 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 879 7) = a (.wire 71 3) * a (.virt 13634) := by
  have c54609 := (publicBatchWrapper86_copies1706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54610 := (publicBatchWrapper86_copies1706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54611 := (publicBatchWrapper86_copies1706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_879_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row879 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_879_1
  simp only [← c54609, ← c54610, ← c54611] at e_879_1
  have hr := e_879_1
  linear_combination hr

theorem publicBatchWrapper86_f13829 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 879 11) = a (.wire 71 3) * a (.virt 13635) := by
  have c54612 := (publicBatchWrapper86_copies1706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54613 := (publicBatchWrapper86_copies1706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54614 := (publicBatchWrapper86_copies1706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_879_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row879 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_879_2
  simp only [← c54612, ← c54613, ← c54614] at e_879_2
  have hr := e_879_2
  linear_combination hr

theorem publicBatchWrapper86_f13830 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 879 15) = a (.wire 71 3) * a (.virt 13636) := by
  have c54615 := (publicBatchWrapper86_copies1706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54616 := (publicBatchWrapper86_copies1706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54617 := (publicBatchWrapper86_copies1706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_879_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row879 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_879_3
  simp only [← c54615, ← c54616, ← c54617] at e_879_3
  have hr := e_879_3
  linear_combination hr

theorem publicBatchWrapper86_f13831 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 879 19) = a (.wire 71 3) * a (.virt 13637) := by
  have c54618 := (publicBatchWrapper86_copies1706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54619 := (publicBatchWrapper86_copies1706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54620 := (publicBatchWrapper86_copies1706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_879_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row879 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_879_4
  simp only [← c54618, ← c54619, ← c54620] at e_879_4
  have hr := e_879_4
  linear_combination hr

theorem publicBatchWrapper86_f13832 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 879 23) = a (.wire 71 3) * a (.virt 13638) := by
  have c54621 := (publicBatchWrapper86_copies1706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54622 := (publicBatchWrapper86_copies1706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54623 := (publicBatchWrapper86_copies1706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_879_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row879 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_879_5
  simp only [← c54621, ← c54622, ← c54623] at e_879_5
  have hr := e_879_5
  linear_combination hr

theorem publicBatchWrapper86_f13833 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 879 27) = a (.wire 71 3) * a (.virt 13639) := by
  have c54624 := (publicBatchWrapper86_copies1707 a h).1
  have c54625 := (publicBatchWrapper86_copies1707 a h).2.1
  have c54626 := (publicBatchWrapper86_copies1707 a h).2.2.1
  have e_879_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row879 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_879_6
  simp only [← c54624, ← c54625, ← c54626] at e_879_6
  have hr := e_879_6
  linear_combination hr

theorem publicBatchWrapper86_f13834 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 879 31) = a (.wire 71 3) * a (.virt 13640) := by
  have c54627 := (publicBatchWrapper86_copies1707 a h).2.2.2.1
  have c54628 := (publicBatchWrapper86_copies1707 a h).2.2.2.2.1
  have c54629 := (publicBatchWrapper86_copies1707 a h).2.2.2.2.2.1
  have e_879_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row879 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_879_7
  simp only [← c54627, ← c54628, ← c54629] at e_879_7
  have hr := e_879_7
  linear_combination hr

theorem publicBatchWrapper86_f13835 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 879 35) = a (.wire 71 3) * a (.virt 13641) := by
  have c54630 := (publicBatchWrapper86_copies1707 a h).2.2.2.2.2.2.1
  have c54631 := (publicBatchWrapper86_copies1707 a h).2.2.2.2.2.2.2.1
  have c54632 := (publicBatchWrapper86_copies1707 a h).2.2.2.2.2.2.2.2.1
  have e_879_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row879 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_879_8
  simp only [← c54630, ← c54631, ← c54632] at e_879_8
  have hr := e_879_8
  linear_combination hr

theorem publicBatchWrapper86_f13836 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 879 39) = a (.wire 71 3) * a (.virt 13642) := by
  have c54633 := (publicBatchWrapper86_copies1707 a h).2.2.2.2.2.2.2.2.2.1
  have c54634 := (publicBatchWrapper86_copies1707 a h).2.2.2.2.2.2.2.2.2.2.1
  have c54635 := (publicBatchWrapper86_copies1707 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_879_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row879 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_879_9
  simp only [← c54633, ← c54634, ← c54635] at e_879_9
  have hr := e_879_9
  linear_combination hr

theorem publicBatchWrapper86_f13837 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 879 43) = a (.wire 71 3) * a (.virt 13643) := by
  have c54636 := (publicBatchWrapper86_copies1707 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54637 := (publicBatchWrapper86_copies1707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54638 := (publicBatchWrapper86_copies1707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_879_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row879 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_879_10
  simp only [← c54636, ← c54637, ← c54638] at e_879_10
  have hr := e_879_10
  linear_combination hr

theorem publicBatchWrapper86_f13838 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 879 47) = a (.wire 71 3) * a (.virt 13644) := by
  have c54639 := (publicBatchWrapper86_copies1707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54640 := (publicBatchWrapper86_copies1707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54641 := (publicBatchWrapper86_copies1707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_879_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row879 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_879_11
  simp only [← c54639, ← c54640, ← c54641] at e_879_11
  have hr := e_879_11
  linear_combination hr

theorem publicBatchWrapper86_f13839 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 879 51) = a (.wire 71 3) * a (.virt 13645) := by
  have c54642 := (publicBatchWrapper86_copies1707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54643 := (publicBatchWrapper86_copies1707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54644 := (publicBatchWrapper86_copies1707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_879_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row879 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_879_12
  simp only [← c54642, ← c54643, ← c54644] at e_879_12
  have hr := e_879_12
  linear_combination hr

theorem publicBatchWrapper86_f13840 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 879 55) = a (.wire 71 3) * a (.virt 13646) := by
  have c54645 := (publicBatchWrapper86_copies1707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54646 := (publicBatchWrapper86_copies1707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54647 := (publicBatchWrapper86_copies1707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_879_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row879 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_879_13
  simp only [← c54645, ← c54646, ← c54647] at e_879_13
  have hr := e_879_13
  linear_combination hr

theorem publicBatchWrapper86_f13841 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 879 59) = a (.wire 71 3) * a (.virt 13647) := by
  have c54648 := (publicBatchWrapper86_copies1707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54649 := (publicBatchWrapper86_copies1707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54650 := (publicBatchWrapper86_copies1707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_879_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row879 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_879_14
  simp only [← c54648, ← c54649, ← c54650] at e_879_14
  have hr := e_879_14
  linear_combination hr

theorem publicBatchWrapper86_f13842 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 879 63) = a (.wire 71 3) * a (.virt 13648) := by
  have c54651 := (publicBatchWrapper86_copies1707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54652 := (publicBatchWrapper86_copies1707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54653 := (publicBatchWrapper86_copies1707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_879_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row879 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_879_15
  simp only [← c54651, ← c54652, ← c54653] at e_879_15
  have hr := e_879_15
  linear_combination hr

theorem publicBatchWrapper86_f13843 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 879 67) = a (.wire 71 3) * a (.virt 13649) := by
  have c54654 := (publicBatchWrapper86_copies1707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54655 := (publicBatchWrapper86_copies1707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c54656 := (publicBatchWrapper86_copies1708 a h).1
  have e_879_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row879 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_879_16
  simp only [← c54654, ← c54655, ← c54656] at e_879_16
  have hr := e_879_16
  linear_combination hr

theorem publicBatchWrapper86_f13844 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 879 71) = a (.wire 71 3) * a (.virt 13650) := by
  have c54657 := (publicBatchWrapper86_copies1708 a h).2.1
  have c54658 := (publicBatchWrapper86_copies1708 a h).2.2.1
  have c54659 := (publicBatchWrapper86_copies1708 a h).2.2.2.1
  have e_879_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row879 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_879_17
  simp only [← c54657, ← c54658, ← c54659] at e_879_17
  have hr := e_879_17
  linear_combination hr

theorem publicBatchWrapper86_f13845 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 879 75) = a (.wire 71 3) * a (.virt 13651) := by
  have c54660 := (publicBatchWrapper86_copies1708 a h).2.2.2.2.1
  have c54661 := (publicBatchWrapper86_copies1708 a h).2.2.2.2.2.1
  have c54662 := (publicBatchWrapper86_copies1708 a h).2.2.2.2.2.2.1
  have e_879_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row879 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_879_18
  simp only [← c54660, ← c54661, ← c54662] at e_879_18
  have hr := e_879_18
  linear_combination hr

theorem publicBatchWrapper86_f13846 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 879 79) = a (.wire 71 3) * a (.virt 13652) := by
  have c54663 := (publicBatchWrapper86_copies1708 a h).2.2.2.2.2.2.2.1
  have c54664 := (publicBatchWrapper86_copies1708 a h).2.2.2.2.2.2.2.2.1
  have c54665 := (publicBatchWrapper86_copies1708 a h).2.2.2.2.2.2.2.2.2.1
  have e_879_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row879 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_879_19
  simp only [← c54663, ← c54664, ← c54665] at e_879_19
  have hr := e_879_19
  linear_combination hr

theorem publicBatchWrapper86_f13847 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 880 3) = a (.wire 71 3) * a (.virt 13653) := by
  have c54666 := (publicBatchWrapper86_copies1708 a h).2.2.2.2.2.2.2.2.2.2.1
  have c54667 := (publicBatchWrapper86_copies1708 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c54668 := (publicBatchWrapper86_copies1708 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_880_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row880 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_880_0
  simp only [← c54666, ← c54667, ← c54668] at e_880_0
  have hr := e_880_0
  linear_combination hr

theorem publicBatchWrapper86_f13848 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 880 7) = a (.wire 71 3) * a (.virt 13654) := by
  have c54669 := (publicBatchWrapper86_copies1708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54670 := (publicBatchWrapper86_copies1708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54671 := (publicBatchWrapper86_copies1708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_880_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row880 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_880_1
  simp only [← c54669, ← c54670, ← c54671] at e_880_1
  have hr := e_880_1
  linear_combination hr

theorem publicBatchWrapper86_f13849 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 880 11) = a (.wire 71 3) * a (.virt 13655) := by
  have c54672 := (publicBatchWrapper86_copies1708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54673 := (publicBatchWrapper86_copies1708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54674 := (publicBatchWrapper86_copies1708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_880_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row880 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_880_2
  simp only [← c54672, ← c54673, ← c54674] at e_880_2
  have hr := e_880_2
  linear_combination hr

theorem publicBatchWrapper86_f13850 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 880 15) = a (.wire 71 3) * a (.virt 13656) := by
  have c54675 := (publicBatchWrapper86_copies1708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54676 := (publicBatchWrapper86_copies1708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54677 := (publicBatchWrapper86_copies1708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_880_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row880 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_880_3
  simp only [← c54675, ← c54676, ← c54677] at e_880_3
  have hr := e_880_3
  linear_combination hr

theorem publicBatchWrapper86_f13851 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 880 19) = a (.wire 71 3) * a (.virt 13657) := by
  have c54678 := (publicBatchWrapper86_copies1708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54679 := (publicBatchWrapper86_copies1708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54680 := (publicBatchWrapper86_copies1708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_880_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row880 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_880_4
  simp only [← c54678, ← c54679, ← c54680] at e_880_4
  have hr := e_880_4
  linear_combination hr

theorem publicBatchWrapper86_f13852 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 880 23) = a (.wire 71 3) * a (.virt 13658) := by
  have c54681 := (publicBatchWrapper86_copies1708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54682 := (publicBatchWrapper86_copies1708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54683 := (publicBatchWrapper86_copies1708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_880_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row880 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_880_5
  simp only [← c54681, ← c54682, ← c54683] at e_880_5
  have hr := e_880_5
  linear_combination hr

theorem publicBatchWrapper86_f13853 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 880 27) = a (.wire 71 3) * a (.virt 13659) := by
  have c54684 := (publicBatchWrapper86_copies1708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54685 := (publicBatchWrapper86_copies1708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54686 := (publicBatchWrapper86_copies1708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_880_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row880 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_880_6
  simp only [← c54684, ← c54685, ← c54686] at e_880_6
  have hr := e_880_6
  linear_combination hr

theorem publicBatchWrapper86_f13854 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 880 31) = a (.wire 71 3) * a (.virt 13660) := by
  have c54687 := (publicBatchWrapper86_copies1708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c54688 := (publicBatchWrapper86_copies1709 a h).1
  have c54689 := (publicBatchWrapper86_copies1709 a h).2.1
  have e_880_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row880 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_880_7
  simp only [← c54687, ← c54688, ← c54689] at e_880_7
  have hr := e_880_7
  linear_combination hr

theorem publicBatchWrapper86_f13855 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 880 35) = a (.wire 71 3) * a (.virt 13661) := by
  have c54690 := (publicBatchWrapper86_copies1709 a h).2.2.1
  have c54691 := (publicBatchWrapper86_copies1709 a h).2.2.2.1
  have c54692 := (publicBatchWrapper86_copies1709 a h).2.2.2.2.1
  have e_880_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row880 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_880_8
  simp only [← c54690, ← c54691, ← c54692] at e_880_8
  have hr := e_880_8
  linear_combination hr

theorem publicBatchWrapper86_f13856 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 880 39) = a (.wire 71 3) * a (.virt 13662) := by
  have c54693 := (publicBatchWrapper86_copies1709 a h).2.2.2.2.2.1
  have c54694 := (publicBatchWrapper86_copies1709 a h).2.2.2.2.2.2.1
  have c54695 := (publicBatchWrapper86_copies1709 a h).2.2.2.2.2.2.2.1
  have e_880_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row880 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_880_9
  simp only [← c54693, ← c54694, ← c54695] at e_880_9
  have hr := e_880_9
  linear_combination hr

theorem publicBatchWrapper86_f13857 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 880 43) = a (.wire 71 3) * a (.virt 13663) := by
  have c54696 := (publicBatchWrapper86_copies1709 a h).2.2.2.2.2.2.2.2.1
  have c54697 := (publicBatchWrapper86_copies1709 a h).2.2.2.2.2.2.2.2.2.1
  have c54698 := (publicBatchWrapper86_copies1709 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_880_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row880 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_880_10
  simp only [← c54696, ← c54697, ← c54698] at e_880_10
  have hr := e_880_10
  linear_combination hr

theorem publicBatchWrapper86_f13858 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 880 47) = a (.wire 71 3) * a (.virt 13664) := by
  have c54699 := (publicBatchWrapper86_copies1709 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c54700 := (publicBatchWrapper86_copies1709 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54701 := (publicBatchWrapper86_copies1709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_880_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row880 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_880_11
  simp only [← c54699, ← c54700, ← c54701] at e_880_11
  have hr := e_880_11
  linear_combination hr

theorem publicBatchWrapper86_f13859 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 880 51) = a (.wire 71 3) * a (.virt 13665) := by
  have c54702 := (publicBatchWrapper86_copies1709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54703 := (publicBatchWrapper86_copies1709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54704 := (publicBatchWrapper86_copies1709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_880_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row880 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_880_12
  simp only [← c54702, ← c54703, ← c54704] at e_880_12
  have hr := e_880_12
  linear_combination hr

theorem publicBatchWrapper86_f13860 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 880 55) = a (.wire 71 3) * a (.virt 13666) := by
  have c54705 := (publicBatchWrapper86_copies1709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54706 := (publicBatchWrapper86_copies1709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54707 := (publicBatchWrapper86_copies1709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_880_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row880 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_880_13
  simp only [← c54705, ← c54706, ← c54707] at e_880_13
  have hr := e_880_13
  linear_combination hr

theorem publicBatchWrapper86_f13861 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 880 59) = a (.wire 71 3) * a (.virt 13667) := by
  have c54708 := (publicBatchWrapper86_copies1709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54709 := (publicBatchWrapper86_copies1709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54710 := (publicBatchWrapper86_copies1709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_880_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row880 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_880_14
  simp only [← c54708, ← c54709, ← c54710] at e_880_14
  have hr := e_880_14
  linear_combination hr

theorem publicBatchWrapper86_f13862 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 880 63) = a (.wire 71 3) * a (.virt 13668) := by
  have c54711 := (publicBatchWrapper86_copies1709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54712 := (publicBatchWrapper86_copies1709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54713 := (publicBatchWrapper86_copies1709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_880_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row880 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_880_15
  simp only [← c54711, ← c54712, ← c54713] at e_880_15
  have hr := e_880_15
  linear_combination hr

theorem publicBatchWrapper86_f13863 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 880 67) = a (.wire 71 3) * a (.virt 13669) := by
  have c54714 := (publicBatchWrapper86_copies1709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54715 := (publicBatchWrapper86_copies1709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54716 := (publicBatchWrapper86_copies1709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_880_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row880 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_880_16
  simp only [← c54714, ← c54715, ← c54716] at e_880_16
  have hr := e_880_16
  linear_combination hr

theorem publicBatchWrapper86_f13864 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 880 71) = a (.wire 71 3) * a (.virt 13670) := by
  have c54717 := (publicBatchWrapper86_copies1709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54718 := (publicBatchWrapper86_copies1709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54719 := (publicBatchWrapper86_copies1709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_880_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row880 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_880_17
  simp only [← c54717, ← c54718, ← c54719] at e_880_17
  have hr := e_880_17
  linear_combination hr

theorem publicBatchWrapper86_f13865 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 880 75) = a (.wire 71 3) * a (.virt 13671) := by
  have c54720 := (publicBatchWrapper86_copies1710 a h).1
  have c54721 := (publicBatchWrapper86_copies1710 a h).2.1
  have c54722 := (publicBatchWrapper86_copies1710 a h).2.2.1
  have e_880_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row880 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_880_18
  simp only [← c54720, ← c54721, ← c54722] at e_880_18
  have hr := e_880_18
  linear_combination hr

theorem publicBatchWrapper86_f13866 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 880 79) = a (.wire 71 3) * a (.virt 13672) := by
  have c54723 := (publicBatchWrapper86_copies1710 a h).2.2.2.1
  have c54724 := (publicBatchWrapper86_copies1710 a h).2.2.2.2.1
  have c54725 := (publicBatchWrapper86_copies1710 a h).2.2.2.2.2.1
  have e_880_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row880 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_880_19
  simp only [← c54723, ← c54724, ← c54725] at e_880_19
  have hr := e_880_19
  linear_combination hr

theorem publicBatchWrapper86_f13867 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 881 3) = a (.wire 71 3) * a (.virt 13673) := by
  have c54726 := (publicBatchWrapper86_copies1710 a h).2.2.2.2.2.2.1
  have c54727 := (publicBatchWrapper86_copies1710 a h).2.2.2.2.2.2.2.1
  have c54728 := (publicBatchWrapper86_copies1710 a h).2.2.2.2.2.2.2.2.1
  have e_881_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row881 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_881_0
  simp only [← c54726, ← c54727, ← c54728] at e_881_0
  have hr := e_881_0
  linear_combination hr

theorem publicBatchWrapper86_f13868 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 881 7) = a (.wire 71 3) * a (.virt 13674) := by
  have c54729 := (publicBatchWrapper86_copies1710 a h).2.2.2.2.2.2.2.2.2.1
  have c54730 := (publicBatchWrapper86_copies1710 a h).2.2.2.2.2.2.2.2.2.2.1
  have c54731 := (publicBatchWrapper86_copies1710 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_881_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row881 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_881_1
  simp only [← c54729, ← c54730, ← c54731] at e_881_1
  have hr := e_881_1
  linear_combination hr

theorem publicBatchWrapper86_f13869 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 881 11) = a (.wire 71 3) * a (.virt 13675) := by
  have c54732 := (publicBatchWrapper86_copies1710 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54733 := (publicBatchWrapper86_copies1710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54734 := (publicBatchWrapper86_copies1710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_881_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row881 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_881_2
  simp only [← c54732, ← c54733, ← c54734] at e_881_2
  have hr := e_881_2
  linear_combination hr

theorem publicBatchWrapper86_f13870 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 881 15) = a (.wire 71 3) * a (.virt 13676) := by
  have c54735 := (publicBatchWrapper86_copies1710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54736 := (publicBatchWrapper86_copies1710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54737 := (publicBatchWrapper86_copies1710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_881_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row881 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_881_3
  simp only [← c54735, ← c54736, ← c54737] at e_881_3
  have hr := e_881_3
  linear_combination hr

theorem publicBatchWrapper86_f13871 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 881 19) = a (.wire 71 3) * a (.virt 13677) := by
  have c54738 := (publicBatchWrapper86_copies1710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54739 := (publicBatchWrapper86_copies1710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54740 := (publicBatchWrapper86_copies1710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_881_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row881 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_881_4
  simp only [← c54738, ← c54739, ← c54740] at e_881_4
  have hr := e_881_4
  linear_combination hr

theorem publicBatchWrapper86_f13872 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 881 23) = a (.wire 71 3) * a (.virt 13678) := by
  have c54741 := (publicBatchWrapper86_copies1710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54742 := (publicBatchWrapper86_copies1710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54743 := (publicBatchWrapper86_copies1710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_881_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row881 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_881_5
  simp only [← c54741, ← c54742, ← c54743] at e_881_5
  have hr := e_881_5
  linear_combination hr

theorem publicBatchWrapper86_f13873 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 881 27) = a (.wire 71 3) * a (.virt 13679) := by
  have c54744 := (publicBatchWrapper86_copies1710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54745 := (publicBatchWrapper86_copies1710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54746 := (publicBatchWrapper86_copies1710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_881_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row881 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_881_6
  simp only [← c54744, ← c54745, ← c54746] at e_881_6
  have hr := e_881_6
  linear_combination hr

theorem publicBatchWrapper86_f13874 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 881 31) = a (.wire 71 3) * a (.virt 13680) := by
  have c54747 := (publicBatchWrapper86_copies1710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54748 := (publicBatchWrapper86_copies1710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54749 := (publicBatchWrapper86_copies1710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_881_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row881 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_881_7
  simp only [← c54747, ← c54748, ← c54749] at e_881_7
  have hr := e_881_7
  linear_combination hr

theorem publicBatchWrapper86_f13875 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 881 35) = a (.wire 71 3) * a (.virt 13681) := by
  have c54750 := (publicBatchWrapper86_copies1710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54751 := (publicBatchWrapper86_copies1710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c54752 := (publicBatchWrapper86_copies1711 a h).1
  have e_881_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row881 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_881_8
  simp only [← c54750, ← c54751, ← c54752] at e_881_8
  have hr := e_881_8
  linear_combination hr

theorem publicBatchWrapper86_f13876 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 881 39) = a (.wire 71 3) * a (.virt 13682) := by
  have c54753 := (publicBatchWrapper86_copies1711 a h).2.1
  have c54754 := (publicBatchWrapper86_copies1711 a h).2.2.1
  have c54755 := (publicBatchWrapper86_copies1711 a h).2.2.2.1
  have e_881_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row881 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_881_9
  simp only [← c54753, ← c54754, ← c54755] at e_881_9
  have hr := e_881_9
  linear_combination hr

theorem publicBatchWrapper86_f13877 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 881 43) = a (.wire 71 3) * a (.virt 13683) := by
  have c54756 := (publicBatchWrapper86_copies1711 a h).2.2.2.2.1
  have c54757 := (publicBatchWrapper86_copies1711 a h).2.2.2.2.2.1
  have c54758 := (publicBatchWrapper86_copies1711 a h).2.2.2.2.2.2.1
  have e_881_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row881 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_881_10
  simp only [← c54756, ← c54757, ← c54758] at e_881_10
  have hr := e_881_10
  linear_combination hr

theorem publicBatchWrapper86_f13878 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 881 47) = a (.wire 71 3) * a (.virt 13684) := by
  have c54759 := (publicBatchWrapper86_copies1711 a h).2.2.2.2.2.2.2.1
  have c54760 := (publicBatchWrapper86_copies1711 a h).2.2.2.2.2.2.2.2.1
  have c54761 := (publicBatchWrapper86_copies1711 a h).2.2.2.2.2.2.2.2.2.1
  have e_881_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row881 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_881_11
  simp only [← c54759, ← c54760, ← c54761] at e_881_11
  have hr := e_881_11
  linear_combination hr

theorem publicBatchWrapper86_f13879 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 881 51) = a (.wire 71 3) * a (.virt 13685) := by
  have c54762 := (publicBatchWrapper86_copies1711 a h).2.2.2.2.2.2.2.2.2.2.1
  have c54763 := (publicBatchWrapper86_copies1711 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c54764 := (publicBatchWrapper86_copies1711 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_881_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row881 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_881_12
  simp only [← c54762, ← c54763, ← c54764] at e_881_12
  have hr := e_881_12
  linear_combination hr

theorem publicBatchWrapper86_f13880 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 881 55) = a (.wire 71 3) * a (.virt 13686) := by
  have c54765 := (publicBatchWrapper86_copies1711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54766 := (publicBatchWrapper86_copies1711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54767 := (publicBatchWrapper86_copies1711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_881_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row881 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_881_13
  simp only [← c54765, ← c54766, ← c54767] at e_881_13
  have hr := e_881_13
  linear_combination hr

theorem publicBatchWrapper86_f13881 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 881 59) = a (.wire 71 3) * a (.virt 13687) := by
  have c54768 := (publicBatchWrapper86_copies1711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54769 := (publicBatchWrapper86_copies1711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54770 := (publicBatchWrapper86_copies1711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_881_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row881 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_881_14
  simp only [← c54768, ← c54769, ← c54770] at e_881_14
  have hr := e_881_14
  linear_combination hr

theorem publicBatchWrapper86_f13882 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 881 63) = a (.wire 71 3) * a (.virt 13688) := by
  have c54771 := (publicBatchWrapper86_copies1711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54772 := (publicBatchWrapper86_copies1711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54773 := (publicBatchWrapper86_copies1711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_881_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row881 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_881_15
  simp only [← c54771, ← c54772, ← c54773] at e_881_15
  have hr := e_881_15
  linear_combination hr

theorem publicBatchWrapper86_f13883 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 881 67) = a (.wire 71 3) * a (.virt 13689) := by
  have c54774 := (publicBatchWrapper86_copies1711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54775 := (publicBatchWrapper86_copies1711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54776 := (publicBatchWrapper86_copies1711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_881_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row881 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_881_16
  simp only [← c54774, ← c54775, ← c54776] at e_881_16
  have hr := e_881_16
  linear_combination hr

theorem publicBatchWrapper86_f13884 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 881 71) = a (.wire 71 3) * a (.virt 13690) := by
  have c54777 := (publicBatchWrapper86_copies1711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54778 := (publicBatchWrapper86_copies1711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54779 := (publicBatchWrapper86_copies1711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_881_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row881 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_881_17
  simp only [← c54777, ← c54778, ← c54779] at e_881_17
  have hr := e_881_17
  linear_combination hr

theorem publicBatchWrapper86_f13885 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 881 75) = a (.wire 71 3) * a (.virt 13691) := by
  have c54780 := (publicBatchWrapper86_copies1711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54781 := (publicBatchWrapper86_copies1711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54782 := (publicBatchWrapper86_copies1711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_881_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row881 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_881_18
  simp only [← c54780, ← c54781, ← c54782] at e_881_18
  have hr := e_881_18
  linear_combination hr

theorem publicBatchWrapper86_f13886 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 881 79) = a (.wire 71 3) * a (.virt 13692) := by
  have c54783 := (publicBatchWrapper86_copies1711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c54784 := (publicBatchWrapper86_copies1712 a h).1
  have c54785 := (publicBatchWrapper86_copies1712 a h).2.1
  have e_881_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row881 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_881_19
  simp only [← c54783, ← c54784, ← c54785] at e_881_19
  have hr := e_881_19
  linear_combination hr

theorem publicBatchWrapper86_f13887 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 882 3) = a (.wire 71 3) * a (.virt 13693) := by
  have c54786 := (publicBatchWrapper86_copies1712 a h).2.2.1
  have c54787 := (publicBatchWrapper86_copies1712 a h).2.2.2.1
  have c54788 := (publicBatchWrapper86_copies1712 a h).2.2.2.2.1
  have e_882_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row882 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_882_0
  simp only [← c54786, ← c54787, ← c54788] at e_882_0
  have hr := e_882_0
  linear_combination hr

theorem publicBatchWrapper86_f13888 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 882 7) = a (.wire 71 3) * a (.virt 13694) := by
  have c54789 := (publicBatchWrapper86_copies1712 a h).2.2.2.2.2.1
  have c54790 := (publicBatchWrapper86_copies1712 a h).2.2.2.2.2.2.1
  have c54791 := (publicBatchWrapper86_copies1712 a h).2.2.2.2.2.2.2.1
  have e_882_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row882 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_882_1
  simp only [← c54789, ← c54790, ← c54791] at e_882_1
  have hr := e_882_1
  linear_combination hr

theorem publicBatchWrapper86_f13889 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 882 11) = a (.wire 71 3) * a (.virt 13695) := by
  have c54792 := (publicBatchWrapper86_copies1712 a h).2.2.2.2.2.2.2.2.1
  have c54793 := (publicBatchWrapper86_copies1712 a h).2.2.2.2.2.2.2.2.2.1
  have c54794 := (publicBatchWrapper86_copies1712 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_882_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row882 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_882_2
  simp only [← c54792, ← c54793, ← c54794] at e_882_2
  have hr := e_882_2
  linear_combination hr

theorem publicBatchWrapper86_f13890 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 882 15) = a (.wire 71 3) * a (.virt 13696) := by
  have c54795 := (publicBatchWrapper86_copies1712 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c54796 := (publicBatchWrapper86_copies1712 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54797 := (publicBatchWrapper86_copies1712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_882_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row882 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_882_3
  simp only [← c54795, ← c54796, ← c54797] at e_882_3
  have hr := e_882_3
  linear_combination hr

theorem publicBatchWrapper86_f13891 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 882 19) = a (.wire 71 3) * a (.virt 13697) := by
  have c54798 := (publicBatchWrapper86_copies1712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54799 := (publicBatchWrapper86_copies1712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54800 := (publicBatchWrapper86_copies1712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_882_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row882 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_882_4
  simp only [← c54798, ← c54799, ← c54800] at e_882_4
  have hr := e_882_4
  linear_combination hr

theorem publicBatchWrapper86_f13892 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 882 23) = a (.wire 71 3) * a (.virt 13698) := by
  have c54801 := (publicBatchWrapper86_copies1712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54802 := (publicBatchWrapper86_copies1712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54803 := (publicBatchWrapper86_copies1712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_882_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row882 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_882_5
  simp only [← c54801, ← c54802, ← c54803] at e_882_5
  have hr := e_882_5
  linear_combination hr

theorem publicBatchWrapper86_f13893 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 882 27) = a (.wire 71 3) * a (.virt 13699) := by
  have c54804 := (publicBatchWrapper86_copies1712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54805 := (publicBatchWrapper86_copies1712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54806 := (publicBatchWrapper86_copies1712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_882_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row882 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_882_6
  simp only [← c54804, ← c54805, ← c54806] at e_882_6
  have hr := e_882_6
  linear_combination hr

theorem publicBatchWrapper86_f13894 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 882 31) = a (.wire 71 3) * a (.virt 13700) := by
  have c54807 := (publicBatchWrapper86_copies1712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54808 := (publicBatchWrapper86_copies1712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54809 := (publicBatchWrapper86_copies1712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_882_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row882 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_882_7
  simp only [← c54807, ← c54808, ← c54809] at e_882_7
  have hr := e_882_7
  linear_combination hr

theorem publicBatchWrapper86_f13895 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 882 35) = a (.wire 71 3) * a (.virt 13701) := by
  have c54810 := (publicBatchWrapper86_copies1712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54811 := (publicBatchWrapper86_copies1712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54812 := (publicBatchWrapper86_copies1712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_882_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row882 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_882_8
  simp only [← c54810, ← c54811, ← c54812] at e_882_8
  have hr := e_882_8
  linear_combination hr

theorem publicBatchWrapper86_f13896 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 882 39) = a (.wire 71 3) * a (.virt 13702) := by
  have c54813 := (publicBatchWrapper86_copies1712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54814 := (publicBatchWrapper86_copies1712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54815 := (publicBatchWrapper86_copies1712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_882_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row882 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_882_9
  simp only [← c54813, ← c54814, ← c54815] at e_882_9
  have hr := e_882_9
  linear_combination hr

theorem publicBatchWrapper86_f13897 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 882 43) = a (.wire 71 3) * a (.virt 13703) := by
  have c54816 := (publicBatchWrapper86_copies1713 a h).1
  have c54817 := (publicBatchWrapper86_copies1713 a h).2.1
  have c54818 := (publicBatchWrapper86_copies1713 a h).2.2.1
  have e_882_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row882 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_882_10
  simp only [← c54816, ← c54817, ← c54818] at e_882_10
  have hr := e_882_10
  linear_combination hr

theorem publicBatchWrapper86_f13898 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 882 47) = a (.wire 71 3) * a (.virt 13704) := by
  have c54819 := (publicBatchWrapper86_copies1713 a h).2.2.2.1
  have c54820 := (publicBatchWrapper86_copies1713 a h).2.2.2.2.1
  have c54821 := (publicBatchWrapper86_copies1713 a h).2.2.2.2.2.1
  have e_882_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row882 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_882_11
  simp only [← c54819, ← c54820, ← c54821] at e_882_11
  have hr := e_882_11
  linear_combination hr

theorem publicBatchWrapper86_f13899 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 882 51) = a (.wire 71 3) * a (.virt 13705) := by
  have c54822 := (publicBatchWrapper86_copies1713 a h).2.2.2.2.2.2.1
  have c54823 := (publicBatchWrapper86_copies1713 a h).2.2.2.2.2.2.2.1
  have c54824 := (publicBatchWrapper86_copies1713 a h).2.2.2.2.2.2.2.2.1
  have e_882_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row882 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_882_12
  simp only [← c54822, ← c54823, ← c54824] at e_882_12
  have hr := e_882_12
  linear_combination hr

theorem publicBatchWrapper86_f13900 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 882 55) = a (.wire 71 3) * a (.virt 13706) := by
  have c54825 := (publicBatchWrapper86_copies1713 a h).2.2.2.2.2.2.2.2.2.1
  have c54826 := (publicBatchWrapper86_copies1713 a h).2.2.2.2.2.2.2.2.2.2.1
  have c54827 := (publicBatchWrapper86_copies1713 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_882_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row882 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_882_13
  simp only [← c54825, ← c54826, ← c54827] at e_882_13
  have hr := e_882_13
  linear_combination hr

theorem publicBatchWrapper86_f13901 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 882 59) = a (.wire 71 3) * a (.virt 13707) := by
  have c54828 := (publicBatchWrapper86_copies1713 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54829 := (publicBatchWrapper86_copies1713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54830 := (publicBatchWrapper86_copies1713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_882_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row882 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_882_14
  simp only [← c54828, ← c54829, ← c54830] at e_882_14
  have hr := e_882_14
  linear_combination hr

theorem publicBatchWrapper86_f13902 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 882 63) = a (.wire 71 3) * a (.virt 13708) := by
  have c54831 := (publicBatchWrapper86_copies1713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54832 := (publicBatchWrapper86_copies1713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54833 := (publicBatchWrapper86_copies1713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_882_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row882 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_882_15
  simp only [← c54831, ← c54832, ← c54833] at e_882_15
  have hr := e_882_15
  linear_combination hr

theorem publicBatchWrapper86_f13903 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 882 67) = a (.wire 71 3) * a (.virt 13709) := by
  have c54834 := (publicBatchWrapper86_copies1713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54835 := (publicBatchWrapper86_copies1713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54836 := (publicBatchWrapper86_copies1713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_882_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row882 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_882_16
  simp only [← c54834, ← c54835, ← c54836] at e_882_16
  have hr := e_882_16
  linear_combination hr

theorem publicBatchWrapper86_f13904 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 882 71) = a (.wire 71 3) * a (.virt 13710) := by
  have c54837 := (publicBatchWrapper86_copies1713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54838 := (publicBatchWrapper86_copies1713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54839 := (publicBatchWrapper86_copies1713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_882_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row882 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_882_17
  simp only [← c54837, ← c54838, ← c54839] at e_882_17
  have hr := e_882_17
  linear_combination hr

theorem publicBatchWrapper86_f13905 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 882 75) = a (.wire 71 3) * a (.virt 13711) := by
  have c54840 := (publicBatchWrapper86_copies1713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54841 := (publicBatchWrapper86_copies1713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54842 := (publicBatchWrapper86_copies1713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_882_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row882 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_882_18
  simp only [← c54840, ← c54841, ← c54842] at e_882_18
  have hr := e_882_18
  linear_combination hr

theorem publicBatchWrapper86_f13906 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 882 79) = a (.wire 71 3) * a (.virt 13712) := by
  have c54843 := (publicBatchWrapper86_copies1713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54844 := (publicBatchWrapper86_copies1713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54845 := (publicBatchWrapper86_copies1713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_882_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row882 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_882_19
  simp only [← c54843, ← c54844, ← c54845] at e_882_19
  have hr := e_882_19
  linear_combination hr

theorem publicBatchWrapper86_f13907 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 883 3) = a (.wire 71 3) * a (.virt 13713) := by
  have c54846 := (publicBatchWrapper86_copies1713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54847 := (publicBatchWrapper86_copies1713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c54848 := (publicBatchWrapper86_copies1714 a h).1
  have e_883_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row883 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_883_0
  simp only [← c54846, ← c54847, ← c54848] at e_883_0
  have hr := e_883_0
  linear_combination hr

theorem publicBatchWrapper86_f13908 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 883 7) = a (.wire 71 3) * a (.virt 13714) := by
  have c54849 := (publicBatchWrapper86_copies1714 a h).2.1
  have c54850 := (publicBatchWrapper86_copies1714 a h).2.2.1
  have c54851 := (publicBatchWrapper86_copies1714 a h).2.2.2.1
  have e_883_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row883 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_883_1
  simp only [← c54849, ← c54850, ← c54851] at e_883_1
  have hr := e_883_1
  linear_combination hr

theorem publicBatchWrapper86_f13909 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 883 11) = a (.wire 71 3) * a (.virt 13715) := by
  have c54852 := (publicBatchWrapper86_copies1714 a h).2.2.2.2.1
  have c54853 := (publicBatchWrapper86_copies1714 a h).2.2.2.2.2.1
  have c54854 := (publicBatchWrapper86_copies1714 a h).2.2.2.2.2.2.1
  have e_883_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row883 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_883_2
  simp only [← c54852, ← c54853, ← c54854] at e_883_2
  have hr := e_883_2
  linear_combination hr

theorem publicBatchWrapper86_f13910 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 883 15) = a (.wire 71 3) * a (.virt 13716) := by
  have c54855 := (publicBatchWrapper86_copies1714 a h).2.2.2.2.2.2.2.1
  have c54856 := (publicBatchWrapper86_copies1714 a h).2.2.2.2.2.2.2.2.1
  have c54857 := (publicBatchWrapper86_copies1714 a h).2.2.2.2.2.2.2.2.2.1
  have e_883_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row883 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_883_3
  simp only [← c54855, ← c54856, ← c54857] at e_883_3
  have hr := e_883_3
  linear_combination hr

theorem publicBatchWrapper86_f13911 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 883 19) = a (.wire 71 3) * a (.virt 13717) := by
  have c54858 := (publicBatchWrapper86_copies1714 a h).2.2.2.2.2.2.2.2.2.2.1
  have c54859 := (publicBatchWrapper86_copies1714 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c54860 := (publicBatchWrapper86_copies1714 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_883_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row883 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_883_4
  simp only [← c54858, ← c54859, ← c54860] at e_883_4
  have hr := e_883_4
  linear_combination hr

theorem publicBatchWrapper86_f13912 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 883 23) = a (.wire 71 3) * a (.virt 13718) := by
  have c54861 := (publicBatchWrapper86_copies1714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54862 := (publicBatchWrapper86_copies1714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54863 := (publicBatchWrapper86_copies1714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_883_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row883 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_883_5
  simp only [← c54861, ← c54862, ← c54863] at e_883_5
  have hr := e_883_5
  linear_combination hr

theorem publicBatchWrapper86_f13913 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 883 27) = a (.wire 71 3) * a (.virt 13719) := by
  have c54864 := (publicBatchWrapper86_copies1714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54865 := (publicBatchWrapper86_copies1714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54866 := (publicBatchWrapper86_copies1714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_883_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row883 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_883_6
  simp only [← c54864, ← c54865, ← c54866] at e_883_6
  have hr := e_883_6
  linear_combination hr

theorem publicBatchWrapper86_f13914 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 883 31) = a (.wire 71 3) * a (.virt 13720) := by
  have c54867 := (publicBatchWrapper86_copies1714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54868 := (publicBatchWrapper86_copies1714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54869 := (publicBatchWrapper86_copies1714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_883_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row883 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_883_7
  simp only [← c54867, ← c54868, ← c54869] at e_883_7
  have hr := e_883_7
  linear_combination hr

theorem publicBatchWrapper86_f13915 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 883 35) = a (.wire 71 3) * a (.virt 13721) := by
  have c54870 := (publicBatchWrapper86_copies1714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54871 := (publicBatchWrapper86_copies1714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54872 := (publicBatchWrapper86_copies1714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_883_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row883 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_883_8
  simp only [← c54870, ← c54871, ← c54872] at e_883_8
  have hr := e_883_8
  linear_combination hr

theorem publicBatchWrapper86_f13916 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 883 39) = a (.wire 71 3) * a (.virt 13722) := by
  have c54873 := (publicBatchWrapper86_copies1714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54874 := (publicBatchWrapper86_copies1714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54875 := (publicBatchWrapper86_copies1714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_883_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row883 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_883_9
  simp only [← c54873, ← c54874, ← c54875] at e_883_9
  have hr := e_883_9
  linear_combination hr

theorem publicBatchWrapper86_f13917 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 883 43) = a (.wire 71 3) * a (.virt 13723) := by
  have c54876 := (publicBatchWrapper86_copies1714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54877 := (publicBatchWrapper86_copies1714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54878 := (publicBatchWrapper86_copies1714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_883_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row883 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_883_10
  simp only [← c54876, ← c54877, ← c54878] at e_883_10
  have hr := e_883_10
  linear_combination hr

theorem publicBatchWrapper86_f13918 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 883 47) = a (.wire 71 3) * a (.virt 13724) := by
  have c54879 := (publicBatchWrapper86_copies1714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c54880 := (publicBatchWrapper86_copies1715 a h).1
  have c54881 := (publicBatchWrapper86_copies1715 a h).2.1
  have e_883_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row883 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_883_11
  simp only [← c54879, ← c54880, ← c54881] at e_883_11
  have hr := e_883_11
  linear_combination hr

theorem publicBatchWrapper86_f13919 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 883 51) = a (.wire 71 3) * a (.virt 13725) := by
  have c54882 := (publicBatchWrapper86_copies1715 a h).2.2.1
  have c54883 := (publicBatchWrapper86_copies1715 a h).2.2.2.1
  have c54884 := (publicBatchWrapper86_copies1715 a h).2.2.2.2.1
  have e_883_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row883 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_883_12
  simp only [← c54882, ← c54883, ← c54884] at e_883_12
  have hr := e_883_12
  linear_combination hr

theorem publicBatchWrapper86_f13920 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 883 55) = a (.wire 71 3) * a (.virt 13726) := by
  have c54885 := (publicBatchWrapper86_copies1715 a h).2.2.2.2.2.1
  have c54886 := (publicBatchWrapper86_copies1715 a h).2.2.2.2.2.2.1
  have c54887 := (publicBatchWrapper86_copies1715 a h).2.2.2.2.2.2.2.1
  have e_883_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row883 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_883_13
  simp only [← c54885, ← c54886, ← c54887] at e_883_13
  have hr := e_883_13
  linear_combination hr

theorem publicBatchWrapper86_f13921 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 883 59) = a (.wire 71 3) * a (.virt 13727) := by
  have c54888 := (publicBatchWrapper86_copies1715 a h).2.2.2.2.2.2.2.2.1
  have c54889 := (publicBatchWrapper86_copies1715 a h).2.2.2.2.2.2.2.2.2.1
  have c54890 := (publicBatchWrapper86_copies1715 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_883_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row883 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_883_14
  simp only [← c54888, ← c54889, ← c54890] at e_883_14
  have hr := e_883_14
  linear_combination hr

theorem publicBatchWrapper86_f13922 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 883 63) = a (.wire 71 3) * a (.virt 13728) := by
  have c54891 := (publicBatchWrapper86_copies1715 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c54892 := (publicBatchWrapper86_copies1715 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54893 := (publicBatchWrapper86_copies1715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_883_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row883 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_883_15
  simp only [← c54891, ← c54892, ← c54893] at e_883_15
  have hr := e_883_15
  linear_combination hr

theorem publicBatchWrapper86_f13923 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 883 67) = a (.wire 71 3) * a (.virt 13729) := by
  have c54894 := (publicBatchWrapper86_copies1715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54895 := (publicBatchWrapper86_copies1715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54896 := (publicBatchWrapper86_copies1715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_883_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row883 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_883_16
  simp only [← c54894, ← c54895, ← c54896] at e_883_16
  have hr := e_883_16
  linear_combination hr

theorem publicBatchWrapper86_f13924 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 883 71) = a (.wire 71 3) * a (.virt 13730) := by
  have c54897 := (publicBatchWrapper86_copies1715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54898 := (publicBatchWrapper86_copies1715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54899 := (publicBatchWrapper86_copies1715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_883_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row883 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_883_17
  simp only [← c54897, ← c54898, ← c54899] at e_883_17
  have hr := e_883_17
  linear_combination hr

theorem publicBatchWrapper86_f13925 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 883 75) = a (.wire 71 3) * a (.virt 13731) := by
  have c54900 := (publicBatchWrapper86_copies1715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54901 := (publicBatchWrapper86_copies1715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54902 := (publicBatchWrapper86_copies1715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_883_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row883 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_883_18
  simp only [← c54900, ← c54901, ← c54902] at e_883_18
  have hr := e_883_18
  linear_combination hr

theorem publicBatchWrapper86_f13926 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 883 79) = a (.wire 71 3) * a (.virt 13732) := by
  have c54903 := (publicBatchWrapper86_copies1715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54904 := (publicBatchWrapper86_copies1715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54905 := (publicBatchWrapper86_copies1715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_883_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row883 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_883_19
  simp only [← c54903, ← c54904, ← c54905] at e_883_19
  have hr := e_883_19
  linear_combination hr

theorem publicBatchWrapper86_f13927 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 884 3) = a (.wire 71 3) * a (.virt 13733) := by
  have c54906 := (publicBatchWrapper86_copies1715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54907 := (publicBatchWrapper86_copies1715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54908 := (publicBatchWrapper86_copies1715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_884_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row884 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_884_0
  simp only [← c54906, ← c54907, ← c54908] at e_884_0
  have hr := e_884_0
  linear_combination hr

theorem publicBatchWrapper86_f13928 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 884 7) = a (.wire 71 3) * a (.virt 13734) := by
  have c54909 := (publicBatchWrapper86_copies1715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54910 := (publicBatchWrapper86_copies1715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54911 := (publicBatchWrapper86_copies1715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_884_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row884 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_884_1
  simp only [← c54909, ← c54910, ← c54911] at e_884_1
  have hr := e_884_1
  linear_combination hr

theorem publicBatchWrapper86_f13929 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 884 11) = a (.wire 71 3) * a (.virt 13735) := by
  have c54912 := (publicBatchWrapper86_copies1716 a h).1
  have c54913 := (publicBatchWrapper86_copies1716 a h).2.1
  have c54914 := (publicBatchWrapper86_copies1716 a h).2.2.1
  have e_884_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row884 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_884_2
  simp only [← c54912, ← c54913, ← c54914] at e_884_2
  have hr := e_884_2
  linear_combination hr

theorem publicBatchWrapper86_f13930 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 884 15) = a (.wire 71 3) * a (.virt 13736) := by
  have c54915 := (publicBatchWrapper86_copies1716 a h).2.2.2.1
  have c54916 := (publicBatchWrapper86_copies1716 a h).2.2.2.2.1
  have c54917 := (publicBatchWrapper86_copies1716 a h).2.2.2.2.2.1
  have e_884_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row884 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_884_3
  simp only [← c54915, ← c54916, ← c54917] at e_884_3
  have hr := e_884_3
  linear_combination hr

theorem publicBatchWrapper86_f13931 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 884 19) = a (.wire 71 3) * a (.virt 13737) := by
  have c54918 := (publicBatchWrapper86_copies1716 a h).2.2.2.2.2.2.1
  have c54919 := (publicBatchWrapper86_copies1716 a h).2.2.2.2.2.2.2.1
  have c54920 := (publicBatchWrapper86_copies1716 a h).2.2.2.2.2.2.2.2.1
  have e_884_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row884 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_884_4
  simp only [← c54918, ← c54919, ← c54920] at e_884_4
  have hr := e_884_4
  linear_combination hr

theorem publicBatchWrapper86_f13932 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 884 23) = a (.wire 71 3) * a (.virt 13738) := by
  have c54921 := (publicBatchWrapper86_copies1716 a h).2.2.2.2.2.2.2.2.2.1
  have c54922 := (publicBatchWrapper86_copies1716 a h).2.2.2.2.2.2.2.2.2.2.1
  have c54923 := (publicBatchWrapper86_copies1716 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_884_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row884 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_884_5
  simp only [← c54921, ← c54922, ← c54923] at e_884_5
  have hr := e_884_5
  linear_combination hr

theorem publicBatchWrapper86_f13933 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 884 27) = a (.wire 71 3) * a (.virt 13739) := by
  have c54924 := (publicBatchWrapper86_copies1716 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54925 := (publicBatchWrapper86_copies1716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54926 := (publicBatchWrapper86_copies1716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_884_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row884 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_884_6
  simp only [← c54924, ← c54925, ← c54926] at e_884_6
  have hr := e_884_6
  linear_combination hr

theorem publicBatchWrapper86_f13934 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 884 31) = a (.wire 71 3) * a (.virt 13740) := by
  have c54927 := (publicBatchWrapper86_copies1716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54928 := (publicBatchWrapper86_copies1716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54929 := (publicBatchWrapper86_copies1716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_884_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row884 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_884_7
  simp only [← c54927, ← c54928, ← c54929] at e_884_7
  have hr := e_884_7
  linear_combination hr

theorem publicBatchWrapper86_f13935 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 884 35) = a (.wire 71 3) * a (.virt 13741) := by
  have c54930 := (publicBatchWrapper86_copies1716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54931 := (publicBatchWrapper86_copies1716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54932 := (publicBatchWrapper86_copies1716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_884_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row884 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_884_8
  simp only [← c54930, ← c54931, ← c54932] at e_884_8
  have hr := e_884_8
  linear_combination hr

theorem publicBatchWrapper86_f13936 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 884 39) = a (.wire 71 3) * a (.virt 13742) := by
  have c54933 := (publicBatchWrapper86_copies1716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54934 := (publicBatchWrapper86_copies1716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54935 := (publicBatchWrapper86_copies1716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_884_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row884 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_884_9
  simp only [← c54933, ← c54934, ← c54935] at e_884_9
  have hr := e_884_9
  linear_combination hr

theorem publicBatchWrapper86_f13937 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 884 43) = a (.wire 71 3) * a (.virt 13743) := by
  have c54936 := (publicBatchWrapper86_copies1716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54937 := (publicBatchWrapper86_copies1716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54938 := (publicBatchWrapper86_copies1716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_884_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row884 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_884_10
  simp only [← c54936, ← c54937, ← c54938] at e_884_10
  have hr := e_884_10
  linear_combination hr

theorem publicBatchWrapper86_f13938 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 884 47) = a (.wire 71 3) * a (.virt 13744) := by
  have c54939 := (publicBatchWrapper86_copies1716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54940 := (publicBatchWrapper86_copies1716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54941 := (publicBatchWrapper86_copies1716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_884_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row884 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_884_11
  simp only [← c54939, ← c54940, ← c54941] at e_884_11
  have hr := e_884_11
  linear_combination hr

theorem publicBatchWrapper86_f13939 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 884 51) = a (.wire 71 3) * a (.virt 13745) := by
  have c54942 := (publicBatchWrapper86_copies1716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54943 := (publicBatchWrapper86_copies1716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c54944 := (publicBatchWrapper86_copies1717 a h).1
  have e_884_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row884 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_884_12
  simp only [← c54942, ← c54943, ← c54944] at e_884_12
  have hr := e_884_12
  linear_combination hr

theorem publicBatchWrapper86_f13940 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 884 55) = a (.wire 71 3) * a (.virt 13746) := by
  have c54945 := (publicBatchWrapper86_copies1717 a h).2.1
  have c54946 := (publicBatchWrapper86_copies1717 a h).2.2.1
  have c54947 := (publicBatchWrapper86_copies1717 a h).2.2.2.1
  have e_884_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row884 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_884_13
  simp only [← c54945, ← c54946, ← c54947] at e_884_13
  have hr := e_884_13
  linear_combination hr

theorem publicBatchWrapper86_f13941 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 884 59) = a (.wire 71 3) * a (.virt 13747) := by
  have c54948 := (publicBatchWrapper86_copies1717 a h).2.2.2.2.1
  have c54949 := (publicBatchWrapper86_copies1717 a h).2.2.2.2.2.1
  have c54950 := (publicBatchWrapper86_copies1717 a h).2.2.2.2.2.2.1
  have e_884_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row884 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_884_14
  simp only [← c54948, ← c54949, ← c54950] at e_884_14
  have hr := e_884_14
  linear_combination hr

theorem publicBatchWrapper86_f13942 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 884 63) = a (.wire 71 3) * a (.virt 13748) := by
  have c54951 := (publicBatchWrapper86_copies1717 a h).2.2.2.2.2.2.2.1
  have c54952 := (publicBatchWrapper86_copies1717 a h).2.2.2.2.2.2.2.2.1
  have c54953 := (publicBatchWrapper86_copies1717 a h).2.2.2.2.2.2.2.2.2.1
  have e_884_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row884 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_884_15
  simp only [← c54951, ← c54952, ← c54953] at e_884_15
  have hr := e_884_15
  linear_combination hr

theorem publicBatchWrapper86_f13943 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 884 67) = a (.wire 71 3) * a (.virt 13749) := by
  have c54954 := (publicBatchWrapper86_copies1717 a h).2.2.2.2.2.2.2.2.2.2.1
  have c54955 := (publicBatchWrapper86_copies1717 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c54956 := (publicBatchWrapper86_copies1717 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_884_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row884 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_884_16
  simp only [← c54954, ← c54955, ← c54956] at e_884_16
  have hr := e_884_16
  linear_combination hr

theorem publicBatchWrapper86_f13944 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 884 71) = a (.wire 71 3) * a (.virt 13750) := by
  have c54957 := (publicBatchWrapper86_copies1717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54958 := (publicBatchWrapper86_copies1717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54959 := (publicBatchWrapper86_copies1717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_884_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row884 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_884_17
  simp only [← c54957, ← c54958, ← c54959] at e_884_17
  have hr := e_884_17
  linear_combination hr

theorem publicBatchWrapper86_f13945 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 884 75) = a (.wire 71 3) * a (.virt 13751) := by
  have c54960 := (publicBatchWrapper86_copies1717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54961 := (publicBatchWrapper86_copies1717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54962 := (publicBatchWrapper86_copies1717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_884_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row884 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_884_18
  simp only [← c54960, ← c54961, ← c54962] at e_884_18
  have hr := e_884_18
  linear_combination hr

theorem publicBatchWrapper86_f13946 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 884 79) = a (.wire 71 3) * a (.virt 13752) := by
  have c54963 := (publicBatchWrapper86_copies1717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54964 := (publicBatchWrapper86_copies1717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54965 := (publicBatchWrapper86_copies1717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_884_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row884 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_884_19
  simp only [← c54963, ← c54964, ← c54965] at e_884_19
  have hr := e_884_19
  linear_combination hr

theorem publicBatchWrapper86_f13947 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 885 3) = a (.wire 71 3) * a (.virt 13753) := by
  have c54966 := (publicBatchWrapper86_copies1717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54967 := (publicBatchWrapper86_copies1717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54968 := (publicBatchWrapper86_copies1717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_885_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row885 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_885_0
  simp only [← c54966, ← c54967, ← c54968] at e_885_0
  have hr := e_885_0
  linear_combination hr

theorem publicBatchWrapper86_f13948 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 885 7) = a (.wire 71 3) * a (.virt 13754) := by
  have c54969 := (publicBatchWrapper86_copies1717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54970 := (publicBatchWrapper86_copies1717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54971 := (publicBatchWrapper86_copies1717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_885_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row885 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_885_1
  simp only [← c54969, ← c54970, ← c54971] at e_885_1
  have hr := e_885_1
  linear_combination hr

theorem publicBatchWrapper86_f13949 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 885 11) = a (.wire 71 3) * a (.virt 13755) := by
  have c54972 := (publicBatchWrapper86_copies1717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54973 := (publicBatchWrapper86_copies1717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54974 := (publicBatchWrapper86_copies1717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_885_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row885 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_885_2
  simp only [← c54972, ← c54973, ← c54974] at e_885_2
  have hr := e_885_2
  linear_combination hr

theorem publicBatchWrapper86_f13950 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 885 15) = a (.wire 71 3) * a (.virt 13756) := by
  have c54975 := (publicBatchWrapper86_copies1717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c54976 := (publicBatchWrapper86_copies1718 a h).1
  have c54977 := (publicBatchWrapper86_copies1718 a h).2.1
  have e_885_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row885 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_885_3
  simp only [← c54975, ← c54976, ← c54977] at e_885_3
  have hr := e_885_3
  linear_combination hr

theorem publicBatchWrapper86_f13951 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 885 19) = a (.wire 71 3) * a (.virt 13757) := by
  have c54978 := (publicBatchWrapper86_copies1718 a h).2.2.1
  have c54979 := (publicBatchWrapper86_copies1718 a h).2.2.2.1
  have c54980 := (publicBatchWrapper86_copies1718 a h).2.2.2.2.1
  have e_885_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row885 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_885_4
  simp only [← c54978, ← c54979, ← c54980] at e_885_4
  have hr := e_885_4
  linear_combination hr

theorem publicBatchWrapper86_f13952 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 885 23) = a (.wire 71 3) * a (.virt 13758) := by
  have c54981 := (publicBatchWrapper86_copies1718 a h).2.2.2.2.2.1
  have c54982 := (publicBatchWrapper86_copies1718 a h).2.2.2.2.2.2.1
  have c54983 := (publicBatchWrapper86_copies1718 a h).2.2.2.2.2.2.2.1
  have e_885_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row885 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_885_5
  simp only [← c54981, ← c54982, ← c54983] at e_885_5
  have hr := e_885_5
  linear_combination hr

theorem publicBatchWrapper86_f13953 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 885 27) = a (.wire 71 3) * a (.virt 13759) := by
  have c54984 := (publicBatchWrapper86_copies1718 a h).2.2.2.2.2.2.2.2.1
  have c54985 := (publicBatchWrapper86_copies1718 a h).2.2.2.2.2.2.2.2.2.1
  have c54986 := (publicBatchWrapper86_copies1718 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_885_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row885 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_885_6
  simp only [← c54984, ← c54985, ← c54986] at e_885_6
  have hr := e_885_6
  linear_combination hr

theorem publicBatchWrapper86_f13954 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 885 31) = a (.wire 71 3) * a (.virt 13760) := by
  have c54987 := (publicBatchWrapper86_copies1718 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c54988 := (publicBatchWrapper86_copies1718 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54989 := (publicBatchWrapper86_copies1718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_885_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row885 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_885_7
  simp only [← c54987, ← c54988, ← c54989] at e_885_7
  have hr := e_885_7
  linear_combination hr

theorem publicBatchWrapper86_f13955 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 885 35) = a (.wire 71 3) * a (.virt 13761) := by
  have c54990 := (publicBatchWrapper86_copies1718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54991 := (publicBatchWrapper86_copies1718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54992 := (publicBatchWrapper86_copies1718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_885_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row885 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_885_8
  simp only [← c54990, ← c54991, ← c54992] at e_885_8
  have hr := e_885_8
  linear_combination hr

theorem publicBatchWrapper86_f13956 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 885 39) = a (.wire 71 3) * a (.virt 13762) := by
  have c54993 := (publicBatchWrapper86_copies1718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54994 := (publicBatchWrapper86_copies1718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54995 := (publicBatchWrapper86_copies1718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_885_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row885 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_885_9
  simp only [← c54993, ← c54994, ← c54995] at e_885_9
  have hr := e_885_9
  linear_combination hr

theorem publicBatchWrapper86_f13957 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 885 43) = a (.wire 71 3) * a (.virt 13763) := by
  have c54996 := (publicBatchWrapper86_copies1718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54997 := (publicBatchWrapper86_copies1718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54998 := (publicBatchWrapper86_copies1718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_885_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row885 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_885_10
  simp only [← c54996, ← c54997, ← c54998] at e_885_10
  have hr := e_885_10
  linear_combination hr

theorem publicBatchWrapper86_f13958 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 885 47) = a (.wire 71 3) * a (.virt 13764) := by
  have c54999 := (publicBatchWrapper86_copies1718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55000 := (publicBatchWrapper86_copies1718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55001 := (publicBatchWrapper86_copies1718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_885_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row885 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_885_11
  simp only [← c54999, ← c55000, ← c55001] at e_885_11
  have hr := e_885_11
  linear_combination hr

theorem publicBatchWrapper86_f13959 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 885 51) = a (.wire 71 3) * a (.virt 13765) := by
  have c55002 := (publicBatchWrapper86_copies1718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55003 := (publicBatchWrapper86_copies1718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55004 := (publicBatchWrapper86_copies1718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_885_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row885 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_885_12
  simp only [← c55002, ← c55003, ← c55004] at e_885_12
  have hr := e_885_12
  linear_combination hr

theorem publicBatchWrapper86_f13960 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 885 55) = a (.wire 71 3) * a (.virt 13766) := by
  have c55005 := (publicBatchWrapper86_copies1718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55006 := (publicBatchWrapper86_copies1718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55007 := (publicBatchWrapper86_copies1718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_885_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row885 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_885_13
  simp only [← c55005, ← c55006, ← c55007] at e_885_13
  have hr := e_885_13
  linear_combination hr

theorem publicBatchWrapper86_f13961 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 885 59) = a (.wire 71 3) * a (.virt 13767) := by
  have c55008 := (publicBatchWrapper86_copies1719 a h).1
  have c55009 := (publicBatchWrapper86_copies1719 a h).2.1
  have c55010 := (publicBatchWrapper86_copies1719 a h).2.2.1
  have e_885_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row885 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_885_14
  simp only [← c55008, ← c55009, ← c55010] at e_885_14
  have hr := e_885_14
  linear_combination hr

theorem publicBatchWrapper86_f13962 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 885 63) = a (.wire 71 3) * a (.virt 13768) := by
  have c55011 := (publicBatchWrapper86_copies1719 a h).2.2.2.1
  have c55012 := (publicBatchWrapper86_copies1719 a h).2.2.2.2.1
  have c55013 := (publicBatchWrapper86_copies1719 a h).2.2.2.2.2.1
  have e_885_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row885 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_885_15
  simp only [← c55011, ← c55012, ← c55013] at e_885_15
  have hr := e_885_15
  linear_combination hr

theorem publicBatchWrapper86_f13963 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 885 67) = a (.wire 71 3) * a (.virt 13769) := by
  have c55014 := (publicBatchWrapper86_copies1719 a h).2.2.2.2.2.2.1
  have c55015 := (publicBatchWrapper86_copies1719 a h).2.2.2.2.2.2.2.1
  have c55016 := (publicBatchWrapper86_copies1719 a h).2.2.2.2.2.2.2.2.1
  have e_885_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row885 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_885_16
  simp only [← c55014, ← c55015, ← c55016] at e_885_16
  have hr := e_885_16
  linear_combination hr

theorem publicBatchWrapper86_f13964 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 885 71) = a (.wire 71 39) * a (.virt 13810) := by
  have c55017 := (publicBatchWrapper86_copies1719 a h).2.2.2.2.2.2.2.2.2.1
  have c55018 := (publicBatchWrapper86_copies1719 a h).2.2.2.2.2.2.2.2.2.2.1
  have c55019 := (publicBatchWrapper86_copies1719 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_885_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row885 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_885_17
  simp only [← c55017, ← c55018, ← c55019] at e_885_17
  have hr := e_885_17
  linear_combination hr

theorem publicBatchWrapper86_f13965 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 885 75) = a (.wire 71 39) * a (.virt 13811) := by
  have c55020 := (publicBatchWrapper86_copies1719 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55021 := (publicBatchWrapper86_copies1719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55022 := (publicBatchWrapper86_copies1719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_885_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row885 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_885_18
  simp only [← c55020, ← c55021, ← c55022] at e_885_18
  have hr := e_885_18
  linear_combination hr

theorem publicBatchWrapper86_f13966 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 885 79) = a (.wire 71 39) * a (.virt 13812) := by
  have c55023 := (publicBatchWrapper86_copies1719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55024 := (publicBatchWrapper86_copies1719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55025 := (publicBatchWrapper86_copies1719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_885_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row885 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_885_19
  simp only [← c55023, ← c55024, ← c55025] at e_885_19
  have hr := e_885_19
  linear_combination hr

theorem publicBatchWrapper86_f13967 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 886 3) = a (.wire 71 39) * a (.virt 13813) := by
  have c55026 := (publicBatchWrapper86_copies1719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55027 := (publicBatchWrapper86_copies1719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55028 := (publicBatchWrapper86_copies1719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_886_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row886 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_886_0
  simp only [← c55026, ← c55027, ← c55028] at e_886_0
  have hr := e_886_0
  linear_combination hr

theorem publicBatchWrapper86_f13968 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 886 7) = a (.wire 71 39) * a (.virt 13814) := by
  have c55029 := (publicBatchWrapper86_copies1719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55030 := (publicBatchWrapper86_copies1719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55031 := (publicBatchWrapper86_copies1719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_886_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row886 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_886_1
  simp only [← c55029, ← c55030, ← c55031] at e_886_1
  have hr := e_886_1
  linear_combination hr

theorem publicBatchWrapper86_f13969 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 886 11) = a (.wire 71 39) * a (.virt 13815) := by
  have c55032 := (publicBatchWrapper86_copies1719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55033 := (publicBatchWrapper86_copies1719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55034 := (publicBatchWrapper86_copies1719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_886_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row886 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_886_2
  simp only [← c55032, ← c55033, ← c55034] at e_886_2
  have hr := e_886_2
  linear_combination hr

theorem publicBatchWrapper86_f13970 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 886 15) = a (.wire 71 39) * a (.virt 13816) := by
  have c55035 := (publicBatchWrapper86_copies1719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55036 := (publicBatchWrapper86_copies1719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55037 := (publicBatchWrapper86_copies1719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_886_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row886 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_886_3
  simp only [← c55035, ← c55036, ← c55037] at e_886_3
  have hr := e_886_3
  linear_combination hr

theorem publicBatchWrapper86_f13971 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 886 19) = a (.wire 71 39) * a (.virt 13817) := by
  have c55038 := (publicBatchWrapper86_copies1719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55039 := (publicBatchWrapper86_copies1719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c55040 := (publicBatchWrapper86_copies1720 a h).1
  have e_886_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row886 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_886_4
  simp only [← c55038, ← c55039, ← c55040] at e_886_4
  have hr := e_886_4
  linear_combination hr

theorem publicBatchWrapper86_f13972 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 886 23) = a (.wire 71 39) * a (.virt 13818) := by
  have c55041 := (publicBatchWrapper86_copies1720 a h).2.1
  have c55042 := (publicBatchWrapper86_copies1720 a h).2.2.1
  have c55043 := (publicBatchWrapper86_copies1720 a h).2.2.2.1
  have e_886_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row886 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_886_5
  simp only [← c55041, ← c55042, ← c55043] at e_886_5
  have hr := e_886_5
  linear_combination hr

theorem publicBatchWrapper86_f13973 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 886 27) = a (.wire 71 39) * a (.virt 13819) := by
  have c55044 := (publicBatchWrapper86_copies1720 a h).2.2.2.2.1
  have c55045 := (publicBatchWrapper86_copies1720 a h).2.2.2.2.2.1
  have c55046 := (publicBatchWrapper86_copies1720 a h).2.2.2.2.2.2.1
  have e_886_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row886 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_886_6
  simp only [← c55044, ← c55045, ← c55046] at e_886_6
  have hr := e_886_6
  linear_combination hr

theorem publicBatchWrapper86_f13974 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 886 31) = a (.wire 71 39) * a (.virt 13820) := by
  have c55047 := (publicBatchWrapper86_copies1720 a h).2.2.2.2.2.2.2.1
  have c55048 := (publicBatchWrapper86_copies1720 a h).2.2.2.2.2.2.2.2.1
  have c55049 := (publicBatchWrapper86_copies1720 a h).2.2.2.2.2.2.2.2.2.1
  have e_886_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row886 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_886_7
  simp only [← c55047, ← c55048, ← c55049] at e_886_7
  have hr := e_886_7
  linear_combination hr

theorem publicBatchWrapper86_f13975 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 886 35) = a (.wire 71 39) * a (.virt 13821) := by
  have c55050 := (publicBatchWrapper86_copies1720 a h).2.2.2.2.2.2.2.2.2.2.1
  have c55051 := (publicBatchWrapper86_copies1720 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c55052 := (publicBatchWrapper86_copies1720 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_886_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row886 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_886_8
  simp only [← c55050, ← c55051, ← c55052] at e_886_8
  have hr := e_886_8
  linear_combination hr

theorem publicBatchWrapper86_f13976 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 886 39) = a (.wire 71 39) * a (.virt 13822) := by
  have c55053 := (publicBatchWrapper86_copies1720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55054 := (publicBatchWrapper86_copies1720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55055 := (publicBatchWrapper86_copies1720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_886_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row886 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_886_9
  simp only [← c55053, ← c55054, ← c55055] at e_886_9
  have hr := e_886_9
  linear_combination hr

theorem publicBatchWrapper86_f13977 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 886 43) = a (.wire 71 39) * a (.virt 13823) := by
  have c55056 := (publicBatchWrapper86_copies1720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55057 := (publicBatchWrapper86_copies1720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55058 := (publicBatchWrapper86_copies1720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_886_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row886 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_886_10
  simp only [← c55056, ← c55057, ← c55058] at e_886_10
  have hr := e_886_10
  linear_combination hr

theorem publicBatchWrapper86_f13978 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 886 47) = a (.wire 71 39) * a (.virt 13824) := by
  have c55059 := (publicBatchWrapper86_copies1720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55060 := (publicBatchWrapper86_copies1720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55061 := (publicBatchWrapper86_copies1720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_886_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row886 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_886_11
  simp only [← c55059, ← c55060, ← c55061] at e_886_11
  have hr := e_886_11
  linear_combination hr

theorem publicBatchWrapper86_f13979 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 886 51) = a (.wire 71 39) * a (.virt 13825) := by
  have c55062 := (publicBatchWrapper86_copies1720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55063 := (publicBatchWrapper86_copies1720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55064 := (publicBatchWrapper86_copies1720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_886_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row886 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_886_12
  simp only [← c55062, ← c55063, ← c55064] at e_886_12
  have hr := e_886_12
  linear_combination hr

theorem publicBatchWrapper86_f13980 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 886 55) = a (.wire 71 39) * a (.virt 13826) := by
  have c55065 := (publicBatchWrapper86_copies1720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55066 := (publicBatchWrapper86_copies1720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55067 := (publicBatchWrapper86_copies1720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_886_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row886 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_886_13
  simp only [← c55065, ← c55066, ← c55067] at e_886_13
  have hr := e_886_13
  linear_combination hr

theorem publicBatchWrapper86_f13981 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 886 59) = a (.wire 71 39) * a (.virt 13827) := by
  have c55068 := (publicBatchWrapper86_copies1720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55069 := (publicBatchWrapper86_copies1720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55070 := (publicBatchWrapper86_copies1720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_886_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row886 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_886_14
  simp only [← c55068, ← c55069, ← c55070] at e_886_14
  have hr := e_886_14
  linear_combination hr

theorem publicBatchWrapper86_f13982 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 886 63) = a (.wire 71 39) * a (.virt 13828) := by
  have c55071 := (publicBatchWrapper86_copies1720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c55072 := (publicBatchWrapper86_copies1721 a h).1
  have c55073 := (publicBatchWrapper86_copies1721 a h).2.1
  have e_886_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row886 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_886_15
  simp only [← c55071, ← c55072, ← c55073] at e_886_15
  have hr := e_886_15
  linear_combination hr

theorem publicBatchWrapper86_f13983 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 886 67) = a (.wire 71 39) * a (.virt 13829) := by
  have c55074 := (publicBatchWrapper86_copies1721 a h).2.2.1
  have c55075 := (publicBatchWrapper86_copies1721 a h).2.2.2.1
  have c55076 := (publicBatchWrapper86_copies1721 a h).2.2.2.2.1
  have e_886_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row886 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_886_16
  simp only [← c55074, ← c55075, ← c55076] at e_886_16
  have hr := e_886_16
  linear_combination hr

theorem publicBatchWrapper86_f13984 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 886 71) = a (.wire 71 39) * a (.virt 13830) := by
  have c55077 := (publicBatchWrapper86_copies1721 a h).2.2.2.2.2.1
  have c55078 := (publicBatchWrapper86_copies1721 a h).2.2.2.2.2.2.1
  have c55079 := (publicBatchWrapper86_copies1721 a h).2.2.2.2.2.2.2.1
  have e_886_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row886 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_886_17
  simp only [← c55077, ← c55078, ← c55079] at e_886_17
  have hr := e_886_17
  linear_combination hr

theorem publicBatchWrapper86_f13985 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 886 75) = a (.wire 71 39) * a (.virt 13831) := by
  have c55080 := (publicBatchWrapper86_copies1721 a h).2.2.2.2.2.2.2.2.1
  have c55081 := (publicBatchWrapper86_copies1721 a h).2.2.2.2.2.2.2.2.2.1
  have c55082 := (publicBatchWrapper86_copies1721 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_886_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row886 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_886_18
  simp only [← c55080, ← c55081, ← c55082] at e_886_18
  have hr := e_886_18
  linear_combination hr

theorem publicBatchWrapper86_f13986 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 886 79) = a (.wire 71 39) * a (.virt 13832) := by
  have c55083 := (publicBatchWrapper86_copies1721 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c55084 := (publicBatchWrapper86_copies1721 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55085 := (publicBatchWrapper86_copies1721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_886_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row886 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_886_19
  simp only [← c55083, ← c55084, ← c55085] at e_886_19
  have hr := e_886_19
  linear_combination hr

theorem publicBatchWrapper86_f13987 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 887 3) = a (.wire 71 39) * a (.virt 13833) := by
  have c55086 := (publicBatchWrapper86_copies1721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55087 := (publicBatchWrapper86_copies1721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55088 := (publicBatchWrapper86_copies1721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_887_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row887 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_887_0
  simp only [← c55086, ← c55087, ← c55088] at e_887_0
  have hr := e_887_0
  linear_combination hr

theorem publicBatchWrapper86_f13988 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 887 7) = a (.wire 71 39) * a (.virt 13834) := by
  have c55089 := (publicBatchWrapper86_copies1721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55090 := (publicBatchWrapper86_copies1721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55091 := (publicBatchWrapper86_copies1721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_887_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row887 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_887_1
  simp only [← c55089, ← c55090, ← c55091] at e_887_1
  have hr := e_887_1
  linear_combination hr

theorem publicBatchWrapper86_f13989 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 887 11) = a (.wire 71 39) * a (.virt 13835) := by
  have c55092 := (publicBatchWrapper86_copies1721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55093 := (publicBatchWrapper86_copies1721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55094 := (publicBatchWrapper86_copies1721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_887_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row887 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_887_2
  simp only [← c55092, ← c55093, ← c55094] at e_887_2
  have hr := e_887_2
  linear_combination hr

theorem publicBatchWrapper86_f13990 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 887 15) = a (.wire 71 39) * a (.virt 13836) := by
  have c55095 := (publicBatchWrapper86_copies1721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55096 := (publicBatchWrapper86_copies1721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55097 := (publicBatchWrapper86_copies1721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_887_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row887 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_887_3
  simp only [← c55095, ← c55096, ← c55097] at e_887_3
  have hr := e_887_3
  linear_combination hr

theorem publicBatchWrapper86_f13991 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 887 19) = a (.wire 71 39) * a (.virt 13837) := by
  have c55098 := (publicBatchWrapper86_copies1721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55099 := (publicBatchWrapper86_copies1721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55100 := (publicBatchWrapper86_copies1721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_887_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row887 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_887_4
  simp only [← c55098, ← c55099, ← c55100] at e_887_4
  have hr := e_887_4
  linear_combination hr

theorem publicBatchWrapper86_f13992 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 887 23) = a (.wire 71 39) * a (.virt 13838) := by
  have c55101 := (publicBatchWrapper86_copies1721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55102 := (publicBatchWrapper86_copies1721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55103 := (publicBatchWrapper86_copies1721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_887_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row887 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_887_5
  simp only [← c55101, ← c55102, ← c55103] at e_887_5
  have hr := e_887_5
  linear_combination hr

theorem publicBatchWrapper86_f13993 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 887 27) = a (.wire 71 39) * a (.virt 13839) := by
  have c55104 := (publicBatchWrapper86_copies1722 a h).1
  have c55105 := (publicBatchWrapper86_copies1722 a h).2.1
  have c55106 := (publicBatchWrapper86_copies1722 a h).2.2.1
  have e_887_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row887 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_887_6
  simp only [← c55104, ← c55105, ← c55106] at e_887_6
  have hr := e_887_6
  linear_combination hr

theorem publicBatchWrapper86_f13994 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 887 31) = a (.wire 71 39) * a (.virt 13840) := by
  have c55107 := (publicBatchWrapper86_copies1722 a h).2.2.2.1
  have c55108 := (publicBatchWrapper86_copies1722 a h).2.2.2.2.1
  have c55109 := (publicBatchWrapper86_copies1722 a h).2.2.2.2.2.1
  have e_887_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row887 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_887_7
  simp only [← c55107, ← c55108, ← c55109] at e_887_7
  have hr := e_887_7
  linear_combination hr

theorem publicBatchWrapper86_f13995 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 887 35) = a (.wire 71 39) * a (.virt 13841) := by
  have c55110 := (publicBatchWrapper86_copies1722 a h).2.2.2.2.2.2.1
  have c55111 := (publicBatchWrapper86_copies1722 a h).2.2.2.2.2.2.2.1
  have c55112 := (publicBatchWrapper86_copies1722 a h).2.2.2.2.2.2.2.2.1
  have e_887_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row887 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_887_8
  simp only [← c55110, ← c55111, ← c55112] at e_887_8
  have hr := e_887_8
  linear_combination hr

theorem publicBatchWrapper86_f13996 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 887 39) = a (.wire 71 39) * a (.virt 13842) := by
  have c55113 := (publicBatchWrapper86_copies1722 a h).2.2.2.2.2.2.2.2.2.1
  have c55114 := (publicBatchWrapper86_copies1722 a h).2.2.2.2.2.2.2.2.2.2.1
  have c55115 := (publicBatchWrapper86_copies1722 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_887_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row887 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_887_9
  simp only [← c55113, ← c55114, ← c55115] at e_887_9
  have hr := e_887_9
  linear_combination hr

theorem publicBatchWrapper86_f13997 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 887 43) = a (.wire 71 39) * a (.virt 13843) := by
  have c55116 := (publicBatchWrapper86_copies1722 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55117 := (publicBatchWrapper86_copies1722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55118 := (publicBatchWrapper86_copies1722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_887_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row887 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_887_10
  simp only [← c55116, ← c55117, ← c55118] at e_887_10
  have hr := e_887_10
  linear_combination hr

theorem publicBatchWrapper86_f13998 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 887 47) = a (.wire 71 39) * a (.virt 13844) := by
  have c55119 := (publicBatchWrapper86_copies1722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55120 := (publicBatchWrapper86_copies1722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55121 := (publicBatchWrapper86_copies1722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_887_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row887 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_887_11
  simp only [← c55119, ← c55120, ← c55121] at e_887_11
  have hr := e_887_11
  linear_combination hr

theorem publicBatchWrapper86_f13999 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 887 51) = a (.wire 71 39) * a (.virt 13845) := by
  have c55122 := (publicBatchWrapper86_copies1722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55123 := (publicBatchWrapper86_copies1722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55124 := (publicBatchWrapper86_copies1722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_887_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row887 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_887_12
  simp only [← c55122, ← c55123, ← c55124] at e_887_12
  have hr := e_887_12
  linear_combination hr

theorem publicBatchWrapper86_f14000 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 887 55) = a (.wire 71 39) * a (.virt 13846) := by
  have c55125 := (publicBatchWrapper86_copies1722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55126 := (publicBatchWrapper86_copies1722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55127 := (publicBatchWrapper86_copies1722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_887_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row887 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_887_13
  simp only [← c55125, ← c55126, ← c55127] at e_887_13
  have hr := e_887_13
  linear_combination hr

theorem publicBatchWrapper86_f14001 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 887 59) = a (.wire 71 39) * a (.virt 13847) := by
  have c55128 := (publicBatchWrapper86_copies1722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55129 := (publicBatchWrapper86_copies1722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55130 := (publicBatchWrapper86_copies1722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_887_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row887 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_887_14
  simp only [← c55128, ← c55129, ← c55130] at e_887_14
  have hr := e_887_14
  linear_combination hr

theorem publicBatchWrapper86_f14002 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 887 63) = a (.wire 71 39) * a (.virt 13848) := by
  have c55131 := (publicBatchWrapper86_copies1722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55132 := (publicBatchWrapper86_copies1722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55133 := (publicBatchWrapper86_copies1722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_887_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row887 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_887_15
  simp only [← c55131, ← c55132, ← c55133] at e_887_15
  have hr := e_887_15
  linear_combination hr

theorem publicBatchWrapper86_f14003 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 887 67) = a (.wire 71 39) * a (.virt 13849) := by
  have c55134 := (publicBatchWrapper86_copies1722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55135 := (publicBatchWrapper86_copies1722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c55136 := (publicBatchWrapper86_copies1723 a h).1
  have e_887_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row887 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_887_16
  simp only [← c55134, ← c55135, ← c55136] at e_887_16
  have hr := e_887_16
  linear_combination hr

theorem publicBatchWrapper86_f14004 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 887 71) = a (.wire 71 39) * a (.virt 13850) := by
  have c55137 := (publicBatchWrapper86_copies1723 a h).2.1
  have c55138 := (publicBatchWrapper86_copies1723 a h).2.2.1
  have c55139 := (publicBatchWrapper86_copies1723 a h).2.2.2.1
  have e_887_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row887 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_887_17
  simp only [← c55137, ← c55138, ← c55139] at e_887_17
  have hr := e_887_17
  linear_combination hr

theorem publicBatchWrapper86_f14005 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 887 75) = a (.wire 71 39) * a (.virt 13851) := by
  have c55140 := (publicBatchWrapper86_copies1723 a h).2.2.2.2.1
  have c55141 := (publicBatchWrapper86_copies1723 a h).2.2.2.2.2.1
  have c55142 := (publicBatchWrapper86_copies1723 a h).2.2.2.2.2.2.1
  have e_887_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row887 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_887_18
  simp only [← c55140, ← c55141, ← c55142] at e_887_18
  have hr := e_887_18
  linear_combination hr

theorem publicBatchWrapper86_f14006 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 887 79) = a (.wire 71 39) * a (.virt 13852) := by
  have c55143 := (publicBatchWrapper86_copies1723 a h).2.2.2.2.2.2.2.1
  have c55144 := (publicBatchWrapper86_copies1723 a h).2.2.2.2.2.2.2.2.1
  have c55145 := (publicBatchWrapper86_copies1723 a h).2.2.2.2.2.2.2.2.2.1
  have e_887_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row887 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_887_19
  simp only [← c55143, ← c55144, ← c55145] at e_887_19
  have hr := e_887_19
  linear_combination hr

theorem publicBatchWrapper86_f14007 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 888 3) = a (.wire 71 39) * a (.virt 13853) := by
  have c55146 := (publicBatchWrapper86_copies1723 a h).2.2.2.2.2.2.2.2.2.2.1
  have c55147 := (publicBatchWrapper86_copies1723 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c55148 := (publicBatchWrapper86_copies1723 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_888_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row888 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_888_0
  simp only [← c55146, ← c55147, ← c55148] at e_888_0
  have hr := e_888_0
  linear_combination hr

theorem publicBatchWrapper86_f14008 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 888 7) = a (.wire 71 39) * a (.virt 13854) := by
  have c55149 := (publicBatchWrapper86_copies1723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55150 := (publicBatchWrapper86_copies1723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55151 := (publicBatchWrapper86_copies1723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_888_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row888 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_888_1
  simp only [← c55149, ← c55150, ← c55151] at e_888_1
  have hr := e_888_1
  linear_combination hr

theorem publicBatchWrapper86_f14009 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 888 11) = a (.wire 71 39) * a (.virt 13855) := by
  have c55152 := (publicBatchWrapper86_copies1723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55153 := (publicBatchWrapper86_copies1723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55154 := (publicBatchWrapper86_copies1723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_888_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row888 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_888_2
  simp only [← c55152, ← c55153, ← c55154] at e_888_2
  have hr := e_888_2
  linear_combination hr

theorem publicBatchWrapper86_f14010 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 888 15) = a (.wire 71 39) * a (.virt 13856) := by
  have c55155 := (publicBatchWrapper86_copies1723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55156 := (publicBatchWrapper86_copies1723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55157 := (publicBatchWrapper86_copies1723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_888_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row888 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_888_3
  simp only [← c55155, ← c55156, ← c55157] at e_888_3
  have hr := e_888_3
  linear_combination hr

theorem publicBatchWrapper86_f14011 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 888 19) = a (.wire 71 39) * a (.virt 13857) := by
  have c55158 := (publicBatchWrapper86_copies1723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55159 := (publicBatchWrapper86_copies1723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55160 := (publicBatchWrapper86_copies1723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_888_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row888 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_888_4
  simp only [← c55158, ← c55159, ← c55160] at e_888_4
  have hr := e_888_4
  linear_combination hr

theorem publicBatchWrapper86_f14012 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 888 23) = a (.wire 71 39) * a (.virt 13858) := by
  have c55161 := (publicBatchWrapper86_copies1723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55162 := (publicBatchWrapper86_copies1723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55163 := (publicBatchWrapper86_copies1723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_888_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row888 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_888_5
  simp only [← c55161, ← c55162, ← c55163] at e_888_5
  have hr := e_888_5
  linear_combination hr

theorem publicBatchWrapper86_f14013 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 888 27) = a (.wire 71 39) * a (.virt 13859) := by
  have c55164 := (publicBatchWrapper86_copies1723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55165 := (publicBatchWrapper86_copies1723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55166 := (publicBatchWrapper86_copies1723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_888_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row888 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_888_6
  simp only [← c55164, ← c55165, ← c55166] at e_888_6
  have hr := e_888_6
  linear_combination hr

theorem publicBatchWrapper86_f14014 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 888 31) = a (.wire 71 39) * a (.virt 13860) := by
  have c55167 := (publicBatchWrapper86_copies1723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c55168 := (publicBatchWrapper86_copies1724 a h).1
  have c55169 := (publicBatchWrapper86_copies1724 a h).2.1
  have e_888_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row888 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_888_7
  simp only [← c55167, ← c55168, ← c55169] at e_888_7
  have hr := e_888_7
  linear_combination hr

theorem publicBatchWrapper86_f14015 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 888 35) = a (.wire 71 39) * a (.virt 13861) := by
  have c55170 := (publicBatchWrapper86_copies1724 a h).2.2.1
  have c55171 := (publicBatchWrapper86_copies1724 a h).2.2.2.1
  have c55172 := (publicBatchWrapper86_copies1724 a h).2.2.2.2.1
  have e_888_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row888 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_888_8
  simp only [← c55170, ← c55171, ← c55172] at e_888_8
  have hr := e_888_8
  linear_combination hr

theorem publicBatchWrapper86_f14016 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 888 39) = a (.wire 71 39) * a (.virt 13862) := by
  have c55173 := (publicBatchWrapper86_copies1724 a h).2.2.2.2.2.1
  have c55174 := (publicBatchWrapper86_copies1724 a h).2.2.2.2.2.2.1
  have c55175 := (publicBatchWrapper86_copies1724 a h).2.2.2.2.2.2.2.1
  have e_888_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row888 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_888_9
  simp only [← c55173, ← c55174, ← c55175] at e_888_9
  have hr := e_888_9
  linear_combination hr

theorem publicBatchWrapper86_f14017 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 888 43) = a (.wire 71 39) * a (.virt 13863) := by
  have c55176 := (publicBatchWrapper86_copies1724 a h).2.2.2.2.2.2.2.2.1
  have c55177 := (publicBatchWrapper86_copies1724 a h).2.2.2.2.2.2.2.2.2.1
  have c55178 := (publicBatchWrapper86_copies1724 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_888_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row888 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_888_10
  simp only [← c55176, ← c55177, ← c55178] at e_888_10
  have hr := e_888_10
  linear_combination hr

theorem publicBatchWrapper86_f14018 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 888 47) = a (.wire 71 39) * a (.virt 13864) := by
  have c55179 := (publicBatchWrapper86_copies1724 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c55180 := (publicBatchWrapper86_copies1724 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55181 := (publicBatchWrapper86_copies1724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_888_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row888 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_888_11
  simp only [← c55179, ← c55180, ← c55181] at e_888_11
  have hr := e_888_11
  linear_combination hr

theorem publicBatchWrapper86_f14019 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 888 51) = a (.wire 71 39) * a (.virt 13865) := by
  have c55182 := (publicBatchWrapper86_copies1724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55183 := (publicBatchWrapper86_copies1724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55184 := (publicBatchWrapper86_copies1724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_888_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row888 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_888_12
  simp only [← c55182, ← c55183, ← c55184] at e_888_12
  have hr := e_888_12
  linear_combination hr

theorem publicBatchWrapper86_f14020 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 888 55) = a (.wire 71 39) * a (.virt 13866) := by
  have c55185 := (publicBatchWrapper86_copies1724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55186 := (publicBatchWrapper86_copies1724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55187 := (publicBatchWrapper86_copies1724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_888_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row888 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_888_13
  simp only [← c55185, ← c55186, ← c55187] at e_888_13
  have hr := e_888_13
  linear_combination hr

theorem publicBatchWrapper86_f14021 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 888 59) = a (.wire 71 39) * a (.virt 13867) := by
  have c55188 := (publicBatchWrapper86_copies1724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55189 := (publicBatchWrapper86_copies1724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55190 := (publicBatchWrapper86_copies1724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_888_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row888 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_888_14
  simp only [← c55188, ← c55189, ← c55190] at e_888_14
  have hr := e_888_14
  linear_combination hr

theorem publicBatchWrapper86_f14022 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 888 63) = a (.wire 71 39) * a (.virt 13868) := by
  have c55191 := (publicBatchWrapper86_copies1724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55192 := (publicBatchWrapper86_copies1724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55193 := (publicBatchWrapper86_copies1724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_888_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row888 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_888_15
  simp only [← c55191, ← c55192, ← c55193] at e_888_15
  have hr := e_888_15
  linear_combination hr

theorem publicBatchWrapper86_f14023 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 888 67) = a (.wire 71 39) * a (.virt 13869) := by
  have c55194 := (publicBatchWrapper86_copies1724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55195 := (publicBatchWrapper86_copies1724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55196 := (publicBatchWrapper86_copies1724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_888_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row888 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_888_16
  simp only [← c55194, ← c55195, ← c55196] at e_888_16
  have hr := e_888_16
  linear_combination hr

theorem publicBatchWrapper86_f14024 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 888 71) = a (.wire 71 39) * a (.virt 13870) := by
  have c55197 := (publicBatchWrapper86_copies1724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55198 := (publicBatchWrapper86_copies1724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55199 := (publicBatchWrapper86_copies1724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_888_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row888 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_888_17
  simp only [← c55197, ← c55198, ← c55199] at e_888_17
  have hr := e_888_17
  linear_combination hr

theorem publicBatchWrapper86_f14025 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 888 75) = a (.wire 71 39) * a (.virt 13871) := by
  have c55200 := (publicBatchWrapper86_copies1725 a h).1
  have c55201 := (publicBatchWrapper86_copies1725 a h).2.1
  have c55202 := (publicBatchWrapper86_copies1725 a h).2.2.1
  have e_888_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row888 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_888_18
  simp only [← c55200, ← c55201, ← c55202] at e_888_18
  have hr := e_888_18
  linear_combination hr

theorem publicBatchWrapper86_f14026 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 888 79) = a (.wire 71 39) * a (.virt 13872) := by
  have c55203 := (publicBatchWrapper86_copies1725 a h).2.2.2.1
  have c55204 := (publicBatchWrapper86_copies1725 a h).2.2.2.2.1
  have c55205 := (publicBatchWrapper86_copies1725 a h).2.2.2.2.2.1
  have e_888_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row888 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_888_19
  simp only [← c55203, ← c55204, ← c55205] at e_888_19
  have hr := e_888_19
  linear_combination hr

theorem publicBatchWrapper86_f14027 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 889 3) = a (.wire 71 39) * a (.virt 13873) := by
  have c55206 := (publicBatchWrapper86_copies1725 a h).2.2.2.2.2.2.1
  have c55207 := (publicBatchWrapper86_copies1725 a h).2.2.2.2.2.2.2.1
  have c55208 := (publicBatchWrapper86_copies1725 a h).2.2.2.2.2.2.2.2.1
  have e_889_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row889 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_889_0
  simp only [← c55206, ← c55207, ← c55208] at e_889_0
  have hr := e_889_0
  linear_combination hr

theorem publicBatchWrapper86_f14028 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 889 7) = a (.wire 71 39) * a (.virt 13874) := by
  have c55209 := (publicBatchWrapper86_copies1725 a h).2.2.2.2.2.2.2.2.2.1
  have c55210 := (publicBatchWrapper86_copies1725 a h).2.2.2.2.2.2.2.2.2.2.1
  have c55211 := (publicBatchWrapper86_copies1725 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_889_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row889 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_889_1
  simp only [← c55209, ← c55210, ← c55211] at e_889_1
  have hr := e_889_1
  linear_combination hr

theorem publicBatchWrapper86_f14029 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 889 11) = a (.wire 71 39) * a (.virt 13875) := by
  have c55212 := (publicBatchWrapper86_copies1725 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55213 := (publicBatchWrapper86_copies1725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55214 := (publicBatchWrapper86_copies1725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_889_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row889 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_889_2
  simp only [← c55212, ← c55213, ← c55214] at e_889_2
  have hr := e_889_2
  linear_combination hr

theorem publicBatchWrapper86_f14030 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 889 15) = a (.wire 71 39) * a (.virt 13876) := by
  have c55215 := (publicBatchWrapper86_copies1725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55216 := (publicBatchWrapper86_copies1725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55217 := (publicBatchWrapper86_copies1725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_889_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row889 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_889_3
  simp only [← c55215, ← c55216, ← c55217] at e_889_3
  have hr := e_889_3
  linear_combination hr

theorem publicBatchWrapper86_f14031 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 889 19) = a (.wire 71 39) * a (.virt 13877) := by
  have c55218 := (publicBatchWrapper86_copies1725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55219 := (publicBatchWrapper86_copies1725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55220 := (publicBatchWrapper86_copies1725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_889_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row889 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_889_4
  simp only [← c55218, ← c55219, ← c55220] at e_889_4
  have hr := e_889_4
  linear_combination hr

theorem publicBatchWrapper86_f14032 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 889 23) = a (.wire 71 39) * a (.virt 13878) := by
  have c55221 := (publicBatchWrapper86_copies1725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55222 := (publicBatchWrapper86_copies1725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55223 := (publicBatchWrapper86_copies1725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_889_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row889 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_889_5
  simp only [← c55221, ← c55222, ← c55223] at e_889_5
  have hr := e_889_5
  linear_combination hr

theorem publicBatchWrapper86_f14033 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 889 27) = a (.wire 71 39) * a (.virt 13879) := by
  have c55224 := (publicBatchWrapper86_copies1725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55225 := (publicBatchWrapper86_copies1725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55226 := (publicBatchWrapper86_copies1725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_889_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row889 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_889_6
  simp only [← c55224, ← c55225, ← c55226] at e_889_6
  have hr := e_889_6
  linear_combination hr

theorem publicBatchWrapper86_f14034 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 889 31) = a (.wire 71 39) * a (.virt 13880) := by
  have c55227 := (publicBatchWrapper86_copies1725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55228 := (publicBatchWrapper86_copies1725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55229 := (publicBatchWrapper86_copies1725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_889_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row889 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_889_7
  simp only [← c55227, ← c55228, ← c55229] at e_889_7
  have hr := e_889_7
  linear_combination hr

theorem publicBatchWrapper86_f14035 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 889 35) = a (.wire 71 39) * a (.virt 13881) := by
  have c55230 := (publicBatchWrapper86_copies1725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55231 := (publicBatchWrapper86_copies1725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c55232 := (publicBatchWrapper86_copies1726 a h).1
  have e_889_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row889 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_889_8
  simp only [← c55230, ← c55231, ← c55232] at e_889_8
  have hr := e_889_8
  linear_combination hr

theorem publicBatchWrapper86_f14036 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 889 39) = a (.wire 71 39) * a (.virt 13882) := by
  have c55233 := (publicBatchWrapper86_copies1726 a h).2.1
  have c55234 := (publicBatchWrapper86_copies1726 a h).2.2.1
  have c55235 := (publicBatchWrapper86_copies1726 a h).2.2.2.1
  have e_889_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row889 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_889_9
  simp only [← c55233, ← c55234, ← c55235] at e_889_9
  have hr := e_889_9
  linear_combination hr

theorem publicBatchWrapper86_f14037 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 889 43) = a (.wire 71 39) * a (.virt 13883) := by
  have c55236 := (publicBatchWrapper86_copies1726 a h).2.2.2.2.1
  have c55237 := (publicBatchWrapper86_copies1726 a h).2.2.2.2.2.1
  have c55238 := (publicBatchWrapper86_copies1726 a h).2.2.2.2.2.2.1
  have e_889_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row889 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_889_10
  simp only [← c55236, ← c55237, ← c55238] at e_889_10
  have hr := e_889_10
  linear_combination hr

theorem publicBatchWrapper86_f14038 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 889 47) = a (.wire 71 39) * a (.virt 13884) := by
  have c55239 := (publicBatchWrapper86_copies1726 a h).2.2.2.2.2.2.2.1
  have c55240 := (publicBatchWrapper86_copies1726 a h).2.2.2.2.2.2.2.2.1
  have c55241 := (publicBatchWrapper86_copies1726 a h).2.2.2.2.2.2.2.2.2.1
  have e_889_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row889 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_889_11
  simp only [← c55239, ← c55240, ← c55241] at e_889_11
  have hr := e_889_11
  linear_combination hr

theorem publicBatchWrapper86_f14039 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 889 51) = a (.wire 71 39) * a (.virt 13885) := by
  have c55242 := (publicBatchWrapper86_copies1726 a h).2.2.2.2.2.2.2.2.2.2.1
  have c55243 := (publicBatchWrapper86_copies1726 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c55244 := (publicBatchWrapper86_copies1726 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_889_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row889 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_889_12
  simp only [← c55242, ← c55243, ← c55244] at e_889_12
  have hr := e_889_12
  linear_combination hr

theorem publicBatchWrapper86_f14040 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 889 55) = a (.wire 71 39) * a (.virt 13886) := by
  have c55245 := (publicBatchWrapper86_copies1726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55246 := (publicBatchWrapper86_copies1726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55247 := (publicBatchWrapper86_copies1726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_889_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row889 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_889_13
  simp only [← c55245, ← c55246, ← c55247] at e_889_13
  have hr := e_889_13
  linear_combination hr

theorem publicBatchWrapper86_f14041 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 889 59) = a (.wire 71 39) * a (.virt 13887) := by
  have c55248 := (publicBatchWrapper86_copies1726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55249 := (publicBatchWrapper86_copies1726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55250 := (publicBatchWrapper86_copies1726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_889_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row889 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_889_14
  simp only [← c55248, ← c55249, ← c55250] at e_889_14
  have hr := e_889_14
  linear_combination hr

theorem publicBatchWrapper86_f14042 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 889 63) = a (.wire 71 39) * a (.virt 13888) := by
  have c55251 := (publicBatchWrapper86_copies1726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55252 := (publicBatchWrapper86_copies1726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55253 := (publicBatchWrapper86_copies1726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_889_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row889 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_889_15
  simp only [← c55251, ← c55252, ← c55253] at e_889_15
  have hr := e_889_15
  linear_combination hr

theorem publicBatchWrapper86_f14043 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 889 67) = a (.wire 71 39) * a (.virt 13889) := by
  have c55254 := (publicBatchWrapper86_copies1726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55255 := (publicBatchWrapper86_copies1726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55256 := (publicBatchWrapper86_copies1726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_889_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row889 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_889_16
  simp only [← c55254, ← c55255, ← c55256] at e_889_16
  have hr := e_889_16
  linear_combination hr

theorem publicBatchWrapper86_f14044 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 889 71) = a (.wire 71 39) * a (.virt 13890) := by
  have c55257 := (publicBatchWrapper86_copies1726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55258 := (publicBatchWrapper86_copies1726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55259 := (publicBatchWrapper86_copies1726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_889_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row889 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_889_17
  simp only [← c55257, ← c55258, ← c55259] at e_889_17
  have hr := e_889_17
  linear_combination hr

theorem publicBatchWrapper86_f14045 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 889 75) = a (.wire 71 39) * a (.virt 13891) := by
  have c55260 := (publicBatchWrapper86_copies1726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55261 := (publicBatchWrapper86_copies1726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55262 := (publicBatchWrapper86_copies1726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_889_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row889 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_889_18
  simp only [← c55260, ← c55261, ← c55262] at e_889_18
  have hr := e_889_18
  linear_combination hr

theorem publicBatchWrapper86_f14046 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 889 79) = a (.wire 71 39) * a (.virt 13892) := by
  have c55263 := (publicBatchWrapper86_copies1726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c55264 := (publicBatchWrapper86_copies1727 a h).1
  have c55265 := (publicBatchWrapper86_copies1727 a h).2.1
  have e_889_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row889 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_889_19
  simp only [← c55263, ← c55264, ← c55265] at e_889_19
  have hr := e_889_19
  linear_combination hr

theorem publicBatchWrapper86_f14047 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 890 3) = a (.wire 71 39) * a (.virt 13893) := by
  have c55266 := (publicBatchWrapper86_copies1727 a h).2.2.1
  have c55267 := (publicBatchWrapper86_copies1727 a h).2.2.2.1
  have c55268 := (publicBatchWrapper86_copies1727 a h).2.2.2.2.1
  have e_890_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row890 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_890_0
  simp only [← c55266, ← c55267, ← c55268] at e_890_0
  have hr := e_890_0
  linear_combination hr

theorem publicBatchWrapper86_f14048 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 890 7) = a (.wire 71 39) * a (.virt 13894) := by
  have c55269 := (publicBatchWrapper86_copies1727 a h).2.2.2.2.2.1
  have c55270 := (publicBatchWrapper86_copies1727 a h).2.2.2.2.2.2.1
  have c55271 := (publicBatchWrapper86_copies1727 a h).2.2.2.2.2.2.2.1
  have e_890_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row890 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_890_1
  simp only [← c55269, ← c55270, ← c55271] at e_890_1
  have hr := e_890_1
  linear_combination hr

theorem publicBatchWrapper86_f14049 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 890 11) = a (.wire 71 39) * a (.virt 13895) := by
  have c55272 := (publicBatchWrapper86_copies1727 a h).2.2.2.2.2.2.2.2.1
  have c55273 := (publicBatchWrapper86_copies1727 a h).2.2.2.2.2.2.2.2.2.1
  have c55274 := (publicBatchWrapper86_copies1727 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_890_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row890 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_890_2
  simp only [← c55272, ← c55273, ← c55274] at e_890_2
  have hr := e_890_2
  linear_combination hr

theorem publicBatchWrapper86_f14050 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 890 15) = a (.wire 71 39) * a (.virt 13896) := by
  have c55275 := (publicBatchWrapper86_copies1727 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c55276 := (publicBatchWrapper86_copies1727 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55277 := (publicBatchWrapper86_copies1727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_890_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row890 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_890_3
  simp only [← c55275, ← c55276, ← c55277] at e_890_3
  have hr := e_890_3
  linear_combination hr

theorem publicBatchWrapper86_f14051 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 890 19) = a (.wire 71 39) * a (.virt 13897) := by
  have c55278 := (publicBatchWrapper86_copies1727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55279 := (publicBatchWrapper86_copies1727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55280 := (publicBatchWrapper86_copies1727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_890_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row890 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_890_4
  simp only [← c55278, ← c55279, ← c55280] at e_890_4
  have hr := e_890_4
  linear_combination hr

theorem publicBatchWrapper86_f14052 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 890 23) = a (.wire 71 39) * a (.virt 13898) := by
  have c55281 := (publicBatchWrapper86_copies1727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55282 := (publicBatchWrapper86_copies1727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55283 := (publicBatchWrapper86_copies1727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_890_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row890 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_890_5
  simp only [← c55281, ← c55282, ← c55283] at e_890_5
  have hr := e_890_5
  linear_combination hr

theorem publicBatchWrapper86_f14053 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 890 27) = a (.wire 71 39) * a (.virt 13899) := by
  have c55284 := (publicBatchWrapper86_copies1727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55285 := (publicBatchWrapper86_copies1727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55286 := (publicBatchWrapper86_copies1727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_890_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row890 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_890_6
  simp only [← c55284, ← c55285, ← c55286] at e_890_6
  have hr := e_890_6
  linear_combination hr

theorem publicBatchWrapper86_f14054 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 890 31) = a (.wire 71 39) * a (.virt 13900) := by
  have c55287 := (publicBatchWrapper86_copies1727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55288 := (publicBatchWrapper86_copies1727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55289 := (publicBatchWrapper86_copies1727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_890_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row890 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_890_7
  simp only [← c55287, ← c55288, ← c55289] at e_890_7
  have hr := e_890_7
  linear_combination hr

theorem publicBatchWrapper86_f14055 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 890 35) = a (.wire 71 39) * a (.virt 13901) := by
  have c55290 := (publicBatchWrapper86_copies1727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55291 := (publicBatchWrapper86_copies1727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55292 := (publicBatchWrapper86_copies1727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_890_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row890 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_890_8
  simp only [← c55290, ← c55291, ← c55292] at e_890_8
  have hr := e_890_8
  linear_combination hr

theorem publicBatchWrapper86_f14056 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 890 39) = a (.wire 71 39) * a (.virt 13902) := by
  have c55293 := (publicBatchWrapper86_copies1727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55294 := (publicBatchWrapper86_copies1727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55295 := (publicBatchWrapper86_copies1727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_890_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row890 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_890_9
  simp only [← c55293, ← c55294, ← c55295] at e_890_9
  have hr := e_890_9
  linear_combination hr

theorem publicBatchWrapper86_f14057 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 890 43) = a (.wire 71 39) * a (.virt 13903) := by
  have c55296 := (publicBatchWrapper86_copies1728 a h).1
  have c55297 := (publicBatchWrapper86_copies1728 a h).2.1
  have c55298 := (publicBatchWrapper86_copies1728 a h).2.2.1
  have e_890_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row890 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_890_10
  simp only [← c55296, ← c55297, ← c55298] at e_890_10
  have hr := e_890_10
  linear_combination hr

theorem publicBatchWrapper86_f14058 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 890 47) = a (.wire 71 39) * a (.virt 13904) := by
  have c55299 := (publicBatchWrapper86_copies1728 a h).2.2.2.1
  have c55300 := (publicBatchWrapper86_copies1728 a h).2.2.2.2.1
  have c55301 := (publicBatchWrapper86_copies1728 a h).2.2.2.2.2.1
  have e_890_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row890 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_890_11
  simp only [← c55299, ← c55300, ← c55301] at e_890_11
  have hr := e_890_11
  linear_combination hr

theorem publicBatchWrapper86_f14059 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 890 51) = a (.wire 71 39) * a (.virt 13905) := by
  have c55302 := (publicBatchWrapper86_copies1728 a h).2.2.2.2.2.2.1
  have c55303 := (publicBatchWrapper86_copies1728 a h).2.2.2.2.2.2.2.1
  have c55304 := (publicBatchWrapper86_copies1728 a h).2.2.2.2.2.2.2.2.1
  have e_890_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row890 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_890_12
  simp only [← c55302, ← c55303, ← c55304] at e_890_12
  have hr := e_890_12
  linear_combination hr

theorem publicBatchWrapper86_f14060 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 890 55) = a (.wire 71 39) * a (.virt 13906) := by
  have c55305 := (publicBatchWrapper86_copies1728 a h).2.2.2.2.2.2.2.2.2.1
  have c55306 := (publicBatchWrapper86_copies1728 a h).2.2.2.2.2.2.2.2.2.2.1
  have c55307 := (publicBatchWrapper86_copies1728 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_890_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row890 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_890_13
  simp only [← c55305, ← c55306, ← c55307] at e_890_13
  have hr := e_890_13
  linear_combination hr

theorem publicBatchWrapper86_f14061 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 890 59) = a (.wire 71 39) * a (.virt 13907) := by
  have c55308 := (publicBatchWrapper86_copies1728 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55309 := (publicBatchWrapper86_copies1728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55310 := (publicBatchWrapper86_copies1728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_890_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row890 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_890_14
  simp only [← c55308, ← c55309, ← c55310] at e_890_14
  have hr := e_890_14
  linear_combination hr

theorem publicBatchWrapper86_f14062 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 890 63) = a (.wire 71 39) * a (.virt 13908) := by
  have c55311 := (publicBatchWrapper86_copies1728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55312 := (publicBatchWrapper86_copies1728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55313 := (publicBatchWrapper86_copies1728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_890_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row890 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_890_15
  simp only [← c55311, ← c55312, ← c55313] at e_890_15
  have hr := e_890_15
  linear_combination hr

theorem publicBatchWrapper86_f14063 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 890 67) = a (.wire 71 39) * a (.virt 13909) := by
  have c55314 := (publicBatchWrapper86_copies1728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55315 := (publicBatchWrapper86_copies1728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55316 := (publicBatchWrapper86_copies1728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_890_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row890 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_890_16
  simp only [← c55314, ← c55315, ← c55316] at e_890_16
  have hr := e_890_16
  linear_combination hr

theorem publicBatchWrapper86_f14064 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 890 71) = a (.wire 71 39) * a (.virt 13910) := by
  have c55317 := (publicBatchWrapper86_copies1728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55318 := (publicBatchWrapper86_copies1728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55319 := (publicBatchWrapper86_copies1728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_890_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row890 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_890_17
  simp only [← c55317, ← c55318, ← c55319] at e_890_17
  have hr := e_890_17
  linear_combination hr

theorem publicBatchWrapper86_f14065 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 890 75) = a (.wire 71 39) * a (.virt 13911) := by
  have c55320 := (publicBatchWrapper86_copies1728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55321 := (publicBatchWrapper86_copies1728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55322 := (publicBatchWrapper86_copies1728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_890_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row890 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_890_18
  simp only [← c55320, ← c55321, ← c55322] at e_890_18
  have hr := e_890_18
  linear_combination hr

theorem publicBatchWrapper86_f14066 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 890 79) = a (.wire 71 39) * a (.virt 13912) := by
  have c55323 := (publicBatchWrapper86_copies1728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55324 := (publicBatchWrapper86_copies1728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55325 := (publicBatchWrapper86_copies1728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_890_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row890 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_890_19
  simp only [← c55323, ← c55324, ← c55325] at e_890_19
  have hr := e_890_19
  linear_combination hr

theorem publicBatchWrapper86_f14067 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 891 3) = a (.wire 71 39) * a (.virt 13913) := by
  have c55326 := (publicBatchWrapper86_copies1728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55327 := (publicBatchWrapper86_copies1728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c55328 := (publicBatchWrapper86_copies1729 a h).1
  have e_891_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row891 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_891_0
  simp only [← c55326, ← c55327, ← c55328] at e_891_0
  have hr := e_891_0
  linear_combination hr

theorem publicBatchWrapper86_f14068 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 891 7) = a (.wire 71 39) * a (.virt 13914) := by
  have c55329 := (publicBatchWrapper86_copies1729 a h).2.1
  have c55330 := (publicBatchWrapper86_copies1729 a h).2.2.1
  have c55331 := (publicBatchWrapper86_copies1729 a h).2.2.2.1
  have e_891_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row891 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_891_1
  simp only [← c55329, ← c55330, ← c55331] at e_891_1
  have hr := e_891_1
  linear_combination hr

theorem publicBatchWrapper86_f14069 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 891 11) = a (.wire 71 39) * a (.virt 13915) := by
  have c55332 := (publicBatchWrapper86_copies1729 a h).2.2.2.2.1
  have c55333 := (publicBatchWrapper86_copies1729 a h).2.2.2.2.2.1
  have c55334 := (publicBatchWrapper86_copies1729 a h).2.2.2.2.2.2.1
  have e_891_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row891 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_891_2
  simp only [← c55332, ← c55333, ← c55334] at e_891_2
  have hr := e_891_2
  linear_combination hr

theorem publicBatchWrapper86_f14070 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 891 15) = a (.wire 71 39) * a (.virt 13916) := by
  have c55335 := (publicBatchWrapper86_copies1729 a h).2.2.2.2.2.2.2.1
  have c55336 := (publicBatchWrapper86_copies1729 a h).2.2.2.2.2.2.2.2.1
  have c55337 := (publicBatchWrapper86_copies1729 a h).2.2.2.2.2.2.2.2.2.1
  have e_891_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row891 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_891_3
  simp only [← c55335, ← c55336, ← c55337] at e_891_3
  have hr := e_891_3
  linear_combination hr

theorem publicBatchWrapper86_f14071 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 891 19) = a (.wire 71 39) * a (.virt 13917) := by
  have c55338 := (publicBatchWrapper86_copies1729 a h).2.2.2.2.2.2.2.2.2.2.1
  have c55339 := (publicBatchWrapper86_copies1729 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c55340 := (publicBatchWrapper86_copies1729 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_891_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row891 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_891_4
  simp only [← c55338, ← c55339, ← c55340] at e_891_4
  have hr := e_891_4
  linear_combination hr

theorem publicBatchWrapper86_f14072 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 891 23) = a (.wire 71 39) * a (.virt 13918) := by
  have c55341 := (publicBatchWrapper86_copies1729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55342 := (publicBatchWrapper86_copies1729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55343 := (publicBatchWrapper86_copies1729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_891_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row891 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_891_5
  simp only [← c55341, ← c55342, ← c55343] at e_891_5
  have hr := e_891_5
  linear_combination hr

theorem publicBatchWrapper86_f14073 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 891 27) = a (.wire 71 39) * a (.virt 13919) := by
  have c55344 := (publicBatchWrapper86_copies1729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55345 := (publicBatchWrapper86_copies1729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55346 := (publicBatchWrapper86_copies1729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_891_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row891 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_891_6
  simp only [← c55344, ← c55345, ← c55346] at e_891_6
  have hr := e_891_6
  linear_combination hr

theorem publicBatchWrapper86_f14074 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 891 31) = a (.wire 71 39) * a (.virt 13920) := by
  have c55347 := (publicBatchWrapper86_copies1729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55348 := (publicBatchWrapper86_copies1729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55349 := (publicBatchWrapper86_copies1729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_891_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row891 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_891_7
  simp only [← c55347, ← c55348, ← c55349] at e_891_7
  have hr := e_891_7
  linear_combination hr

theorem publicBatchWrapper86_f14075 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 891 35) = a (.wire 71 39) * a (.virt 13921) := by
  have c55350 := (publicBatchWrapper86_copies1729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55351 := (publicBatchWrapper86_copies1729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55352 := (publicBatchWrapper86_copies1729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_891_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row891 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_891_8
  simp only [← c55350, ← c55351, ← c55352] at e_891_8
  have hr := e_891_8
  linear_combination hr

theorem publicBatchWrapper86_f14076 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 891 39) = a (.wire 71 39) * a (.virt 13922) := by
  have c55353 := (publicBatchWrapper86_copies1729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55354 := (publicBatchWrapper86_copies1729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55355 := (publicBatchWrapper86_copies1729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_891_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row891 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_891_9
  simp only [← c55353, ← c55354, ← c55355] at e_891_9
  have hr := e_891_9
  linear_combination hr

theorem publicBatchWrapper86_f14077 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 891 43) = a (.wire 71 39) * a (.virt 13923) := by
  have c55356 := (publicBatchWrapper86_copies1729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55357 := (publicBatchWrapper86_copies1729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55358 := (publicBatchWrapper86_copies1729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_891_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row891 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_891_10
  simp only [← c55356, ← c55357, ← c55358] at e_891_10
  have hr := e_891_10
  linear_combination hr

theorem publicBatchWrapper86_f14078 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 891 47) = a (.wire 71 39) * a (.virt 13924) := by
  have c55359 := (publicBatchWrapper86_copies1729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c55360 := (publicBatchWrapper86_copies1730 a h).1
  have c55361 := (publicBatchWrapper86_copies1730 a h).2.1
  have e_891_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row891 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_891_11
  simp only [← c55359, ← c55360, ← c55361] at e_891_11
  have hr := e_891_11
  linear_combination hr

theorem publicBatchWrapper86_f14079 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 891 51) = a (.wire 71 39) * a (.virt 13925) := by
  have c55362 := (publicBatchWrapper86_copies1730 a h).2.2.1
  have c55363 := (publicBatchWrapper86_copies1730 a h).2.2.2.1
  have c55364 := (publicBatchWrapper86_copies1730 a h).2.2.2.2.1
  have e_891_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row891 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_891_12
  simp only [← c55362, ← c55363, ← c55364] at e_891_12
  have hr := e_891_12
  linear_combination hr

theorem publicBatchWrapper86_f14080 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 891 55) = a (.wire 71 39) * a (.virt 13926) := by
  have c55365 := (publicBatchWrapper86_copies1730 a h).2.2.2.2.2.1
  have c55366 := (publicBatchWrapper86_copies1730 a h).2.2.2.2.2.2.1
  have c55367 := (publicBatchWrapper86_copies1730 a h).2.2.2.2.2.2.2.1
  have e_891_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row891 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_891_13
  simp only [← c55365, ← c55366, ← c55367] at e_891_13
  have hr := e_891_13
  linear_combination hr

theorem publicBatchWrapper86_f14081 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 891 59) = a (.wire 71 39) * a (.virt 13927) := by
  have c55368 := (publicBatchWrapper86_copies1730 a h).2.2.2.2.2.2.2.2.1
  have c55369 := (publicBatchWrapper86_copies1730 a h).2.2.2.2.2.2.2.2.2.1
  have c55370 := (publicBatchWrapper86_copies1730 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_891_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row891 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_891_14
  simp only [← c55368, ← c55369, ← c55370] at e_891_14
  have hr := e_891_14
  linear_combination hr

theorem publicBatchWrapper86_f14082 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 891 63) = a (.wire 71 39) * a (.virt 13928) := by
  have c55371 := (publicBatchWrapper86_copies1730 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c55372 := (publicBatchWrapper86_copies1730 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55373 := (publicBatchWrapper86_copies1730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_891_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row891 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_891_15
  simp only [← c55371, ← c55372, ← c55373] at e_891_15
  have hr := e_891_15
  linear_combination hr

theorem publicBatchWrapper86_f14083 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 891 67) = a (.wire 71 39) * a (.virt 13929) := by
  have c55374 := (publicBatchWrapper86_copies1730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55375 := (publicBatchWrapper86_copies1730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55376 := (publicBatchWrapper86_copies1730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_891_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row891 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_891_16
  simp only [← c55374, ← c55375, ← c55376] at e_891_16
  have hr := e_891_16
  linear_combination hr

theorem publicBatchWrapper86_f14084 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 891 71) = a (.wire 71 39) * a (.virt 13930) := by
  have c55377 := (publicBatchWrapper86_copies1730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55378 := (publicBatchWrapper86_copies1730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55379 := (publicBatchWrapper86_copies1730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_891_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row891 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_891_17
  simp only [← c55377, ← c55378, ← c55379] at e_891_17
  have hr := e_891_17
  linear_combination hr

theorem publicBatchWrapper86_f14085 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 891 75) = a (.wire 71 39) * a (.virt 13931) := by
  have c55380 := (publicBatchWrapper86_copies1730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55381 := (publicBatchWrapper86_copies1730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55382 := (publicBatchWrapper86_copies1730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_891_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row891 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_891_18
  simp only [← c55380, ← c55381, ← c55382] at e_891_18
  have hr := e_891_18
  linear_combination hr

theorem publicBatchWrapper86_f14086 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 891 79) = a (.wire 71 39) * a (.virt 13932) := by
  have c55383 := (publicBatchWrapper86_copies1730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55384 := (publicBatchWrapper86_copies1730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55385 := (publicBatchWrapper86_copies1730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_891_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row891 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_891_19
  simp only [← c55383, ← c55384, ← c55385] at e_891_19
  have hr := e_891_19
  linear_combination hr

theorem publicBatchWrapper86_f14087 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 892 3) = a (.wire 71 39) * a (.virt 13933) := by
  have c55386 := (publicBatchWrapper86_copies1730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55387 := (publicBatchWrapper86_copies1730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55388 := (publicBatchWrapper86_copies1730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_892_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row892 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_892_0
  simp only [← c55386, ← c55387, ← c55388] at e_892_0
  have hr := e_892_0
  linear_combination hr

theorem publicBatchWrapper86_f14088 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 892 7) = a (.wire 71 39) * a (.virt 13934) := by
  have c55389 := (publicBatchWrapper86_copies1730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55390 := (publicBatchWrapper86_copies1730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55391 := (publicBatchWrapper86_copies1730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_892_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row892 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_892_1
  simp only [← c55389, ← c55390, ← c55391] at e_892_1
  have hr := e_892_1
  linear_combination hr

theorem publicBatchWrapper86_f14089 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 892 11) = a (.wire 71 39) * a (.virt 13935) := by
  have c55392 := (publicBatchWrapper86_copies1731 a h).1
  have c55393 := (publicBatchWrapper86_copies1731 a h).2.1
  have c55394 := (publicBatchWrapper86_copies1731 a h).2.2.1
  have e_892_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row892 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_892_2
  simp only [← c55392, ← c55393, ← c55394] at e_892_2
  have hr := e_892_2
  linear_combination hr

theorem publicBatchWrapper86_f14090 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 892 15) = a (.wire 71 39) * a (.virt 13936) := by
  have c55395 := (publicBatchWrapper86_copies1731 a h).2.2.2.1
  have c55396 := (publicBatchWrapper86_copies1731 a h).2.2.2.2.1
  have c55397 := (publicBatchWrapper86_copies1731 a h).2.2.2.2.2.1
  have e_892_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row892 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_892_3
  simp only [← c55395, ← c55396, ← c55397] at e_892_3
  have hr := e_892_3
  linear_combination hr

theorem publicBatchWrapper86_f14091 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 892 19) = a (.wire 71 39) * a (.virt 13937) := by
  have c55398 := (publicBatchWrapper86_copies1731 a h).2.2.2.2.2.2.1
  have c55399 := (publicBatchWrapper86_copies1731 a h).2.2.2.2.2.2.2.1
  have c55400 := (publicBatchWrapper86_copies1731 a h).2.2.2.2.2.2.2.2.1
  have e_892_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row892 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_892_4
  simp only [← c55398, ← c55399, ← c55400] at e_892_4
  have hr := e_892_4
  linear_combination hr

theorem publicBatchWrapper86_f14092 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 892 23) = a (.wire 71 39) * a (.virt 13938) := by
  have c55401 := (publicBatchWrapper86_copies1731 a h).2.2.2.2.2.2.2.2.2.1
  have c55402 := (publicBatchWrapper86_copies1731 a h).2.2.2.2.2.2.2.2.2.2.1
  have c55403 := (publicBatchWrapper86_copies1731 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_892_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row892 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_892_5
  simp only [← c55401, ← c55402, ← c55403] at e_892_5
  have hr := e_892_5
  linear_combination hr

theorem publicBatchWrapper86_f14093 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 892 27) = a (.wire 71 39) * a (.virt 13939) := by
  have c55404 := (publicBatchWrapper86_copies1731 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55405 := (publicBatchWrapper86_copies1731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55406 := (publicBatchWrapper86_copies1731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_892_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row892 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_892_6
  simp only [← c55404, ← c55405, ← c55406] at e_892_6
  have hr := e_892_6
  linear_combination hr

theorem publicBatchWrapper86_f14094 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 892 31) = a (.wire 71 39) * a (.virt 13940) := by
  have c55407 := (publicBatchWrapper86_copies1731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55408 := (publicBatchWrapper86_copies1731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55409 := (publicBatchWrapper86_copies1731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_892_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row892 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_892_7
  simp only [← c55407, ← c55408, ← c55409] at e_892_7
  have hr := e_892_7
  linear_combination hr

theorem publicBatchWrapper86_f14095 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 892 35) = a (.wire 71 39) * a (.virt 13941) := by
  have c55410 := (publicBatchWrapper86_copies1731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55411 := (publicBatchWrapper86_copies1731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55412 := (publicBatchWrapper86_copies1731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_892_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row892 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_892_8
  simp only [← c55410, ← c55411, ← c55412] at e_892_8
  have hr := e_892_8
  linear_combination hr

theorem publicBatchWrapper86_f14096 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 892 39) = a (.wire 71 39) * a (.virt 13942) := by
  have c55413 := (publicBatchWrapper86_copies1731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55414 := (publicBatchWrapper86_copies1731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55415 := (publicBatchWrapper86_copies1731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_892_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row892 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_892_9
  simp only [← c55413, ← c55414, ← c55415] at e_892_9
  have hr := e_892_9
  linear_combination hr

theorem publicBatchWrapper86_f14097 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 892 43) = a (.wire 71 39) * a (.virt 13943) := by
  have c55416 := (publicBatchWrapper86_copies1731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55417 := (publicBatchWrapper86_copies1731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55418 := (publicBatchWrapper86_copies1731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_892_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row892 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_892_10
  simp only [← c55416, ← c55417, ← c55418] at e_892_10
  have hr := e_892_10
  linear_combination hr

theorem publicBatchWrapper86_f14098 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 892 47) = a (.wire 71 39) * a (.virt 13944) := by
  have c55419 := (publicBatchWrapper86_copies1731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55420 := (publicBatchWrapper86_copies1731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55421 := (publicBatchWrapper86_copies1731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_892_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row892 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_892_11
  simp only [← c55419, ← c55420, ← c55421] at e_892_11
  have hr := e_892_11
  linear_combination hr

theorem publicBatchWrapper86_f14099 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 892 51) = a (.wire 71 39) * a (.virt 13945) := by
  have c55422 := (publicBatchWrapper86_copies1731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55423 := (publicBatchWrapper86_copies1731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c55424 := (publicBatchWrapper86_copies1732 a h).1
  have e_892_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row892 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_892_12
  simp only [← c55422, ← c55423, ← c55424] at e_892_12
  have hr := e_892_12
  linear_combination hr

theorem publicBatchWrapper86_f14100 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 892 55) = a (.wire 71 39) * a (.virt 13946) := by
  have c55425 := (publicBatchWrapper86_copies1732 a h).2.1
  have c55426 := (publicBatchWrapper86_copies1732 a h).2.2.1
  have c55427 := (publicBatchWrapper86_copies1732 a h).2.2.2.1
  have e_892_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row892 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_892_13
  simp only [← c55425, ← c55426, ← c55427] at e_892_13
  have hr := e_892_13
  linear_combination hr

theorem publicBatchWrapper86_f14101 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 892 59) = a (.wire 71 39) * a (.virt 13947) := by
  have c55428 := (publicBatchWrapper86_copies1732 a h).2.2.2.2.1
  have c55429 := (publicBatchWrapper86_copies1732 a h).2.2.2.2.2.1
  have c55430 := (publicBatchWrapper86_copies1732 a h).2.2.2.2.2.2.1
  have e_892_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row892 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_892_14
  simp only [← c55428, ← c55429, ← c55430] at e_892_14
  have hr := e_892_14
  linear_combination hr

theorem publicBatchWrapper86_f14102 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 892 63) = a (.wire 71 39) * a (.virt 13948) := by
  have c55431 := (publicBatchWrapper86_copies1732 a h).2.2.2.2.2.2.2.1
  have c55432 := (publicBatchWrapper86_copies1732 a h).2.2.2.2.2.2.2.2.1
  have c55433 := (publicBatchWrapper86_copies1732 a h).2.2.2.2.2.2.2.2.2.1
  have e_892_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row892 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_892_15
  simp only [← c55431, ← c55432, ← c55433] at e_892_15
  have hr := e_892_15
  linear_combination hr

theorem publicBatchWrapper86_f14103 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 892 67) = a (.wire 71 39) * a (.virt 13949) := by
  have c55434 := (publicBatchWrapper86_copies1732 a h).2.2.2.2.2.2.2.2.2.2.1
  have c55435 := (publicBatchWrapper86_copies1732 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c55436 := (publicBatchWrapper86_copies1732 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_892_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row892 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_892_16
  simp only [← c55434, ← c55435, ← c55436] at e_892_16
  have hr := e_892_16
  linear_combination hr

theorem publicBatchWrapper86_f14104 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 892 71) = a (.wire 71 39) * a (.virt 13950) := by
  have c55437 := (publicBatchWrapper86_copies1732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55438 := (publicBatchWrapper86_copies1732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55439 := (publicBatchWrapper86_copies1732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_892_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row892 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_892_17
  simp only [← c55437, ← c55438, ← c55439] at e_892_17
  have hr := e_892_17
  linear_combination hr

theorem publicBatchWrapper86_f14105 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 892 75) = a (.wire 71 39) * a (.virt 13951) := by
  have c55440 := (publicBatchWrapper86_copies1732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55441 := (publicBatchWrapper86_copies1732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55442 := (publicBatchWrapper86_copies1732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_892_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row892 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_892_18
  simp only [← c55440, ← c55441, ← c55442] at e_892_18
  have hr := e_892_18
  linear_combination hr

theorem publicBatchWrapper86_f14106 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 892 79) = a (.wire 71 39) * a (.virt 13952) := by
  have c55443 := (publicBatchWrapper86_copies1732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55444 := (publicBatchWrapper86_copies1732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55445 := (publicBatchWrapper86_copies1732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_892_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row892 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_892_19
  simp only [← c55443, ← c55444, ← c55445] at e_892_19
  have hr := e_892_19
  linear_combination hr

theorem publicBatchWrapper86_f14107 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 893 3) = a (.wire 71 39) * a (.virt 13953) := by
  have c55446 := (publicBatchWrapper86_copies1732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55447 := (publicBatchWrapper86_copies1732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55448 := (publicBatchWrapper86_copies1732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_893_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row893 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_893_0
  simp only [← c55446, ← c55447, ← c55448] at e_893_0
  have hr := e_893_0
  linear_combination hr

theorem publicBatchWrapper86_f14108 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 893 7) = a (.wire 71 39) * a (.virt 13954) := by
  have c55449 := (publicBatchWrapper86_copies1732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55450 := (publicBatchWrapper86_copies1732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55451 := (publicBatchWrapper86_copies1732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_893_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row893 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_893_1
  simp only [← c55449, ← c55450, ← c55451] at e_893_1
  have hr := e_893_1
  linear_combination hr

theorem publicBatchWrapper86_f14109 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 893 11) = a (.wire 71 39) * a (.virt 13955) := by
  have c55452 := (publicBatchWrapper86_copies1732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55453 := (publicBatchWrapper86_copies1732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55454 := (publicBatchWrapper86_copies1732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_893_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row893 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_893_2
  simp only [← c55452, ← c55453, ← c55454] at e_893_2
  have hr := e_893_2
  linear_combination hr

theorem publicBatchWrapper86_f14110 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 893 15) = a (.wire 71 39) * a (.virt 13956) := by
  have c55455 := (publicBatchWrapper86_copies1732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c55456 := (publicBatchWrapper86_copies1733 a h).1
  have c55457 := (publicBatchWrapper86_copies1733 a h).2.1
  have e_893_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row893 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_893_3
  simp only [← c55455, ← c55456, ← c55457] at e_893_3
  have hr := e_893_3
  linear_combination hr

theorem publicBatchWrapper86_f14111 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 893 19) = a (.wire 71 39) * a (.virt 13957) := by
  have c55458 := (publicBatchWrapper86_copies1733 a h).2.2.1
  have c55459 := (publicBatchWrapper86_copies1733 a h).2.2.2.1
  have c55460 := (publicBatchWrapper86_copies1733 a h).2.2.2.2.1
  have e_893_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row893 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_893_4
  simp only [← c55458, ← c55459, ← c55460] at e_893_4
  have hr := e_893_4
  linear_combination hr

theorem publicBatchWrapper86_f14112 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 893 23) = a (.wire 71 39) * a (.virt 13958) := by
  have c55461 := (publicBatchWrapper86_copies1733 a h).2.2.2.2.2.1
  have c55462 := (publicBatchWrapper86_copies1733 a h).2.2.2.2.2.2.1
  have c55463 := (publicBatchWrapper86_copies1733 a h).2.2.2.2.2.2.2.1
  have e_893_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row893 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_893_5
  simp only [← c55461, ← c55462, ← c55463] at e_893_5
  have hr := e_893_5
  linear_combination hr

theorem publicBatchWrapper86_f14113 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 893 27) = a (.wire 71 39) * a (.virt 13959) := by
  have c55464 := (publicBatchWrapper86_copies1733 a h).2.2.2.2.2.2.2.2.1
  have c55465 := (publicBatchWrapper86_copies1733 a h).2.2.2.2.2.2.2.2.2.1
  have c55466 := (publicBatchWrapper86_copies1733 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_893_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row893 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_893_6
  simp only [← c55464, ← c55465, ← c55466] at e_893_6
  have hr := e_893_6
  linear_combination hr

theorem publicBatchWrapper86_f14114 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 893 31) = a (.wire 71 39) * a (.virt 13960) := by
  have c55467 := (publicBatchWrapper86_copies1733 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c55468 := (publicBatchWrapper86_copies1733 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55469 := (publicBatchWrapper86_copies1733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_893_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row893 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_893_7
  simp only [← c55467, ← c55468, ← c55469] at e_893_7
  have hr := e_893_7
  linear_combination hr

theorem publicBatchWrapper86_f14115 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 893 35) = a (.wire 71 39) * a (.virt 13961) := by
  have c55470 := (publicBatchWrapper86_copies1733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55471 := (publicBatchWrapper86_copies1733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55472 := (publicBatchWrapper86_copies1733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_893_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row893 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_893_8
  simp only [← c55470, ← c55471, ← c55472] at e_893_8
  have hr := e_893_8
  linear_combination hr

theorem publicBatchWrapper86_f14116 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 893 39) = a (.wire 71 39) * a (.virt 13962) := by
  have c55473 := (publicBatchWrapper86_copies1733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55474 := (publicBatchWrapper86_copies1733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55475 := (publicBatchWrapper86_copies1733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_893_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row893 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_893_9
  simp only [← c55473, ← c55474, ← c55475] at e_893_9
  have hr := e_893_9
  linear_combination hr

theorem publicBatchWrapper86_f14117 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 893 43) = a (.wire 71 39) * a (.virt 13963) := by
  have c55476 := (publicBatchWrapper86_copies1733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55477 := (publicBatchWrapper86_copies1733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55478 := (publicBatchWrapper86_copies1733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_893_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row893 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_893_10
  simp only [← c55476, ← c55477, ← c55478] at e_893_10
  have hr := e_893_10
  linear_combination hr

theorem publicBatchWrapper86_f14118 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 893 47) = a (.wire 71 39) * a (.virt 13964) := by
  have c55479 := (publicBatchWrapper86_copies1733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55480 := (publicBatchWrapper86_copies1733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55481 := (publicBatchWrapper86_copies1733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_893_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row893 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_893_11
  simp only [← c55479, ← c55480, ← c55481] at e_893_11
  have hr := e_893_11
  linear_combination hr

theorem publicBatchWrapper86_f14119 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 893 51) = a (.wire 71 39) * a (.virt 13965) := by
  have c55482 := (publicBatchWrapper86_copies1733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55483 := (publicBatchWrapper86_copies1733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55484 := (publicBatchWrapper86_copies1733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_893_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row893 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_893_12
  simp only [← c55482, ← c55483, ← c55484] at e_893_12
  have hr := e_893_12
  linear_combination hr

theorem publicBatchWrapper86_f14120 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 893 55) = a (.wire 71 39) * a (.virt 13966) := by
  have c55485 := (publicBatchWrapper86_copies1733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55486 := (publicBatchWrapper86_copies1733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55487 := (publicBatchWrapper86_copies1733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_893_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row893 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_893_13
  simp only [← c55485, ← c55486, ← c55487] at e_893_13
  have hr := e_893_13
  linear_combination hr

theorem publicBatchWrapper86_f14121 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 893 59) = a (.wire 71 39) * a (.virt 13967) := by
  have c55488 := (publicBatchWrapper86_copies1734 a h).1
  have c55489 := (publicBatchWrapper86_copies1734 a h).2.1
  have c55490 := (publicBatchWrapper86_copies1734 a h).2.2.1
  have e_893_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row893 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_893_14
  simp only [← c55488, ← c55489, ← c55490] at e_893_14
  have hr := e_893_14
  linear_combination hr

theorem publicBatchWrapper86_f14122 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 893 63) = a (.wire 71 39) * a (.virt 13968) := by
  have c55491 := (publicBatchWrapper86_copies1734 a h).2.2.2.1
  have c55492 := (publicBatchWrapper86_copies1734 a h).2.2.2.2.1
  have c55493 := (publicBatchWrapper86_copies1734 a h).2.2.2.2.2.1
  have e_893_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row893 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_893_15
  simp only [← c55491, ← c55492, ← c55493] at e_893_15
  have hr := e_893_15
  linear_combination hr

theorem publicBatchWrapper86_f14123 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 893 67) = a (.wire 71 39) * a (.virt 13969) := by
  have c55494 := (publicBatchWrapper86_copies1734 a h).2.2.2.2.2.2.1
  have c55495 := (publicBatchWrapper86_copies1734 a h).2.2.2.2.2.2.2.1
  have c55496 := (publicBatchWrapper86_copies1734 a h).2.2.2.2.2.2.2.2.1
  have e_893_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row893 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_893_16
  simp only [← c55494, ← c55495, ← c55496] at e_893_16
  have hr := e_893_16
  linear_combination hr

theorem publicBatchWrapper86_f14124 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 893 71) = a (.wire 71 75) * a (.virt 14010) := by
  have c55497 := (publicBatchWrapper86_copies1734 a h).2.2.2.2.2.2.2.2.2.1
  have c55498 := (publicBatchWrapper86_copies1734 a h).2.2.2.2.2.2.2.2.2.2.1
  have c55499 := (publicBatchWrapper86_copies1734 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_893_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row893 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_893_17
  simp only [← c55497, ← c55498, ← c55499] at e_893_17
  have hr := e_893_17
  linear_combination hr

theorem publicBatchWrapper86_f14125 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 893 75) = a (.wire 71 75) * a (.virt 14011) := by
  have c55500 := (publicBatchWrapper86_copies1734 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55501 := (publicBatchWrapper86_copies1734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55502 := (publicBatchWrapper86_copies1734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_893_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row893 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_893_18
  simp only [← c55500, ← c55501, ← c55502] at e_893_18
  have hr := e_893_18
  linear_combination hr

theorem publicBatchWrapper86_f14126 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 893 79) = a (.wire 71 75) * a (.virt 14012) := by
  have c55503 := (publicBatchWrapper86_copies1734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55504 := (publicBatchWrapper86_copies1734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55505 := (publicBatchWrapper86_copies1734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_893_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row893 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_893_19
  simp only [← c55503, ← c55504, ← c55505] at e_893_19
  have hr := e_893_19
  linear_combination hr

theorem publicBatchWrapper86_f14127 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 894 3) = a (.wire 71 75) * a (.virt 14013) := by
  have c55506 := (publicBatchWrapper86_copies1734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55507 := (publicBatchWrapper86_copies1734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55508 := (publicBatchWrapper86_copies1734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_894_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row894 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_894_0
  simp only [← c55506, ← c55507, ← c55508] at e_894_0
  have hr := e_894_0
  linear_combination hr

theorem publicBatchWrapper86_f14128 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 894 7) = a (.wire 71 75) * a (.virt 14014) := by
  have c55509 := (publicBatchWrapper86_copies1734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55510 := (publicBatchWrapper86_copies1734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55511 := (publicBatchWrapper86_copies1734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_894_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row894 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_894_1
  simp only [← c55509, ← c55510, ← c55511] at e_894_1
  have hr := e_894_1
  linear_combination hr

theorem publicBatchWrapper86_f14129 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 894 11) = a (.wire 71 75) * a (.virt 14015) := by
  have c55512 := (publicBatchWrapper86_copies1734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55513 := (publicBatchWrapper86_copies1734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55514 := (publicBatchWrapper86_copies1734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_894_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row894 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_894_2
  simp only [← c55512, ← c55513, ← c55514] at e_894_2
  have hr := e_894_2
  linear_combination hr

theorem publicBatchWrapper86_f14130 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 894 15) = a (.wire 71 75) * a (.virt 14016) := by
  have c55515 := (publicBatchWrapper86_copies1734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55516 := (publicBatchWrapper86_copies1734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55517 := (publicBatchWrapper86_copies1734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_894_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row894 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_894_3
  simp only [← c55515, ← c55516, ← c55517] at e_894_3
  have hr := e_894_3
  linear_combination hr

theorem publicBatchWrapper86_f14131 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 894 19) = a (.wire 71 75) * a (.virt 14017) := by
  have c55518 := (publicBatchWrapper86_copies1734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55519 := (publicBatchWrapper86_copies1734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c55520 := (publicBatchWrapper86_copies1735 a h).1
  have e_894_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row894 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_894_4
  simp only [← c55518, ← c55519, ← c55520] at e_894_4
  have hr := e_894_4
  linear_combination hr

theorem publicBatchWrapper86_f14132 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 894 23) = a (.wire 71 75) * a (.virt 14018) := by
  have c55521 := (publicBatchWrapper86_copies1735 a h).2.1
  have c55522 := (publicBatchWrapper86_copies1735 a h).2.2.1
  have c55523 := (publicBatchWrapper86_copies1735 a h).2.2.2.1
  have e_894_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row894 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_894_5
  simp only [← c55521, ← c55522, ← c55523] at e_894_5
  have hr := e_894_5
  linear_combination hr

theorem publicBatchWrapper86_f14133 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 894 27) = a (.wire 71 75) * a (.virt 14019) := by
  have c55524 := (publicBatchWrapper86_copies1735 a h).2.2.2.2.1
  have c55525 := (publicBatchWrapper86_copies1735 a h).2.2.2.2.2.1
  have c55526 := (publicBatchWrapper86_copies1735 a h).2.2.2.2.2.2.1
  have e_894_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row894 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_894_6
  simp only [← c55524, ← c55525, ← c55526] at e_894_6
  have hr := e_894_6
  linear_combination hr

theorem publicBatchWrapper86_f14134 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 894 31) = a (.wire 71 75) * a (.virt 14020) := by
  have c55527 := (publicBatchWrapper86_copies1735 a h).2.2.2.2.2.2.2.1
  have c55528 := (publicBatchWrapper86_copies1735 a h).2.2.2.2.2.2.2.2.1
  have c55529 := (publicBatchWrapper86_copies1735 a h).2.2.2.2.2.2.2.2.2.1
  have e_894_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row894 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_894_7
  simp only [← c55527, ← c55528, ← c55529] at e_894_7
  have hr := e_894_7
  linear_combination hr

theorem publicBatchWrapper86_f14135 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 894 35) = a (.wire 71 75) * a (.virt 14021) := by
  have c55530 := (publicBatchWrapper86_copies1735 a h).2.2.2.2.2.2.2.2.2.2.1
  have c55531 := (publicBatchWrapper86_copies1735 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c55532 := (publicBatchWrapper86_copies1735 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_894_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row894 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_894_8
  simp only [← c55530, ← c55531, ← c55532] at e_894_8
  have hr := e_894_8
  linear_combination hr

theorem publicBatchWrapper86_f14136 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 894 39) = a (.wire 71 75) * a (.virt 14022) := by
  have c55533 := (publicBatchWrapper86_copies1735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55534 := (publicBatchWrapper86_copies1735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55535 := (publicBatchWrapper86_copies1735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_894_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row894 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_894_9
  simp only [← c55533, ← c55534, ← c55535] at e_894_9
  have hr := e_894_9
  linear_combination hr

theorem publicBatchWrapper86_f14137 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 894 43) = a (.wire 71 75) * a (.virt 14023) := by
  have c55536 := (publicBatchWrapper86_copies1735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55537 := (publicBatchWrapper86_copies1735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55538 := (publicBatchWrapper86_copies1735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_894_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row894 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_894_10
  simp only [← c55536, ← c55537, ← c55538] at e_894_10
  have hr := e_894_10
  linear_combination hr

theorem publicBatchWrapper86_f14138 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 894 47) = a (.wire 71 75) * a (.virt 14024) := by
  have c55539 := (publicBatchWrapper86_copies1735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55540 := (publicBatchWrapper86_copies1735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55541 := (publicBatchWrapper86_copies1735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_894_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row894 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_894_11
  simp only [← c55539, ← c55540, ← c55541] at e_894_11
  have hr := e_894_11
  linear_combination hr

theorem publicBatchWrapper86_f14139 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 894 51) = a (.wire 71 75) * a (.virt 14025) := by
  have c55542 := (publicBatchWrapper86_copies1735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55543 := (publicBatchWrapper86_copies1735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55544 := (publicBatchWrapper86_copies1735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_894_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row894 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_894_12
  simp only [← c55542, ← c55543, ← c55544] at e_894_12
  have hr := e_894_12
  linear_combination hr

theorem publicBatchWrapper86_f14140 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 894 55) = a (.wire 71 75) * a (.virt 14026) := by
  have c55545 := (publicBatchWrapper86_copies1735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55546 := (publicBatchWrapper86_copies1735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55547 := (publicBatchWrapper86_copies1735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_894_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row894 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_894_13
  simp only [← c55545, ← c55546, ← c55547] at e_894_13
  have hr := e_894_13
  linear_combination hr

theorem publicBatchWrapper86_f14141 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 894 59) = a (.wire 71 75) * a (.virt 14027) := by
  have c55548 := (publicBatchWrapper86_copies1735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55549 := (publicBatchWrapper86_copies1735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55550 := (publicBatchWrapper86_copies1735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_894_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row894 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_894_14
  simp only [← c55548, ← c55549, ← c55550] at e_894_14
  have hr := e_894_14
  linear_combination hr

theorem publicBatchWrapper86_f14142 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 894 63) = a (.wire 71 75) * a (.virt 14028) := by
  have c55551 := (publicBatchWrapper86_copies1735 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c55552 := (publicBatchWrapper86_copies1736 a h).1
  have c55553 := (publicBatchWrapper86_copies1736 a h).2.1
  have e_894_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row894 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_894_15
  simp only [← c55551, ← c55552, ← c55553] at e_894_15
  have hr := e_894_15
  linear_combination hr

theorem publicBatchWrapper86_f14143 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 894 67) = a (.wire 71 75) * a (.virt 14029) := by
  have c55554 := (publicBatchWrapper86_copies1736 a h).2.2.1
  have c55555 := (publicBatchWrapper86_copies1736 a h).2.2.2.1
  have c55556 := (publicBatchWrapper86_copies1736 a h).2.2.2.2.1
  have e_894_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row894 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_894_16
  simp only [← c55554, ← c55555, ← c55556] at e_894_16
  have hr := e_894_16
  linear_combination hr

theorem publicBatchWrapper86_f14144 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 894 71) = a (.wire 71 75) * a (.virt 14030) := by
  have c55557 := (publicBatchWrapper86_copies1736 a h).2.2.2.2.2.1
  have c55558 := (publicBatchWrapper86_copies1736 a h).2.2.2.2.2.2.1
  have c55559 := (publicBatchWrapper86_copies1736 a h).2.2.2.2.2.2.2.1
  have e_894_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row894 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_894_17
  simp only [← c55557, ← c55558, ← c55559] at e_894_17
  have hr := e_894_17
  linear_combination hr

theorem publicBatchWrapper86_f14145 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 894 75) = a (.wire 71 75) * a (.virt 14031) := by
  have c55560 := (publicBatchWrapper86_copies1736 a h).2.2.2.2.2.2.2.2.1
  have c55561 := (publicBatchWrapper86_copies1736 a h).2.2.2.2.2.2.2.2.2.1
  have c55562 := (publicBatchWrapper86_copies1736 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_894_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row894 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_894_18
  simp only [← c55560, ← c55561, ← c55562] at e_894_18
  have hr := e_894_18
  linear_combination hr

theorem publicBatchWrapper86_f14146 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 894 79) = a (.wire 71 75) * a (.virt 14032) := by
  have c55563 := (publicBatchWrapper86_copies1736 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c55564 := (publicBatchWrapper86_copies1736 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55565 := (publicBatchWrapper86_copies1736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_894_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row894 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_894_19
  simp only [← c55563, ← c55564, ← c55565] at e_894_19
  have hr := e_894_19
  linear_combination hr

theorem publicBatchWrapper86_f14147 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 895 3) = a (.wire 71 75) * a (.virt 14033) := by
  have c55566 := (publicBatchWrapper86_copies1736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55567 := (publicBatchWrapper86_copies1736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55568 := (publicBatchWrapper86_copies1736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_895_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row895 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_895_0
  simp only [← c55566, ← c55567, ← c55568] at e_895_0
  have hr := e_895_0
  linear_combination hr

theorem publicBatchWrapper86_f14148 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 895 7) = a (.wire 71 75) * a (.virt 14034) := by
  have c55569 := (publicBatchWrapper86_copies1736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55570 := (publicBatchWrapper86_copies1736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55571 := (publicBatchWrapper86_copies1736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_895_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row895 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_895_1
  simp only [← c55569, ← c55570, ← c55571] at e_895_1
  have hr := e_895_1
  linear_combination hr

theorem publicBatchWrapper86_f14149 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 895 11) = a (.wire 71 75) * a (.virt 14035) := by
  have c55572 := (publicBatchWrapper86_copies1736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55573 := (publicBatchWrapper86_copies1736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55574 := (publicBatchWrapper86_copies1736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_895_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row895 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_895_2
  simp only [← c55572, ← c55573, ← c55574] at e_895_2
  have hr := e_895_2
  linear_combination hr

theorem publicBatchWrapper86_f14150 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 895 15) = a (.wire 71 75) * a (.virt 14036) := by
  have c55575 := (publicBatchWrapper86_copies1736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55576 := (publicBatchWrapper86_copies1736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55577 := (publicBatchWrapper86_copies1736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_895_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row895 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_895_3
  simp only [← c55575, ← c55576, ← c55577] at e_895_3
  have hr := e_895_3
  linear_combination hr

theorem publicBatchWrapper86_f14151 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 895 19) = a (.wire 71 75) * a (.virt 14037) := by
  have c55578 := (publicBatchWrapper86_copies1736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55579 := (publicBatchWrapper86_copies1736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55580 := (publicBatchWrapper86_copies1736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_895_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row895 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_895_4
  simp only [← c55578, ← c55579, ← c55580] at e_895_4
  have hr := e_895_4
  linear_combination hr

theorem publicBatchWrapper86_f14152 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 895 23) = a (.wire 71 75) * a (.virt 14038) := by
  have c55581 := (publicBatchWrapper86_copies1736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55582 := (publicBatchWrapper86_copies1736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55583 := (publicBatchWrapper86_copies1736 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_895_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row895 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_895_5
  simp only [← c55581, ← c55582, ← c55583] at e_895_5
  have hr := e_895_5
  linear_combination hr

theorem publicBatchWrapper86_f14153 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 895 27) = a (.wire 71 75) * a (.virt 14039) := by
  have c55584 := (publicBatchWrapper86_copies1737 a h).1
  have c55585 := (publicBatchWrapper86_copies1737 a h).2.1
  have c55586 := (publicBatchWrapper86_copies1737 a h).2.2.1
  have e_895_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row895 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_895_6
  simp only [← c55584, ← c55585, ← c55586] at e_895_6
  have hr := e_895_6
  linear_combination hr

theorem publicBatchWrapper86_f14154 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 895 31) = a (.wire 71 75) * a (.virt 14040) := by
  have c55587 := (publicBatchWrapper86_copies1737 a h).2.2.2.1
  have c55588 := (publicBatchWrapper86_copies1737 a h).2.2.2.2.1
  have c55589 := (publicBatchWrapper86_copies1737 a h).2.2.2.2.2.1
  have e_895_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row895 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_895_7
  simp only [← c55587, ← c55588, ← c55589] at e_895_7
  have hr := e_895_7
  linear_combination hr

theorem publicBatchWrapper86_f14155 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 895 35) = a (.wire 71 75) * a (.virt 14041) := by
  have c55590 := (publicBatchWrapper86_copies1737 a h).2.2.2.2.2.2.1
  have c55591 := (publicBatchWrapper86_copies1737 a h).2.2.2.2.2.2.2.1
  have c55592 := (publicBatchWrapper86_copies1737 a h).2.2.2.2.2.2.2.2.1
  have e_895_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row895 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_895_8
  simp only [← c55590, ← c55591, ← c55592] at e_895_8
  have hr := e_895_8
  linear_combination hr

theorem publicBatchWrapper86_f14156 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 895 39) = a (.wire 71 75) * a (.virt 14042) := by
  have c55593 := (publicBatchWrapper86_copies1737 a h).2.2.2.2.2.2.2.2.2.1
  have c55594 := (publicBatchWrapper86_copies1737 a h).2.2.2.2.2.2.2.2.2.2.1
  have c55595 := (publicBatchWrapper86_copies1737 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_895_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row895 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_895_9
  simp only [← c55593, ← c55594, ← c55595] at e_895_9
  have hr := e_895_9
  linear_combination hr

theorem publicBatchWrapper86_f14157 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 895 43) = a (.wire 71 75) * a (.virt 14043) := by
  have c55596 := (publicBatchWrapper86_copies1737 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55597 := (publicBatchWrapper86_copies1737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55598 := (publicBatchWrapper86_copies1737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_895_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row895 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_895_10
  simp only [← c55596, ← c55597, ← c55598] at e_895_10
  have hr := e_895_10
  linear_combination hr

theorem publicBatchWrapper86_f14158 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 895 47) = a (.wire 71 75) * a (.virt 14044) := by
  have c55599 := (publicBatchWrapper86_copies1737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55600 := (publicBatchWrapper86_copies1737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55601 := (publicBatchWrapper86_copies1737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_895_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row895 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_895_11
  simp only [← c55599, ← c55600, ← c55601] at e_895_11
  have hr := e_895_11
  linear_combination hr

theorem publicBatchWrapper86_f14159 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 895 51) = a (.wire 71 75) * a (.virt 14045) := by
  have c55602 := (publicBatchWrapper86_copies1737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55603 := (publicBatchWrapper86_copies1737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55604 := (publicBatchWrapper86_copies1737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_895_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row895 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_895_12
  simp only [← c55602, ← c55603, ← c55604] at e_895_12
  have hr := e_895_12
  linear_combination hr

theorem publicBatchWrapper86_f14160 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 895 55) = a (.wire 71 75) * a (.virt 14046) := by
  have c55605 := (publicBatchWrapper86_copies1737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55606 := (publicBatchWrapper86_copies1737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55607 := (publicBatchWrapper86_copies1737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_895_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row895 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_895_13
  simp only [← c55605, ← c55606, ← c55607] at e_895_13
  have hr := e_895_13
  linear_combination hr

theorem publicBatchWrapper86_f14161 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 895 59) = a (.wire 71 75) * a (.virt 14047) := by
  have c55608 := (publicBatchWrapper86_copies1737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55609 := (publicBatchWrapper86_copies1737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55610 := (publicBatchWrapper86_copies1737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_895_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row895 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_895_14
  simp only [← c55608, ← c55609, ← c55610] at e_895_14
  have hr := e_895_14
  linear_combination hr

theorem publicBatchWrapper86_f14162 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 895 63) = a (.wire 71 75) * a (.virt 14048) := by
  have c55611 := (publicBatchWrapper86_copies1737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55612 := (publicBatchWrapper86_copies1737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55613 := (publicBatchWrapper86_copies1737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_895_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row895 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_895_15
  simp only [← c55611, ← c55612, ← c55613] at e_895_15
  have hr := e_895_15
  linear_combination hr

theorem publicBatchWrapper86_f14163 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 895 67) = a (.wire 71 75) * a (.virt 14049) := by
  have c55614 := (publicBatchWrapper86_copies1737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55615 := (publicBatchWrapper86_copies1737 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c55616 := (publicBatchWrapper86_copies1738 a h).1
  have e_895_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row895 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_895_16
  simp only [← c55614, ← c55615, ← c55616] at e_895_16
  have hr := e_895_16
  linear_combination hr

theorem publicBatchWrapper86_f14164 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 895 71) = a (.wire 71 75) * a (.virt 14050) := by
  have c55617 := (publicBatchWrapper86_copies1738 a h).2.1
  have c55618 := (publicBatchWrapper86_copies1738 a h).2.2.1
  have c55619 := (publicBatchWrapper86_copies1738 a h).2.2.2.1
  have e_895_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row895 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_895_17
  simp only [← c55617, ← c55618, ← c55619] at e_895_17
  have hr := e_895_17
  linear_combination hr

theorem publicBatchWrapper86_f14165 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 895 75) = a (.wire 71 75) * a (.virt 14051) := by
  have c55620 := (publicBatchWrapper86_copies1738 a h).2.2.2.2.1
  have c55621 := (publicBatchWrapper86_copies1738 a h).2.2.2.2.2.1
  have c55622 := (publicBatchWrapper86_copies1738 a h).2.2.2.2.2.2.1
  have e_895_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row895 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_895_18
  simp only [← c55620, ← c55621, ← c55622] at e_895_18
  have hr := e_895_18
  linear_combination hr

theorem publicBatchWrapper86_f14166 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 895 79) = a (.wire 71 75) * a (.virt 14052) := by
  have c55623 := (publicBatchWrapper86_copies1738 a h).2.2.2.2.2.2.2.1
  have c55624 := (publicBatchWrapper86_copies1738 a h).2.2.2.2.2.2.2.2.1
  have c55625 := (publicBatchWrapper86_copies1738 a h).2.2.2.2.2.2.2.2.2.1
  have e_895_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row895 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_895_19
  simp only [← c55623, ← c55624, ← c55625] at e_895_19
  have hr := e_895_19
  linear_combination hr

theorem publicBatchWrapper86_f14167 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 896 3) = a (.wire 71 75) * a (.virt 14053) := by
  have c55626 := (publicBatchWrapper86_copies1738 a h).2.2.2.2.2.2.2.2.2.2.1
  have c55627 := (publicBatchWrapper86_copies1738 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c55628 := (publicBatchWrapper86_copies1738 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_896_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row896 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_896_0
  simp only [← c55626, ← c55627, ← c55628] at e_896_0
  have hr := e_896_0
  linear_combination hr

theorem publicBatchWrapper86_f14168 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 896 7) = a (.wire 71 75) * a (.virt 14054) := by
  have c55629 := (publicBatchWrapper86_copies1738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55630 := (publicBatchWrapper86_copies1738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55631 := (publicBatchWrapper86_copies1738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_896_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row896 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_896_1
  simp only [← c55629, ← c55630, ← c55631] at e_896_1
  have hr := e_896_1
  linear_combination hr

theorem publicBatchWrapper86_f14169 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 896 11) = a (.wire 71 75) * a (.virt 14055) := by
  have c55632 := (publicBatchWrapper86_copies1738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55633 := (publicBatchWrapper86_copies1738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55634 := (publicBatchWrapper86_copies1738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_896_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row896 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_896_2
  simp only [← c55632, ← c55633, ← c55634] at e_896_2
  have hr := e_896_2
  linear_combination hr

theorem publicBatchWrapper86_f14170 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 896 15) = a (.wire 71 75) * a (.virt 14056) := by
  have c55635 := (publicBatchWrapper86_copies1738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55636 := (publicBatchWrapper86_copies1738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55637 := (publicBatchWrapper86_copies1738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_896_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row896 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_896_3
  simp only [← c55635, ← c55636, ← c55637] at e_896_3
  have hr := e_896_3
  linear_combination hr

theorem publicBatchWrapper86_f14171 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 896 19) = a (.wire 71 75) * a (.virt 14057) := by
  have c55638 := (publicBatchWrapper86_copies1738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55639 := (publicBatchWrapper86_copies1738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55640 := (publicBatchWrapper86_copies1738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_896_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row896 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_896_4
  simp only [← c55638, ← c55639, ← c55640] at e_896_4
  have hr := e_896_4
  linear_combination hr

theorem publicBatchWrapper86_f14172 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 896 23) = a (.wire 71 75) * a (.virt 14058) := by
  have c55641 := (publicBatchWrapper86_copies1738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55642 := (publicBatchWrapper86_copies1738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55643 := (publicBatchWrapper86_copies1738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_896_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row896 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_896_5
  simp only [← c55641, ← c55642, ← c55643] at e_896_5
  have hr := e_896_5
  linear_combination hr

theorem publicBatchWrapper86_f14173 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 896 27) = a (.wire 71 75) * a (.virt 14059) := by
  have c55644 := (publicBatchWrapper86_copies1738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55645 := (publicBatchWrapper86_copies1738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55646 := (publicBatchWrapper86_copies1738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_896_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row896 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_896_6
  simp only [← c55644, ← c55645, ← c55646] at e_896_6
  have hr := e_896_6
  linear_combination hr

theorem publicBatchWrapper86_f14174 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 896 31) = a (.wire 71 75) * a (.virt 14060) := by
  have c55647 := (publicBatchWrapper86_copies1738 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c55648 := (publicBatchWrapper86_copies1739 a h).1
  have c55649 := (publicBatchWrapper86_copies1739 a h).2.1
  have e_896_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row896 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_896_7
  simp only [← c55647, ← c55648, ← c55649] at e_896_7
  have hr := e_896_7
  linear_combination hr

theorem publicBatchWrapper86_f14175 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 896 35) = a (.wire 71 75) * a (.virt 14061) := by
  have c55650 := (publicBatchWrapper86_copies1739 a h).2.2.1
  have c55651 := (publicBatchWrapper86_copies1739 a h).2.2.2.1
  have c55652 := (publicBatchWrapper86_copies1739 a h).2.2.2.2.1
  have e_896_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row896 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_896_8
  simp only [← c55650, ← c55651, ← c55652] at e_896_8
  have hr := e_896_8
  linear_combination hr

theorem publicBatchWrapper86_f14176 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 896 39) = a (.wire 71 75) * a (.virt 14062) := by
  have c55653 := (publicBatchWrapper86_copies1739 a h).2.2.2.2.2.1
  have c55654 := (publicBatchWrapper86_copies1739 a h).2.2.2.2.2.2.1
  have c55655 := (publicBatchWrapper86_copies1739 a h).2.2.2.2.2.2.2.1
  have e_896_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row896 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_896_9
  simp only [← c55653, ← c55654, ← c55655] at e_896_9
  have hr := e_896_9
  linear_combination hr

theorem publicBatchWrapper86_f14177 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 896 43) = a (.wire 71 75) * a (.virt 14063) := by
  have c55656 := (publicBatchWrapper86_copies1739 a h).2.2.2.2.2.2.2.2.1
  have c55657 := (publicBatchWrapper86_copies1739 a h).2.2.2.2.2.2.2.2.2.1
  have c55658 := (publicBatchWrapper86_copies1739 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_896_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row896 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_896_10
  simp only [← c55656, ← c55657, ← c55658] at e_896_10
  have hr := e_896_10
  linear_combination hr

theorem publicBatchWrapper86_f14178 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 896 47) = a (.wire 71 75) * a (.virt 14064) := by
  have c55659 := (publicBatchWrapper86_copies1739 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c55660 := (publicBatchWrapper86_copies1739 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55661 := (publicBatchWrapper86_copies1739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_896_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row896 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_896_11
  simp only [← c55659, ← c55660, ← c55661] at e_896_11
  have hr := e_896_11
  linear_combination hr

theorem publicBatchWrapper86_f14179 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 896 51) = a (.wire 71 75) * a (.virt 14065) := by
  have c55662 := (publicBatchWrapper86_copies1739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55663 := (publicBatchWrapper86_copies1739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55664 := (publicBatchWrapper86_copies1739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_896_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row896 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_896_12
  simp only [← c55662, ← c55663, ← c55664] at e_896_12
  have hr := e_896_12
  linear_combination hr

theorem publicBatchWrapper86_f14180 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 896 55) = a (.wire 71 75) * a (.virt 14066) := by
  have c55665 := (publicBatchWrapper86_copies1739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55666 := (publicBatchWrapper86_copies1739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55667 := (publicBatchWrapper86_copies1739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_896_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row896 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_896_13
  simp only [← c55665, ← c55666, ← c55667] at e_896_13
  have hr := e_896_13
  linear_combination hr

theorem publicBatchWrapper86_f14181 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 896 59) = a (.wire 71 75) * a (.virt 14067) := by
  have c55668 := (publicBatchWrapper86_copies1739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55669 := (publicBatchWrapper86_copies1739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55670 := (publicBatchWrapper86_copies1739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_896_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row896 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_896_14
  simp only [← c55668, ← c55669, ← c55670] at e_896_14
  have hr := e_896_14
  linear_combination hr

theorem publicBatchWrapper86_f14182 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 896 63) = a (.wire 71 75) * a (.virt 14068) := by
  have c55671 := (publicBatchWrapper86_copies1739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55672 := (publicBatchWrapper86_copies1739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55673 := (publicBatchWrapper86_copies1739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_896_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row896 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_896_15
  simp only [← c55671, ← c55672, ← c55673] at e_896_15
  have hr := e_896_15
  linear_combination hr

theorem publicBatchWrapper86_f14183 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 896 67) = a (.wire 71 75) * a (.virt 14069) := by
  have c55674 := (publicBatchWrapper86_copies1739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55675 := (publicBatchWrapper86_copies1739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55676 := (publicBatchWrapper86_copies1739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_896_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row896 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_896_16
  simp only [← c55674, ← c55675, ← c55676] at e_896_16
  have hr := e_896_16
  linear_combination hr

theorem publicBatchWrapper86_f14184 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 896 71) = a (.wire 71 75) * a (.virt 14070) := by
  have c55677 := (publicBatchWrapper86_copies1739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55678 := (publicBatchWrapper86_copies1739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55679 := (publicBatchWrapper86_copies1739 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_896_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row896 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_896_17
  simp only [← c55677, ← c55678, ← c55679] at e_896_17
  have hr := e_896_17
  linear_combination hr

theorem publicBatchWrapper86_f14185 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 896 75) = a (.wire 71 75) * a (.virt 14071) := by
  have c55680 := (publicBatchWrapper86_copies1740 a h).1
  have c55681 := (publicBatchWrapper86_copies1740 a h).2.1
  have c55682 := (publicBatchWrapper86_copies1740 a h).2.2.1
  have e_896_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row896 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_896_18
  simp only [← c55680, ← c55681, ← c55682] at e_896_18
  have hr := e_896_18
  linear_combination hr

theorem publicBatchWrapper86_f14186 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 896 79) = a (.wire 71 75) * a (.virt 14072) := by
  have c55683 := (publicBatchWrapper86_copies1740 a h).2.2.2.1
  have c55684 := (publicBatchWrapper86_copies1740 a h).2.2.2.2.1
  have c55685 := (publicBatchWrapper86_copies1740 a h).2.2.2.2.2.1
  have e_896_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row896 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_896_19
  simp only [← c55683, ← c55684, ← c55685] at e_896_19
  have hr := e_896_19
  linear_combination hr

theorem publicBatchWrapper86_f14187 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 897 3) = a (.wire 71 75) * a (.virt 14073) := by
  have c55686 := (publicBatchWrapper86_copies1740 a h).2.2.2.2.2.2.1
  have c55687 := (publicBatchWrapper86_copies1740 a h).2.2.2.2.2.2.2.1
  have c55688 := (publicBatchWrapper86_copies1740 a h).2.2.2.2.2.2.2.2.1
  have e_897_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row897 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_897_0
  simp only [← c55686, ← c55687, ← c55688] at e_897_0
  have hr := e_897_0
  linear_combination hr

theorem publicBatchWrapper86_f14188 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 897 7) = a (.wire 71 75) * a (.virt 14074) := by
  have c55689 := (publicBatchWrapper86_copies1740 a h).2.2.2.2.2.2.2.2.2.1
  have c55690 := (publicBatchWrapper86_copies1740 a h).2.2.2.2.2.2.2.2.2.2.1
  have c55691 := (publicBatchWrapper86_copies1740 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_897_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row897 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_897_1
  simp only [← c55689, ← c55690, ← c55691] at e_897_1
  have hr := e_897_1
  linear_combination hr

theorem publicBatchWrapper86_f14189 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 897 11) = a (.wire 71 75) * a (.virt 14075) := by
  have c55692 := (publicBatchWrapper86_copies1740 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55693 := (publicBatchWrapper86_copies1740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55694 := (publicBatchWrapper86_copies1740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_897_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row897 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_897_2
  simp only [← c55692, ← c55693, ← c55694] at e_897_2
  have hr := e_897_2
  linear_combination hr

theorem publicBatchWrapper86_f14190 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 897 15) = a (.wire 71 75) * a (.virt 14076) := by
  have c55695 := (publicBatchWrapper86_copies1740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55696 := (publicBatchWrapper86_copies1740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55697 := (publicBatchWrapper86_copies1740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_897_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row897 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_897_3
  simp only [← c55695, ← c55696, ← c55697] at e_897_3
  have hr := e_897_3
  linear_combination hr

theorem publicBatchWrapper86_f14191 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 897 19) = a (.wire 71 75) * a (.virt 14077) := by
  have c55698 := (publicBatchWrapper86_copies1740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55699 := (publicBatchWrapper86_copies1740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55700 := (publicBatchWrapper86_copies1740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_897_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row897 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_897_4
  simp only [← c55698, ← c55699, ← c55700] at e_897_4
  have hr := e_897_4
  linear_combination hr

theorem publicBatchWrapper86_f14192 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 897 23) = a (.wire 71 75) * a (.virt 14078) := by
  have c55701 := (publicBatchWrapper86_copies1740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55702 := (publicBatchWrapper86_copies1740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55703 := (publicBatchWrapper86_copies1740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_897_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row897 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_897_5
  simp only [← c55701, ← c55702, ← c55703] at e_897_5
  have hr := e_897_5
  linear_combination hr

theorem publicBatchWrapper86_f14193 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 897 27) = a (.wire 71 75) * a (.virt 14079) := by
  have c55704 := (publicBatchWrapper86_copies1740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55705 := (publicBatchWrapper86_copies1740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55706 := (publicBatchWrapper86_copies1740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_897_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row897 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_897_6
  simp only [← c55704, ← c55705, ← c55706] at e_897_6
  have hr := e_897_6
  linear_combination hr

theorem publicBatchWrapper86_f14194 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 897 31) = a (.wire 71 75) * a (.virt 14080) := by
  have c55707 := (publicBatchWrapper86_copies1740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55708 := (publicBatchWrapper86_copies1740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55709 := (publicBatchWrapper86_copies1740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_897_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row897 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_897_7
  simp only [← c55707, ← c55708, ← c55709] at e_897_7
  have hr := e_897_7
  linear_combination hr

theorem publicBatchWrapper86_f14195 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 897 35) = a (.wire 71 75) * a (.virt 14081) := by
  have c55710 := (publicBatchWrapper86_copies1740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55711 := (publicBatchWrapper86_copies1740 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c55712 := (publicBatchWrapper86_copies1741 a h).1
  have e_897_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row897 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_897_8
  simp only [← c55710, ← c55711, ← c55712] at e_897_8
  have hr := e_897_8
  linear_combination hr

theorem publicBatchWrapper86_f14196 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 897 39) = a (.wire 71 75) * a (.virt 14082) := by
  have c55713 := (publicBatchWrapper86_copies1741 a h).2.1
  have c55714 := (publicBatchWrapper86_copies1741 a h).2.2.1
  have c55715 := (publicBatchWrapper86_copies1741 a h).2.2.2.1
  have e_897_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row897 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_897_9
  simp only [← c55713, ← c55714, ← c55715] at e_897_9
  have hr := e_897_9
  linear_combination hr

theorem publicBatchWrapper86_f14197 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 897 43) = a (.wire 71 75) * a (.virt 14083) := by
  have c55716 := (publicBatchWrapper86_copies1741 a h).2.2.2.2.1
  have c55717 := (publicBatchWrapper86_copies1741 a h).2.2.2.2.2.1
  have c55718 := (publicBatchWrapper86_copies1741 a h).2.2.2.2.2.2.1
  have e_897_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row897 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_897_10
  simp only [← c55716, ← c55717, ← c55718] at e_897_10
  have hr := e_897_10
  linear_combination hr

theorem publicBatchWrapper86_f14198 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 897 47) = a (.wire 71 75) * a (.virt 14084) := by
  have c55719 := (publicBatchWrapper86_copies1741 a h).2.2.2.2.2.2.2.1
  have c55720 := (publicBatchWrapper86_copies1741 a h).2.2.2.2.2.2.2.2.1
  have c55721 := (publicBatchWrapper86_copies1741 a h).2.2.2.2.2.2.2.2.2.1
  have e_897_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row897 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_897_11
  simp only [← c55719, ← c55720, ← c55721] at e_897_11
  have hr := e_897_11
  linear_combination hr

theorem publicBatchWrapper86_f14199 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 897 51) = a (.wire 71 75) * a (.virt 14085) := by
  have c55722 := (publicBatchWrapper86_copies1741 a h).2.2.2.2.2.2.2.2.2.2.1
  have c55723 := (publicBatchWrapper86_copies1741 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c55724 := (publicBatchWrapper86_copies1741 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_897_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row897 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_897_12
  simp only [← c55722, ← c55723, ← c55724] at e_897_12
  have hr := e_897_12
  linear_combination hr

theorem publicBatchWrapper86_f14200 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 897 55) = a (.wire 71 75) * a (.virt 14086) := by
  have c55725 := (publicBatchWrapper86_copies1741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55726 := (publicBatchWrapper86_copies1741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55727 := (publicBatchWrapper86_copies1741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_897_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row897 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_897_13
  simp only [← c55725, ← c55726, ← c55727] at e_897_13
  have hr := e_897_13
  linear_combination hr

theorem publicBatchWrapper86_f14201 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 897 59) = a (.wire 71 75) * a (.virt 14087) := by
  have c55728 := (publicBatchWrapper86_copies1741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55729 := (publicBatchWrapper86_copies1741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55730 := (publicBatchWrapper86_copies1741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_897_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row897 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_897_14
  simp only [← c55728, ← c55729, ← c55730] at e_897_14
  have hr := e_897_14
  linear_combination hr

theorem publicBatchWrapper86_f14202 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 897 63) = a (.wire 71 75) * a (.virt 14088) := by
  have c55731 := (publicBatchWrapper86_copies1741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55732 := (publicBatchWrapper86_copies1741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55733 := (publicBatchWrapper86_copies1741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_897_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row897 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_897_15
  simp only [← c55731, ← c55732, ← c55733] at e_897_15
  have hr := e_897_15
  linear_combination hr

theorem publicBatchWrapper86_f14203 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 897 67) = a (.wire 71 75) * a (.virt 14089) := by
  have c55734 := (publicBatchWrapper86_copies1741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55735 := (publicBatchWrapper86_copies1741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55736 := (publicBatchWrapper86_copies1741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_897_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row897 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_897_16
  simp only [← c55734, ← c55735, ← c55736] at e_897_16
  have hr := e_897_16
  linear_combination hr

theorem publicBatchWrapper86_f14204 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 897 71) = a (.wire 71 75) * a (.virt 14090) := by
  have c55737 := (publicBatchWrapper86_copies1741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55738 := (publicBatchWrapper86_copies1741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55739 := (publicBatchWrapper86_copies1741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_897_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row897 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_897_17
  simp only [← c55737, ← c55738, ← c55739] at e_897_17
  have hr := e_897_17
  linear_combination hr

theorem publicBatchWrapper86_f14205 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 897 75) = a (.wire 71 75) * a (.virt 14091) := by
  have c55740 := (publicBatchWrapper86_copies1741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55741 := (publicBatchWrapper86_copies1741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55742 := (publicBatchWrapper86_copies1741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_897_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row897 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_897_18
  simp only [← c55740, ← c55741, ← c55742] at e_897_18
  have hr := e_897_18
  linear_combination hr

theorem publicBatchWrapper86_f14206 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 897 79) = a (.wire 71 75) * a (.virt 14092) := by
  have c55743 := (publicBatchWrapper86_copies1741 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c55744 := (publicBatchWrapper86_copies1742 a h).1
  have c55745 := (publicBatchWrapper86_copies1742 a h).2.1
  have e_897_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row897 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_897_19
  simp only [← c55743, ← c55744, ← c55745] at e_897_19
  have hr := e_897_19
  linear_combination hr

theorem publicBatchWrapper86_f14207 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 898 3) = a (.wire 71 75) * a (.virt 14093) := by
  have c55746 := (publicBatchWrapper86_copies1742 a h).2.2.1
  have c55747 := (publicBatchWrapper86_copies1742 a h).2.2.2.1
  have c55748 := (publicBatchWrapper86_copies1742 a h).2.2.2.2.1
  have e_898_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row898 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_898_0
  simp only [← c55746, ← c55747, ← c55748] at e_898_0
  have hr := e_898_0
  linear_combination hr

theorem publicBatchWrapper86_f14208 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 898 7) = a (.wire 71 75) * a (.virt 14094) := by
  have c55749 := (publicBatchWrapper86_copies1742 a h).2.2.2.2.2.1
  have c55750 := (publicBatchWrapper86_copies1742 a h).2.2.2.2.2.2.1
  have c55751 := (publicBatchWrapper86_copies1742 a h).2.2.2.2.2.2.2.1
  have e_898_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row898 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_898_1
  simp only [← c55749, ← c55750, ← c55751] at e_898_1
  have hr := e_898_1
  linear_combination hr

theorem publicBatchWrapper86_f14209 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 898 11) = a (.wire 71 75) * a (.virt 14095) := by
  have c55752 := (publicBatchWrapper86_copies1742 a h).2.2.2.2.2.2.2.2.1
  have c55753 := (publicBatchWrapper86_copies1742 a h).2.2.2.2.2.2.2.2.2.1
  have c55754 := (publicBatchWrapper86_copies1742 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_898_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row898 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_898_2
  simp only [← c55752, ← c55753, ← c55754] at e_898_2
  have hr := e_898_2
  linear_combination hr

theorem publicBatchWrapper86_f14210 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 898 15) = a (.wire 71 75) * a (.virt 14096) := by
  have c55755 := (publicBatchWrapper86_copies1742 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c55756 := (publicBatchWrapper86_copies1742 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55757 := (publicBatchWrapper86_copies1742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_898_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row898 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_898_3
  simp only [← c55755, ← c55756, ← c55757] at e_898_3
  have hr := e_898_3
  linear_combination hr

theorem publicBatchWrapper86_f14211 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 898 19) = a (.wire 71 75) * a (.virt 14097) := by
  have c55758 := (publicBatchWrapper86_copies1742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55759 := (publicBatchWrapper86_copies1742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55760 := (publicBatchWrapper86_copies1742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_898_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row898 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_898_4
  simp only [← c55758, ← c55759, ← c55760] at e_898_4
  have hr := e_898_4
  linear_combination hr

theorem publicBatchWrapper86_f14212 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 898 23) = a (.wire 71 75) * a (.virt 14098) := by
  have c55761 := (publicBatchWrapper86_copies1742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55762 := (publicBatchWrapper86_copies1742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55763 := (publicBatchWrapper86_copies1742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_898_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row898 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_898_5
  simp only [← c55761, ← c55762, ← c55763] at e_898_5
  have hr := e_898_5
  linear_combination hr

theorem publicBatchWrapper86_f14213 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 898 27) = a (.wire 71 75) * a (.virt 14099) := by
  have c55764 := (publicBatchWrapper86_copies1742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55765 := (publicBatchWrapper86_copies1742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55766 := (publicBatchWrapper86_copies1742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_898_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row898 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_898_6
  simp only [← c55764, ← c55765, ← c55766] at e_898_6
  have hr := e_898_6
  linear_combination hr

theorem publicBatchWrapper86_f14214 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 898 31) = a (.wire 71 75) * a (.virt 14100) := by
  have c55767 := (publicBatchWrapper86_copies1742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55768 := (publicBatchWrapper86_copies1742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55769 := (publicBatchWrapper86_copies1742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_898_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row898 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_898_7
  simp only [← c55767, ← c55768, ← c55769] at e_898_7
  have hr := e_898_7
  linear_combination hr

theorem publicBatchWrapper86_f14215 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 898 35) = a (.wire 71 75) * a (.virt 14101) := by
  have c55770 := (publicBatchWrapper86_copies1742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55771 := (publicBatchWrapper86_copies1742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55772 := (publicBatchWrapper86_copies1742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_898_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row898 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_898_8
  simp only [← c55770, ← c55771, ← c55772] at e_898_8
  have hr := e_898_8
  linear_combination hr

theorem publicBatchWrapper86_f14216 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 898 39) = a (.wire 71 75) * a (.virt 14102) := by
  have c55773 := (publicBatchWrapper86_copies1742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55774 := (publicBatchWrapper86_copies1742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55775 := (publicBatchWrapper86_copies1742 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_898_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row898 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_898_9
  simp only [← c55773, ← c55774, ← c55775] at e_898_9
  have hr := e_898_9
  linear_combination hr

theorem publicBatchWrapper86_f14217 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 898 43) = a (.wire 71 75) * a (.virt 14103) := by
  have c55776 := (publicBatchWrapper86_copies1743 a h).1
  have c55777 := (publicBatchWrapper86_copies1743 a h).2.1
  have c55778 := (publicBatchWrapper86_copies1743 a h).2.2.1
  have e_898_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row898 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_898_10
  simp only [← c55776, ← c55777, ← c55778] at e_898_10
  have hr := e_898_10
  linear_combination hr

theorem publicBatchWrapper86_f14218 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 898 47) = a (.wire 71 75) * a (.virt 14104) := by
  have c55779 := (publicBatchWrapper86_copies1743 a h).2.2.2.1
  have c55780 := (publicBatchWrapper86_copies1743 a h).2.2.2.2.1
  have c55781 := (publicBatchWrapper86_copies1743 a h).2.2.2.2.2.1
  have e_898_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row898 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_898_11
  simp only [← c55779, ← c55780, ← c55781] at e_898_11
  have hr := e_898_11
  linear_combination hr

theorem publicBatchWrapper86_f14219 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 898 51) = a (.wire 71 75) * a (.virt 14105) := by
  have c55782 := (publicBatchWrapper86_copies1743 a h).2.2.2.2.2.2.1
  have c55783 := (publicBatchWrapper86_copies1743 a h).2.2.2.2.2.2.2.1
  have c55784 := (publicBatchWrapper86_copies1743 a h).2.2.2.2.2.2.2.2.1
  have e_898_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row898 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_898_12
  simp only [← c55782, ← c55783, ← c55784] at e_898_12
  have hr := e_898_12
  linear_combination hr

theorem publicBatchWrapper86_f14220 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 898 55) = a (.wire 71 75) * a (.virt 14106) := by
  have c55785 := (publicBatchWrapper86_copies1743 a h).2.2.2.2.2.2.2.2.2.1
  have c55786 := (publicBatchWrapper86_copies1743 a h).2.2.2.2.2.2.2.2.2.2.1
  have c55787 := (publicBatchWrapper86_copies1743 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_898_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row898 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_898_13
  simp only [← c55785, ← c55786, ← c55787] at e_898_13
  have hr := e_898_13
  linear_combination hr

theorem publicBatchWrapper86_f14221 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 898 59) = a (.wire 71 75) * a (.virt 14107) := by
  have c55788 := (publicBatchWrapper86_copies1743 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55789 := (publicBatchWrapper86_copies1743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55790 := (publicBatchWrapper86_copies1743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_898_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row898 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_898_14
  simp only [← c55788, ← c55789, ← c55790] at e_898_14
  have hr := e_898_14
  linear_combination hr

theorem publicBatchWrapper86_f14222 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 898 63) = a (.wire 71 75) * a (.virt 14108) := by
  have c55791 := (publicBatchWrapper86_copies1743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55792 := (publicBatchWrapper86_copies1743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55793 := (publicBatchWrapper86_copies1743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_898_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row898 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_898_15
  simp only [← c55791, ← c55792, ← c55793] at e_898_15
  have hr := e_898_15
  linear_combination hr

theorem publicBatchWrapper86_f14223 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 898 67) = a (.wire 71 75) * a (.virt 14109) := by
  have c55794 := (publicBatchWrapper86_copies1743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55795 := (publicBatchWrapper86_copies1743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55796 := (publicBatchWrapper86_copies1743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_898_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row898 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_898_16
  simp only [← c55794, ← c55795, ← c55796] at e_898_16
  have hr := e_898_16
  linear_combination hr

theorem publicBatchWrapper86_f14224 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 898 71) = a (.wire 71 75) * a (.virt 14110) := by
  have c55797 := (publicBatchWrapper86_copies1743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55798 := (publicBatchWrapper86_copies1743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55799 := (publicBatchWrapper86_copies1743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_898_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row898 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_898_17
  simp only [← c55797, ← c55798, ← c55799] at e_898_17
  have hr := e_898_17
  linear_combination hr

theorem publicBatchWrapper86_f14225 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 898 75) = a (.wire 71 75) * a (.virt 14111) := by
  have c55800 := (publicBatchWrapper86_copies1743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55801 := (publicBatchWrapper86_copies1743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55802 := (publicBatchWrapper86_copies1743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_898_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row898 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_898_18
  simp only [← c55800, ← c55801, ← c55802] at e_898_18
  have hr := e_898_18
  linear_combination hr

theorem publicBatchWrapper86_f14226 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 898 79) = a (.wire 71 75) * a (.virt 14112) := by
  have c55803 := (publicBatchWrapper86_copies1743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55804 := (publicBatchWrapper86_copies1743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55805 := (publicBatchWrapper86_copies1743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_898_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row898 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_898_19
  simp only [← c55803, ← c55804, ← c55805] at e_898_19
  have hr := e_898_19
  linear_combination hr

theorem publicBatchWrapper86_f14227 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 899 3) = a (.wire 71 75) * a (.virt 14113) := by
  have c55806 := (publicBatchWrapper86_copies1743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55807 := (publicBatchWrapper86_copies1743 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c55808 := (publicBatchWrapper86_copies1744 a h).1
  have e_899_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row899 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_899_0
  simp only [← c55806, ← c55807, ← c55808] at e_899_0
  have hr := e_899_0
  linear_combination hr

theorem publicBatchWrapper86_f14228 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 899 7) = a (.wire 71 75) * a (.virt 14114) := by
  have c55809 := (publicBatchWrapper86_copies1744 a h).2.1
  have c55810 := (publicBatchWrapper86_copies1744 a h).2.2.1
  have c55811 := (publicBatchWrapper86_copies1744 a h).2.2.2.1
  have e_899_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row899 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_899_1
  simp only [← c55809, ← c55810, ← c55811] at e_899_1
  have hr := e_899_1
  linear_combination hr

theorem publicBatchWrapper86_f14229 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 899 11) = a (.wire 71 75) * a (.virt 14115) := by
  have c55812 := (publicBatchWrapper86_copies1744 a h).2.2.2.2.1
  have c55813 := (publicBatchWrapper86_copies1744 a h).2.2.2.2.2.1
  have c55814 := (publicBatchWrapper86_copies1744 a h).2.2.2.2.2.2.1
  have e_899_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row899 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_899_2
  simp only [← c55812, ← c55813, ← c55814] at e_899_2
  have hr := e_899_2
  linear_combination hr

theorem publicBatchWrapper86_f14230 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 899 15) = a (.wire 71 75) * a (.virt 14116) := by
  have c55815 := (publicBatchWrapper86_copies1744 a h).2.2.2.2.2.2.2.1
  have c55816 := (publicBatchWrapper86_copies1744 a h).2.2.2.2.2.2.2.2.1
  have c55817 := (publicBatchWrapper86_copies1744 a h).2.2.2.2.2.2.2.2.2.1
  have e_899_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row899 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_899_3
  simp only [← c55815, ← c55816, ← c55817] at e_899_3
  have hr := e_899_3
  linear_combination hr

theorem publicBatchWrapper86_f14231 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 899 19) = a (.wire 71 75) * a (.virt 14117) := by
  have c55818 := (publicBatchWrapper86_copies1744 a h).2.2.2.2.2.2.2.2.2.2.1
  have c55819 := (publicBatchWrapper86_copies1744 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c55820 := (publicBatchWrapper86_copies1744 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_899_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row899 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_899_4
  simp only [← c55818, ← c55819, ← c55820] at e_899_4
  have hr := e_899_4
  linear_combination hr

theorem publicBatchWrapper86_f14232 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 899 23) = a (.wire 71 75) * a (.virt 14118) := by
  have c55821 := (publicBatchWrapper86_copies1744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55822 := (publicBatchWrapper86_copies1744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55823 := (publicBatchWrapper86_copies1744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_899_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row899 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_899_5
  simp only [← c55821, ← c55822, ← c55823] at e_899_5
  have hr := e_899_5
  linear_combination hr

theorem publicBatchWrapper86_f14233 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 899 27) = a (.wire 71 75) * a (.virt 14119) := by
  have c55824 := (publicBatchWrapper86_copies1744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55825 := (publicBatchWrapper86_copies1744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55826 := (publicBatchWrapper86_copies1744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_899_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row899 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_899_6
  simp only [← c55824, ← c55825, ← c55826] at e_899_6
  have hr := e_899_6
  linear_combination hr

theorem publicBatchWrapper86_f14234 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 899 31) = a (.wire 71 75) * a (.virt 14120) := by
  have c55827 := (publicBatchWrapper86_copies1744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55828 := (publicBatchWrapper86_copies1744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55829 := (publicBatchWrapper86_copies1744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_899_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row899 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_899_7
  simp only [← c55827, ← c55828, ← c55829] at e_899_7
  have hr := e_899_7
  linear_combination hr

theorem publicBatchWrapper86_f14235 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 899 35) = a (.wire 71 75) * a (.virt 14121) := by
  have c55830 := (publicBatchWrapper86_copies1744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55831 := (publicBatchWrapper86_copies1744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55832 := (publicBatchWrapper86_copies1744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_899_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row899 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_899_8
  simp only [← c55830, ← c55831, ← c55832] at e_899_8
  have hr := e_899_8
  linear_combination hr

theorem publicBatchWrapper86_f14236 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 899 39) = a (.wire 71 75) * a (.virt 14122) := by
  have c55833 := (publicBatchWrapper86_copies1744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55834 := (publicBatchWrapper86_copies1744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55835 := (publicBatchWrapper86_copies1744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_899_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row899 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_899_9
  simp only [← c55833, ← c55834, ← c55835] at e_899_9
  have hr := e_899_9
  linear_combination hr

theorem publicBatchWrapper86_f14237 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 899 43) = a (.wire 71 75) * a (.virt 14123) := by
  have c55836 := (publicBatchWrapper86_copies1744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55837 := (publicBatchWrapper86_copies1744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55838 := (publicBatchWrapper86_copies1744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_899_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row899 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_899_10
  simp only [← c55836, ← c55837, ← c55838] at e_899_10
  have hr := e_899_10
  linear_combination hr

theorem publicBatchWrapper86_f14238 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 899 47) = a (.wire 71 75) * a (.virt 14124) := by
  have c55839 := (publicBatchWrapper86_copies1744 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c55840 := (publicBatchWrapper86_copies1745 a h).1
  have c55841 := (publicBatchWrapper86_copies1745 a h).2.1
  have e_899_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row899 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_899_11
  simp only [← c55839, ← c55840, ← c55841] at e_899_11
  have hr := e_899_11
  linear_combination hr

theorem publicBatchWrapper86_f14239 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 899 51) = a (.wire 71 75) * a (.virt 14125) := by
  have c55842 := (publicBatchWrapper86_copies1745 a h).2.2.1
  have c55843 := (publicBatchWrapper86_copies1745 a h).2.2.2.1
  have c55844 := (publicBatchWrapper86_copies1745 a h).2.2.2.2.1
  have e_899_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row899 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_899_12
  simp only [← c55842, ← c55843, ← c55844] at e_899_12
  have hr := e_899_12
  linear_combination hr

theorem publicBatchWrapper86_f14240 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 899 55) = a (.wire 71 75) * a (.virt 14126) := by
  have c55845 := (publicBatchWrapper86_copies1745 a h).2.2.2.2.2.1
  have c55846 := (publicBatchWrapper86_copies1745 a h).2.2.2.2.2.2.1
  have c55847 := (publicBatchWrapper86_copies1745 a h).2.2.2.2.2.2.2.1
  have e_899_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row899 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_899_13
  simp only [← c55845, ← c55846, ← c55847] at e_899_13
  have hr := e_899_13
  linear_combination hr

theorem publicBatchWrapper86_f14241 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 899 59) = a (.wire 71 75) * a (.virt 14127) := by
  have c55848 := (publicBatchWrapper86_copies1745 a h).2.2.2.2.2.2.2.2.1
  have c55849 := (publicBatchWrapper86_copies1745 a h).2.2.2.2.2.2.2.2.2.1
  have c55850 := (publicBatchWrapper86_copies1745 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_899_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row899 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_899_14
  simp only [← c55848, ← c55849, ← c55850] at e_899_14
  have hr := e_899_14
  linear_combination hr

theorem publicBatchWrapper86_f14242 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 899 63) = a (.wire 71 75) * a (.virt 14128) := by
  have c55851 := (publicBatchWrapper86_copies1745 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c55852 := (publicBatchWrapper86_copies1745 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55853 := (publicBatchWrapper86_copies1745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_899_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row899 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_899_15
  simp only [← c55851, ← c55852, ← c55853] at e_899_15
  have hr := e_899_15
  linear_combination hr

theorem publicBatchWrapper86_f14243 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 899 67) = a (.wire 71 75) * a (.virt 14129) := by
  have c55854 := (publicBatchWrapper86_copies1745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55855 := (publicBatchWrapper86_copies1745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55856 := (publicBatchWrapper86_copies1745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_899_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row899 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_899_16
  simp only [← c55854, ← c55855, ← c55856] at e_899_16
  have hr := e_899_16
  linear_combination hr

theorem publicBatchWrapper86_f14244 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 899 71) = a (.wire 71 75) * a (.virt 14130) := by
  have c55857 := (publicBatchWrapper86_copies1745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55858 := (publicBatchWrapper86_copies1745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55859 := (publicBatchWrapper86_copies1745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_899_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row899 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_899_17
  simp only [← c55857, ← c55858, ← c55859] at e_899_17
  have hr := e_899_17
  linear_combination hr

theorem publicBatchWrapper86_f14245 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 899 75) = a (.wire 71 75) * a (.virt 14131) := by
  have c55860 := (publicBatchWrapper86_copies1745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55861 := (publicBatchWrapper86_copies1745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55862 := (publicBatchWrapper86_copies1745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_899_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row899 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_899_18
  simp only [← c55860, ← c55861, ← c55862] at e_899_18
  have hr := e_899_18
  linear_combination hr

theorem publicBatchWrapper86_f14246 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 899 79) = a (.wire 71 75) * a (.virt 14132) := by
  have c55863 := (publicBatchWrapper86_copies1745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55864 := (publicBatchWrapper86_copies1745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55865 := (publicBatchWrapper86_copies1745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_899_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row899 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_899_19
  simp only [← c55863, ← c55864, ← c55865] at e_899_19
  have hr := e_899_19
  linear_combination hr

theorem publicBatchWrapper86_f14247 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 900 3) = a (.wire 71 75) * a (.virt 14133) := by
  have c55866 := (publicBatchWrapper86_copies1745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55867 := (publicBatchWrapper86_copies1745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55868 := (publicBatchWrapper86_copies1745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_900_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row900 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_900_0
  simp only [← c55866, ← c55867, ← c55868] at e_900_0
  have hr := e_900_0
  linear_combination hr

theorem publicBatchWrapper86_f14248 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 900 7) = a (.wire 71 75) * a (.virt 14134) := by
  have c55869 := (publicBatchWrapper86_copies1745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55870 := (publicBatchWrapper86_copies1745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55871 := (publicBatchWrapper86_copies1745 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_900_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row900 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_900_1
  simp only [← c55869, ← c55870, ← c55871] at e_900_1
  have hr := e_900_1
  linear_combination hr

theorem publicBatchWrapper86_f14249 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 900 11) = a (.wire 71 75) * a (.virt 14135) := by
  have c55872 := (publicBatchWrapper86_copies1746 a h).1
  have c55873 := (publicBatchWrapper86_copies1746 a h).2.1
  have c55874 := (publicBatchWrapper86_copies1746 a h).2.2.1
  have e_900_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row900 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_900_2
  simp only [← c55872, ← c55873, ← c55874] at e_900_2
  have hr := e_900_2
  linear_combination hr

theorem publicBatchWrapper86_f14250 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 900 15) = a (.wire 71 75) * a (.virt 14136) := by
  have c55875 := (publicBatchWrapper86_copies1746 a h).2.2.2.1
  have c55876 := (publicBatchWrapper86_copies1746 a h).2.2.2.2.1
  have c55877 := (publicBatchWrapper86_copies1746 a h).2.2.2.2.2.1
  have e_900_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row900 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_900_3
  simp only [← c55875, ← c55876, ← c55877] at e_900_3
  have hr := e_900_3
  linear_combination hr

theorem publicBatchWrapper86_f14251 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 900 19) = a (.wire 71 75) * a (.virt 14137) := by
  have c55878 := (publicBatchWrapper86_copies1746 a h).2.2.2.2.2.2.1
  have c55879 := (publicBatchWrapper86_copies1746 a h).2.2.2.2.2.2.2.1
  have c55880 := (publicBatchWrapper86_copies1746 a h).2.2.2.2.2.2.2.2.1
  have e_900_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row900 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_900_4
  simp only [← c55878, ← c55879, ← c55880] at e_900_4
  have hr := e_900_4
  linear_combination hr

theorem publicBatchWrapper86_f14252 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 900 23) = a (.wire 71 75) * a (.virt 14138) := by
  have c55881 := (publicBatchWrapper86_copies1746 a h).2.2.2.2.2.2.2.2.2.1
  have c55882 := (publicBatchWrapper86_copies1746 a h).2.2.2.2.2.2.2.2.2.2.1
  have c55883 := (publicBatchWrapper86_copies1746 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_900_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row900 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_900_5
  simp only [← c55881, ← c55882, ← c55883] at e_900_5
  have hr := e_900_5
  linear_combination hr

theorem publicBatchWrapper86_f14253 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 900 27) = a (.wire 71 75) * a (.virt 14139) := by
  have c55884 := (publicBatchWrapper86_copies1746 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55885 := (publicBatchWrapper86_copies1746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55886 := (publicBatchWrapper86_copies1746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_900_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row900 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_900_6
  simp only [← c55884, ← c55885, ← c55886] at e_900_6
  have hr := e_900_6
  linear_combination hr

theorem publicBatchWrapper86_f14254 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 900 31) = a (.wire 71 75) * a (.virt 14140) := by
  have c55887 := (publicBatchWrapper86_copies1746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55888 := (publicBatchWrapper86_copies1746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55889 := (publicBatchWrapper86_copies1746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_900_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row900 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_900_7
  simp only [← c55887, ← c55888, ← c55889] at e_900_7
  have hr := e_900_7
  linear_combination hr

theorem publicBatchWrapper86_f14255 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 900 35) = a (.wire 71 75) * a (.virt 14141) := by
  have c55890 := (publicBatchWrapper86_copies1746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55891 := (publicBatchWrapper86_copies1746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55892 := (publicBatchWrapper86_copies1746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_900_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row900 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_900_8
  simp only [← c55890, ← c55891, ← c55892] at e_900_8
  have hr := e_900_8
  linear_combination hr

theorem publicBatchWrapper86_f14256 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 900 39) = a (.wire 71 75) * a (.virt 14142) := by
  have c55893 := (publicBatchWrapper86_copies1746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55894 := (publicBatchWrapper86_copies1746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55895 := (publicBatchWrapper86_copies1746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_900_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row900 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_900_9
  simp only [← c55893, ← c55894, ← c55895] at e_900_9
  have hr := e_900_9
  linear_combination hr

theorem publicBatchWrapper86_f14257 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 900 43) = a (.wire 71 75) * a (.virt 14143) := by
  have c55896 := (publicBatchWrapper86_copies1746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55897 := (publicBatchWrapper86_copies1746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55898 := (publicBatchWrapper86_copies1746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_900_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row900 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_900_10
  simp only [← c55896, ← c55897, ← c55898] at e_900_10
  have hr := e_900_10
  linear_combination hr

theorem publicBatchWrapper86_f14258 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 900 47) = a (.wire 71 75) * a (.virt 14144) := by
  have c55899 := (publicBatchWrapper86_copies1746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55900 := (publicBatchWrapper86_copies1746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55901 := (publicBatchWrapper86_copies1746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_900_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row900 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_900_11
  simp only [← c55899, ← c55900, ← c55901] at e_900_11
  have hr := e_900_11
  linear_combination hr

theorem publicBatchWrapper86_f14259 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 900 51) = a (.wire 71 75) * a (.virt 14145) := by
  have c55902 := (publicBatchWrapper86_copies1746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55903 := (publicBatchWrapper86_copies1746 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c55904 := (publicBatchWrapper86_copies1747 a h).1
  have e_900_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row900 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_900_12
  simp only [← c55902, ← c55903, ← c55904] at e_900_12
  have hr := e_900_12
  linear_combination hr

theorem publicBatchWrapper86_f14260 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 900 55) = a (.wire 71 75) * a (.virt 14146) := by
  have c55905 := (publicBatchWrapper86_copies1747 a h).2.1
  have c55906 := (publicBatchWrapper86_copies1747 a h).2.2.1
  have c55907 := (publicBatchWrapper86_copies1747 a h).2.2.2.1
  have e_900_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row900 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_900_13
  simp only [← c55905, ← c55906, ← c55907] at e_900_13
  have hr := e_900_13
  linear_combination hr

theorem publicBatchWrapper86_f14261 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 900 59) = a (.wire 71 75) * a (.virt 14147) := by
  have c55908 := (publicBatchWrapper86_copies1747 a h).2.2.2.2.1
  have c55909 := (publicBatchWrapper86_copies1747 a h).2.2.2.2.2.1
  have c55910 := (publicBatchWrapper86_copies1747 a h).2.2.2.2.2.2.1
  have e_900_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row900 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_900_14
  simp only [← c55908, ← c55909, ← c55910] at e_900_14
  have hr := e_900_14
  linear_combination hr

theorem publicBatchWrapper86_f14262 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 900 63) = a (.wire 71 75) * a (.virt 14148) := by
  have c55911 := (publicBatchWrapper86_copies1747 a h).2.2.2.2.2.2.2.1
  have c55912 := (publicBatchWrapper86_copies1747 a h).2.2.2.2.2.2.2.2.1
  have c55913 := (publicBatchWrapper86_copies1747 a h).2.2.2.2.2.2.2.2.2.1
  have e_900_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row900 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_900_15
  simp only [← c55911, ← c55912, ← c55913] at e_900_15
  have hr := e_900_15
  linear_combination hr

theorem publicBatchWrapper86_f14263 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 900 67) = a (.wire 71 75) * a (.virt 14149) := by
  have c55914 := (publicBatchWrapper86_copies1747 a h).2.2.2.2.2.2.2.2.2.2.1
  have c55915 := (publicBatchWrapper86_copies1747 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c55916 := (publicBatchWrapper86_copies1747 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_900_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row900 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_900_16
  simp only [← c55914, ← c55915, ← c55916] at e_900_16
  have hr := e_900_16
  linear_combination hr

theorem publicBatchWrapper86_f14264 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 900 71) = a (.wire 71 75) * a (.virt 14150) := by
  have c55917 := (publicBatchWrapper86_copies1747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55918 := (publicBatchWrapper86_copies1747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55919 := (publicBatchWrapper86_copies1747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_900_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row900 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_900_17
  simp only [← c55917, ← c55918, ← c55919] at e_900_17
  have hr := e_900_17
  linear_combination hr

theorem publicBatchWrapper86_f14265 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 900 75) = a (.wire 71 75) * a (.virt 14151) := by
  have c55920 := (publicBatchWrapper86_copies1747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55921 := (publicBatchWrapper86_copies1747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55922 := (publicBatchWrapper86_copies1747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_900_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row900 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_900_18
  simp only [← c55920, ← c55921, ← c55922] at e_900_18
  have hr := e_900_18
  linear_combination hr

theorem publicBatchWrapper86_f14266 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 900 79) = a (.wire 71 75) * a (.virt 14152) := by
  have c55923 := (publicBatchWrapper86_copies1747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55924 := (publicBatchWrapper86_copies1747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55925 := (publicBatchWrapper86_copies1747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_900_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row900 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_900_19
  simp only [← c55923, ← c55924, ← c55925] at e_900_19
  have hr := e_900_19
  linear_combination hr

theorem publicBatchWrapper86_f14267 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 901 3) = a (.wire 71 75) * a (.virt 14153) := by
  have c55926 := (publicBatchWrapper86_copies1747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55927 := (publicBatchWrapper86_copies1747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55928 := (publicBatchWrapper86_copies1747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_901_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row901 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_901_0
  simp only [← c55926, ← c55927, ← c55928] at e_901_0
  have hr := e_901_0
  linear_combination hr

theorem publicBatchWrapper86_f14268 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 901 7) = a (.wire 71 75) * a (.virt 14154) := by
  have c55929 := (publicBatchWrapper86_copies1747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55930 := (publicBatchWrapper86_copies1747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55931 := (publicBatchWrapper86_copies1747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_901_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row901 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_901_1
  simp only [← c55929, ← c55930, ← c55931] at e_901_1
  have hr := e_901_1
  linear_combination hr

theorem publicBatchWrapper86_f14269 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 901 11) = a (.wire 71 75) * a (.virt 14155) := by
  have c55932 := (publicBatchWrapper86_copies1747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55933 := (publicBatchWrapper86_copies1747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55934 := (publicBatchWrapper86_copies1747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_901_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row901 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_901_2
  simp only [← c55932, ← c55933, ← c55934] at e_901_2
  have hr := e_901_2
  linear_combination hr

theorem publicBatchWrapper86_f14270 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 901 15) = a (.wire 71 75) * a (.virt 14156) := by
  have c55935 := (publicBatchWrapper86_copies1747 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c55936 := (publicBatchWrapper86_copies1748 a h).1
  have c55937 := (publicBatchWrapper86_copies1748 a h).2.1
  have e_901_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row901 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_901_3
  simp only [← c55935, ← c55936, ← c55937] at e_901_3
  have hr := e_901_3
  linear_combination hr

theorem publicBatchWrapper86_f14271 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 901 19) = a (.wire 71 75) * a (.virt 14157) := by
  have c55938 := (publicBatchWrapper86_copies1748 a h).2.2.1
  have c55939 := (publicBatchWrapper86_copies1748 a h).2.2.2.1
  have c55940 := (publicBatchWrapper86_copies1748 a h).2.2.2.2.1
  have e_901_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row901 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_901_4
  simp only [← c55938, ← c55939, ← c55940] at e_901_4
  have hr := e_901_4
  linear_combination hr

theorem publicBatchWrapper86_f14272 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 901 23) = a (.wire 71 75) * a (.virt 14158) := by
  have c55941 := (publicBatchWrapper86_copies1748 a h).2.2.2.2.2.1
  have c55942 := (publicBatchWrapper86_copies1748 a h).2.2.2.2.2.2.1
  have c55943 := (publicBatchWrapper86_copies1748 a h).2.2.2.2.2.2.2.1
  have e_901_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row901 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_901_5
  simp only [← c55941, ← c55942, ← c55943] at e_901_5
  have hr := e_901_5
  linear_combination hr

theorem publicBatchWrapper86_f14273 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 901 27) = a (.wire 71 75) * a (.virt 14159) := by
  have c55944 := (publicBatchWrapper86_copies1748 a h).2.2.2.2.2.2.2.2.1
  have c55945 := (publicBatchWrapper86_copies1748 a h).2.2.2.2.2.2.2.2.2.1
  have c55946 := (publicBatchWrapper86_copies1748 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_901_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row901 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_901_6
  simp only [← c55944, ← c55945, ← c55946] at e_901_6
  have hr := e_901_6
  linear_combination hr

theorem publicBatchWrapper86_f14274 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 901 31) = a (.wire 71 75) * a (.virt 14160) := by
  have c55947 := (publicBatchWrapper86_copies1748 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c55948 := (publicBatchWrapper86_copies1748 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55949 := (publicBatchWrapper86_copies1748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_901_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row901 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_901_7
  simp only [← c55947, ← c55948, ← c55949] at e_901_7
  have hr := e_901_7
  linear_combination hr

theorem publicBatchWrapper86_f14275 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 901 35) = a (.wire 71 75) * a (.virt 14161) := by
  have c55950 := (publicBatchWrapper86_copies1748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55951 := (publicBatchWrapper86_copies1748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55952 := (publicBatchWrapper86_copies1748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_901_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row901 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_901_8
  simp only [← c55950, ← c55951, ← c55952] at e_901_8
  have hr := e_901_8
  linear_combination hr

theorem publicBatchWrapper86_f14276 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 901 39) = a (.wire 71 75) * a (.virt 14162) := by
  have c55953 := (publicBatchWrapper86_copies1748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55954 := (publicBatchWrapper86_copies1748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55955 := (publicBatchWrapper86_copies1748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_901_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row901 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_901_9
  simp only [← c55953, ← c55954, ← c55955] at e_901_9
  have hr := e_901_9
  linear_combination hr

theorem publicBatchWrapper86_f14277 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 901 43) = a (.wire 71 75) * a (.virt 14163) := by
  have c55956 := (publicBatchWrapper86_copies1748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55957 := (publicBatchWrapper86_copies1748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55958 := (publicBatchWrapper86_copies1748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_901_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row901 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_901_10
  simp only [← c55956, ← c55957, ← c55958] at e_901_10
  have hr := e_901_10
  linear_combination hr

theorem publicBatchWrapper86_f14278 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 901 47) = a (.wire 71 75) * a (.virt 14164) := by
  have c55959 := (publicBatchWrapper86_copies1748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55960 := (publicBatchWrapper86_copies1748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55961 := (publicBatchWrapper86_copies1748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_901_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row901 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_901_11
  simp only [← c55959, ← c55960, ← c55961] at e_901_11
  have hr := e_901_11
  linear_combination hr

theorem publicBatchWrapper86_f14279 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 901 51) = a (.wire 71 75) * a (.virt 14165) := by
  have c55962 := (publicBatchWrapper86_copies1748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55963 := (publicBatchWrapper86_copies1748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55964 := (publicBatchWrapper86_copies1748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_901_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row901 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_901_12
  simp only [← c55962, ← c55963, ← c55964] at e_901_12
  have hr := e_901_12
  linear_combination hr

theorem publicBatchWrapper86_f14280 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 901 55) = a (.wire 71 75) * a (.virt 14166) := by
  have c55965 := (publicBatchWrapper86_copies1748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55966 := (publicBatchWrapper86_copies1748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55967 := (publicBatchWrapper86_copies1748 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_901_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row901 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_901_13
  simp only [← c55965, ← c55966, ← c55967] at e_901_13
  have hr := e_901_13
  linear_combination hr

theorem publicBatchWrapper86_f14281 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 901 59) = a (.wire 71 75) * a (.virt 14167) := by
  have c55968 := (publicBatchWrapper86_copies1749 a h).1
  have c55969 := (publicBatchWrapper86_copies1749 a h).2.1
  have c55970 := (publicBatchWrapper86_copies1749 a h).2.2.1
  have e_901_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row901 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_901_14
  simp only [← c55968, ← c55969, ← c55970] at e_901_14
  have hr := e_901_14
  linear_combination hr

theorem publicBatchWrapper86_f14282 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 901 63) = a (.wire 71 75) * a (.virt 14168) := by
  have c55971 := (publicBatchWrapper86_copies1749 a h).2.2.2.1
  have c55972 := (publicBatchWrapper86_copies1749 a h).2.2.2.2.1
  have c55973 := (publicBatchWrapper86_copies1749 a h).2.2.2.2.2.1
  have e_901_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row901 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_901_15
  simp only [← c55971, ← c55972, ← c55973] at e_901_15
  have hr := e_901_15
  linear_combination hr

theorem publicBatchWrapper86_f14283 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 901 67) = a (.wire 71 75) * a (.virt 14169) := by
  have c55974 := (publicBatchWrapper86_copies1749 a h).2.2.2.2.2.2.1
  have c55975 := (publicBatchWrapper86_copies1749 a h).2.2.2.2.2.2.2.1
  have c55976 := (publicBatchWrapper86_copies1749 a h).2.2.2.2.2.2.2.2.1
  have e_901_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row901 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_901_16
  simp only [← c55974, ← c55975, ← c55976] at e_901_16
  have hr := e_901_16
  linear_combination hr

theorem publicBatchWrapper86_f14284 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 901 71) = a (.wire 73 31) * a (.virt 14210) := by
  have c55977 := (publicBatchWrapper86_copies1749 a h).2.2.2.2.2.2.2.2.2.1
  have c55978 := (publicBatchWrapper86_copies1749 a h).2.2.2.2.2.2.2.2.2.2.1
  have c55979 := (publicBatchWrapper86_copies1749 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_901_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row901 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_901_17
  simp only [← c55977, ← c55978, ← c55979] at e_901_17
  have hr := e_901_17
  linear_combination hr

theorem publicBatchWrapper86_f14285 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 901 75) = a (.wire 73 31) * a (.virt 14211) := by
  have c55980 := (publicBatchWrapper86_copies1749 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55981 := (publicBatchWrapper86_copies1749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55982 := (publicBatchWrapper86_copies1749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_901_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row901 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_901_18
  simp only [← c55980, ← c55981, ← c55982] at e_901_18
  have hr := e_901_18
  linear_combination hr

theorem publicBatchWrapper86_f14286 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 901 79) = a (.wire 73 31) * a (.virt 14212) := by
  have c55983 := (publicBatchWrapper86_copies1749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55984 := (publicBatchWrapper86_copies1749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55985 := (publicBatchWrapper86_copies1749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_901_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row901 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_901_19
  simp only [← c55983, ← c55984, ← c55985] at e_901_19
  have hr := e_901_19
  linear_combination hr

theorem publicBatchWrapper86_f14287 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 902 3) = a (.wire 73 31) * a (.virt 14213) := by
  have c55986 := (publicBatchWrapper86_copies1749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55987 := (publicBatchWrapper86_copies1749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55988 := (publicBatchWrapper86_copies1749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_902_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row902 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_902_0
  simp only [← c55986, ← c55987, ← c55988] at e_902_0
  have hr := e_902_0
  linear_combination hr

theorem publicBatchWrapper86_f14288 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 902 7) = a (.wire 73 31) * a (.virt 14214) := by
  have c55989 := (publicBatchWrapper86_copies1749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55990 := (publicBatchWrapper86_copies1749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55991 := (publicBatchWrapper86_copies1749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_902_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row902 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_902_1
  simp only [← c55989, ← c55990, ← c55991] at e_902_1
  have hr := e_902_1
  linear_combination hr

theorem publicBatchWrapper86_f14289 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 902 11) = a (.wire 73 31) * a (.virt 14215) := by
  have c55992 := (publicBatchWrapper86_copies1749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55993 := (publicBatchWrapper86_copies1749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55994 := (publicBatchWrapper86_copies1749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_902_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row902 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_902_2
  simp only [← c55992, ← c55993, ← c55994] at e_902_2
  have hr := e_902_2
  linear_combination hr

theorem publicBatchWrapper86_f14290 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 902 15) = a (.wire 73 31) * a (.virt 14216) := by
  have c55995 := (publicBatchWrapper86_copies1749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55996 := (publicBatchWrapper86_copies1749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55997 := (publicBatchWrapper86_copies1749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_902_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row902 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_902_3
  simp only [← c55995, ← c55996, ← c55997] at e_902_3
  have hr := e_902_3
  linear_combination hr

theorem publicBatchWrapper86_f14291 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 902 19) = a (.wire 73 31) * a (.virt 14217) := by
  have c55998 := (publicBatchWrapper86_copies1749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55999 := (publicBatchWrapper86_copies1749 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c56000 := (publicBatchWrapper86_copies1750 a h).1
  have e_902_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row902 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_902_4
  simp only [← c55998, ← c55999, ← c56000] at e_902_4
  have hr := e_902_4
  linear_combination hr

theorem publicBatchWrapper86_f14292 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 902 23) = a (.wire 73 31) * a (.virt 14218) := by
  have c56001 := (publicBatchWrapper86_copies1750 a h).2.1
  have c56002 := (publicBatchWrapper86_copies1750 a h).2.2.1
  have c56003 := (publicBatchWrapper86_copies1750 a h).2.2.2.1
  have e_902_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row902 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_902_5
  simp only [← c56001, ← c56002, ← c56003] at e_902_5
  have hr := e_902_5
  linear_combination hr

theorem publicBatchWrapper86_f14293 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 902 27) = a (.wire 73 31) * a (.virt 14219) := by
  have c56004 := (publicBatchWrapper86_copies1750 a h).2.2.2.2.1
  have c56005 := (publicBatchWrapper86_copies1750 a h).2.2.2.2.2.1
  have c56006 := (publicBatchWrapper86_copies1750 a h).2.2.2.2.2.2.1
  have e_902_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row902 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_902_6
  simp only [← c56004, ← c56005, ← c56006] at e_902_6
  have hr := e_902_6
  linear_combination hr

theorem publicBatchWrapper86_f14294 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 902 31) = a (.wire 73 31) * a (.virt 14220) := by
  have c56007 := (publicBatchWrapper86_copies1750 a h).2.2.2.2.2.2.2.1
  have c56008 := (publicBatchWrapper86_copies1750 a h).2.2.2.2.2.2.2.2.1
  have c56009 := (publicBatchWrapper86_copies1750 a h).2.2.2.2.2.2.2.2.2.1
  have e_902_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row902 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_902_7
  simp only [← c56007, ← c56008, ← c56009] at e_902_7
  have hr := e_902_7
  linear_combination hr

theorem publicBatchWrapper86_f14295 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 902 35) = a (.wire 73 31) * a (.virt 14221) := by
  have c56010 := (publicBatchWrapper86_copies1750 a h).2.2.2.2.2.2.2.2.2.2.1
  have c56011 := (publicBatchWrapper86_copies1750 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c56012 := (publicBatchWrapper86_copies1750 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_902_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row902 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_902_8
  simp only [← c56010, ← c56011, ← c56012] at e_902_8
  have hr := e_902_8
  linear_combination hr

theorem publicBatchWrapper86_f14296 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 902 39) = a (.wire 73 31) * a (.virt 14222) := by
  have c56013 := (publicBatchWrapper86_copies1750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56014 := (publicBatchWrapper86_copies1750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56015 := (publicBatchWrapper86_copies1750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_902_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row902 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_902_9
  simp only [← c56013, ← c56014, ← c56015] at e_902_9
  have hr := e_902_9
  linear_combination hr

theorem publicBatchWrapper86_f14297 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 902 43) = a (.wire 73 31) * a (.virt 14223) := by
  have c56016 := (publicBatchWrapper86_copies1750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56017 := (publicBatchWrapper86_copies1750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56018 := (publicBatchWrapper86_copies1750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_902_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row902 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_902_10
  simp only [← c56016, ← c56017, ← c56018] at e_902_10
  have hr := e_902_10
  linear_combination hr

theorem publicBatchWrapper86_f14298 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 902 47) = a (.wire 73 31) * a (.virt 14224) := by
  have c56019 := (publicBatchWrapper86_copies1750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56020 := (publicBatchWrapper86_copies1750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56021 := (publicBatchWrapper86_copies1750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_902_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row902 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_902_11
  simp only [← c56019, ← c56020, ← c56021] at e_902_11
  have hr := e_902_11
  linear_combination hr

theorem publicBatchWrapper86_f14299 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 902 51) = a (.wire 73 31) * a (.virt 14225) := by
  have c56022 := (publicBatchWrapper86_copies1750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56023 := (publicBatchWrapper86_copies1750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56024 := (publicBatchWrapper86_copies1750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_902_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row902 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_902_12
  simp only [← c56022, ← c56023, ← c56024] at e_902_12
  have hr := e_902_12
  linear_combination hr

theorem publicBatchWrapper86_f14300 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 902 55) = a (.wire 73 31) * a (.virt 14226) := by
  have c56025 := (publicBatchWrapper86_copies1750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56026 := (publicBatchWrapper86_copies1750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56027 := (publicBatchWrapper86_copies1750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_902_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row902 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_902_13
  simp only [← c56025, ← c56026, ← c56027] at e_902_13
  have hr := e_902_13
  linear_combination hr

theorem publicBatchWrapper86_f14301 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 902 59) = a (.wire 73 31) * a (.virt 14227) := by
  have c56028 := (publicBatchWrapper86_copies1750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56029 := (publicBatchWrapper86_copies1750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56030 := (publicBatchWrapper86_copies1750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_902_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row902 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_902_14
  simp only [← c56028, ← c56029, ← c56030] at e_902_14
  have hr := e_902_14
  linear_combination hr

theorem publicBatchWrapper86_f14302 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 902 63) = a (.wire 73 31) * a (.virt 14228) := by
  have c56031 := (publicBatchWrapper86_copies1750 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c56032 := (publicBatchWrapper86_copies1751 a h).1
  have c56033 := (publicBatchWrapper86_copies1751 a h).2.1
  have e_902_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row902 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_902_15
  simp only [← c56031, ← c56032, ← c56033] at e_902_15
  have hr := e_902_15
  linear_combination hr

theorem publicBatchWrapper86_f14303 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 902 67) = a (.wire 73 31) * a (.virt 14229) := by
  have c56034 := (publicBatchWrapper86_copies1751 a h).2.2.1
  have c56035 := (publicBatchWrapper86_copies1751 a h).2.2.2.1
  have c56036 := (publicBatchWrapper86_copies1751 a h).2.2.2.2.1
  have e_902_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row902 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_902_16
  simp only [← c56034, ← c56035, ← c56036] at e_902_16
  have hr := e_902_16
  linear_combination hr

theorem publicBatchWrapper86_f14304 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 902 71) = a (.wire 73 31) * a (.virt 14230) := by
  have c56037 := (publicBatchWrapper86_copies1751 a h).2.2.2.2.2.1
  have c56038 := (publicBatchWrapper86_copies1751 a h).2.2.2.2.2.2.1
  have c56039 := (publicBatchWrapper86_copies1751 a h).2.2.2.2.2.2.2.1
  have e_902_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row902 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_902_17
  simp only [← c56037, ← c56038, ← c56039] at e_902_17
  have hr := e_902_17
  linear_combination hr

theorem publicBatchWrapper86_f14305 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 902 75) = a (.wire 73 31) * a (.virt 14231) := by
  have c56040 := (publicBatchWrapper86_copies1751 a h).2.2.2.2.2.2.2.2.1
  have c56041 := (publicBatchWrapper86_copies1751 a h).2.2.2.2.2.2.2.2.2.1
  have c56042 := (publicBatchWrapper86_copies1751 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_902_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row902 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_902_18
  simp only [← c56040, ← c56041, ← c56042] at e_902_18
  have hr := e_902_18
  linear_combination hr

theorem publicBatchWrapper86_f14306 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 902 79) = a (.wire 73 31) * a (.virt 14232) := by
  have c56043 := (publicBatchWrapper86_copies1751 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c56044 := (publicBatchWrapper86_copies1751 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56045 := (publicBatchWrapper86_copies1751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_902_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row902 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_902_19
  simp only [← c56043, ← c56044, ← c56045] at e_902_19
  have hr := e_902_19
  linear_combination hr

theorem publicBatchWrapper86_f14307 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 903 3) = a (.wire 73 31) * a (.virt 14233) := by
  have c56046 := (publicBatchWrapper86_copies1751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56047 := (publicBatchWrapper86_copies1751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56048 := (publicBatchWrapper86_copies1751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_903_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row903 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_903_0
  simp only [← c56046, ← c56047, ← c56048] at e_903_0
  have hr := e_903_0
  linear_combination hr

theorem publicBatchWrapper86_f14308 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 903 7) = a (.wire 73 31) * a (.virt 14234) := by
  have c56049 := (publicBatchWrapper86_copies1751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56050 := (publicBatchWrapper86_copies1751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56051 := (publicBatchWrapper86_copies1751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_903_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row903 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_903_1
  simp only [← c56049, ← c56050, ← c56051] at e_903_1
  have hr := e_903_1
  linear_combination hr

theorem publicBatchWrapper86_f14309 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 903 11) = a (.wire 73 31) * a (.virt 14235) := by
  have c56052 := (publicBatchWrapper86_copies1751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56053 := (publicBatchWrapper86_copies1751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56054 := (publicBatchWrapper86_copies1751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_903_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row903 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_903_2
  simp only [← c56052, ← c56053, ← c56054] at e_903_2
  have hr := e_903_2
  linear_combination hr

theorem publicBatchWrapper86_f14310 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 903 15) = a (.wire 73 31) * a (.virt 14236) := by
  have c56055 := (publicBatchWrapper86_copies1751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56056 := (publicBatchWrapper86_copies1751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56057 := (publicBatchWrapper86_copies1751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_903_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row903 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_903_3
  simp only [← c56055, ← c56056, ← c56057] at e_903_3
  have hr := e_903_3
  linear_combination hr

theorem publicBatchWrapper86_f14311 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 903 19) = a (.wire 73 31) * a (.virt 14237) := by
  have c56058 := (publicBatchWrapper86_copies1751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56059 := (publicBatchWrapper86_copies1751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56060 := (publicBatchWrapper86_copies1751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_903_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row903 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_903_4
  simp only [← c56058, ← c56059, ← c56060] at e_903_4
  have hr := e_903_4
  linear_combination hr

theorem publicBatchWrapper86_f14312 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 903 23) = a (.wire 73 31) * a (.virt 14238) := by
  have c56061 := (publicBatchWrapper86_copies1751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56062 := (publicBatchWrapper86_copies1751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56063 := (publicBatchWrapper86_copies1751 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_903_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row903 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_903_5
  simp only [← c56061, ← c56062, ← c56063] at e_903_5
  have hr := e_903_5
  linear_combination hr

theorem publicBatchWrapper86_f14313 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 903 27) = a (.wire 73 31) * a (.virt 14239) := by
  have c56064 := (publicBatchWrapper86_copies1752 a h).1
  have c56065 := (publicBatchWrapper86_copies1752 a h).2.1
  have c56066 := (publicBatchWrapper86_copies1752 a h).2.2.1
  have e_903_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row903 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_903_6
  simp only [← c56064, ← c56065, ← c56066] at e_903_6
  have hr := e_903_6
  linear_combination hr

theorem publicBatchWrapper86_f14314 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 903 31) = a (.wire 73 31) * a (.virt 14240) := by
  have c56067 := (publicBatchWrapper86_copies1752 a h).2.2.2.1
  have c56068 := (publicBatchWrapper86_copies1752 a h).2.2.2.2.1
  have c56069 := (publicBatchWrapper86_copies1752 a h).2.2.2.2.2.1
  have e_903_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row903 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_903_7
  simp only [← c56067, ← c56068, ← c56069] at e_903_7
  have hr := e_903_7
  linear_combination hr

theorem publicBatchWrapper86_f14315 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 903 35) = a (.wire 73 31) * a (.virt 14241) := by
  have c56070 := (publicBatchWrapper86_copies1752 a h).2.2.2.2.2.2.1
  have c56071 := (publicBatchWrapper86_copies1752 a h).2.2.2.2.2.2.2.1
  have c56072 := (publicBatchWrapper86_copies1752 a h).2.2.2.2.2.2.2.2.1
  have e_903_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row903 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_903_8
  simp only [← c56070, ← c56071, ← c56072] at e_903_8
  have hr := e_903_8
  linear_combination hr

theorem publicBatchWrapper86_f14316 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 903 39) = a (.wire 73 31) * a (.virt 14242) := by
  have c56073 := (publicBatchWrapper86_copies1752 a h).2.2.2.2.2.2.2.2.2.1
  have c56074 := (publicBatchWrapper86_copies1752 a h).2.2.2.2.2.2.2.2.2.2.1
  have c56075 := (publicBatchWrapper86_copies1752 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_903_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row903 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_903_9
  simp only [← c56073, ← c56074, ← c56075] at e_903_9
  have hr := e_903_9
  linear_combination hr

theorem publicBatchWrapper86_f14317 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 903 43) = a (.wire 73 31) * a (.virt 14243) := by
  have c56076 := (publicBatchWrapper86_copies1752 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56077 := (publicBatchWrapper86_copies1752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56078 := (publicBatchWrapper86_copies1752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_903_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row903 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_903_10
  simp only [← c56076, ← c56077, ← c56078] at e_903_10
  have hr := e_903_10
  linear_combination hr

theorem publicBatchWrapper86_f14318 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 903 47) = a (.wire 73 31) * a (.virt 14244) := by
  have c56079 := (publicBatchWrapper86_copies1752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56080 := (publicBatchWrapper86_copies1752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56081 := (publicBatchWrapper86_copies1752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_903_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row903 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_903_11
  simp only [← c56079, ← c56080, ← c56081] at e_903_11
  have hr := e_903_11
  linear_combination hr

theorem publicBatchWrapper86_f14319 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 903 51) = a (.wire 73 31) * a (.virt 14245) := by
  have c56082 := (publicBatchWrapper86_copies1752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56083 := (publicBatchWrapper86_copies1752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56084 := (publicBatchWrapper86_copies1752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_903_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row903 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_903_12
  simp only [← c56082, ← c56083, ← c56084] at e_903_12
  have hr := e_903_12
  linear_combination hr

theorem publicBatchWrapper86_f14320 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 903 55) = a (.wire 73 31) * a (.virt 14246) := by
  have c56085 := (publicBatchWrapper86_copies1752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56086 := (publicBatchWrapper86_copies1752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56087 := (publicBatchWrapper86_copies1752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_903_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row903 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_903_13
  simp only [← c56085, ← c56086, ← c56087] at e_903_13
  have hr := e_903_13
  linear_combination hr

theorem publicBatchWrapper86_f14321 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 903 59) = a (.wire 73 31) * a (.virt 14247) := by
  have c56088 := (publicBatchWrapper86_copies1752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56089 := (publicBatchWrapper86_copies1752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56090 := (publicBatchWrapper86_copies1752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_903_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row903 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_903_14
  simp only [← c56088, ← c56089, ← c56090] at e_903_14
  have hr := e_903_14
  linear_combination hr

theorem publicBatchWrapper86_f14322 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 903 63) = a (.wire 73 31) * a (.virt 14248) := by
  have c56091 := (publicBatchWrapper86_copies1752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56092 := (publicBatchWrapper86_copies1752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56093 := (publicBatchWrapper86_copies1752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_903_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row903 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_903_15
  simp only [← c56091, ← c56092, ← c56093] at e_903_15
  have hr := e_903_15
  linear_combination hr

theorem publicBatchWrapper86_f14323 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 903 67) = a (.wire 73 31) * a (.virt 14249) := by
  have c56094 := (publicBatchWrapper86_copies1752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56095 := (publicBatchWrapper86_copies1752 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c56096 := (publicBatchWrapper86_copies1753 a h).1
  have e_903_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row903 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_903_16
  simp only [← c56094, ← c56095, ← c56096] at e_903_16
  have hr := e_903_16
  linear_combination hr

theorem publicBatchWrapper86_f14324 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 903 71) = a (.wire 73 31) * a (.virt 14250) := by
  have c56097 := (publicBatchWrapper86_copies1753 a h).2.1
  have c56098 := (publicBatchWrapper86_copies1753 a h).2.2.1
  have c56099 := (publicBatchWrapper86_copies1753 a h).2.2.2.1
  have e_903_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row903 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_903_17
  simp only [← c56097, ← c56098, ← c56099] at e_903_17
  have hr := e_903_17
  linear_combination hr

theorem publicBatchWrapper86_f14325 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 903 75) = a (.wire 73 31) * a (.virt 14251) := by
  have c56100 := (publicBatchWrapper86_copies1753 a h).2.2.2.2.1
  have c56101 := (publicBatchWrapper86_copies1753 a h).2.2.2.2.2.1
  have c56102 := (publicBatchWrapper86_copies1753 a h).2.2.2.2.2.2.1
  have e_903_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row903 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_903_18
  simp only [← c56100, ← c56101, ← c56102] at e_903_18
  have hr := e_903_18
  linear_combination hr

theorem publicBatchWrapper86_f14326 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 903 79) = a (.wire 73 31) * a (.virt 14252) := by
  have c56103 := (publicBatchWrapper86_copies1753 a h).2.2.2.2.2.2.2.1
  have c56104 := (publicBatchWrapper86_copies1753 a h).2.2.2.2.2.2.2.2.1
  have c56105 := (publicBatchWrapper86_copies1753 a h).2.2.2.2.2.2.2.2.2.1
  have e_903_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row903 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_903_19
  simp only [← c56103, ← c56104, ← c56105] at e_903_19
  have hr := e_903_19
  linear_combination hr

theorem publicBatchWrapper86_f14327 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 904 3) = a (.wire 73 31) * a (.virt 14253) := by
  have c56106 := (publicBatchWrapper86_copies1753 a h).2.2.2.2.2.2.2.2.2.2.1
  have c56107 := (publicBatchWrapper86_copies1753 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c56108 := (publicBatchWrapper86_copies1753 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_904_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row904 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_904_0
  simp only [← c56106, ← c56107, ← c56108] at e_904_0
  have hr := e_904_0
  linear_combination hr

theorem publicBatchWrapper86_f14328 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 904 7) = a (.wire 73 31) * a (.virt 14254) := by
  have c56109 := (publicBatchWrapper86_copies1753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56110 := (publicBatchWrapper86_copies1753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56111 := (publicBatchWrapper86_copies1753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_904_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row904 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_904_1
  simp only [← c56109, ← c56110, ← c56111] at e_904_1
  have hr := e_904_1
  linear_combination hr

theorem publicBatchWrapper86_f14329 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 904 11) = a (.wire 73 31) * a (.virt 14255) := by
  have c56112 := (publicBatchWrapper86_copies1753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56113 := (publicBatchWrapper86_copies1753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56114 := (publicBatchWrapper86_copies1753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_904_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row904 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_904_2
  simp only [← c56112, ← c56113, ← c56114] at e_904_2
  have hr := e_904_2
  linear_combination hr

theorem publicBatchWrapper86_f14330 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 904 15) = a (.wire 73 31) * a (.virt 14256) := by
  have c56115 := (publicBatchWrapper86_copies1753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56116 := (publicBatchWrapper86_copies1753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56117 := (publicBatchWrapper86_copies1753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_904_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row904 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_904_3
  simp only [← c56115, ← c56116, ← c56117] at e_904_3
  have hr := e_904_3
  linear_combination hr

theorem publicBatchWrapper86_f14331 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 904 19) = a (.wire 73 31) * a (.virt 14257) := by
  have c56118 := (publicBatchWrapper86_copies1753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56119 := (publicBatchWrapper86_copies1753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56120 := (publicBatchWrapper86_copies1753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_904_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row904 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_904_4
  simp only [← c56118, ← c56119, ← c56120] at e_904_4
  have hr := e_904_4
  linear_combination hr

theorem publicBatchWrapper86_f14332 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 904 23) = a (.wire 73 31) * a (.virt 14258) := by
  have c56121 := (publicBatchWrapper86_copies1753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56122 := (publicBatchWrapper86_copies1753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56123 := (publicBatchWrapper86_copies1753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_904_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row904 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_904_5
  simp only [← c56121, ← c56122, ← c56123] at e_904_5
  have hr := e_904_5
  linear_combination hr

theorem publicBatchWrapper86_f14333 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 904 27) = a (.wire 73 31) * a (.virt 14259) := by
  have c56124 := (publicBatchWrapper86_copies1753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56125 := (publicBatchWrapper86_copies1753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56126 := (publicBatchWrapper86_copies1753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_904_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row904 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_904_6
  simp only [← c56124, ← c56125, ← c56126] at e_904_6
  have hr := e_904_6
  linear_combination hr

theorem publicBatchWrapper86_f14334 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 904 31) = a (.wire 73 31) * a (.virt 14260) := by
  have c56127 := (publicBatchWrapper86_copies1753 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c56128 := (publicBatchWrapper86_copies1754 a h).1
  have c56129 := (publicBatchWrapper86_copies1754 a h).2.1
  have e_904_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row904 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_904_7
  simp only [← c56127, ← c56128, ← c56129] at e_904_7
  have hr := e_904_7
  linear_combination hr

theorem publicBatchWrapper86_f14335 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 904 35) = a (.wire 73 31) * a (.virt 14261) := by
  have c56130 := (publicBatchWrapper86_copies1754 a h).2.2.1
  have c56131 := (publicBatchWrapper86_copies1754 a h).2.2.2.1
  have c56132 := (publicBatchWrapper86_copies1754 a h).2.2.2.2.1
  have e_904_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row904 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_904_8
  simp only [← c56130, ← c56131, ← c56132] at e_904_8
  have hr := e_904_8
  linear_combination hr

theorem publicBatchWrapper86_f14336 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 904 39) = a (.wire 73 31) * a (.virt 14262) := by
  have c56133 := (publicBatchWrapper86_copies1754 a h).2.2.2.2.2.1
  have c56134 := (publicBatchWrapper86_copies1754 a h).2.2.2.2.2.2.1
  have c56135 := (publicBatchWrapper86_copies1754 a h).2.2.2.2.2.2.2.1
  have e_904_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row904 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_904_9
  simp only [← c56133, ← c56134, ← c56135] at e_904_9
  have hr := e_904_9
  linear_combination hr

theorem publicBatchWrapper86_f14337 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 904 43) = a (.wire 73 31) * a (.virt 14263) := by
  have c56136 := (publicBatchWrapper86_copies1754 a h).2.2.2.2.2.2.2.2.1
  have c56137 := (publicBatchWrapper86_copies1754 a h).2.2.2.2.2.2.2.2.2.1
  have c56138 := (publicBatchWrapper86_copies1754 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_904_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row904 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_904_10
  simp only [← c56136, ← c56137, ← c56138] at e_904_10
  have hr := e_904_10
  linear_combination hr

theorem publicBatchWrapper86_f14338 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 904 47) = a (.wire 73 31) * a (.virt 14264) := by
  have c56139 := (publicBatchWrapper86_copies1754 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c56140 := (publicBatchWrapper86_copies1754 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56141 := (publicBatchWrapper86_copies1754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_904_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row904 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_904_11
  simp only [← c56139, ← c56140, ← c56141] at e_904_11
  have hr := e_904_11
  linear_combination hr

theorem publicBatchWrapper86_f14339 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 904 51) = a (.wire 73 31) * a (.virt 14265) := by
  have c56142 := (publicBatchWrapper86_copies1754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56143 := (publicBatchWrapper86_copies1754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56144 := (publicBatchWrapper86_copies1754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_904_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row904 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_904_12
  simp only [← c56142, ← c56143, ← c56144] at e_904_12
  have hr := e_904_12
  linear_combination hr

theorem publicBatchWrapper86_f14340 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 904 55) = a (.wire 73 31) * a (.virt 14266) := by
  have c56145 := (publicBatchWrapper86_copies1754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56146 := (publicBatchWrapper86_copies1754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56147 := (publicBatchWrapper86_copies1754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_904_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row904 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_904_13
  simp only [← c56145, ← c56146, ← c56147] at e_904_13
  have hr := e_904_13
  linear_combination hr

theorem publicBatchWrapper86_f14341 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 904 59) = a (.wire 73 31) * a (.virt 14267) := by
  have c56148 := (publicBatchWrapper86_copies1754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56149 := (publicBatchWrapper86_copies1754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56150 := (publicBatchWrapper86_copies1754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_904_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row904 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_904_14
  simp only [← c56148, ← c56149, ← c56150] at e_904_14
  have hr := e_904_14
  linear_combination hr

theorem publicBatchWrapper86_f14342 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 904 63) = a (.wire 73 31) * a (.virt 14268) := by
  have c56151 := (publicBatchWrapper86_copies1754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56152 := (publicBatchWrapper86_copies1754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56153 := (publicBatchWrapper86_copies1754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_904_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row904 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_904_15
  simp only [← c56151, ← c56152, ← c56153] at e_904_15
  have hr := e_904_15
  linear_combination hr

theorem publicBatchWrapper86_f14343 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 904 67) = a (.wire 73 31) * a (.virt 14269) := by
  have c56154 := (publicBatchWrapper86_copies1754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56155 := (publicBatchWrapper86_copies1754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56156 := (publicBatchWrapper86_copies1754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_904_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row904 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_904_16
  simp only [← c56154, ← c56155, ← c56156] at e_904_16
  have hr := e_904_16
  linear_combination hr

theorem publicBatchWrapper86_f14344 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 904 71) = a (.wire 73 31) * a (.virt 14270) := by
  have c56157 := (publicBatchWrapper86_copies1754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56158 := (publicBatchWrapper86_copies1754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56159 := (publicBatchWrapper86_copies1754 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_904_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row904 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_904_17
  simp only [← c56157, ← c56158, ← c56159] at e_904_17
  have hr := e_904_17
  linear_combination hr

theorem publicBatchWrapper86_f14345 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 904 75) = a (.wire 73 31) * a (.virt 14271) := by
  have c56160 := (publicBatchWrapper86_copies1755 a h).1
  have c56161 := (publicBatchWrapper86_copies1755 a h).2.1
  have c56162 := (publicBatchWrapper86_copies1755 a h).2.2.1
  have e_904_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row904 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_904_18
  simp only [← c56160, ← c56161, ← c56162] at e_904_18
  have hr := e_904_18
  linear_combination hr

theorem publicBatchWrapper86_f14346 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 904 79) = a (.wire 73 31) * a (.virt 14272) := by
  have c56163 := (publicBatchWrapper86_copies1755 a h).2.2.2.1
  have c56164 := (publicBatchWrapper86_copies1755 a h).2.2.2.2.1
  have c56165 := (publicBatchWrapper86_copies1755 a h).2.2.2.2.2.1
  have e_904_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row904 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_904_19
  simp only [← c56163, ← c56164, ← c56165] at e_904_19
  have hr := e_904_19
  linear_combination hr

theorem publicBatchWrapper86_f14347 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 905 3) = a (.wire 73 31) * a (.virt 14273) := by
  have c56166 := (publicBatchWrapper86_copies1755 a h).2.2.2.2.2.2.1
  have c56167 := (publicBatchWrapper86_copies1755 a h).2.2.2.2.2.2.2.1
  have c56168 := (publicBatchWrapper86_copies1755 a h).2.2.2.2.2.2.2.2.1
  have e_905_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row905 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_905_0
  simp only [← c56166, ← c56167, ← c56168] at e_905_0
  have hr := e_905_0
  linear_combination hr

theorem publicBatchWrapper86_f14348 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 905 7) = a (.wire 73 31) * a (.virt 14274) := by
  have c56169 := (publicBatchWrapper86_copies1755 a h).2.2.2.2.2.2.2.2.2.1
  have c56170 := (publicBatchWrapper86_copies1755 a h).2.2.2.2.2.2.2.2.2.2.1
  have c56171 := (publicBatchWrapper86_copies1755 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_905_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row905 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_905_1
  simp only [← c56169, ← c56170, ← c56171] at e_905_1
  have hr := e_905_1
  linear_combination hr

theorem publicBatchWrapper86_f14349 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 905 11) = a (.wire 73 31) * a (.virt 14275) := by
  have c56172 := (publicBatchWrapper86_copies1755 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56173 := (publicBatchWrapper86_copies1755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56174 := (publicBatchWrapper86_copies1755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_905_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row905 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_905_2
  simp only [← c56172, ← c56173, ← c56174] at e_905_2
  have hr := e_905_2
  linear_combination hr

theorem publicBatchWrapper86_f14350 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 905 15) = a (.wire 73 31) * a (.virt 14276) := by
  have c56175 := (publicBatchWrapper86_copies1755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56176 := (publicBatchWrapper86_copies1755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56177 := (publicBatchWrapper86_copies1755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_905_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row905 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_905_3
  simp only [← c56175, ← c56176, ← c56177] at e_905_3
  have hr := e_905_3
  linear_combination hr

theorem publicBatchWrapper86_f14351 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 905 19) = a (.wire 73 31) * a (.virt 14277) := by
  have c56178 := (publicBatchWrapper86_copies1755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56179 := (publicBatchWrapper86_copies1755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56180 := (publicBatchWrapper86_copies1755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_905_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row905 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_905_4
  simp only [← c56178, ← c56179, ← c56180] at e_905_4
  have hr := e_905_4
  linear_combination hr

theorem publicBatchWrapper86_f14352 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 905 23) = a (.wire 73 31) * a (.virt 14278) := by
  have c56181 := (publicBatchWrapper86_copies1755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56182 := (publicBatchWrapper86_copies1755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56183 := (publicBatchWrapper86_copies1755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_905_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row905 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_905_5
  simp only [← c56181, ← c56182, ← c56183] at e_905_5
  have hr := e_905_5
  linear_combination hr

theorem publicBatchWrapper86_f14353 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 905 27) = a (.wire 73 31) * a (.virt 14279) := by
  have c56184 := (publicBatchWrapper86_copies1755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56185 := (publicBatchWrapper86_copies1755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56186 := (publicBatchWrapper86_copies1755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_905_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row905 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_905_6
  simp only [← c56184, ← c56185, ← c56186] at e_905_6
  have hr := e_905_6
  linear_combination hr

theorem publicBatchWrapper86_f14354 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 905 31) = a (.wire 73 31) * a (.virt 14280) := by
  have c56187 := (publicBatchWrapper86_copies1755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56188 := (publicBatchWrapper86_copies1755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56189 := (publicBatchWrapper86_copies1755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_905_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row905 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_905_7
  simp only [← c56187, ← c56188, ← c56189] at e_905_7
  have hr := e_905_7
  linear_combination hr

theorem publicBatchWrapper86_f14355 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 905 35) = a (.wire 73 31) * a (.virt 14281) := by
  have c56190 := (publicBatchWrapper86_copies1755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56191 := (publicBatchWrapper86_copies1755 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c56192 := (publicBatchWrapper86_copies1756 a h).1
  have e_905_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row905 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_905_8
  simp only [← c56190, ← c56191, ← c56192] at e_905_8
  have hr := e_905_8
  linear_combination hr

theorem publicBatchWrapper86_f14356 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 905 39) = a (.wire 73 31) * a (.virt 14282) := by
  have c56193 := (publicBatchWrapper86_copies1756 a h).2.1
  have c56194 := (publicBatchWrapper86_copies1756 a h).2.2.1
  have c56195 := (publicBatchWrapper86_copies1756 a h).2.2.2.1
  have e_905_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row905 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_905_9
  simp only [← c56193, ← c56194, ← c56195] at e_905_9
  have hr := e_905_9
  linear_combination hr

theorem publicBatchWrapper86_f14357 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 905 43) = a (.wire 73 31) * a (.virt 14283) := by
  have c56196 := (publicBatchWrapper86_copies1756 a h).2.2.2.2.1
  have c56197 := (publicBatchWrapper86_copies1756 a h).2.2.2.2.2.1
  have c56198 := (publicBatchWrapper86_copies1756 a h).2.2.2.2.2.2.1
  have e_905_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row905 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_905_10
  simp only [← c56196, ← c56197, ← c56198] at e_905_10
  have hr := e_905_10
  linear_combination hr

theorem publicBatchWrapper86_f14358 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 905 47) = a (.wire 73 31) * a (.virt 14284) := by
  have c56199 := (publicBatchWrapper86_copies1756 a h).2.2.2.2.2.2.2.1
  have c56200 := (publicBatchWrapper86_copies1756 a h).2.2.2.2.2.2.2.2.1
  have c56201 := (publicBatchWrapper86_copies1756 a h).2.2.2.2.2.2.2.2.2.1
  have e_905_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row905 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_905_11
  simp only [← c56199, ← c56200, ← c56201] at e_905_11
  have hr := e_905_11
  linear_combination hr

theorem publicBatchWrapper86_f14359 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 905 51) = a (.wire 73 31) * a (.virt 14285) := by
  have c56202 := (publicBatchWrapper86_copies1756 a h).2.2.2.2.2.2.2.2.2.2.1
  have c56203 := (publicBatchWrapper86_copies1756 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c56204 := (publicBatchWrapper86_copies1756 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_905_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row905 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_905_12
  simp only [← c56202, ← c56203, ← c56204] at e_905_12
  have hr := e_905_12
  linear_combination hr

theorem publicBatchWrapper86_f14360 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 905 55) = a (.wire 73 31) * a (.virt 14286) := by
  have c56205 := (publicBatchWrapper86_copies1756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56206 := (publicBatchWrapper86_copies1756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56207 := (publicBatchWrapper86_copies1756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_905_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row905 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_905_13
  simp only [← c56205, ← c56206, ← c56207] at e_905_13
  have hr := e_905_13
  linear_combination hr

theorem publicBatchWrapper86_f14361 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 905 59) = a (.wire 73 31) * a (.virt 14287) := by
  have c56208 := (publicBatchWrapper86_copies1756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56209 := (publicBatchWrapper86_copies1756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56210 := (publicBatchWrapper86_copies1756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_905_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row905 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_905_14
  simp only [← c56208, ← c56209, ← c56210] at e_905_14
  have hr := e_905_14
  linear_combination hr

theorem publicBatchWrapper86_f14362 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 905 63) = a (.wire 73 31) * a (.virt 14288) := by
  have c56211 := (publicBatchWrapper86_copies1756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56212 := (publicBatchWrapper86_copies1756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56213 := (publicBatchWrapper86_copies1756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_905_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row905 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_905_15
  simp only [← c56211, ← c56212, ← c56213] at e_905_15
  have hr := e_905_15
  linear_combination hr

theorem publicBatchWrapper86_f14363 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 905 67) = a (.wire 73 31) * a (.virt 14289) := by
  have c56214 := (publicBatchWrapper86_copies1756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56215 := (publicBatchWrapper86_copies1756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56216 := (publicBatchWrapper86_copies1756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_905_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row905 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_905_16
  simp only [← c56214, ← c56215, ← c56216] at e_905_16
  have hr := e_905_16
  linear_combination hr

theorem publicBatchWrapper86_f14364 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 905 71) = a (.wire 73 31) * a (.virt 14290) := by
  have c56217 := (publicBatchWrapper86_copies1756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56218 := (publicBatchWrapper86_copies1756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56219 := (publicBatchWrapper86_copies1756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_905_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row905 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_905_17
  simp only [← c56217, ← c56218, ← c56219] at e_905_17
  have hr := e_905_17
  linear_combination hr

theorem publicBatchWrapper86_f14365 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 905 75) = a (.wire 73 31) * a (.virt 14291) := by
  have c56220 := (publicBatchWrapper86_copies1756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56221 := (publicBatchWrapper86_copies1756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56222 := (publicBatchWrapper86_copies1756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_905_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row905 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_905_18
  simp only [← c56220, ← c56221, ← c56222] at e_905_18
  have hr := e_905_18
  linear_combination hr

theorem publicBatchWrapper86_f14366 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 905 79) = a (.wire 73 31) * a (.virt 14292) := by
  have c56223 := (publicBatchWrapper86_copies1756 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c56224 := (publicBatchWrapper86_copies1757 a h).1
  have c56225 := (publicBatchWrapper86_copies1757 a h).2.1
  have e_905_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row905 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_905_19
  simp only [← c56223, ← c56224, ← c56225] at e_905_19
  have hr := e_905_19
  linear_combination hr

theorem publicBatchWrapper86_f14367 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 906 3) = a (.wire 73 31) * a (.virt 14293) := by
  have c56226 := (publicBatchWrapper86_copies1757 a h).2.2.1
  have c56227 := (publicBatchWrapper86_copies1757 a h).2.2.2.1
  have c56228 := (publicBatchWrapper86_copies1757 a h).2.2.2.2.1
  have e_906_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row906 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_906_0
  simp only [← c56226, ← c56227, ← c56228] at e_906_0
  have hr := e_906_0
  linear_combination hr

theorem publicBatchWrapper86_f14368 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 906 7) = a (.wire 73 31) * a (.virt 14294) := by
  have c56229 := (publicBatchWrapper86_copies1757 a h).2.2.2.2.2.1
  have c56230 := (publicBatchWrapper86_copies1757 a h).2.2.2.2.2.2.1
  have c56231 := (publicBatchWrapper86_copies1757 a h).2.2.2.2.2.2.2.1
  have e_906_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row906 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_906_1
  simp only [← c56229, ← c56230, ← c56231] at e_906_1
  have hr := e_906_1
  linear_combination hr

theorem publicBatchWrapper86_f14369 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 906 11) = a (.wire 73 31) * a (.virt 14295) := by
  have c56232 := (publicBatchWrapper86_copies1757 a h).2.2.2.2.2.2.2.2.1
  have c56233 := (publicBatchWrapper86_copies1757 a h).2.2.2.2.2.2.2.2.2.1
  have c56234 := (publicBatchWrapper86_copies1757 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_906_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row906 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_906_2
  simp only [← c56232, ← c56233, ← c56234] at e_906_2
  have hr := e_906_2
  linear_combination hr

theorem publicBatchWrapper86_f14370 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 906 15) = a (.wire 73 31) * a (.virt 14296) := by
  have c56235 := (publicBatchWrapper86_copies1757 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c56236 := (publicBatchWrapper86_copies1757 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56237 := (publicBatchWrapper86_copies1757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_906_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row906 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_906_3
  simp only [← c56235, ← c56236, ← c56237] at e_906_3
  have hr := e_906_3
  linear_combination hr

theorem publicBatchWrapper86_f14371 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 906 19) = a (.wire 73 31) * a (.virt 14297) := by
  have c56238 := (publicBatchWrapper86_copies1757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56239 := (publicBatchWrapper86_copies1757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56240 := (publicBatchWrapper86_copies1757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_906_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row906 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_906_4
  simp only [← c56238, ← c56239, ← c56240] at e_906_4
  have hr := e_906_4
  linear_combination hr

theorem publicBatchWrapper86_f14372 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 906 23) = a (.wire 73 31) * a (.virt 14298) := by
  have c56241 := (publicBatchWrapper86_copies1757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56242 := (publicBatchWrapper86_copies1757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56243 := (publicBatchWrapper86_copies1757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_906_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row906 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_906_5
  simp only [← c56241, ← c56242, ← c56243] at e_906_5
  have hr := e_906_5
  linear_combination hr

theorem publicBatchWrapper86_f14373 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 906 27) = a (.wire 73 31) * a (.virt 14299) := by
  have c56244 := (publicBatchWrapper86_copies1757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56245 := (publicBatchWrapper86_copies1757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56246 := (publicBatchWrapper86_copies1757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_906_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row906 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_906_6
  simp only [← c56244, ← c56245, ← c56246] at e_906_6
  have hr := e_906_6
  linear_combination hr

theorem publicBatchWrapper86_f14374 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 906 31) = a (.wire 73 31) * a (.virt 14300) := by
  have c56247 := (publicBatchWrapper86_copies1757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56248 := (publicBatchWrapper86_copies1757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56249 := (publicBatchWrapper86_copies1757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_906_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row906 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_906_7
  simp only [← c56247, ← c56248, ← c56249] at e_906_7
  have hr := e_906_7
  linear_combination hr

theorem publicBatchWrapper86_f14375 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 906 35) = a (.wire 73 31) * a (.virt 14301) := by
  have c56250 := (publicBatchWrapper86_copies1757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56251 := (publicBatchWrapper86_copies1757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56252 := (publicBatchWrapper86_copies1757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_906_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row906 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_906_8
  simp only [← c56250, ← c56251, ← c56252] at e_906_8
  have hr := e_906_8
  linear_combination hr

theorem publicBatchWrapper86_f14376 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 906 39) = a (.wire 73 31) * a (.virt 14302) := by
  have c56253 := (publicBatchWrapper86_copies1757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56254 := (publicBatchWrapper86_copies1757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56255 := (publicBatchWrapper86_copies1757 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_906_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row906 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_906_9
  simp only [← c56253, ← c56254, ← c56255] at e_906_9
  have hr := e_906_9
  linear_combination hr

theorem publicBatchWrapper86_f14377 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 906 43) = a (.wire 73 31) * a (.virt 14303) := by
  have c56256 := (publicBatchWrapper86_copies1758 a h).1
  have c56257 := (publicBatchWrapper86_copies1758 a h).2.1
  have c56258 := (publicBatchWrapper86_copies1758 a h).2.2.1
  have e_906_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row906 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_906_10
  simp only [← c56256, ← c56257, ← c56258] at e_906_10
  have hr := e_906_10
  linear_combination hr

theorem publicBatchWrapper86_f14378 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 906 47) = a (.wire 73 31) * a (.virt 14304) := by
  have c56259 := (publicBatchWrapper86_copies1758 a h).2.2.2.1
  have c56260 := (publicBatchWrapper86_copies1758 a h).2.2.2.2.1
  have c56261 := (publicBatchWrapper86_copies1758 a h).2.2.2.2.2.1
  have e_906_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row906 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_906_11
  simp only [← c56259, ← c56260, ← c56261] at e_906_11
  have hr := e_906_11
  linear_combination hr

theorem publicBatchWrapper86_f14379 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 906 51) = a (.wire 73 31) * a (.virt 14305) := by
  have c56262 := (publicBatchWrapper86_copies1758 a h).2.2.2.2.2.2.1
  have c56263 := (publicBatchWrapper86_copies1758 a h).2.2.2.2.2.2.2.1
  have c56264 := (publicBatchWrapper86_copies1758 a h).2.2.2.2.2.2.2.2.1
  have e_906_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row906 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_906_12
  simp only [← c56262, ← c56263, ← c56264] at e_906_12
  have hr := e_906_12
  linear_combination hr

theorem publicBatchWrapper86_f14380 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 906 55) = a (.wire 73 31) * a (.virt 14306) := by
  have c56265 := (publicBatchWrapper86_copies1758 a h).2.2.2.2.2.2.2.2.2.1
  have c56266 := (publicBatchWrapper86_copies1758 a h).2.2.2.2.2.2.2.2.2.2.1
  have c56267 := (publicBatchWrapper86_copies1758 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_906_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row906 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_906_13
  simp only [← c56265, ← c56266, ← c56267] at e_906_13
  have hr := e_906_13
  linear_combination hr

theorem publicBatchWrapper86_f14381 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 906 59) = a (.wire 73 31) * a (.virt 14307) := by
  have c56268 := (publicBatchWrapper86_copies1758 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56269 := (publicBatchWrapper86_copies1758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56270 := (publicBatchWrapper86_copies1758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_906_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row906 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_906_14
  simp only [← c56268, ← c56269, ← c56270] at e_906_14
  have hr := e_906_14
  linear_combination hr

theorem publicBatchWrapper86_f14382 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 906 63) = a (.wire 73 31) * a (.virt 14308) := by
  have c56271 := (publicBatchWrapper86_copies1758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56272 := (publicBatchWrapper86_copies1758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56273 := (publicBatchWrapper86_copies1758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_906_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row906 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_906_15
  simp only [← c56271, ← c56272, ← c56273] at e_906_15
  have hr := e_906_15
  linear_combination hr

theorem publicBatchWrapper86_f14383 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 906 67) = a (.wire 73 31) * a (.virt 14309) := by
  have c56274 := (publicBatchWrapper86_copies1758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56275 := (publicBatchWrapper86_copies1758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56276 := (publicBatchWrapper86_copies1758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_906_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row906 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_906_16
  simp only [← c56274, ← c56275, ← c56276] at e_906_16
  have hr := e_906_16
  linear_combination hr

theorem publicBatchWrapper86_f14384 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 906 71) = a (.wire 73 31) * a (.virt 14310) := by
  have c56277 := (publicBatchWrapper86_copies1758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56278 := (publicBatchWrapper86_copies1758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56279 := (publicBatchWrapper86_copies1758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_906_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row906 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_906_17
  simp only [← c56277, ← c56278, ← c56279] at e_906_17
  have hr := e_906_17
  linear_combination hr

theorem publicBatchWrapper86_f14385 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 906 75) = a (.wire 73 31) * a (.virt 14311) := by
  have c56280 := (publicBatchWrapper86_copies1758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56281 := (publicBatchWrapper86_copies1758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56282 := (publicBatchWrapper86_copies1758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_906_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row906 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_906_18
  simp only [← c56280, ← c56281, ← c56282] at e_906_18
  have hr := e_906_18
  linear_combination hr

theorem publicBatchWrapper86_f14386 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 906 79) = a (.wire 73 31) * a (.virt 14312) := by
  have c56283 := (publicBatchWrapper86_copies1758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56284 := (publicBatchWrapper86_copies1758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56285 := (publicBatchWrapper86_copies1758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_906_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row906 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_906_19
  simp only [← c56283, ← c56284, ← c56285] at e_906_19
  have hr := e_906_19
  linear_combination hr

theorem publicBatchWrapper86_f14387 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 907 3) = a (.wire 73 31) * a (.virt 14313) := by
  have c56286 := (publicBatchWrapper86_copies1758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56287 := (publicBatchWrapper86_copies1758 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c56288 := (publicBatchWrapper86_copies1759 a h).1
  have e_907_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row907 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_907_0
  simp only [← c56286, ← c56287, ← c56288] at e_907_0
  have hr := e_907_0
  linear_combination hr

theorem publicBatchWrapper86_f14388 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 907 7) = a (.wire 73 31) * a (.virt 14314) := by
  have c56289 := (publicBatchWrapper86_copies1759 a h).2.1
  have c56290 := (publicBatchWrapper86_copies1759 a h).2.2.1
  have c56291 := (publicBatchWrapper86_copies1759 a h).2.2.2.1
  have e_907_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row907 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_907_1
  simp only [← c56289, ← c56290, ← c56291] at e_907_1
  have hr := e_907_1
  linear_combination hr

theorem publicBatchWrapper86_f14389 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 907 11) = a (.wire 73 31) * a (.virt 14315) := by
  have c56292 := (publicBatchWrapper86_copies1759 a h).2.2.2.2.1
  have c56293 := (publicBatchWrapper86_copies1759 a h).2.2.2.2.2.1
  have c56294 := (publicBatchWrapper86_copies1759 a h).2.2.2.2.2.2.1
  have e_907_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row907 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_907_2
  simp only [← c56292, ← c56293, ← c56294] at e_907_2
  have hr := e_907_2
  linear_combination hr

theorem publicBatchWrapper86_f14390 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 907 15) = a (.wire 73 31) * a (.virt 14316) := by
  have c56295 := (publicBatchWrapper86_copies1759 a h).2.2.2.2.2.2.2.1
  have c56296 := (publicBatchWrapper86_copies1759 a h).2.2.2.2.2.2.2.2.1
  have c56297 := (publicBatchWrapper86_copies1759 a h).2.2.2.2.2.2.2.2.2.1
  have e_907_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row907 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_907_3
  simp only [← c56295, ← c56296, ← c56297] at e_907_3
  have hr := e_907_3
  linear_combination hr

theorem publicBatchWrapper86_f14391 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 907 19) = a (.wire 73 31) * a (.virt 14317) := by
  have c56298 := (publicBatchWrapper86_copies1759 a h).2.2.2.2.2.2.2.2.2.2.1
  have c56299 := (publicBatchWrapper86_copies1759 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c56300 := (publicBatchWrapper86_copies1759 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_907_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row907 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_907_4
  simp only [← c56298, ← c56299, ← c56300] at e_907_4
  have hr := e_907_4
  linear_combination hr

theorem publicBatchWrapper86_f14392 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 907 23) = a (.wire 73 31) * a (.virt 14318) := by
  have c56301 := (publicBatchWrapper86_copies1759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56302 := (publicBatchWrapper86_copies1759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56303 := (publicBatchWrapper86_copies1759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_907_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row907 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_907_5
  simp only [← c56301, ← c56302, ← c56303] at e_907_5
  have hr := e_907_5
  linear_combination hr

theorem publicBatchWrapper86_f14393 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 907 27) = a (.wire 73 31) * a (.virt 14319) := by
  have c56304 := (publicBatchWrapper86_copies1759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56305 := (publicBatchWrapper86_copies1759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56306 := (publicBatchWrapper86_copies1759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_907_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row907 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_907_6
  simp only [← c56304, ← c56305, ← c56306] at e_907_6
  have hr := e_907_6
  linear_combination hr

theorem publicBatchWrapper86_f14394 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 907 31) = a (.wire 73 31) * a (.virt 14320) := by
  have c56307 := (publicBatchWrapper86_copies1759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56308 := (publicBatchWrapper86_copies1759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56309 := (publicBatchWrapper86_copies1759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_907_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row907 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_907_7
  simp only [← c56307, ← c56308, ← c56309] at e_907_7
  have hr := e_907_7
  linear_combination hr

theorem publicBatchWrapper86_f14395 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 907 35) = a (.wire 73 31) * a (.virt 14321) := by
  have c56310 := (publicBatchWrapper86_copies1759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56311 := (publicBatchWrapper86_copies1759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56312 := (publicBatchWrapper86_copies1759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_907_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row907 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_907_8
  simp only [← c56310, ← c56311, ← c56312] at e_907_8
  have hr := e_907_8
  linear_combination hr

theorem publicBatchWrapper86_f14396 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 907 39) = a (.wire 73 31) * a (.virt 14322) := by
  have c56313 := (publicBatchWrapper86_copies1759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56314 := (publicBatchWrapper86_copies1759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56315 := (publicBatchWrapper86_copies1759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_907_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row907 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_907_9
  simp only [← c56313, ← c56314, ← c56315] at e_907_9
  have hr := e_907_9
  linear_combination hr

theorem publicBatchWrapper86_f14397 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 907 43) = a (.wire 73 31) * a (.virt 14323) := by
  have c56316 := (publicBatchWrapper86_copies1759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56317 := (publicBatchWrapper86_copies1759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56318 := (publicBatchWrapper86_copies1759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_907_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row907 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_907_10
  simp only [← c56316, ← c56317, ← c56318] at e_907_10
  have hr := e_907_10
  linear_combination hr

theorem publicBatchWrapper86_f14398 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 907 47) = a (.wire 73 31) * a (.virt 14324) := by
  have c56319 := (publicBatchWrapper86_copies1759 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c56320 := (publicBatchWrapper86_copies1760 a h).1
  have c56321 := (publicBatchWrapper86_copies1760 a h).2.1
  have e_907_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row907 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_907_11
  simp only [← c56319, ← c56320, ← c56321] at e_907_11
  have hr := e_907_11
  linear_combination hr

theorem publicBatchWrapper86_f14399 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 907 51) = a (.wire 73 31) * a (.virt 14325) := by
  have c56322 := (publicBatchWrapper86_copies1760 a h).2.2.1
  have c56323 := (publicBatchWrapper86_copies1760 a h).2.2.2.1
  have c56324 := (publicBatchWrapper86_copies1760 a h).2.2.2.2.1
  have e_907_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row907 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_907_12
  simp only [← c56322, ← c56323, ← c56324] at e_907_12
  have hr := e_907_12
  linear_combination hr

theorem publicBatchWrapper86_f14400 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 907 55) = a (.wire 73 31) * a (.virt 14326) := by
  have c56325 := (publicBatchWrapper86_copies1760 a h).2.2.2.2.2.1
  have c56326 := (publicBatchWrapper86_copies1760 a h).2.2.2.2.2.2.1
  have c56327 := (publicBatchWrapper86_copies1760 a h).2.2.2.2.2.2.2.1
  have e_907_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row907 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_907_13
  simp only [← c56325, ← c56326, ← c56327] at e_907_13
  have hr := e_907_13
  linear_combination hr

theorem publicBatchWrapper86_f14401 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 907 59) = a (.wire 73 31) * a (.virt 14327) := by
  have c56328 := (publicBatchWrapper86_copies1760 a h).2.2.2.2.2.2.2.2.1
  have c56329 := (publicBatchWrapper86_copies1760 a h).2.2.2.2.2.2.2.2.2.1
  have c56330 := (publicBatchWrapper86_copies1760 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_907_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row907 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_907_14
  simp only [← c56328, ← c56329, ← c56330] at e_907_14
  have hr := e_907_14
  linear_combination hr

theorem publicBatchWrapper86_f14402 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 907 63) = a (.wire 73 31) * a (.virt 14328) := by
  have c56331 := (publicBatchWrapper86_copies1760 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c56332 := (publicBatchWrapper86_copies1760 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56333 := (publicBatchWrapper86_copies1760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_907_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row907 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_907_15
  simp only [← c56331, ← c56332, ← c56333] at e_907_15
  have hr := e_907_15
  linear_combination hr

theorem publicBatchWrapper86_f14403 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 907 67) = a (.wire 73 31) * a (.virt 14329) := by
  have c56334 := (publicBatchWrapper86_copies1760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56335 := (publicBatchWrapper86_copies1760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56336 := (publicBatchWrapper86_copies1760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_907_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row907 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_907_16
  simp only [← c56334, ← c56335, ← c56336] at e_907_16
  have hr := e_907_16
  linear_combination hr

theorem publicBatchWrapper86_f14404 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 907 71) = a (.wire 73 31) * a (.virt 14330) := by
  have c56337 := (publicBatchWrapper86_copies1760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56338 := (publicBatchWrapper86_copies1760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56339 := (publicBatchWrapper86_copies1760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_907_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row907 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_907_17
  simp only [← c56337, ← c56338, ← c56339] at e_907_17
  have hr := e_907_17
  linear_combination hr

theorem publicBatchWrapper86_f14405 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 907 75) = a (.wire 73 31) * a (.virt 14331) := by
  have c56340 := (publicBatchWrapper86_copies1760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56341 := (publicBatchWrapper86_copies1760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56342 := (publicBatchWrapper86_copies1760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_907_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row907 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_907_18
  simp only [← c56340, ← c56341, ← c56342] at e_907_18
  have hr := e_907_18
  linear_combination hr

theorem publicBatchWrapper86_f14406 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 907 79) = a (.wire 73 31) * a (.virt 14332) := by
  have c56343 := (publicBatchWrapper86_copies1760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56344 := (publicBatchWrapper86_copies1760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56345 := (publicBatchWrapper86_copies1760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_907_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row907 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_907_19
  simp only [← c56343, ← c56344, ← c56345] at e_907_19
  have hr := e_907_19
  linear_combination hr

theorem publicBatchWrapper86_f14407 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 908 3) = a (.wire 73 31) * a (.virt 14333) := by
  have c56346 := (publicBatchWrapper86_copies1760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56347 := (publicBatchWrapper86_copies1760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56348 := (publicBatchWrapper86_copies1760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_908_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row908 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_908_0
  simp only [← c56346, ← c56347, ← c56348] at e_908_0
  have hr := e_908_0
  linear_combination hr

theorem publicBatchWrapper86_f14408 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 908 7) = a (.wire 73 31) * a (.virt 14334) := by
  have c56349 := (publicBatchWrapper86_copies1760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56350 := (publicBatchWrapper86_copies1760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56351 := (publicBatchWrapper86_copies1760 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_908_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row908 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_908_1
  simp only [← c56349, ← c56350, ← c56351] at e_908_1
  have hr := e_908_1
  linear_combination hr

theorem publicBatchWrapper86_f14409 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 908 11) = a (.wire 73 31) * a (.virt 14335) := by
  have c56352 := (publicBatchWrapper86_copies1761 a h).1
  have c56353 := (publicBatchWrapper86_copies1761 a h).2.1
  have c56354 := (publicBatchWrapper86_copies1761 a h).2.2.1
  have e_908_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row908 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_908_2
  simp only [← c56352, ← c56353, ← c56354] at e_908_2
  have hr := e_908_2
  linear_combination hr

theorem publicBatchWrapper86_f14410 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 908 15) = a (.wire 73 31) * a (.virt 14336) := by
  have c56355 := (publicBatchWrapper86_copies1761 a h).2.2.2.1
  have c56356 := (publicBatchWrapper86_copies1761 a h).2.2.2.2.1
  have c56357 := (publicBatchWrapper86_copies1761 a h).2.2.2.2.2.1
  have e_908_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row908 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_908_3
  simp only [← c56355, ← c56356, ← c56357] at e_908_3
  have hr := e_908_3
  linear_combination hr

theorem publicBatchWrapper86_f14411 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 908 19) = a (.wire 73 31) * a (.virt 14337) := by
  have c56358 := (publicBatchWrapper86_copies1761 a h).2.2.2.2.2.2.1
  have c56359 := (publicBatchWrapper86_copies1761 a h).2.2.2.2.2.2.2.1
  have c56360 := (publicBatchWrapper86_copies1761 a h).2.2.2.2.2.2.2.2.1
  have e_908_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row908 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_908_4
  simp only [← c56358, ← c56359, ← c56360] at e_908_4
  have hr := e_908_4
  linear_combination hr

theorem publicBatchWrapper86_f14412 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 908 23) = a (.wire 73 31) * a (.virt 14338) := by
  have c56361 := (publicBatchWrapper86_copies1761 a h).2.2.2.2.2.2.2.2.2.1
  have c56362 := (publicBatchWrapper86_copies1761 a h).2.2.2.2.2.2.2.2.2.2.1
  have c56363 := (publicBatchWrapper86_copies1761 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_908_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row908 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_908_5
  simp only [← c56361, ← c56362, ← c56363] at e_908_5
  have hr := e_908_5
  linear_combination hr

theorem publicBatchWrapper86_f14413 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 908 27) = a (.wire 73 31) * a (.virt 14339) := by
  have c56364 := (publicBatchWrapper86_copies1761 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56365 := (publicBatchWrapper86_copies1761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56366 := (publicBatchWrapper86_copies1761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_908_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row908 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_908_6
  simp only [← c56364, ← c56365, ← c56366] at e_908_6
  have hr := e_908_6
  linear_combination hr

theorem publicBatchWrapper86_f14414 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 908 31) = a (.wire 73 31) * a (.virt 14340) := by
  have c56367 := (publicBatchWrapper86_copies1761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56368 := (publicBatchWrapper86_copies1761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56369 := (publicBatchWrapper86_copies1761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_908_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row908 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_908_7
  simp only [← c56367, ← c56368, ← c56369] at e_908_7
  have hr := e_908_7
  linear_combination hr

theorem publicBatchWrapper86_f14415 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 908 35) = a (.wire 73 31) * a (.virt 14341) := by
  have c56370 := (publicBatchWrapper86_copies1761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56371 := (publicBatchWrapper86_copies1761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56372 := (publicBatchWrapper86_copies1761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_908_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row908 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_908_8
  simp only [← c56370, ← c56371, ← c56372] at e_908_8
  have hr := e_908_8
  linear_combination hr

theorem publicBatchWrapper86_f14416 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 908 39) = a (.wire 73 31) * a (.virt 14342) := by
  have c56373 := (publicBatchWrapper86_copies1761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56374 := (publicBatchWrapper86_copies1761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56375 := (publicBatchWrapper86_copies1761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_908_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row908 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_908_9
  simp only [← c56373, ← c56374, ← c56375] at e_908_9
  have hr := e_908_9
  linear_combination hr

theorem publicBatchWrapper86_f14417 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 908 43) = a (.wire 73 31) * a (.virt 14343) := by
  have c56376 := (publicBatchWrapper86_copies1761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56377 := (publicBatchWrapper86_copies1761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56378 := (publicBatchWrapper86_copies1761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_908_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row908 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_908_10
  simp only [← c56376, ← c56377, ← c56378] at e_908_10
  have hr := e_908_10
  linear_combination hr

theorem publicBatchWrapper86_f14418 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 908 47) = a (.wire 73 31) * a (.virt 14344) := by
  have c56379 := (publicBatchWrapper86_copies1761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56380 := (publicBatchWrapper86_copies1761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56381 := (publicBatchWrapper86_copies1761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_908_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row908 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_908_11
  simp only [← c56379, ← c56380, ← c56381] at e_908_11
  have hr := e_908_11
  linear_combination hr

theorem publicBatchWrapper86_f14419 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 908 51) = a (.wire 73 31) * a (.virt 14345) := by
  have c56382 := (publicBatchWrapper86_copies1761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56383 := (publicBatchWrapper86_copies1761 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c56384 := (publicBatchWrapper86_copies1762 a h).1
  have e_908_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row908 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_908_12
  simp only [← c56382, ← c56383, ← c56384] at e_908_12
  have hr := e_908_12
  linear_combination hr

theorem publicBatchWrapper86_f14420 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 908 55) = a (.wire 73 31) * a (.virt 14346) := by
  have c56385 := (publicBatchWrapper86_copies1762 a h).2.1
  have c56386 := (publicBatchWrapper86_copies1762 a h).2.2.1
  have c56387 := (publicBatchWrapper86_copies1762 a h).2.2.2.1
  have e_908_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row908 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_908_13
  simp only [← c56385, ← c56386, ← c56387] at e_908_13
  have hr := e_908_13
  linear_combination hr

theorem publicBatchWrapper86_f14421 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 908 59) = a (.wire 73 31) * a (.virt 14347) := by
  have c56388 := (publicBatchWrapper86_copies1762 a h).2.2.2.2.1
  have c56389 := (publicBatchWrapper86_copies1762 a h).2.2.2.2.2.1
  have c56390 := (publicBatchWrapper86_copies1762 a h).2.2.2.2.2.2.1
  have e_908_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row908 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_908_14
  simp only [← c56388, ← c56389, ← c56390] at e_908_14
  have hr := e_908_14
  linear_combination hr

theorem publicBatchWrapper86_f14422 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 908 63) = a (.wire 73 31) * a (.virt 14348) := by
  have c56391 := (publicBatchWrapper86_copies1762 a h).2.2.2.2.2.2.2.1
  have c56392 := (publicBatchWrapper86_copies1762 a h).2.2.2.2.2.2.2.2.1
  have c56393 := (publicBatchWrapper86_copies1762 a h).2.2.2.2.2.2.2.2.2.1
  have e_908_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row908 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_908_15
  simp only [← c56391, ← c56392, ← c56393] at e_908_15
  have hr := e_908_15
  linear_combination hr

theorem publicBatchWrapper86_f14423 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 908 67) = a (.wire 73 31) * a (.virt 14349) := by
  have c56394 := (publicBatchWrapper86_copies1762 a h).2.2.2.2.2.2.2.2.2.2.1
  have c56395 := (publicBatchWrapper86_copies1762 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c56396 := (publicBatchWrapper86_copies1762 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_908_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row908 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_908_16
  simp only [← c56394, ← c56395, ← c56396] at e_908_16
  have hr := e_908_16
  linear_combination hr

theorem publicBatchWrapper86_f14424 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 908 71) = a (.wire 73 31) * a (.virt 14350) := by
  have c56397 := (publicBatchWrapper86_copies1762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56398 := (publicBatchWrapper86_copies1762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56399 := (publicBatchWrapper86_copies1762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_908_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row908 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_908_17
  simp only [← c56397, ← c56398, ← c56399] at e_908_17
  have hr := e_908_17
  linear_combination hr

theorem publicBatchWrapper86_f14425 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 908 75) = a (.wire 73 31) * a (.virt 14351) := by
  have c56400 := (publicBatchWrapper86_copies1762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56401 := (publicBatchWrapper86_copies1762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56402 := (publicBatchWrapper86_copies1762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_908_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row908 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_908_18
  simp only [← c56400, ← c56401, ← c56402] at e_908_18
  have hr := e_908_18
  linear_combination hr

theorem publicBatchWrapper86_f14426 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 908 79) = a (.wire 73 31) * a (.virt 14352) := by
  have c56403 := (publicBatchWrapper86_copies1762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56404 := (publicBatchWrapper86_copies1762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56405 := (publicBatchWrapper86_copies1762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_908_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row908 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_908_19
  simp only [← c56403, ← c56404, ← c56405] at e_908_19
  have hr := e_908_19
  linear_combination hr

theorem publicBatchWrapper86_f14427 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 909 3) = a (.wire 73 31) * a (.virt 14353) := by
  have c56406 := (publicBatchWrapper86_copies1762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56407 := (publicBatchWrapper86_copies1762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56408 := (publicBatchWrapper86_copies1762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_909_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row909 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_909_0
  simp only [← c56406, ← c56407, ← c56408] at e_909_0
  have hr := e_909_0
  linear_combination hr

theorem publicBatchWrapper86_f14428 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 909 7) = a (.wire 73 31) * a (.virt 14354) := by
  have c56409 := (publicBatchWrapper86_copies1762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56410 := (publicBatchWrapper86_copies1762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56411 := (publicBatchWrapper86_copies1762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_909_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row909 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_909_1
  simp only [← c56409, ← c56410, ← c56411] at e_909_1
  have hr := e_909_1
  linear_combination hr

theorem publicBatchWrapper86_f14429 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 909 11) = a (.wire 73 31) * a (.virt 14355) := by
  have c56412 := (publicBatchWrapper86_copies1762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56413 := (publicBatchWrapper86_copies1762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56414 := (publicBatchWrapper86_copies1762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_909_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row909 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_909_2
  simp only [← c56412, ← c56413, ← c56414] at e_909_2
  have hr := e_909_2
  linear_combination hr

theorem publicBatchWrapper86_f14430 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 909 15) = a (.wire 73 31) * a (.virt 14356) := by
  have c56415 := (publicBatchWrapper86_copies1762 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c56416 := (publicBatchWrapper86_copies1763 a h).1
  have c56417 := (publicBatchWrapper86_copies1763 a h).2.1
  have e_909_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row909 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_909_3
  simp only [← c56415, ← c56416, ← c56417] at e_909_3
  have hr := e_909_3
  linear_combination hr

theorem publicBatchWrapper86_f14431 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 909 19) = a (.wire 73 31) * a (.virt 14357) := by
  have c56418 := (publicBatchWrapper86_copies1763 a h).2.2.1
  have c56419 := (publicBatchWrapper86_copies1763 a h).2.2.2.1
  have c56420 := (publicBatchWrapper86_copies1763 a h).2.2.2.2.1
  have e_909_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row909 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_909_4
  simp only [← c56418, ← c56419, ← c56420] at e_909_4
  have hr := e_909_4
  linear_combination hr

theorem publicBatchWrapper86_f14432 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 909 23) = a (.wire 73 31) * a (.virt 14358) := by
  have c56421 := (publicBatchWrapper86_copies1763 a h).2.2.2.2.2.1
  have c56422 := (publicBatchWrapper86_copies1763 a h).2.2.2.2.2.2.1
  have c56423 := (publicBatchWrapper86_copies1763 a h).2.2.2.2.2.2.2.1
  have e_909_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row909 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_909_5
  simp only [← c56421, ← c56422, ← c56423] at e_909_5
  have hr := e_909_5
  linear_combination hr

theorem publicBatchWrapper86_f14433 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 909 27) = a (.wire 73 31) * a (.virt 14359) := by
  have c56424 := (publicBatchWrapper86_copies1763 a h).2.2.2.2.2.2.2.2.1
  have c56425 := (publicBatchWrapper86_copies1763 a h).2.2.2.2.2.2.2.2.2.1
  have c56426 := (publicBatchWrapper86_copies1763 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_909_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row909 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_909_6
  simp only [← c56424, ← c56425, ← c56426] at e_909_6
  have hr := e_909_6
  linear_combination hr

theorem publicBatchWrapper86_f14434 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 909 31) = a (.wire 73 31) * a (.virt 14360) := by
  have c56427 := (publicBatchWrapper86_copies1763 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c56428 := (publicBatchWrapper86_copies1763 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56429 := (publicBatchWrapper86_copies1763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_909_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row909 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_909_7
  simp only [← c56427, ← c56428, ← c56429] at e_909_7
  have hr := e_909_7
  linear_combination hr

theorem publicBatchWrapper86_f14435 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 909 35) = a (.wire 73 31) * a (.virt 14361) := by
  have c56430 := (publicBatchWrapper86_copies1763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56431 := (publicBatchWrapper86_copies1763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56432 := (publicBatchWrapper86_copies1763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_909_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row909 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_909_8
  simp only [← c56430, ← c56431, ← c56432] at e_909_8
  have hr := e_909_8
  linear_combination hr

theorem publicBatchWrapper86_f14436 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 909 39) = a (.wire 73 31) * a (.virt 14362) := by
  have c56433 := (publicBatchWrapper86_copies1763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56434 := (publicBatchWrapper86_copies1763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56435 := (publicBatchWrapper86_copies1763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_909_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row909 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_909_9
  simp only [← c56433, ← c56434, ← c56435] at e_909_9
  have hr := e_909_9
  linear_combination hr

theorem publicBatchWrapper86_f14437 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 909 43) = a (.wire 73 31) * a (.virt 14363) := by
  have c56436 := (publicBatchWrapper86_copies1763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56437 := (publicBatchWrapper86_copies1763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56438 := (publicBatchWrapper86_copies1763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_909_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row909 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_909_10
  simp only [← c56436, ← c56437, ← c56438] at e_909_10
  have hr := e_909_10
  linear_combination hr

theorem publicBatchWrapper86_f14438 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 909 47) = a (.wire 73 31) * a (.virt 14364) := by
  have c56439 := (publicBatchWrapper86_copies1763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56440 := (publicBatchWrapper86_copies1763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56441 := (publicBatchWrapper86_copies1763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_909_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row909 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_909_11
  simp only [← c56439, ← c56440, ← c56441] at e_909_11
  have hr := e_909_11
  linear_combination hr

theorem publicBatchWrapper86_f14439 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 909 51) = a (.wire 73 31) * a (.virt 14365) := by
  have c56442 := (publicBatchWrapper86_copies1763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56443 := (publicBatchWrapper86_copies1763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56444 := (publicBatchWrapper86_copies1763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_909_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row909 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_909_12
  simp only [← c56442, ← c56443, ← c56444] at e_909_12
  have hr := e_909_12
  linear_combination hr

theorem publicBatchWrapper86_f14440 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 909 55) = a (.wire 73 31) * a (.virt 14366) := by
  have c56445 := (publicBatchWrapper86_copies1763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56446 := (publicBatchWrapper86_copies1763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56447 := (publicBatchWrapper86_copies1763 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_909_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row909 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_909_13
  simp only [← c56445, ← c56446, ← c56447] at e_909_13
  have hr := e_909_13
  linear_combination hr

theorem publicBatchWrapper86_f14441 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 909 59) = a (.wire 73 31) * a (.virt 14367) := by
  have c56448 := (publicBatchWrapper86_copies1764 a h).1
  have c56449 := (publicBatchWrapper86_copies1764 a h).2.1
  have c56450 := (publicBatchWrapper86_copies1764 a h).2.2.1
  have e_909_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row909 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_909_14
  simp only [← c56448, ← c56449, ← c56450] at e_909_14
  have hr := e_909_14
  linear_combination hr

theorem publicBatchWrapper86_f14442 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 909 63) = a (.wire 73 31) * a (.virt 14368) := by
  have c56451 := (publicBatchWrapper86_copies1764 a h).2.2.2.1
  have c56452 := (publicBatchWrapper86_copies1764 a h).2.2.2.2.1
  have c56453 := (publicBatchWrapper86_copies1764 a h).2.2.2.2.2.1
  have e_909_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row909 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_909_15
  simp only [← c56451, ← c56452, ← c56453] at e_909_15
  have hr := e_909_15
  linear_combination hr

theorem publicBatchWrapper86_f14443 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 909 67) = a (.wire 73 31) * a (.virt 14369) := by
  have c56454 := (publicBatchWrapper86_copies1764 a h).2.2.2.2.2.2.1
  have c56455 := (publicBatchWrapper86_copies1764 a h).2.2.2.2.2.2.2.1
  have c56456 := (publicBatchWrapper86_copies1764 a h).2.2.2.2.2.2.2.2.1
  have e_909_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row909 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_909_16
  simp only [← c56454, ← c56455, ← c56456] at e_909_16
  have hr := e_909_16
  linear_combination hr

theorem publicBatchWrapper86_f14444 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 909 71) = a (.wire 73 67) * a (.virt 14410) := by
  have c56457 := (publicBatchWrapper86_copies1764 a h).2.2.2.2.2.2.2.2.2.1
  have c56458 := (publicBatchWrapper86_copies1764 a h).2.2.2.2.2.2.2.2.2.2.1
  have c56459 := (publicBatchWrapper86_copies1764 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_909_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row909 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_909_17
  simp only [← c56457, ← c56458, ← c56459] at e_909_17
  have hr := e_909_17
  linear_combination hr

theorem publicBatchWrapper86_f14445 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 909 75) = a (.wire 73 67) * a (.virt 14411) := by
  have c56460 := (publicBatchWrapper86_copies1764 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56461 := (publicBatchWrapper86_copies1764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56462 := (publicBatchWrapper86_copies1764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_909_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row909 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_909_18
  simp only [← c56460, ← c56461, ← c56462] at e_909_18
  have hr := e_909_18
  linear_combination hr

theorem publicBatchWrapper86_f14446 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 909 79) = a (.wire 73 67) * a (.virt 14412) := by
  have c56463 := (publicBatchWrapper86_copies1764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56464 := (publicBatchWrapper86_copies1764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56465 := (publicBatchWrapper86_copies1764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_909_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row909 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_909_19
  simp only [← c56463, ← c56464, ← c56465] at e_909_19
  have hr := e_909_19
  linear_combination hr

theorem publicBatchWrapper86_f14447 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 910 3) = a (.wire 73 67) * a (.virt 14413) := by
  have c56466 := (publicBatchWrapper86_copies1764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56467 := (publicBatchWrapper86_copies1764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56468 := (publicBatchWrapper86_copies1764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_910_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row910 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_910_0
  simp only [← c56466, ← c56467, ← c56468] at e_910_0
  have hr := e_910_0
  linear_combination hr

theorem publicBatchWrapper86_f14448 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 910 7) = a (.wire 73 67) * a (.virt 14414) := by
  have c56469 := (publicBatchWrapper86_copies1764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56470 := (publicBatchWrapper86_copies1764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56471 := (publicBatchWrapper86_copies1764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_910_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row910 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_910_1
  simp only [← c56469, ← c56470, ← c56471] at e_910_1
  have hr := e_910_1
  linear_combination hr

theorem publicBatchWrapper86_f14449 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 910 11) = a (.wire 73 67) * a (.virt 14415) := by
  have c56472 := (publicBatchWrapper86_copies1764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56473 := (publicBatchWrapper86_copies1764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56474 := (publicBatchWrapper86_copies1764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_910_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row910 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_910_2
  simp only [← c56472, ← c56473, ← c56474] at e_910_2
  have hr := e_910_2
  linear_combination hr

theorem publicBatchWrapper86_f14450 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 910 15) = a (.wire 73 67) * a (.virt 14416) := by
  have c56475 := (publicBatchWrapper86_copies1764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56476 := (publicBatchWrapper86_copies1764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56477 := (publicBatchWrapper86_copies1764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_910_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row910 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_910_3
  simp only [← c56475, ← c56476, ← c56477] at e_910_3
  have hr := e_910_3
  linear_combination hr

theorem publicBatchWrapper86_f14451 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 910 19) = a (.wire 73 67) * a (.virt 14417) := by
  have c56478 := (publicBatchWrapper86_copies1764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56479 := (publicBatchWrapper86_copies1764 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c56480 := (publicBatchWrapper86_copies1765 a h).1
  have e_910_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row910 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_910_4
  simp only [← c56478, ← c56479, ← c56480] at e_910_4
  have hr := e_910_4
  linear_combination hr

theorem publicBatchWrapper86_f14452 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 910 23) = a (.wire 73 67) * a (.virt 14418) := by
  have c56481 := (publicBatchWrapper86_copies1765 a h).2.1
  have c56482 := (publicBatchWrapper86_copies1765 a h).2.2.1
  have c56483 := (publicBatchWrapper86_copies1765 a h).2.2.2.1
  have e_910_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row910 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_910_5
  simp only [← c56481, ← c56482, ← c56483] at e_910_5
  have hr := e_910_5
  linear_combination hr

theorem publicBatchWrapper86_f14453 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 910 27) = a (.wire 73 67) * a (.virt 14419) := by
  have c56484 := (publicBatchWrapper86_copies1765 a h).2.2.2.2.1
  have c56485 := (publicBatchWrapper86_copies1765 a h).2.2.2.2.2.1
  have c56486 := (publicBatchWrapper86_copies1765 a h).2.2.2.2.2.2.1
  have e_910_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row910 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_910_6
  simp only [← c56484, ← c56485, ← c56486] at e_910_6
  have hr := e_910_6
  linear_combination hr

theorem publicBatchWrapper86_f14454 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 910 31) = a (.wire 73 67) * a (.virt 14420) := by
  have c56487 := (publicBatchWrapper86_copies1765 a h).2.2.2.2.2.2.2.1
  have c56488 := (publicBatchWrapper86_copies1765 a h).2.2.2.2.2.2.2.2.1
  have c56489 := (publicBatchWrapper86_copies1765 a h).2.2.2.2.2.2.2.2.2.1
  have e_910_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row910 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_910_7
  simp only [← c56487, ← c56488, ← c56489] at e_910_7
  have hr := e_910_7
  linear_combination hr

theorem publicBatchWrapper86_f14455 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 910 35) = a (.wire 73 67) * a (.virt 14421) := by
  have c56490 := (publicBatchWrapper86_copies1765 a h).2.2.2.2.2.2.2.2.2.2.1
  have c56491 := (publicBatchWrapper86_copies1765 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c56492 := (publicBatchWrapper86_copies1765 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_910_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row910 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_910_8
  simp only [← c56490, ← c56491, ← c56492] at e_910_8
  have hr := e_910_8
  linear_combination hr

theorem publicBatchWrapper86_f14456 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 910 39) = a (.wire 73 67) * a (.virt 14422) := by
  have c56493 := (publicBatchWrapper86_copies1765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56494 := (publicBatchWrapper86_copies1765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56495 := (publicBatchWrapper86_copies1765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_910_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row910 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_910_9
  simp only [← c56493, ← c56494, ← c56495] at e_910_9
  have hr := e_910_9
  linear_combination hr

theorem publicBatchWrapper86_f14457 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 910 43) = a (.wire 73 67) * a (.virt 14423) := by
  have c56496 := (publicBatchWrapper86_copies1765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56497 := (publicBatchWrapper86_copies1765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56498 := (publicBatchWrapper86_copies1765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_910_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row910 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_910_10
  simp only [← c56496, ← c56497, ← c56498] at e_910_10
  have hr := e_910_10
  linear_combination hr

theorem publicBatchWrapper86_f14458 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 910 47) = a (.wire 73 67) * a (.virt 14424) := by
  have c56499 := (publicBatchWrapper86_copies1765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56500 := (publicBatchWrapper86_copies1765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56501 := (publicBatchWrapper86_copies1765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_910_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row910 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_910_11
  simp only [← c56499, ← c56500, ← c56501] at e_910_11
  have hr := e_910_11
  linear_combination hr

theorem publicBatchWrapper86_f14459 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 910 51) = a (.wire 73 67) * a (.virt 14425) := by
  have c56502 := (publicBatchWrapper86_copies1765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56503 := (publicBatchWrapper86_copies1765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56504 := (publicBatchWrapper86_copies1765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_910_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row910 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_910_12
  simp only [← c56502, ← c56503, ← c56504] at e_910_12
  have hr := e_910_12
  linear_combination hr

theorem publicBatchWrapper86_f14460 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 910 55) = a (.wire 73 67) * a (.virt 14426) := by
  have c56505 := (publicBatchWrapper86_copies1765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56506 := (publicBatchWrapper86_copies1765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56507 := (publicBatchWrapper86_copies1765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_910_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row910 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_910_13
  simp only [← c56505, ← c56506, ← c56507] at e_910_13
  have hr := e_910_13
  linear_combination hr

theorem publicBatchWrapper86_f14461 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 910 59) = a (.wire 73 67) * a (.virt 14427) := by
  have c56508 := (publicBatchWrapper86_copies1765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56509 := (publicBatchWrapper86_copies1765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56510 := (publicBatchWrapper86_copies1765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_910_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row910 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_910_14
  simp only [← c56508, ← c56509, ← c56510] at e_910_14
  have hr := e_910_14
  linear_combination hr

theorem publicBatchWrapper86_f14462 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 910 63) = a (.wire 73 67) * a (.virt 14428) := by
  have c56511 := (publicBatchWrapper86_copies1765 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c56512 := (publicBatchWrapper86_copies1766 a h).1
  have c56513 := (publicBatchWrapper86_copies1766 a h).2.1
  have e_910_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row910 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_910_15
  simp only [← c56511, ← c56512, ← c56513] at e_910_15
  have hr := e_910_15
  linear_combination hr

theorem publicBatchWrapper86_f14463 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 910 67) = a (.wire 73 67) * a (.virt 14429) := by
  have c56514 := (publicBatchWrapper86_copies1766 a h).2.2.1
  have c56515 := (publicBatchWrapper86_copies1766 a h).2.2.2.1
  have c56516 := (publicBatchWrapper86_copies1766 a h).2.2.2.2.1
  have e_910_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row910 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_910_16
  simp only [← c56514, ← c56515, ← c56516] at e_910_16
  have hr := e_910_16
  linear_combination hr

theorem publicBatchWrapper86_f14464 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 910 71) = a (.wire 73 67) * a (.virt 14430) := by
  have c56517 := (publicBatchWrapper86_copies1766 a h).2.2.2.2.2.1
  have c56518 := (publicBatchWrapper86_copies1766 a h).2.2.2.2.2.2.1
  have c56519 := (publicBatchWrapper86_copies1766 a h).2.2.2.2.2.2.2.1
  have e_910_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row910 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_910_17
  simp only [← c56517, ← c56518, ← c56519] at e_910_17
  have hr := e_910_17
  linear_combination hr

theorem publicBatchWrapper86_f14465 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 910 75) = a (.wire 73 67) * a (.virt 14431) := by
  have c56520 := (publicBatchWrapper86_copies1766 a h).2.2.2.2.2.2.2.2.1
  have c56521 := (publicBatchWrapper86_copies1766 a h).2.2.2.2.2.2.2.2.2.1
  have c56522 := (publicBatchWrapper86_copies1766 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_910_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row910 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_910_18
  simp only [← c56520, ← c56521, ← c56522] at e_910_18
  have hr := e_910_18
  linear_combination hr

theorem publicBatchWrapper86_f14466 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 910 79) = a (.wire 73 67) * a (.virt 14432) := by
  have c56523 := (publicBatchWrapper86_copies1766 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c56524 := (publicBatchWrapper86_copies1766 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56525 := (publicBatchWrapper86_copies1766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_910_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row910 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_910_19
  simp only [← c56523, ← c56524, ← c56525] at e_910_19
  have hr := e_910_19
  linear_combination hr

theorem publicBatchWrapper86_f14467 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 911 3) = a (.wire 73 67) * a (.virt 14433) := by
  have c56526 := (publicBatchWrapper86_copies1766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56527 := (publicBatchWrapper86_copies1766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56528 := (publicBatchWrapper86_copies1766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_911_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row911 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_911_0
  simp only [← c56526, ← c56527, ← c56528] at e_911_0
  have hr := e_911_0
  linear_combination hr

theorem publicBatchWrapper86_f14468 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 911 7) = a (.wire 73 67) * a (.virt 14434) := by
  have c56529 := (publicBatchWrapper86_copies1766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56530 := (publicBatchWrapper86_copies1766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56531 := (publicBatchWrapper86_copies1766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_911_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row911 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_911_1
  simp only [← c56529, ← c56530, ← c56531] at e_911_1
  have hr := e_911_1
  linear_combination hr

theorem publicBatchWrapper86_f14469 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 911 11) = a (.wire 73 67) * a (.virt 14435) := by
  have c56532 := (publicBatchWrapper86_copies1766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56533 := (publicBatchWrapper86_copies1766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56534 := (publicBatchWrapper86_copies1766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_911_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row911 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_911_2
  simp only [← c56532, ← c56533, ← c56534] at e_911_2
  have hr := e_911_2
  linear_combination hr

theorem publicBatchWrapper86_f14470 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 911 15) = a (.wire 73 67) * a (.virt 14436) := by
  have c56535 := (publicBatchWrapper86_copies1766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56536 := (publicBatchWrapper86_copies1766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56537 := (publicBatchWrapper86_copies1766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_911_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row911 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_911_3
  simp only [← c56535, ← c56536, ← c56537] at e_911_3
  have hr := e_911_3
  linear_combination hr

theorem publicBatchWrapper86_f14471 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 911 19) = a (.wire 73 67) * a (.virt 14437) := by
  have c56538 := (publicBatchWrapper86_copies1766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56539 := (publicBatchWrapper86_copies1766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56540 := (publicBatchWrapper86_copies1766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_911_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row911 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_911_4
  simp only [← c56538, ← c56539, ← c56540] at e_911_4
  have hr := e_911_4
  linear_combination hr

theorem publicBatchWrapper86_f14472 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 911 23) = a (.wire 73 67) * a (.virt 14438) := by
  have c56541 := (publicBatchWrapper86_copies1766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56542 := (publicBatchWrapper86_copies1766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56543 := (publicBatchWrapper86_copies1766 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_911_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row911 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_911_5
  simp only [← c56541, ← c56542, ← c56543] at e_911_5
  have hr := e_911_5
  linear_combination hr

theorem publicBatchWrapper86_f14473 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 911 27) = a (.wire 73 67) * a (.virt 14439) := by
  have c56544 := (publicBatchWrapper86_copies1767 a h).1
  have c56545 := (publicBatchWrapper86_copies1767 a h).2.1
  have c56546 := (publicBatchWrapper86_copies1767 a h).2.2.1
  have e_911_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row911 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_911_6
  simp only [← c56544, ← c56545, ← c56546] at e_911_6
  have hr := e_911_6
  linear_combination hr

theorem publicBatchWrapper86_f14474 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 911 31) = a (.wire 73 67) * a (.virt 14440) := by
  have c56547 := (publicBatchWrapper86_copies1767 a h).2.2.2.1
  have c56548 := (publicBatchWrapper86_copies1767 a h).2.2.2.2.1
  have c56549 := (publicBatchWrapper86_copies1767 a h).2.2.2.2.2.1
  have e_911_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row911 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_911_7
  simp only [← c56547, ← c56548, ← c56549] at e_911_7
  have hr := e_911_7
  linear_combination hr

theorem publicBatchWrapper86_f14475 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 911 35) = a (.wire 73 67) * a (.virt 14441) := by
  have c56550 := (publicBatchWrapper86_copies1767 a h).2.2.2.2.2.2.1
  have c56551 := (publicBatchWrapper86_copies1767 a h).2.2.2.2.2.2.2.1
  have c56552 := (publicBatchWrapper86_copies1767 a h).2.2.2.2.2.2.2.2.1
  have e_911_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row911 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_911_8
  simp only [← c56550, ← c56551, ← c56552] at e_911_8
  have hr := e_911_8
  linear_combination hr

theorem publicBatchWrapper86_f14476 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 911 39) = a (.wire 73 67) * a (.virt 14442) := by
  have c56553 := (publicBatchWrapper86_copies1767 a h).2.2.2.2.2.2.2.2.2.1
  have c56554 := (publicBatchWrapper86_copies1767 a h).2.2.2.2.2.2.2.2.2.2.1
  have c56555 := (publicBatchWrapper86_copies1767 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_911_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row911 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_911_9
  simp only [← c56553, ← c56554, ← c56555] at e_911_9
  have hr := e_911_9
  linear_combination hr

theorem publicBatchWrapper86_f14477 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 911 43) = a (.wire 73 67) * a (.virt 14443) := by
  have c56556 := (publicBatchWrapper86_copies1767 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56557 := (publicBatchWrapper86_copies1767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56558 := (publicBatchWrapper86_copies1767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_911_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row911 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_911_10
  simp only [← c56556, ← c56557, ← c56558] at e_911_10
  have hr := e_911_10
  linear_combination hr

theorem publicBatchWrapper86_f14478 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 911 47) = a (.wire 73 67) * a (.virt 14444) := by
  have c56559 := (publicBatchWrapper86_copies1767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56560 := (publicBatchWrapper86_copies1767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56561 := (publicBatchWrapper86_copies1767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_911_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row911 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_911_11
  simp only [← c56559, ← c56560, ← c56561] at e_911_11
  have hr := e_911_11
  linear_combination hr

theorem publicBatchWrapper86_f14479 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 911 51) = a (.wire 73 67) * a (.virt 14445) := by
  have c56562 := (publicBatchWrapper86_copies1767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56563 := (publicBatchWrapper86_copies1767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56564 := (publicBatchWrapper86_copies1767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_911_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row911 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_911_12
  simp only [← c56562, ← c56563, ← c56564] at e_911_12
  have hr := e_911_12
  linear_combination hr

theorem publicBatchWrapper86_f14480 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 911 55) = a (.wire 73 67) * a (.virt 14446) := by
  have c56565 := (publicBatchWrapper86_copies1767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56566 := (publicBatchWrapper86_copies1767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56567 := (publicBatchWrapper86_copies1767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_911_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row911 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_911_13
  simp only [← c56565, ← c56566, ← c56567] at e_911_13
  have hr := e_911_13
  linear_combination hr

theorem publicBatchWrapper86_f14481 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 911 59) = a (.wire 73 67) * a (.virt 14447) := by
  have c56568 := (publicBatchWrapper86_copies1767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56569 := (publicBatchWrapper86_copies1767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56570 := (publicBatchWrapper86_copies1767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_911_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row911 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_911_14
  simp only [← c56568, ← c56569, ← c56570] at e_911_14
  have hr := e_911_14
  linear_combination hr

theorem publicBatchWrapper86_f14482 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 911 63) = a (.wire 73 67) * a (.virt 14448) := by
  have c56571 := (publicBatchWrapper86_copies1767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56572 := (publicBatchWrapper86_copies1767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56573 := (publicBatchWrapper86_copies1767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_911_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row911 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_911_15
  simp only [← c56571, ← c56572, ← c56573] at e_911_15
  have hr := e_911_15
  linear_combination hr

theorem publicBatchWrapper86_f14483 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 911 67) = a (.wire 73 67) * a (.virt 14449) := by
  have c56574 := (publicBatchWrapper86_copies1767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56575 := (publicBatchWrapper86_copies1767 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c56576 := (publicBatchWrapper86_copies1768 a h).1
  have e_911_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row911 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_911_16
  simp only [← c56574, ← c56575, ← c56576] at e_911_16
  have hr := e_911_16
  linear_combination hr

theorem publicBatchWrapper86_f14484 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 911 71) = a (.wire 73 67) * a (.virt 14450) := by
  have c56577 := (publicBatchWrapper86_copies1768 a h).2.1
  have c56578 := (publicBatchWrapper86_copies1768 a h).2.2.1
  have c56579 := (publicBatchWrapper86_copies1768 a h).2.2.2.1
  have e_911_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row911 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_911_17
  simp only [← c56577, ← c56578, ← c56579] at e_911_17
  have hr := e_911_17
  linear_combination hr

theorem publicBatchWrapper86_f14485 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 911 75) = a (.wire 73 67) * a (.virt 14451) := by
  have c56580 := (publicBatchWrapper86_copies1768 a h).2.2.2.2.1
  have c56581 := (publicBatchWrapper86_copies1768 a h).2.2.2.2.2.1
  have c56582 := (publicBatchWrapper86_copies1768 a h).2.2.2.2.2.2.1
  have e_911_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row911 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_911_18
  simp only [← c56580, ← c56581, ← c56582] at e_911_18
  have hr := e_911_18
  linear_combination hr

theorem publicBatchWrapper86_f14486 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 911 79) = a (.wire 73 67) * a (.virt 14452) := by
  have c56583 := (publicBatchWrapper86_copies1768 a h).2.2.2.2.2.2.2.1
  have c56584 := (publicBatchWrapper86_copies1768 a h).2.2.2.2.2.2.2.2.1
  have c56585 := (publicBatchWrapper86_copies1768 a h).2.2.2.2.2.2.2.2.2.1
  have e_911_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row911 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_911_19
  simp only [← c56583, ← c56584, ← c56585] at e_911_19
  have hr := e_911_19
  linear_combination hr

theorem publicBatchWrapper86_f14487 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 912 3) = a (.wire 73 67) * a (.virt 14453) := by
  have c56586 := (publicBatchWrapper86_copies1768 a h).2.2.2.2.2.2.2.2.2.2.1
  have c56587 := (publicBatchWrapper86_copies1768 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c56588 := (publicBatchWrapper86_copies1768 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_912_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row912 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_912_0
  simp only [← c56586, ← c56587, ← c56588] at e_912_0
  have hr := e_912_0
  linear_combination hr

theorem publicBatchWrapper86_f14488 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 912 7) = a (.wire 73 67) * a (.virt 14454) := by
  have c56589 := (publicBatchWrapper86_copies1768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56590 := (publicBatchWrapper86_copies1768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56591 := (publicBatchWrapper86_copies1768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_912_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row912 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_912_1
  simp only [← c56589, ← c56590, ← c56591] at e_912_1
  have hr := e_912_1
  linear_combination hr

theorem publicBatchWrapper86_f14489 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 912 11) = a (.wire 73 67) * a (.virt 14455) := by
  have c56592 := (publicBatchWrapper86_copies1768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56593 := (publicBatchWrapper86_copies1768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56594 := (publicBatchWrapper86_copies1768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_912_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row912 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_912_2
  simp only [← c56592, ← c56593, ← c56594] at e_912_2
  have hr := e_912_2
  linear_combination hr

theorem publicBatchWrapper86_f14490 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 912 15) = a (.wire 73 67) * a (.virt 14456) := by
  have c56595 := (publicBatchWrapper86_copies1768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56596 := (publicBatchWrapper86_copies1768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56597 := (publicBatchWrapper86_copies1768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_912_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row912 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_912_3
  simp only [← c56595, ← c56596, ← c56597] at e_912_3
  have hr := e_912_3
  linear_combination hr

theorem publicBatchWrapper86_f14491 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 912 19) = a (.wire 73 67) * a (.virt 14457) := by
  have c56598 := (publicBatchWrapper86_copies1768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56599 := (publicBatchWrapper86_copies1768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56600 := (publicBatchWrapper86_copies1768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_912_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row912 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_912_4
  simp only [← c56598, ← c56599, ← c56600] at e_912_4
  have hr := e_912_4
  linear_combination hr

theorem publicBatchWrapper86_f14492 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 912 23) = a (.wire 73 67) * a (.virt 14458) := by
  have c56601 := (publicBatchWrapper86_copies1768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56602 := (publicBatchWrapper86_copies1768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56603 := (publicBatchWrapper86_copies1768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_912_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row912 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_912_5
  simp only [← c56601, ← c56602, ← c56603] at e_912_5
  have hr := e_912_5
  linear_combination hr

theorem publicBatchWrapper86_f14493 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 912 27) = a (.wire 73 67) * a (.virt 14459) := by
  have c56604 := (publicBatchWrapper86_copies1768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56605 := (publicBatchWrapper86_copies1768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56606 := (publicBatchWrapper86_copies1768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_912_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row912 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_912_6
  simp only [← c56604, ← c56605, ← c56606] at e_912_6
  have hr := e_912_6
  linear_combination hr

theorem publicBatchWrapper86_f14494 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 912 31) = a (.wire 73 67) * a (.virt 14460) := by
  have c56607 := (publicBatchWrapper86_copies1768 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c56608 := (publicBatchWrapper86_copies1769 a h).1
  have c56609 := (publicBatchWrapper86_copies1769 a h).2.1
  have e_912_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row912 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_912_7
  simp only [← c56607, ← c56608, ← c56609] at e_912_7
  have hr := e_912_7
  linear_combination hr

theorem publicBatchWrapper86_f14495 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 912 35) = a (.wire 73 67) * a (.virt 14461) := by
  have c56610 := (publicBatchWrapper86_copies1769 a h).2.2.1
  have c56611 := (publicBatchWrapper86_copies1769 a h).2.2.2.1
  have c56612 := (publicBatchWrapper86_copies1769 a h).2.2.2.2.1
  have e_912_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row912 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_912_8
  simp only [← c56610, ← c56611, ← c56612] at e_912_8
  have hr := e_912_8
  linear_combination hr

theorem publicBatchWrapper86_f14496 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 912 39) = a (.wire 73 67) * a (.virt 14462) := by
  have c56613 := (publicBatchWrapper86_copies1769 a h).2.2.2.2.2.1
  have c56614 := (publicBatchWrapper86_copies1769 a h).2.2.2.2.2.2.1
  have c56615 := (publicBatchWrapper86_copies1769 a h).2.2.2.2.2.2.2.1
  have e_912_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row912 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_912_9
  simp only [← c56613, ← c56614, ← c56615] at e_912_9
  have hr := e_912_9
  linear_combination hr

theorem publicBatchWrapper86_f14497 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 912 43) = a (.wire 73 67) * a (.virt 14463) := by
  have c56616 := (publicBatchWrapper86_copies1769 a h).2.2.2.2.2.2.2.2.1
  have c56617 := (publicBatchWrapper86_copies1769 a h).2.2.2.2.2.2.2.2.2.1
  have c56618 := (publicBatchWrapper86_copies1769 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_912_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row912 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_912_10
  simp only [← c56616, ← c56617, ← c56618] at e_912_10
  have hr := e_912_10
  linear_combination hr

theorem publicBatchWrapper86_f14498 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 912 47) = a (.wire 73 67) * a (.virt 14464) := by
  have c56619 := (publicBatchWrapper86_copies1769 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c56620 := (publicBatchWrapper86_copies1769 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56621 := (publicBatchWrapper86_copies1769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_912_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row912 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_912_11
  simp only [← c56619, ← c56620, ← c56621] at e_912_11
  have hr := e_912_11
  linear_combination hr

theorem publicBatchWrapper86_f14499 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 912 51) = a (.wire 73 67) * a (.virt 14465) := by
  have c56622 := (publicBatchWrapper86_copies1769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56623 := (publicBatchWrapper86_copies1769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56624 := (publicBatchWrapper86_copies1769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_912_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row912 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_912_12
  simp only [← c56622, ← c56623, ← c56624] at e_912_12
  have hr := e_912_12
  linear_combination hr

theorem publicBatchWrapper86_f14500 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 912 55) = a (.wire 73 67) * a (.virt 14466) := by
  have c56625 := (publicBatchWrapper86_copies1769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56626 := (publicBatchWrapper86_copies1769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56627 := (publicBatchWrapper86_copies1769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_912_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row912 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_912_13
  simp only [← c56625, ← c56626, ← c56627] at e_912_13
  have hr := e_912_13
  linear_combination hr

theorem publicBatchWrapper86_f14501 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 912 59) = a (.wire 73 67) * a (.virt 14467) := by
  have c56628 := (publicBatchWrapper86_copies1769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56629 := (publicBatchWrapper86_copies1769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56630 := (publicBatchWrapper86_copies1769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_912_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row912 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_912_14
  simp only [← c56628, ← c56629, ← c56630] at e_912_14
  have hr := e_912_14
  linear_combination hr

theorem publicBatchWrapper86_f14502 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 912 63) = a (.wire 73 67) * a (.virt 14468) := by
  have c56631 := (publicBatchWrapper86_copies1769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56632 := (publicBatchWrapper86_copies1769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56633 := (publicBatchWrapper86_copies1769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_912_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row912 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_912_15
  simp only [← c56631, ← c56632, ← c56633] at e_912_15
  have hr := e_912_15
  linear_combination hr

theorem publicBatchWrapper86_f14503 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 912 67) = a (.wire 73 67) * a (.virt 14469) := by
  have c56634 := (publicBatchWrapper86_copies1769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56635 := (publicBatchWrapper86_copies1769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56636 := (publicBatchWrapper86_copies1769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_912_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row912 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_912_16
  simp only [← c56634, ← c56635, ← c56636] at e_912_16
  have hr := e_912_16
  linear_combination hr

theorem publicBatchWrapper86_f14504 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 912 71) = a (.wire 73 67) * a (.virt 14470) := by
  have c56637 := (publicBatchWrapper86_copies1769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56638 := (publicBatchWrapper86_copies1769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56639 := (publicBatchWrapper86_copies1769 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_912_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row912 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_912_17
  simp only [← c56637, ← c56638, ← c56639] at e_912_17
  have hr := e_912_17
  linear_combination hr

theorem publicBatchWrapper86_f14505 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 912 75) = a (.wire 73 67) * a (.virt 14471) := by
  have c56640 := (publicBatchWrapper86_copies1770 a h).1
  have c56641 := (publicBatchWrapper86_copies1770 a h).2.1
  have c56642 := (publicBatchWrapper86_copies1770 a h).2.2.1
  have e_912_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row912 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_912_18
  simp only [← c56640, ← c56641, ← c56642] at e_912_18
  have hr := e_912_18
  linear_combination hr

theorem publicBatchWrapper86_f14506 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 912 79) = a (.wire 73 67) * a (.virt 14472) := by
  have c56643 := (publicBatchWrapper86_copies1770 a h).2.2.2.1
  have c56644 := (publicBatchWrapper86_copies1770 a h).2.2.2.2.1
  have c56645 := (publicBatchWrapper86_copies1770 a h).2.2.2.2.2.1
  have e_912_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row912 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_912_19
  simp only [← c56643, ← c56644, ← c56645] at e_912_19
  have hr := e_912_19
  linear_combination hr

theorem publicBatchWrapper86_f14507 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 913 3) = a (.wire 73 67) * a (.virt 14473) := by
  have c56646 := (publicBatchWrapper86_copies1770 a h).2.2.2.2.2.2.1
  have c56647 := (publicBatchWrapper86_copies1770 a h).2.2.2.2.2.2.2.1
  have c56648 := (publicBatchWrapper86_copies1770 a h).2.2.2.2.2.2.2.2.1
  have e_913_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row913 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_913_0
  simp only [← c56646, ← c56647, ← c56648] at e_913_0
  have hr := e_913_0
  linear_combination hr

theorem publicBatchWrapper86_f14508 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 913 7) = a (.wire 73 67) * a (.virt 14474) := by
  have c56649 := (publicBatchWrapper86_copies1770 a h).2.2.2.2.2.2.2.2.2.1
  have c56650 := (publicBatchWrapper86_copies1770 a h).2.2.2.2.2.2.2.2.2.2.1
  have c56651 := (publicBatchWrapper86_copies1770 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_913_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row913 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_913_1
  simp only [← c56649, ← c56650, ← c56651] at e_913_1
  have hr := e_913_1
  linear_combination hr

theorem publicBatchWrapper86_f14509 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 913 11) = a (.wire 73 67) * a (.virt 14475) := by
  have c56652 := (publicBatchWrapper86_copies1770 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56653 := (publicBatchWrapper86_copies1770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56654 := (publicBatchWrapper86_copies1770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_913_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row913 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_913_2
  simp only [← c56652, ← c56653, ← c56654] at e_913_2
  have hr := e_913_2
  linear_combination hr

theorem publicBatchWrapper86_f14510 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 913 15) = a (.wire 73 67) * a (.virt 14476) := by
  have c56655 := (publicBatchWrapper86_copies1770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56656 := (publicBatchWrapper86_copies1770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56657 := (publicBatchWrapper86_copies1770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_913_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row913 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_913_3
  simp only [← c56655, ← c56656, ← c56657] at e_913_3
  have hr := e_913_3
  linear_combination hr

theorem publicBatchWrapper86_f14511 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 913 19) = a (.wire 73 67) * a (.virt 14477) := by
  have c56658 := (publicBatchWrapper86_copies1770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56659 := (publicBatchWrapper86_copies1770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56660 := (publicBatchWrapper86_copies1770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_913_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row913 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_913_4
  simp only [← c56658, ← c56659, ← c56660] at e_913_4
  have hr := e_913_4
  linear_combination hr

theorem publicBatchWrapper86_f14512 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 913 23) = a (.wire 73 67) * a (.virt 14478) := by
  have c56661 := (publicBatchWrapper86_copies1770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56662 := (publicBatchWrapper86_copies1770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56663 := (publicBatchWrapper86_copies1770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_913_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row913 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_913_5
  simp only [← c56661, ← c56662, ← c56663] at e_913_5
  have hr := e_913_5
  linear_combination hr

theorem publicBatchWrapper86_f14513 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 913 27) = a (.wire 73 67) * a (.virt 14479) := by
  have c56664 := (publicBatchWrapper86_copies1770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56665 := (publicBatchWrapper86_copies1770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56666 := (publicBatchWrapper86_copies1770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_913_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row913 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_913_6
  simp only [← c56664, ← c56665, ← c56666] at e_913_6
  have hr := e_913_6
  linear_combination hr

theorem publicBatchWrapper86_f14514 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 913 31) = a (.wire 73 67) * a (.virt 14480) := by
  have c56667 := (publicBatchWrapper86_copies1770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56668 := (publicBatchWrapper86_copies1770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56669 := (publicBatchWrapper86_copies1770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_913_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row913 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_913_7
  simp only [← c56667, ← c56668, ← c56669] at e_913_7
  have hr := e_913_7
  linear_combination hr

theorem publicBatchWrapper86_f14515 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 913 35) = a (.wire 73 67) * a (.virt 14481) := by
  have c56670 := (publicBatchWrapper86_copies1770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56671 := (publicBatchWrapper86_copies1770 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c56672 := (publicBatchWrapper86_copies1771 a h).1
  have e_913_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row913 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_913_8
  simp only [← c56670, ← c56671, ← c56672] at e_913_8
  have hr := e_913_8
  linear_combination hr

theorem publicBatchWrapper86_f14516 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 913 39) = a (.wire 73 67) * a (.virt 14482) := by
  have c56673 := (publicBatchWrapper86_copies1771 a h).2.1
  have c56674 := (publicBatchWrapper86_copies1771 a h).2.2.1
  have c56675 := (publicBatchWrapper86_copies1771 a h).2.2.2.1
  have e_913_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row913 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_913_9
  simp only [← c56673, ← c56674, ← c56675] at e_913_9
  have hr := e_913_9
  linear_combination hr

theorem publicBatchWrapper86_f14517 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 913 43) = a (.wire 73 67) * a (.virt 14483) := by
  have c56676 := (publicBatchWrapper86_copies1771 a h).2.2.2.2.1
  have c56677 := (publicBatchWrapper86_copies1771 a h).2.2.2.2.2.1
  have c56678 := (publicBatchWrapper86_copies1771 a h).2.2.2.2.2.2.1
  have e_913_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row913 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_913_10
  simp only [← c56676, ← c56677, ← c56678] at e_913_10
  have hr := e_913_10
  linear_combination hr

theorem publicBatchWrapper86_f14518 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 913 47) = a (.wire 73 67) * a (.virt 14484) := by
  have c56679 := (publicBatchWrapper86_copies1771 a h).2.2.2.2.2.2.2.1
  have c56680 := (publicBatchWrapper86_copies1771 a h).2.2.2.2.2.2.2.2.1
  have c56681 := (publicBatchWrapper86_copies1771 a h).2.2.2.2.2.2.2.2.2.1
  have e_913_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row913 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_913_11
  simp only [← c56679, ← c56680, ← c56681] at e_913_11
  have hr := e_913_11
  linear_combination hr

theorem publicBatchWrapper86_f14519 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 913 51) = a (.wire 73 67) * a (.virt 14485) := by
  have c56682 := (publicBatchWrapper86_copies1771 a h).2.2.2.2.2.2.2.2.2.2.1
  have c56683 := (publicBatchWrapper86_copies1771 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c56684 := (publicBatchWrapper86_copies1771 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_913_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row913 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_913_12
  simp only [← c56682, ← c56683, ← c56684] at e_913_12
  have hr := e_913_12
  linear_combination hr

theorem publicBatchWrapper86_f14520 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 913 55) = a (.wire 73 67) * a (.virt 14486) := by
  have c56685 := (publicBatchWrapper86_copies1771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56686 := (publicBatchWrapper86_copies1771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56687 := (publicBatchWrapper86_copies1771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_913_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row913 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_913_13
  simp only [← c56685, ← c56686, ← c56687] at e_913_13
  have hr := e_913_13
  linear_combination hr

theorem publicBatchWrapper86_f14521 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 913 59) = a (.wire 73 67) * a (.virt 14487) := by
  have c56688 := (publicBatchWrapper86_copies1771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56689 := (publicBatchWrapper86_copies1771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56690 := (publicBatchWrapper86_copies1771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_913_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row913 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_913_14
  simp only [← c56688, ← c56689, ← c56690] at e_913_14
  have hr := e_913_14
  linear_combination hr

theorem publicBatchWrapper86_f14522 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 913 63) = a (.wire 73 67) * a (.virt 14488) := by
  have c56691 := (publicBatchWrapper86_copies1771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56692 := (publicBatchWrapper86_copies1771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56693 := (publicBatchWrapper86_copies1771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_913_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row913 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_913_15
  simp only [← c56691, ← c56692, ← c56693] at e_913_15
  have hr := e_913_15
  linear_combination hr

theorem publicBatchWrapper86_f14523 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 913 67) = a (.wire 73 67) * a (.virt 14489) := by
  have c56694 := (publicBatchWrapper86_copies1771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56695 := (publicBatchWrapper86_copies1771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56696 := (publicBatchWrapper86_copies1771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_913_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row913 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_913_16
  simp only [← c56694, ← c56695, ← c56696] at e_913_16
  have hr := e_913_16
  linear_combination hr

theorem publicBatchWrapper86_f14524 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 913 71) = a (.wire 73 67) * a (.virt 14490) := by
  have c56697 := (publicBatchWrapper86_copies1771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56698 := (publicBatchWrapper86_copies1771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56699 := (publicBatchWrapper86_copies1771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_913_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row913 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_913_17
  simp only [← c56697, ← c56698, ← c56699] at e_913_17
  have hr := e_913_17
  linear_combination hr

theorem publicBatchWrapper86_f14525 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 913 75) = a (.wire 73 67) * a (.virt 14491) := by
  have c56700 := (publicBatchWrapper86_copies1771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56701 := (publicBatchWrapper86_copies1771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56702 := (publicBatchWrapper86_copies1771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_913_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row913 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_913_18
  simp only [← c56700, ← c56701, ← c56702] at e_913_18
  have hr := e_913_18
  linear_combination hr

theorem publicBatchWrapper86_f14526 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 913 79) = a (.wire 73 67) * a (.virt 14492) := by
  have c56703 := (publicBatchWrapper86_copies1771 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c56704 := (publicBatchWrapper86_copies1772 a h).1
  have c56705 := (publicBatchWrapper86_copies1772 a h).2.1
  have e_913_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row913 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_913_19
  simp only [← c56703, ← c56704, ← c56705] at e_913_19
  have hr := e_913_19
  linear_combination hr

theorem publicBatchWrapper86_f14527 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 914 3) = a (.wire 73 67) * a (.virt 14493) := by
  have c56706 := (publicBatchWrapper86_copies1772 a h).2.2.1
  have c56707 := (publicBatchWrapper86_copies1772 a h).2.2.2.1
  have c56708 := (publicBatchWrapper86_copies1772 a h).2.2.2.2.1
  have e_914_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row914 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_914_0
  simp only [← c56706, ← c56707, ← c56708] at e_914_0
  have hr := e_914_0
  linear_combination hr

theorem publicBatchWrapper86_f14528 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 914 7) = a (.wire 73 67) * a (.virt 14494) := by
  have c56709 := (publicBatchWrapper86_copies1772 a h).2.2.2.2.2.1
  have c56710 := (publicBatchWrapper86_copies1772 a h).2.2.2.2.2.2.1
  have c56711 := (publicBatchWrapper86_copies1772 a h).2.2.2.2.2.2.2.1
  have e_914_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row914 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_914_1
  simp only [← c56709, ← c56710, ← c56711] at e_914_1
  have hr := e_914_1
  linear_combination hr

theorem publicBatchWrapper86_f14529 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 914 11) = a (.wire 73 67) * a (.virt 14495) := by
  have c56712 := (publicBatchWrapper86_copies1772 a h).2.2.2.2.2.2.2.2.1
  have c56713 := (publicBatchWrapper86_copies1772 a h).2.2.2.2.2.2.2.2.2.1
  have c56714 := (publicBatchWrapper86_copies1772 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_914_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row914 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_914_2
  simp only [← c56712, ← c56713, ← c56714] at e_914_2
  have hr := e_914_2
  linear_combination hr

theorem publicBatchWrapper86_f14530 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 914 15) = a (.wire 73 67) * a (.virt 14496) := by
  have c56715 := (publicBatchWrapper86_copies1772 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c56716 := (publicBatchWrapper86_copies1772 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56717 := (publicBatchWrapper86_copies1772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_914_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row914 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_914_3
  simp only [← c56715, ← c56716, ← c56717] at e_914_3
  have hr := e_914_3
  linear_combination hr

theorem publicBatchWrapper86_f14531 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 914 19) = a (.wire 73 67) * a (.virt 14497) := by
  have c56718 := (publicBatchWrapper86_copies1772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56719 := (publicBatchWrapper86_copies1772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56720 := (publicBatchWrapper86_copies1772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_914_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row914 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_914_4
  simp only [← c56718, ← c56719, ← c56720] at e_914_4
  have hr := e_914_4
  linear_combination hr

theorem publicBatchWrapper86_f14532 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 914 23) = a (.wire 73 67) * a (.virt 14498) := by
  have c56721 := (publicBatchWrapper86_copies1772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56722 := (publicBatchWrapper86_copies1772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56723 := (publicBatchWrapper86_copies1772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_914_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row914 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_914_5
  simp only [← c56721, ← c56722, ← c56723] at e_914_5
  have hr := e_914_5
  linear_combination hr

theorem publicBatchWrapper86_f14533 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 914 27) = a (.wire 73 67) * a (.virt 14499) := by
  have c56724 := (publicBatchWrapper86_copies1772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56725 := (publicBatchWrapper86_copies1772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56726 := (publicBatchWrapper86_copies1772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_914_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row914 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_914_6
  simp only [← c56724, ← c56725, ← c56726] at e_914_6
  have hr := e_914_6
  linear_combination hr

theorem publicBatchWrapper86_f14534 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 914 31) = a (.wire 73 67) * a (.virt 14500) := by
  have c56727 := (publicBatchWrapper86_copies1772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56728 := (publicBatchWrapper86_copies1772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56729 := (publicBatchWrapper86_copies1772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_914_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row914 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_914_7
  simp only [← c56727, ← c56728, ← c56729] at e_914_7
  have hr := e_914_7
  linear_combination hr

theorem publicBatchWrapper86_f14535 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 914 35) = a (.wire 73 67) * a (.virt 14501) := by
  have c56730 := (publicBatchWrapper86_copies1772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56731 := (publicBatchWrapper86_copies1772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56732 := (publicBatchWrapper86_copies1772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_914_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row914 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_914_8
  simp only [← c56730, ← c56731, ← c56732] at e_914_8
  have hr := e_914_8
  linear_combination hr

theorem publicBatchWrapper86_f14536 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 914 39) = a (.wire 73 67) * a (.virt 14502) := by
  have c56733 := (publicBatchWrapper86_copies1772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56734 := (publicBatchWrapper86_copies1772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56735 := (publicBatchWrapper86_copies1772 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_914_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row914 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_914_9
  simp only [← c56733, ← c56734, ← c56735] at e_914_9
  have hr := e_914_9
  linear_combination hr

theorem publicBatchWrapper86_f14537 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 914 43) = a (.wire 73 67) * a (.virt 14503) := by
  have c56736 := (publicBatchWrapper86_copies1773 a h).1
  have c56737 := (publicBatchWrapper86_copies1773 a h).2.1
  have c56738 := (publicBatchWrapper86_copies1773 a h).2.2.1
  have e_914_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row914 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_914_10
  simp only [← c56736, ← c56737, ← c56738] at e_914_10
  have hr := e_914_10
  linear_combination hr

theorem publicBatchWrapper86_f14538 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 914 47) = a (.wire 73 67) * a (.virt 14504) := by
  have c56739 := (publicBatchWrapper86_copies1773 a h).2.2.2.1
  have c56740 := (publicBatchWrapper86_copies1773 a h).2.2.2.2.1
  have c56741 := (publicBatchWrapper86_copies1773 a h).2.2.2.2.2.1
  have e_914_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row914 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_914_11
  simp only [← c56739, ← c56740, ← c56741] at e_914_11
  have hr := e_914_11
  linear_combination hr

theorem publicBatchWrapper86_f14539 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 914 51) = a (.wire 73 67) * a (.virt 14505) := by
  have c56742 := (publicBatchWrapper86_copies1773 a h).2.2.2.2.2.2.1
  have c56743 := (publicBatchWrapper86_copies1773 a h).2.2.2.2.2.2.2.1
  have c56744 := (publicBatchWrapper86_copies1773 a h).2.2.2.2.2.2.2.2.1
  have e_914_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row914 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_914_12
  simp only [← c56742, ← c56743, ← c56744] at e_914_12
  have hr := e_914_12
  linear_combination hr

theorem publicBatchWrapper86_f14540 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 914 55) = a (.wire 73 67) * a (.virt 14506) := by
  have c56745 := (publicBatchWrapper86_copies1773 a h).2.2.2.2.2.2.2.2.2.1
  have c56746 := (publicBatchWrapper86_copies1773 a h).2.2.2.2.2.2.2.2.2.2.1
  have c56747 := (publicBatchWrapper86_copies1773 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_914_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row914 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_914_13
  simp only [← c56745, ← c56746, ← c56747] at e_914_13
  have hr := e_914_13
  linear_combination hr

theorem publicBatchWrapper86_f14541 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 914 59) = a (.wire 73 67) * a (.virt 14507) := by
  have c56748 := (publicBatchWrapper86_copies1773 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56749 := (publicBatchWrapper86_copies1773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56750 := (publicBatchWrapper86_copies1773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_914_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row914 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_914_14
  simp only [← c56748, ← c56749, ← c56750] at e_914_14
  have hr := e_914_14
  linear_combination hr

theorem publicBatchWrapper86_f14542 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 914 63) = a (.wire 73 67) * a (.virt 14508) := by
  have c56751 := (publicBatchWrapper86_copies1773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56752 := (publicBatchWrapper86_copies1773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56753 := (publicBatchWrapper86_copies1773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_914_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row914 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_914_15
  simp only [← c56751, ← c56752, ← c56753] at e_914_15
  have hr := e_914_15
  linear_combination hr

theorem publicBatchWrapper86_f14543 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 914 67) = a (.wire 73 67) * a (.virt 14509) := by
  have c56754 := (publicBatchWrapper86_copies1773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56755 := (publicBatchWrapper86_copies1773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56756 := (publicBatchWrapper86_copies1773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_914_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row914 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_914_16
  simp only [← c56754, ← c56755, ← c56756] at e_914_16
  have hr := e_914_16
  linear_combination hr

theorem publicBatchWrapper86_f14544 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 914 71) = a (.wire 73 67) * a (.virt 14510) := by
  have c56757 := (publicBatchWrapper86_copies1773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56758 := (publicBatchWrapper86_copies1773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56759 := (publicBatchWrapper86_copies1773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_914_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row914 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_914_17
  simp only [← c56757, ← c56758, ← c56759] at e_914_17
  have hr := e_914_17
  linear_combination hr

theorem publicBatchWrapper86_f14545 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 914 75) = a (.wire 73 67) * a (.virt 14511) := by
  have c56760 := (publicBatchWrapper86_copies1773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56761 := (publicBatchWrapper86_copies1773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56762 := (publicBatchWrapper86_copies1773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_914_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row914 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_914_18
  simp only [← c56760, ← c56761, ← c56762] at e_914_18
  have hr := e_914_18
  linear_combination hr

theorem publicBatchWrapper86_f14546 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 914 79) = a (.wire 73 67) * a (.virt 14512) := by
  have c56763 := (publicBatchWrapper86_copies1773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56764 := (publicBatchWrapper86_copies1773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56765 := (publicBatchWrapper86_copies1773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_914_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row914 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_914_19
  simp only [← c56763, ← c56764, ← c56765] at e_914_19
  have hr := e_914_19
  linear_combination hr

theorem publicBatchWrapper86_f14547 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 915 3) = a (.wire 73 67) * a (.virt 14513) := by
  have c56766 := (publicBatchWrapper86_copies1773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56767 := (publicBatchWrapper86_copies1773 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c56768 := (publicBatchWrapper86_copies1774 a h).1
  have e_915_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row915 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_915_0
  simp only [← c56766, ← c56767, ← c56768] at e_915_0
  have hr := e_915_0
  linear_combination hr

theorem publicBatchWrapper86_f14548 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 915 7) = a (.wire 73 67) * a (.virt 14514) := by
  have c56769 := (publicBatchWrapper86_copies1774 a h).2.1
  have c56770 := (publicBatchWrapper86_copies1774 a h).2.2.1
  have c56771 := (publicBatchWrapper86_copies1774 a h).2.2.2.1
  have e_915_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row915 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_915_1
  simp only [← c56769, ← c56770, ← c56771] at e_915_1
  have hr := e_915_1
  linear_combination hr

theorem publicBatchWrapper86_f14549 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 915 11) = a (.wire 73 67) * a (.virt 14515) := by
  have c56772 := (publicBatchWrapper86_copies1774 a h).2.2.2.2.1
  have c56773 := (publicBatchWrapper86_copies1774 a h).2.2.2.2.2.1
  have c56774 := (publicBatchWrapper86_copies1774 a h).2.2.2.2.2.2.1
  have e_915_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row915 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_915_2
  simp only [← c56772, ← c56773, ← c56774] at e_915_2
  have hr := e_915_2
  linear_combination hr

theorem publicBatchWrapper86_f14550 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 915 15) = a (.wire 73 67) * a (.virt 14516) := by
  have c56775 := (publicBatchWrapper86_copies1774 a h).2.2.2.2.2.2.2.1
  have c56776 := (publicBatchWrapper86_copies1774 a h).2.2.2.2.2.2.2.2.1
  have c56777 := (publicBatchWrapper86_copies1774 a h).2.2.2.2.2.2.2.2.2.1
  have e_915_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row915 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_915_3
  simp only [← c56775, ← c56776, ← c56777] at e_915_3
  have hr := e_915_3
  linear_combination hr

theorem publicBatchWrapper86_f14551 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 915 19) = a (.wire 73 67) * a (.virt 14517) := by
  have c56778 := (publicBatchWrapper86_copies1774 a h).2.2.2.2.2.2.2.2.2.2.1
  have c56779 := (publicBatchWrapper86_copies1774 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c56780 := (publicBatchWrapper86_copies1774 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_915_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row915 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_915_4
  simp only [← c56778, ← c56779, ← c56780] at e_915_4
  have hr := e_915_4
  linear_combination hr

theorem publicBatchWrapper86_f14552 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 915 23) = a (.wire 73 67) * a (.virt 14518) := by
  have c56781 := (publicBatchWrapper86_copies1774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56782 := (publicBatchWrapper86_copies1774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56783 := (publicBatchWrapper86_copies1774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_915_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row915 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_915_5
  simp only [← c56781, ← c56782, ← c56783] at e_915_5
  have hr := e_915_5
  linear_combination hr

theorem publicBatchWrapper86_f14553 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 915 27) = a (.wire 73 67) * a (.virt 14519) := by
  have c56784 := (publicBatchWrapper86_copies1774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56785 := (publicBatchWrapper86_copies1774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56786 := (publicBatchWrapper86_copies1774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_915_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row915 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_915_6
  simp only [← c56784, ← c56785, ← c56786] at e_915_6
  have hr := e_915_6
  linear_combination hr

theorem publicBatchWrapper86_f14554 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 915 31) = a (.wire 73 67) * a (.virt 14520) := by
  have c56787 := (publicBatchWrapper86_copies1774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56788 := (publicBatchWrapper86_copies1774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56789 := (publicBatchWrapper86_copies1774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_915_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row915 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_915_7
  simp only [← c56787, ← c56788, ← c56789] at e_915_7
  have hr := e_915_7
  linear_combination hr

theorem publicBatchWrapper86_f14555 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 915 35) = a (.wire 73 67) * a (.virt 14521) := by
  have c56790 := (publicBatchWrapper86_copies1774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56791 := (publicBatchWrapper86_copies1774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56792 := (publicBatchWrapper86_copies1774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_915_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row915 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_915_8
  simp only [← c56790, ← c56791, ← c56792] at e_915_8
  have hr := e_915_8
  linear_combination hr

theorem publicBatchWrapper86_f14556 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 915 39) = a (.wire 73 67) * a (.virt 14522) := by
  have c56793 := (publicBatchWrapper86_copies1774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56794 := (publicBatchWrapper86_copies1774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56795 := (publicBatchWrapper86_copies1774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_915_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row915 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_915_9
  simp only [← c56793, ← c56794, ← c56795] at e_915_9
  have hr := e_915_9
  linear_combination hr

theorem publicBatchWrapper86_f14557 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 915 43) = a (.wire 73 67) * a (.virt 14523) := by
  have c56796 := (publicBatchWrapper86_copies1774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56797 := (publicBatchWrapper86_copies1774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56798 := (publicBatchWrapper86_copies1774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_915_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row915 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_915_10
  simp only [← c56796, ← c56797, ← c56798] at e_915_10
  have hr := e_915_10
  linear_combination hr

theorem publicBatchWrapper86_f14558 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 915 47) = a (.wire 73 67) * a (.virt 14524) := by
  have c56799 := (publicBatchWrapper86_copies1774 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c56800 := (publicBatchWrapper86_copies1775 a h).1
  have c56801 := (publicBatchWrapper86_copies1775 a h).2.1
  have e_915_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row915 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_915_11
  simp only [← c56799, ← c56800, ← c56801] at e_915_11
  have hr := e_915_11
  linear_combination hr

theorem publicBatchWrapper86_f14559 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 915 51) = a (.wire 73 67) * a (.virt 14525) := by
  have c56802 := (publicBatchWrapper86_copies1775 a h).2.2.1
  have c56803 := (publicBatchWrapper86_copies1775 a h).2.2.2.1
  have c56804 := (publicBatchWrapper86_copies1775 a h).2.2.2.2.1
  have e_915_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row915 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_915_12
  simp only [← c56802, ← c56803, ← c56804] at e_915_12
  have hr := e_915_12
  linear_combination hr

theorem publicBatchWrapper86_f14560 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 915 55) = a (.wire 73 67) * a (.virt 14526) := by
  have c56805 := (publicBatchWrapper86_copies1775 a h).2.2.2.2.2.1
  have c56806 := (publicBatchWrapper86_copies1775 a h).2.2.2.2.2.2.1
  have c56807 := (publicBatchWrapper86_copies1775 a h).2.2.2.2.2.2.2.1
  have e_915_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row915 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_915_13
  simp only [← c56805, ← c56806, ← c56807] at e_915_13
  have hr := e_915_13
  linear_combination hr

theorem publicBatchWrapper86_f14561 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 915 59) = a (.wire 73 67) * a (.virt 14527) := by
  have c56808 := (publicBatchWrapper86_copies1775 a h).2.2.2.2.2.2.2.2.1
  have c56809 := (publicBatchWrapper86_copies1775 a h).2.2.2.2.2.2.2.2.2.1
  have c56810 := (publicBatchWrapper86_copies1775 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_915_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row915 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_915_14
  simp only [← c56808, ← c56809, ← c56810] at e_915_14
  have hr := e_915_14
  linear_combination hr

theorem publicBatchWrapper86_f14562 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 915 63) = a (.wire 73 67) * a (.virt 14528) := by
  have c56811 := (publicBatchWrapper86_copies1775 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c56812 := (publicBatchWrapper86_copies1775 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56813 := (publicBatchWrapper86_copies1775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_915_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row915 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_915_15
  simp only [← c56811, ← c56812, ← c56813] at e_915_15
  have hr := e_915_15
  linear_combination hr

theorem publicBatchWrapper86_f14563 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 915 67) = a (.wire 73 67) * a (.virt 14529) := by
  have c56814 := (publicBatchWrapper86_copies1775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56815 := (publicBatchWrapper86_copies1775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56816 := (publicBatchWrapper86_copies1775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_915_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row915 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_915_16
  simp only [← c56814, ← c56815, ← c56816] at e_915_16
  have hr := e_915_16
  linear_combination hr

theorem publicBatchWrapper86_f14564 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 915 71) = a (.wire 73 67) * a (.virt 14530) := by
  have c56817 := (publicBatchWrapper86_copies1775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56818 := (publicBatchWrapper86_copies1775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56819 := (publicBatchWrapper86_copies1775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_915_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row915 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_915_17
  simp only [← c56817, ← c56818, ← c56819] at e_915_17
  have hr := e_915_17
  linear_combination hr

theorem publicBatchWrapper86_f14565 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 915 75) = a (.wire 73 67) * a (.virt 14531) := by
  have c56820 := (publicBatchWrapper86_copies1775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56821 := (publicBatchWrapper86_copies1775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56822 := (publicBatchWrapper86_copies1775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_915_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row915 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_915_18
  simp only [← c56820, ← c56821, ← c56822] at e_915_18
  have hr := e_915_18
  linear_combination hr

theorem publicBatchWrapper86_f14566 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 915 79) = a (.wire 73 67) * a (.virt 14532) := by
  have c56823 := (publicBatchWrapper86_copies1775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56824 := (publicBatchWrapper86_copies1775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56825 := (publicBatchWrapper86_copies1775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_915_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row915 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_915_19
  simp only [← c56823, ← c56824, ← c56825] at e_915_19
  have hr := e_915_19
  linear_combination hr

theorem publicBatchWrapper86_f14567 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 916 3) = a (.wire 73 67) * a (.virt 14533) := by
  have c56826 := (publicBatchWrapper86_copies1775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56827 := (publicBatchWrapper86_copies1775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56828 := (publicBatchWrapper86_copies1775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_916_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row916 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_916_0
  simp only [← c56826, ← c56827, ← c56828] at e_916_0
  have hr := e_916_0
  linear_combination hr

theorem publicBatchWrapper86_f14568 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 916 7) = a (.wire 73 67) * a (.virt 14534) := by
  have c56829 := (publicBatchWrapper86_copies1775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56830 := (publicBatchWrapper86_copies1775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56831 := (publicBatchWrapper86_copies1775 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_916_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row916 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_916_1
  simp only [← c56829, ← c56830, ← c56831] at e_916_1
  have hr := e_916_1
  linear_combination hr

theorem publicBatchWrapper86_f14569 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 916 11) = a (.wire 73 67) * a (.virt 14535) := by
  have c56832 := (publicBatchWrapper86_copies1776 a h).1
  have c56833 := (publicBatchWrapper86_copies1776 a h).2.1
  have c56834 := (publicBatchWrapper86_copies1776 a h).2.2.1
  have e_916_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row916 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_916_2
  simp only [← c56832, ← c56833, ← c56834] at e_916_2
  have hr := e_916_2
  linear_combination hr

theorem publicBatchWrapper86_f14570 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 916 15) = a (.wire 73 67) * a (.virt 14536) := by
  have c56835 := (publicBatchWrapper86_copies1776 a h).2.2.2.1
  have c56836 := (publicBatchWrapper86_copies1776 a h).2.2.2.2.1
  have c56837 := (publicBatchWrapper86_copies1776 a h).2.2.2.2.2.1
  have e_916_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row916 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_916_3
  simp only [← c56835, ← c56836, ← c56837] at e_916_3
  have hr := e_916_3
  linear_combination hr

theorem publicBatchWrapper86_f14571 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 916 19) = a (.wire 73 67) * a (.virt 14537) := by
  have c56838 := (publicBatchWrapper86_copies1776 a h).2.2.2.2.2.2.1
  have c56839 := (publicBatchWrapper86_copies1776 a h).2.2.2.2.2.2.2.1
  have c56840 := (publicBatchWrapper86_copies1776 a h).2.2.2.2.2.2.2.2.1
  have e_916_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row916 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_916_4
  simp only [← c56838, ← c56839, ← c56840] at e_916_4
  have hr := e_916_4
  linear_combination hr

theorem publicBatchWrapper86_f14572 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 916 23) = a (.wire 73 67) * a (.virt 14538) := by
  have c56841 := (publicBatchWrapper86_copies1776 a h).2.2.2.2.2.2.2.2.2.1
  have c56842 := (publicBatchWrapper86_copies1776 a h).2.2.2.2.2.2.2.2.2.2.1
  have c56843 := (publicBatchWrapper86_copies1776 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_916_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row916 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_916_5
  simp only [← c56841, ← c56842, ← c56843] at e_916_5
  have hr := e_916_5
  linear_combination hr

theorem publicBatchWrapper86_f14573 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 916 27) = a (.wire 73 67) * a (.virt 14539) := by
  have c56844 := (publicBatchWrapper86_copies1776 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56845 := (publicBatchWrapper86_copies1776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56846 := (publicBatchWrapper86_copies1776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_916_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row916 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_916_6
  simp only [← c56844, ← c56845, ← c56846] at e_916_6
  have hr := e_916_6
  linear_combination hr

theorem publicBatchWrapper86_f14574 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 916 31) = a (.wire 73 67) * a (.virt 14540) := by
  have c56847 := (publicBatchWrapper86_copies1776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56848 := (publicBatchWrapper86_copies1776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56849 := (publicBatchWrapper86_copies1776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_916_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row916 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_916_7
  simp only [← c56847, ← c56848, ← c56849] at e_916_7
  have hr := e_916_7
  linear_combination hr

theorem publicBatchWrapper86_f14575 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 916 35) = a (.wire 73 67) * a (.virt 14541) := by
  have c56850 := (publicBatchWrapper86_copies1776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56851 := (publicBatchWrapper86_copies1776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56852 := (publicBatchWrapper86_copies1776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_916_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row916 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_916_8
  simp only [← c56850, ← c56851, ← c56852] at e_916_8
  have hr := e_916_8
  linear_combination hr

theorem publicBatchWrapper86_f14576 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 916 39) = a (.wire 73 67) * a (.virt 14542) := by
  have c56853 := (publicBatchWrapper86_copies1776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56854 := (publicBatchWrapper86_copies1776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56855 := (publicBatchWrapper86_copies1776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_916_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row916 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_916_9
  simp only [← c56853, ← c56854, ← c56855] at e_916_9
  have hr := e_916_9
  linear_combination hr

theorem publicBatchWrapper86_f14577 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 916 43) = a (.wire 73 67) * a (.virt 14543) := by
  have c56856 := (publicBatchWrapper86_copies1776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56857 := (publicBatchWrapper86_copies1776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56858 := (publicBatchWrapper86_copies1776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_916_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row916 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_916_10
  simp only [← c56856, ← c56857, ← c56858] at e_916_10
  have hr := e_916_10
  linear_combination hr

theorem publicBatchWrapper86_f14578 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 916 47) = a (.wire 73 67) * a (.virt 14544) := by
  have c56859 := (publicBatchWrapper86_copies1776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56860 := (publicBatchWrapper86_copies1776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56861 := (publicBatchWrapper86_copies1776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_916_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row916 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_916_11
  simp only [← c56859, ← c56860, ← c56861] at e_916_11
  have hr := e_916_11
  linear_combination hr

theorem publicBatchWrapper86_f14579 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 916 51) = a (.wire 73 67) * a (.virt 14545) := by
  have c56862 := (publicBatchWrapper86_copies1776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56863 := (publicBatchWrapper86_copies1776 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c56864 := (publicBatchWrapper86_copies1777 a h).1
  have e_916_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row916 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_916_12
  simp only [← c56862, ← c56863, ← c56864] at e_916_12
  have hr := e_916_12
  linear_combination hr

theorem publicBatchWrapper86_f14580 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 916 55) = a (.wire 73 67) * a (.virt 14546) := by
  have c56865 := (publicBatchWrapper86_copies1777 a h).2.1
  have c56866 := (publicBatchWrapper86_copies1777 a h).2.2.1
  have c56867 := (publicBatchWrapper86_copies1777 a h).2.2.2.1
  have e_916_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row916 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_916_13
  simp only [← c56865, ← c56866, ← c56867] at e_916_13
  have hr := e_916_13
  linear_combination hr

theorem publicBatchWrapper86_f14581 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 916 59) = a (.wire 73 67) * a (.virt 14547) := by
  have c56868 := (publicBatchWrapper86_copies1777 a h).2.2.2.2.1
  have c56869 := (publicBatchWrapper86_copies1777 a h).2.2.2.2.2.1
  have c56870 := (publicBatchWrapper86_copies1777 a h).2.2.2.2.2.2.1
  have e_916_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row916 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_916_14
  simp only [← c56868, ← c56869, ← c56870] at e_916_14
  have hr := e_916_14
  linear_combination hr

theorem publicBatchWrapper86_f14582 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 916 63) = a (.wire 73 67) * a (.virt 14548) := by
  have c56871 := (publicBatchWrapper86_copies1777 a h).2.2.2.2.2.2.2.1
  have c56872 := (publicBatchWrapper86_copies1777 a h).2.2.2.2.2.2.2.2.1
  have c56873 := (publicBatchWrapper86_copies1777 a h).2.2.2.2.2.2.2.2.2.1
  have e_916_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row916 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_916_15
  simp only [← c56871, ← c56872, ← c56873] at e_916_15
  have hr := e_916_15
  linear_combination hr

theorem publicBatchWrapper86_f14583 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 916 67) = a (.wire 73 67) * a (.virt 14549) := by
  have c56874 := (publicBatchWrapper86_copies1777 a h).2.2.2.2.2.2.2.2.2.2.1
  have c56875 := (publicBatchWrapper86_copies1777 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c56876 := (publicBatchWrapper86_copies1777 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_916_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row916 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_916_16
  simp only [← c56874, ← c56875, ← c56876] at e_916_16
  have hr := e_916_16
  linear_combination hr

theorem publicBatchWrapper86_f14584 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 916 71) = a (.wire 73 67) * a (.virt 14550) := by
  have c56877 := (publicBatchWrapper86_copies1777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56878 := (publicBatchWrapper86_copies1777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56879 := (publicBatchWrapper86_copies1777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_916_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row916 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_916_17
  simp only [← c56877, ← c56878, ← c56879] at e_916_17
  have hr := e_916_17
  linear_combination hr

theorem publicBatchWrapper86_f14585 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 916 75) = a (.wire 73 67) * a (.virt 14551) := by
  have c56880 := (publicBatchWrapper86_copies1777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56881 := (publicBatchWrapper86_copies1777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56882 := (publicBatchWrapper86_copies1777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_916_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row916 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_916_18
  simp only [← c56880, ← c56881, ← c56882] at e_916_18
  have hr := e_916_18
  linear_combination hr

theorem publicBatchWrapper86_f14586 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 916 79) = a (.wire 73 67) * a (.virt 14552) := by
  have c56883 := (publicBatchWrapper86_copies1777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56884 := (publicBatchWrapper86_copies1777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56885 := (publicBatchWrapper86_copies1777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_916_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row916 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_916_19
  simp only [← c56883, ← c56884, ← c56885] at e_916_19
  have hr := e_916_19
  linear_combination hr

theorem publicBatchWrapper86_f14587 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 917 3) = a (.wire 73 67) * a (.virt 14553) := by
  have c56886 := (publicBatchWrapper86_copies1777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56887 := (publicBatchWrapper86_copies1777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56888 := (publicBatchWrapper86_copies1777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_917_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row917 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_917_0
  simp only [← c56886, ← c56887, ← c56888] at e_917_0
  have hr := e_917_0
  linear_combination hr

theorem publicBatchWrapper86_f14588 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 917 7) = a (.wire 73 67) * a (.virt 14554) := by
  have c56889 := (publicBatchWrapper86_copies1777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56890 := (publicBatchWrapper86_copies1777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56891 := (publicBatchWrapper86_copies1777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_917_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row917 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_917_1
  simp only [← c56889, ← c56890, ← c56891] at e_917_1
  have hr := e_917_1
  linear_combination hr

theorem publicBatchWrapper86_f14589 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 917 11) = a (.wire 73 67) * a (.virt 14555) := by
  have c56892 := (publicBatchWrapper86_copies1777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56893 := (publicBatchWrapper86_copies1777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56894 := (publicBatchWrapper86_copies1777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_917_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row917 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_917_2
  simp only [← c56892, ← c56893, ← c56894] at e_917_2
  have hr := e_917_2
  linear_combination hr

theorem publicBatchWrapper86_f14590 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 917 15) = a (.wire 73 67) * a (.virt 14556) := by
  have c56895 := (publicBatchWrapper86_copies1777 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c56896 := (publicBatchWrapper86_copies1778 a h).1
  have c56897 := (publicBatchWrapper86_copies1778 a h).2.1
  have e_917_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row917 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_917_3
  simp only [← c56895, ← c56896, ← c56897] at e_917_3
  have hr := e_917_3
  linear_combination hr

theorem publicBatchWrapper86_f14591 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 917 19) = a (.wire 73 67) * a (.virt 14557) := by
  have c56898 := (publicBatchWrapper86_copies1778 a h).2.2.1
  have c56899 := (publicBatchWrapper86_copies1778 a h).2.2.2.1
  have c56900 := (publicBatchWrapper86_copies1778 a h).2.2.2.2.1
  have e_917_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row917 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_917_4
  simp only [← c56898, ← c56899, ← c56900] at e_917_4
  have hr := e_917_4
  linear_combination hr

theorem publicBatchWrapper86_f14592 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 917 23) = a (.wire 73 67) * a (.virt 14558) := by
  have c56901 := (publicBatchWrapper86_copies1778 a h).2.2.2.2.2.1
  have c56902 := (publicBatchWrapper86_copies1778 a h).2.2.2.2.2.2.1
  have c56903 := (publicBatchWrapper86_copies1778 a h).2.2.2.2.2.2.2.1
  have e_917_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row917 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_917_5
  simp only [← c56901, ← c56902, ← c56903] at e_917_5
  have hr := e_917_5
  linear_combination hr

theorem publicBatchWrapper86_f14593 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 917 27) = a (.wire 73 67) * a (.virt 14559) := by
  have c56904 := (publicBatchWrapper86_copies1778 a h).2.2.2.2.2.2.2.2.1
  have c56905 := (publicBatchWrapper86_copies1778 a h).2.2.2.2.2.2.2.2.2.1
  have c56906 := (publicBatchWrapper86_copies1778 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_917_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row917 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_917_6
  simp only [← c56904, ← c56905, ← c56906] at e_917_6
  have hr := e_917_6
  linear_combination hr

theorem publicBatchWrapper86_f14594 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 917 31) = a (.wire 73 67) * a (.virt 14560) := by
  have c56907 := (publicBatchWrapper86_copies1778 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c56908 := (publicBatchWrapper86_copies1778 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56909 := (publicBatchWrapper86_copies1778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_917_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row917 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_917_7
  simp only [← c56907, ← c56908, ← c56909] at e_917_7
  have hr := e_917_7
  linear_combination hr

theorem publicBatchWrapper86_f14595 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 917 35) = a (.wire 73 67) * a (.virt 14561) := by
  have c56910 := (publicBatchWrapper86_copies1778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56911 := (publicBatchWrapper86_copies1778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56912 := (publicBatchWrapper86_copies1778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_917_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row917 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_917_8
  simp only [← c56910, ← c56911, ← c56912] at e_917_8
  have hr := e_917_8
  linear_combination hr

theorem publicBatchWrapper86_f14596 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 917 39) = a (.wire 73 67) * a (.virt 14562) := by
  have c56913 := (publicBatchWrapper86_copies1778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56914 := (publicBatchWrapper86_copies1778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56915 := (publicBatchWrapper86_copies1778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_917_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row917 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_917_9
  simp only [← c56913, ← c56914, ← c56915] at e_917_9
  have hr := e_917_9
  linear_combination hr

theorem publicBatchWrapper86_f14597 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 917 43) = a (.wire 73 67) * a (.virt 14563) := by
  have c56916 := (publicBatchWrapper86_copies1778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56917 := (publicBatchWrapper86_copies1778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56918 := (publicBatchWrapper86_copies1778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_917_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row917 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_917_10
  simp only [← c56916, ← c56917, ← c56918] at e_917_10
  have hr := e_917_10
  linear_combination hr

theorem publicBatchWrapper86_f14598 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 917 47) = a (.wire 73 67) * a (.virt 14564) := by
  have c56919 := (publicBatchWrapper86_copies1778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56920 := (publicBatchWrapper86_copies1778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56921 := (publicBatchWrapper86_copies1778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_917_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row917 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_917_11
  simp only [← c56919, ← c56920, ← c56921] at e_917_11
  have hr := e_917_11
  linear_combination hr

theorem publicBatchWrapper86_f14599 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 917 51) = a (.wire 73 67) * a (.virt 14565) := by
  have c56922 := (publicBatchWrapper86_copies1778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56923 := (publicBatchWrapper86_copies1778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56924 := (publicBatchWrapper86_copies1778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_917_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row917 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_917_12
  simp only [← c56922, ← c56923, ← c56924] at e_917_12
  have hr := e_917_12
  linear_combination hr

theorem publicBatchWrapper86_f14600 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 917 55) = a (.wire 73 67) * a (.virt 14566) := by
  have c56925 := (publicBatchWrapper86_copies1778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56926 := (publicBatchWrapper86_copies1778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56927 := (publicBatchWrapper86_copies1778 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_917_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row917 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_917_13
  simp only [← c56925, ← c56926, ← c56927] at e_917_13
  have hr := e_917_13
  linear_combination hr

theorem publicBatchWrapper86_f14601 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 917 59) = a (.wire 73 67) * a (.virt 14567) := by
  have c56928 := (publicBatchWrapper86_copies1779 a h).1
  have c56929 := (publicBatchWrapper86_copies1779 a h).2.1
  have c56930 := (publicBatchWrapper86_copies1779 a h).2.2.1
  have e_917_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row917 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_917_14
  simp only [← c56928, ← c56929, ← c56930] at e_917_14
  have hr := e_917_14
  linear_combination hr

theorem publicBatchWrapper86_f14602 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 917 63) = a (.wire 73 67) * a (.virt 14568) := by
  have c56931 := (publicBatchWrapper86_copies1779 a h).2.2.2.1
  have c56932 := (publicBatchWrapper86_copies1779 a h).2.2.2.2.1
  have c56933 := (publicBatchWrapper86_copies1779 a h).2.2.2.2.2.1
  have e_917_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row917 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_917_15
  simp only [← c56931, ← c56932, ← c56933] at e_917_15
  have hr := e_917_15
  linear_combination hr

theorem publicBatchWrapper86_f14603 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 917 67) = a (.wire 73 67) * a (.virt 14569) := by
  have c56934 := (publicBatchWrapper86_copies1779 a h).2.2.2.2.2.2.1
  have c56935 := (publicBatchWrapper86_copies1779 a h).2.2.2.2.2.2.2.1
  have c56936 := (publicBatchWrapper86_copies1779 a h).2.2.2.2.2.2.2.2.1
  have e_917_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row917 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_917_16
  simp only [← c56934, ← c56935, ← c56936] at e_917_16
  have hr := e_917_16
  linear_combination hr

theorem publicBatchWrapper86_f14604 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 917 71) = a (.wire 76 23) * a (.virt 14610) := by
  have c56937 := (publicBatchWrapper86_copies1779 a h).2.2.2.2.2.2.2.2.2.1
  have c56938 := (publicBatchWrapper86_copies1779 a h).2.2.2.2.2.2.2.2.2.2.1
  have c56939 := (publicBatchWrapper86_copies1779 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_917_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row917 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_917_17
  simp only [← c56937, ← c56938, ← c56939] at e_917_17
  have hr := e_917_17
  linear_combination hr

theorem publicBatchWrapper86_f14605 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 917 75) = a (.wire 76 23) * a (.virt 14611) := by
  have c56940 := (publicBatchWrapper86_copies1779 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56941 := (publicBatchWrapper86_copies1779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56942 := (publicBatchWrapper86_copies1779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_917_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row917 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_917_18
  simp only [← c56940, ← c56941, ← c56942] at e_917_18
  have hr := e_917_18
  linear_combination hr

theorem publicBatchWrapper86_f14606 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 917 79) = a (.wire 76 23) * a (.virt 14612) := by
  have c56943 := (publicBatchWrapper86_copies1779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56944 := (publicBatchWrapper86_copies1779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56945 := (publicBatchWrapper86_copies1779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_917_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row917 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_917_19
  simp only [← c56943, ← c56944, ← c56945] at e_917_19
  have hr := e_917_19
  linear_combination hr

theorem publicBatchWrapper86_f14607 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 918 3) = a (.wire 76 23) * a (.virt 14613) := by
  have c56946 := (publicBatchWrapper86_copies1779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56947 := (publicBatchWrapper86_copies1779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56948 := (publicBatchWrapper86_copies1779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_918_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row918 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_918_0
  simp only [← c56946, ← c56947, ← c56948] at e_918_0
  have hr := e_918_0
  linear_combination hr

theorem publicBatchWrapper86_f14608 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 918 7) = a (.wire 76 23) * a (.virt 14614) := by
  have c56949 := (publicBatchWrapper86_copies1779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56950 := (publicBatchWrapper86_copies1779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56951 := (publicBatchWrapper86_copies1779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_918_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row918 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_918_1
  simp only [← c56949, ← c56950, ← c56951] at e_918_1
  have hr := e_918_1
  linear_combination hr

theorem publicBatchWrapper86_f14609 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 918 11) = a (.wire 76 23) * a (.virt 14615) := by
  have c56952 := (publicBatchWrapper86_copies1779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56953 := (publicBatchWrapper86_copies1779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56954 := (publicBatchWrapper86_copies1779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_918_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row918 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_918_2
  simp only [← c56952, ← c56953, ← c56954] at e_918_2
  have hr := e_918_2
  linear_combination hr

theorem publicBatchWrapper86_f14610 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 918 15) = a (.wire 76 23) * a (.virt 14616) := by
  have c56955 := (publicBatchWrapper86_copies1779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56956 := (publicBatchWrapper86_copies1779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56957 := (publicBatchWrapper86_copies1779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_918_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row918 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_918_3
  simp only [← c56955, ← c56956, ← c56957] at e_918_3
  have hr := e_918_3
  linear_combination hr

theorem publicBatchWrapper86_f14611 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 918 19) = a (.wire 76 23) * a (.virt 14617) := by
  have c56958 := (publicBatchWrapper86_copies1779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56959 := (publicBatchWrapper86_copies1779 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c56960 := (publicBatchWrapper86_copies1780 a h).1
  have e_918_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row918 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_918_4
  simp only [← c56958, ← c56959, ← c56960] at e_918_4
  have hr := e_918_4
  linear_combination hr

theorem publicBatchWrapper86_f14612 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 918 23) = a (.wire 76 23) * a (.virt 14618) := by
  have c56961 := (publicBatchWrapper86_copies1780 a h).2.1
  have c56962 := (publicBatchWrapper86_copies1780 a h).2.2.1
  have c56963 := (publicBatchWrapper86_copies1780 a h).2.2.2.1
  have e_918_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row918 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_918_5
  simp only [← c56961, ← c56962, ← c56963] at e_918_5
  have hr := e_918_5
  linear_combination hr

theorem publicBatchWrapper86_f14613 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 918 27) = a (.wire 76 23) * a (.virt 14619) := by
  have c56964 := (publicBatchWrapper86_copies1780 a h).2.2.2.2.1
  have c56965 := (publicBatchWrapper86_copies1780 a h).2.2.2.2.2.1
  have c56966 := (publicBatchWrapper86_copies1780 a h).2.2.2.2.2.2.1
  have e_918_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row918 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_918_6
  simp only [← c56964, ← c56965, ← c56966] at e_918_6
  have hr := e_918_6
  linear_combination hr

theorem publicBatchWrapper86_f14614 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 918 31) = a (.wire 76 23) * a (.virt 14620) := by
  have c56967 := (publicBatchWrapper86_copies1780 a h).2.2.2.2.2.2.2.1
  have c56968 := (publicBatchWrapper86_copies1780 a h).2.2.2.2.2.2.2.2.1
  have c56969 := (publicBatchWrapper86_copies1780 a h).2.2.2.2.2.2.2.2.2.1
  have e_918_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row918 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_918_7
  simp only [← c56967, ← c56968, ← c56969] at e_918_7
  have hr := e_918_7
  linear_combination hr

theorem publicBatchWrapper86_f14615 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 918 35) = a (.wire 76 23) * a (.virt 14621) := by
  have c56970 := (publicBatchWrapper86_copies1780 a h).2.2.2.2.2.2.2.2.2.2.1
  have c56971 := (publicBatchWrapper86_copies1780 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c56972 := (publicBatchWrapper86_copies1780 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_918_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row918 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_918_8
  simp only [← c56970, ← c56971, ← c56972] at e_918_8
  have hr := e_918_8
  linear_combination hr

theorem publicBatchWrapper86_f14616 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 918 39) = a (.wire 76 23) * a (.virt 14622) := by
  have c56973 := (publicBatchWrapper86_copies1780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56974 := (publicBatchWrapper86_copies1780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56975 := (publicBatchWrapper86_copies1780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_918_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row918 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_918_9
  simp only [← c56973, ← c56974, ← c56975] at e_918_9
  have hr := e_918_9
  linear_combination hr

theorem publicBatchWrapper86_f14617 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 918 43) = a (.wire 76 23) * a (.virt 14623) := by
  have c56976 := (publicBatchWrapper86_copies1780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56977 := (publicBatchWrapper86_copies1780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56978 := (publicBatchWrapper86_copies1780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_918_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row918 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_918_10
  simp only [← c56976, ← c56977, ← c56978] at e_918_10
  have hr := e_918_10
  linear_combination hr

theorem publicBatchWrapper86_f14618 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 918 47) = a (.wire 76 23) * a (.virt 14624) := by
  have c56979 := (publicBatchWrapper86_copies1780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56980 := (publicBatchWrapper86_copies1780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56981 := (publicBatchWrapper86_copies1780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_918_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row918 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_918_11
  simp only [← c56979, ← c56980, ← c56981] at e_918_11
  have hr := e_918_11
  linear_combination hr

theorem publicBatchWrapper86_f14619 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 918 51) = a (.wire 76 23) * a (.virt 14625) := by
  have c56982 := (publicBatchWrapper86_copies1780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56983 := (publicBatchWrapper86_copies1780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56984 := (publicBatchWrapper86_copies1780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_918_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row918 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_918_12
  simp only [← c56982, ← c56983, ← c56984] at e_918_12
  have hr := e_918_12
  linear_combination hr

theorem publicBatchWrapper86_f14620 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 918 55) = a (.wire 76 23) * a (.virt 14626) := by
  have c56985 := (publicBatchWrapper86_copies1780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56986 := (publicBatchWrapper86_copies1780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56987 := (publicBatchWrapper86_copies1780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_918_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row918 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_918_13
  simp only [← c56985, ← c56986, ← c56987] at e_918_13
  have hr := e_918_13
  linear_combination hr

theorem publicBatchWrapper86_f14621 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 918 59) = a (.wire 76 23) * a (.virt 14627) := by
  have c56988 := (publicBatchWrapper86_copies1780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56989 := (publicBatchWrapper86_copies1780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c56990 := (publicBatchWrapper86_copies1780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_918_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row918 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_918_14
  simp only [← c56988, ← c56989, ← c56990] at e_918_14
  have hr := e_918_14
  linear_combination hr

theorem publicBatchWrapper86_f14622 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 918 63) = a (.wire 76 23) * a (.virt 14628) := by
  have c56991 := (publicBatchWrapper86_copies1780 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c56992 := (publicBatchWrapper86_copies1781 a h).1
  have c56993 := (publicBatchWrapper86_copies1781 a h).2.1
  have e_918_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row918 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_918_15
  simp only [← c56991, ← c56992, ← c56993] at e_918_15
  have hr := e_918_15
  linear_combination hr

theorem publicBatchWrapper86_f14623 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 918 67) = a (.wire 76 23) * a (.virt 14629) := by
  have c56994 := (publicBatchWrapper86_copies1781 a h).2.2.1
  have c56995 := (publicBatchWrapper86_copies1781 a h).2.2.2.1
  have c56996 := (publicBatchWrapper86_copies1781 a h).2.2.2.2.1
  have e_918_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row918 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_918_16
  simp only [← c56994, ← c56995, ← c56996] at e_918_16
  have hr := e_918_16
  linear_combination hr

theorem publicBatchWrapper86_f14624 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 918 71) = a (.wire 76 23) * a (.virt 14630) := by
  have c56997 := (publicBatchWrapper86_copies1781 a h).2.2.2.2.2.1
  have c56998 := (publicBatchWrapper86_copies1781 a h).2.2.2.2.2.2.1
  have c56999 := (publicBatchWrapper86_copies1781 a h).2.2.2.2.2.2.2.1
  have e_918_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row918 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_918_17
  simp only [← c56997, ← c56998, ← c56999] at e_918_17
  have hr := e_918_17
  linear_combination hr

theorem publicBatchWrapper86_f14625 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 918 75) = a (.wire 76 23) * a (.virt 14631) := by
  have c57000 := (publicBatchWrapper86_copies1781 a h).2.2.2.2.2.2.2.2.1
  have c57001 := (publicBatchWrapper86_copies1781 a h).2.2.2.2.2.2.2.2.2.1
  have c57002 := (publicBatchWrapper86_copies1781 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_918_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row918 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_918_18
  simp only [← c57000, ← c57001, ← c57002] at e_918_18
  have hr := e_918_18
  linear_combination hr

theorem publicBatchWrapper86_f14626 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 918 79) = a (.wire 76 23) * a (.virt 14632) := by
  have c57003 := (publicBatchWrapper86_copies1781 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c57004 := (publicBatchWrapper86_copies1781 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57005 := (publicBatchWrapper86_copies1781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_918_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row918 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_918_19
  simp only [← c57003, ← c57004, ← c57005] at e_918_19
  have hr := e_918_19
  linear_combination hr

theorem publicBatchWrapper86_f14627 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 919 3) = a (.wire 76 23) * a (.virt 14633) := by
  have c57006 := (publicBatchWrapper86_copies1781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57007 := (publicBatchWrapper86_copies1781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57008 := (publicBatchWrapper86_copies1781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_919_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row919 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_919_0
  simp only [← c57006, ← c57007, ← c57008] at e_919_0
  have hr := e_919_0
  linear_combination hr

theorem publicBatchWrapper86_f14628 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 919 7) = a (.wire 76 23) * a (.virt 14634) := by
  have c57009 := (publicBatchWrapper86_copies1781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57010 := (publicBatchWrapper86_copies1781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57011 := (publicBatchWrapper86_copies1781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_919_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row919 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_919_1
  simp only [← c57009, ← c57010, ← c57011] at e_919_1
  have hr := e_919_1
  linear_combination hr

theorem publicBatchWrapper86_f14629 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 919 11) = a (.wire 76 23) * a (.virt 14635) := by
  have c57012 := (publicBatchWrapper86_copies1781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57013 := (publicBatchWrapper86_copies1781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57014 := (publicBatchWrapper86_copies1781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_919_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row919 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_919_2
  simp only [← c57012, ← c57013, ← c57014] at e_919_2
  have hr := e_919_2
  linear_combination hr

theorem publicBatchWrapper86_f14630 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 919 15) = a (.wire 76 23) * a (.virt 14636) := by
  have c57015 := (publicBatchWrapper86_copies1781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57016 := (publicBatchWrapper86_copies1781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57017 := (publicBatchWrapper86_copies1781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_919_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row919 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_919_3
  simp only [← c57015, ← c57016, ← c57017] at e_919_3
  have hr := e_919_3
  linear_combination hr

theorem publicBatchWrapper86_f14631 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 919 19) = a (.wire 76 23) * a (.virt 14637) := by
  have c57018 := (publicBatchWrapper86_copies1781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57019 := (publicBatchWrapper86_copies1781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57020 := (publicBatchWrapper86_copies1781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_919_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row919 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_919_4
  simp only [← c57018, ← c57019, ← c57020] at e_919_4
  have hr := e_919_4
  linear_combination hr

theorem publicBatchWrapper86_f14632 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 919 23) = a (.wire 76 23) * a (.virt 14638) := by
  have c57021 := (publicBatchWrapper86_copies1781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57022 := (publicBatchWrapper86_copies1781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57023 := (publicBatchWrapper86_copies1781 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_919_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row919 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_919_5
  simp only [← c57021, ← c57022, ← c57023] at e_919_5
  have hr := e_919_5
  linear_combination hr

theorem publicBatchWrapper86_f14633 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 919 27) = a (.wire 76 23) * a (.virt 14639) := by
  have c57024 := (publicBatchWrapper86_copies1782 a h).1
  have c57025 := (publicBatchWrapper86_copies1782 a h).2.1
  have c57026 := (publicBatchWrapper86_copies1782 a h).2.2.1
  have e_919_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row919 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_919_6
  simp only [← c57024, ← c57025, ← c57026] at e_919_6
  have hr := e_919_6
  linear_combination hr

theorem publicBatchWrapper86_f14634 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 919 31) = a (.wire 76 23) * a (.virt 14640) := by
  have c57027 := (publicBatchWrapper86_copies1782 a h).2.2.2.1
  have c57028 := (publicBatchWrapper86_copies1782 a h).2.2.2.2.1
  have c57029 := (publicBatchWrapper86_copies1782 a h).2.2.2.2.2.1
  have e_919_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row919 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_919_7
  simp only [← c57027, ← c57028, ← c57029] at e_919_7
  have hr := e_919_7
  linear_combination hr

theorem publicBatchWrapper86_f14635 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 919 35) = a (.wire 76 23) * a (.virt 14641) := by
  have c57030 := (publicBatchWrapper86_copies1782 a h).2.2.2.2.2.2.1
  have c57031 := (publicBatchWrapper86_copies1782 a h).2.2.2.2.2.2.2.1
  have c57032 := (publicBatchWrapper86_copies1782 a h).2.2.2.2.2.2.2.2.1
  have e_919_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row919 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_919_8
  simp only [← c57030, ← c57031, ← c57032] at e_919_8
  have hr := e_919_8
  linear_combination hr

theorem publicBatchWrapper86_f14636 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 919 39) = a (.wire 76 23) * a (.virt 14642) := by
  have c57033 := (publicBatchWrapper86_copies1782 a h).2.2.2.2.2.2.2.2.2.1
  have c57034 := (publicBatchWrapper86_copies1782 a h).2.2.2.2.2.2.2.2.2.2.1
  have c57035 := (publicBatchWrapper86_copies1782 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_919_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row919 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_919_9
  simp only [← c57033, ← c57034, ← c57035] at e_919_9
  have hr := e_919_9
  linear_combination hr

theorem publicBatchWrapper86_f14637 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 919 43) = a (.wire 76 23) * a (.virt 14643) := by
  have c57036 := (publicBatchWrapper86_copies1782 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57037 := (publicBatchWrapper86_copies1782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57038 := (publicBatchWrapper86_copies1782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_919_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row919 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_919_10
  simp only [← c57036, ← c57037, ← c57038] at e_919_10
  have hr := e_919_10
  linear_combination hr

theorem publicBatchWrapper86_f14638 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 919 47) = a (.wire 76 23) * a (.virt 14644) := by
  have c57039 := (publicBatchWrapper86_copies1782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57040 := (publicBatchWrapper86_copies1782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57041 := (publicBatchWrapper86_copies1782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_919_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row919 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_919_11
  simp only [← c57039, ← c57040, ← c57041] at e_919_11
  have hr := e_919_11
  linear_combination hr

theorem publicBatchWrapper86_f14639 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 919 51) = a (.wire 76 23) * a (.virt 14645) := by
  have c57042 := (publicBatchWrapper86_copies1782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57043 := (publicBatchWrapper86_copies1782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57044 := (publicBatchWrapper86_copies1782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_919_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row919 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_919_12
  simp only [← c57042, ← c57043, ← c57044] at e_919_12
  have hr := e_919_12
  linear_combination hr

theorem publicBatchWrapper86_f14640 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 919 55) = a (.wire 76 23) * a (.virt 14646) := by
  have c57045 := (publicBatchWrapper86_copies1782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57046 := (publicBatchWrapper86_copies1782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57047 := (publicBatchWrapper86_copies1782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_919_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row919 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_919_13
  simp only [← c57045, ← c57046, ← c57047] at e_919_13
  have hr := e_919_13
  linear_combination hr

theorem publicBatchWrapper86_f14641 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 919 59) = a (.wire 76 23) * a (.virt 14647) := by
  have c57048 := (publicBatchWrapper86_copies1782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57049 := (publicBatchWrapper86_copies1782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57050 := (publicBatchWrapper86_copies1782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_919_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row919 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_919_14
  simp only [← c57048, ← c57049, ← c57050] at e_919_14
  have hr := e_919_14
  linear_combination hr

theorem publicBatchWrapper86_f14642 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 919 63) = a (.wire 76 23) * a (.virt 14648) := by
  have c57051 := (publicBatchWrapper86_copies1782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57052 := (publicBatchWrapper86_copies1782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57053 := (publicBatchWrapper86_copies1782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_919_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row919 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_919_15
  simp only [← c57051, ← c57052, ← c57053] at e_919_15
  have hr := e_919_15
  linear_combination hr

theorem publicBatchWrapper86_f14643 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 919 67) = a (.wire 76 23) * a (.virt 14649) := by
  have c57054 := (publicBatchWrapper86_copies1782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57055 := (publicBatchWrapper86_copies1782 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c57056 := (publicBatchWrapper86_copies1783 a h).1
  have e_919_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row919 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_919_16
  simp only [← c57054, ← c57055, ← c57056] at e_919_16
  have hr := e_919_16
  linear_combination hr

theorem publicBatchWrapper86_f14644 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 919 71) = a (.wire 76 23) * a (.virt 14650) := by
  have c57057 := (publicBatchWrapper86_copies1783 a h).2.1
  have c57058 := (publicBatchWrapper86_copies1783 a h).2.2.1
  have c57059 := (publicBatchWrapper86_copies1783 a h).2.2.2.1
  have e_919_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row919 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_919_17
  simp only [← c57057, ← c57058, ← c57059] at e_919_17
  have hr := e_919_17
  linear_combination hr

theorem publicBatchWrapper86_f14645 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 919 75) = a (.wire 76 23) * a (.virt 14651) := by
  have c57060 := (publicBatchWrapper86_copies1783 a h).2.2.2.2.1
  have c57061 := (publicBatchWrapper86_copies1783 a h).2.2.2.2.2.1
  have c57062 := (publicBatchWrapper86_copies1783 a h).2.2.2.2.2.2.1
  have e_919_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row919 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_919_18
  simp only [← c57060, ← c57061, ← c57062] at e_919_18
  have hr := e_919_18
  linear_combination hr

theorem publicBatchWrapper86_f14646 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 919 79) = a (.wire 76 23) * a (.virt 14652) := by
  have c57063 := (publicBatchWrapper86_copies1783 a h).2.2.2.2.2.2.2.1
  have c57064 := (publicBatchWrapper86_copies1783 a h).2.2.2.2.2.2.2.2.1
  have c57065 := (publicBatchWrapper86_copies1783 a h).2.2.2.2.2.2.2.2.2.1
  have e_919_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row919 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_919_19
  simp only [← c57063, ← c57064, ← c57065] at e_919_19
  have hr := e_919_19
  linear_combination hr

theorem publicBatchWrapper86_f14647 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 920 3) = a (.wire 76 23) * a (.virt 14653) := by
  have c57066 := (publicBatchWrapper86_copies1783 a h).2.2.2.2.2.2.2.2.2.2.1
  have c57067 := (publicBatchWrapper86_copies1783 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c57068 := (publicBatchWrapper86_copies1783 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_920_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row920 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_920_0
  simp only [← c57066, ← c57067, ← c57068] at e_920_0
  have hr := e_920_0
  linear_combination hr

theorem publicBatchWrapper86_f14648 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 920 7) = a (.wire 76 23) * a (.virt 14654) := by
  have c57069 := (publicBatchWrapper86_copies1783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57070 := (publicBatchWrapper86_copies1783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57071 := (publicBatchWrapper86_copies1783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_920_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row920 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_920_1
  simp only [← c57069, ← c57070, ← c57071] at e_920_1
  have hr := e_920_1
  linear_combination hr

theorem publicBatchWrapper86_f14649 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 920 11) = a (.wire 76 23) * a (.virt 14655) := by
  have c57072 := (publicBatchWrapper86_copies1783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57073 := (publicBatchWrapper86_copies1783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57074 := (publicBatchWrapper86_copies1783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_920_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row920 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_920_2
  simp only [← c57072, ← c57073, ← c57074] at e_920_2
  have hr := e_920_2
  linear_combination hr

theorem publicBatchWrapper86_f14650 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 920 15) = a (.wire 76 23) * a (.virt 14656) := by
  have c57075 := (publicBatchWrapper86_copies1783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57076 := (publicBatchWrapper86_copies1783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57077 := (publicBatchWrapper86_copies1783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_920_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row920 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_920_3
  simp only [← c57075, ← c57076, ← c57077] at e_920_3
  have hr := e_920_3
  linear_combination hr

theorem publicBatchWrapper86_f14651 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 920 19) = a (.wire 76 23) * a (.virt 14657) := by
  have c57078 := (publicBatchWrapper86_copies1783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57079 := (publicBatchWrapper86_copies1783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57080 := (publicBatchWrapper86_copies1783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_920_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row920 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_920_4
  simp only [← c57078, ← c57079, ← c57080] at e_920_4
  have hr := e_920_4
  linear_combination hr

theorem publicBatchWrapper86_f14652 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 920 23) = a (.wire 76 23) * a (.virt 14658) := by
  have c57081 := (publicBatchWrapper86_copies1783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57082 := (publicBatchWrapper86_copies1783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57083 := (publicBatchWrapper86_copies1783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_920_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row920 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_920_5
  simp only [← c57081, ← c57082, ← c57083] at e_920_5
  have hr := e_920_5
  linear_combination hr

theorem publicBatchWrapper86_f14653 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 920 27) = a (.wire 76 23) * a (.virt 14659) := by
  have c57084 := (publicBatchWrapper86_copies1783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57085 := (publicBatchWrapper86_copies1783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57086 := (publicBatchWrapper86_copies1783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_920_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row920 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_920_6
  simp only [← c57084, ← c57085, ← c57086] at e_920_6
  have hr := e_920_6
  linear_combination hr

theorem publicBatchWrapper86_f14654 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 920 31) = a (.wire 76 23) * a (.virt 14660) := by
  have c57087 := (publicBatchWrapper86_copies1783 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c57088 := (publicBatchWrapper86_copies1784 a h).1
  have c57089 := (publicBatchWrapper86_copies1784 a h).2.1
  have e_920_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row920 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_920_7
  simp only [← c57087, ← c57088, ← c57089] at e_920_7
  have hr := e_920_7
  linear_combination hr

theorem publicBatchWrapper86_f14655 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 920 35) = a (.wire 76 23) * a (.virt 14661) := by
  have c57090 := (publicBatchWrapper86_copies1784 a h).2.2.1
  have c57091 := (publicBatchWrapper86_copies1784 a h).2.2.2.1
  have c57092 := (publicBatchWrapper86_copies1784 a h).2.2.2.2.1
  have e_920_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row920 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_920_8
  simp only [← c57090, ← c57091, ← c57092] at e_920_8
  have hr := e_920_8
  linear_combination hr

theorem publicBatchWrapper86_f14656 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 920 39) = a (.wire 76 23) * a (.virt 14662) := by
  have c57093 := (publicBatchWrapper86_copies1784 a h).2.2.2.2.2.1
  have c57094 := (publicBatchWrapper86_copies1784 a h).2.2.2.2.2.2.1
  have c57095 := (publicBatchWrapper86_copies1784 a h).2.2.2.2.2.2.2.1
  have e_920_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row920 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_920_9
  simp only [← c57093, ← c57094, ← c57095] at e_920_9
  have hr := e_920_9
  linear_combination hr

theorem publicBatchWrapper86_f14657 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 920 43) = a (.wire 76 23) * a (.virt 14663) := by
  have c57096 := (publicBatchWrapper86_copies1784 a h).2.2.2.2.2.2.2.2.1
  have c57097 := (publicBatchWrapper86_copies1784 a h).2.2.2.2.2.2.2.2.2.1
  have c57098 := (publicBatchWrapper86_copies1784 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_920_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row920 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_920_10
  simp only [← c57096, ← c57097, ← c57098] at e_920_10
  have hr := e_920_10
  linear_combination hr

theorem publicBatchWrapper86_f14658 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 920 47) = a (.wire 76 23) * a (.virt 14664) := by
  have c57099 := (publicBatchWrapper86_copies1784 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c57100 := (publicBatchWrapper86_copies1784 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57101 := (publicBatchWrapper86_copies1784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_920_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row920 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_920_11
  simp only [← c57099, ← c57100, ← c57101] at e_920_11
  have hr := e_920_11
  linear_combination hr

theorem publicBatchWrapper86_f14659 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 920 51) = a (.wire 76 23) * a (.virt 14665) := by
  have c57102 := (publicBatchWrapper86_copies1784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57103 := (publicBatchWrapper86_copies1784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57104 := (publicBatchWrapper86_copies1784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_920_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row920 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_920_12
  simp only [← c57102, ← c57103, ← c57104] at e_920_12
  have hr := e_920_12
  linear_combination hr

theorem publicBatchWrapper86_f14660 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 920 55) = a (.wire 76 23) * a (.virt 14666) := by
  have c57105 := (publicBatchWrapper86_copies1784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57106 := (publicBatchWrapper86_copies1784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57107 := (publicBatchWrapper86_copies1784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_920_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row920 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_920_13
  simp only [← c57105, ← c57106, ← c57107] at e_920_13
  have hr := e_920_13
  linear_combination hr

theorem publicBatchWrapper86_f14661 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 920 59) = a (.wire 76 23) * a (.virt 14667) := by
  have c57108 := (publicBatchWrapper86_copies1784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57109 := (publicBatchWrapper86_copies1784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57110 := (publicBatchWrapper86_copies1784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_920_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row920 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_920_14
  simp only [← c57108, ← c57109, ← c57110] at e_920_14
  have hr := e_920_14
  linear_combination hr

theorem publicBatchWrapper86_f14662 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 920 63) = a (.wire 76 23) * a (.virt 14668) := by
  have c57111 := (publicBatchWrapper86_copies1784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57112 := (publicBatchWrapper86_copies1784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57113 := (publicBatchWrapper86_copies1784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_920_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row920 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_920_15
  simp only [← c57111, ← c57112, ← c57113] at e_920_15
  have hr := e_920_15
  linear_combination hr

theorem publicBatchWrapper86_f14663 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 920 67) = a (.wire 76 23) * a (.virt 14669) := by
  have c57114 := (publicBatchWrapper86_copies1784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57115 := (publicBatchWrapper86_copies1784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57116 := (publicBatchWrapper86_copies1784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_920_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row920 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_920_16
  simp only [← c57114, ← c57115, ← c57116] at e_920_16
  have hr := e_920_16
  linear_combination hr

theorem publicBatchWrapper86_f14664 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 920 71) = a (.wire 76 23) * a (.virt 14670) := by
  have c57117 := (publicBatchWrapper86_copies1784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57118 := (publicBatchWrapper86_copies1784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57119 := (publicBatchWrapper86_copies1784 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_920_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row920 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_920_17
  simp only [← c57117, ← c57118, ← c57119] at e_920_17
  have hr := e_920_17
  linear_combination hr

theorem publicBatchWrapper86_f14665 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 920 75) = a (.wire 76 23) * a (.virt 14671) := by
  have c57120 := (publicBatchWrapper86_copies1785 a h).1
  have c57121 := (publicBatchWrapper86_copies1785 a h).2.1
  have c57122 := (publicBatchWrapper86_copies1785 a h).2.2.1
  have e_920_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row920 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_920_18
  simp only [← c57120, ← c57121, ← c57122] at e_920_18
  have hr := e_920_18
  linear_combination hr

theorem publicBatchWrapper86_f14666 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 920 79) = a (.wire 76 23) * a (.virt 14672) := by
  have c57123 := (publicBatchWrapper86_copies1785 a h).2.2.2.1
  have c57124 := (publicBatchWrapper86_copies1785 a h).2.2.2.2.1
  have c57125 := (publicBatchWrapper86_copies1785 a h).2.2.2.2.2.1
  have e_920_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row920 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_920_19
  simp only [← c57123, ← c57124, ← c57125] at e_920_19
  have hr := e_920_19
  linear_combination hr

theorem publicBatchWrapper86_f14667 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 921 3) = a (.wire 76 23) * a (.virt 14673) := by
  have c57126 := (publicBatchWrapper86_copies1785 a h).2.2.2.2.2.2.1
  have c57127 := (publicBatchWrapper86_copies1785 a h).2.2.2.2.2.2.2.1
  have c57128 := (publicBatchWrapper86_copies1785 a h).2.2.2.2.2.2.2.2.1
  have e_921_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row921 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_921_0
  simp only [← c57126, ← c57127, ← c57128] at e_921_0
  have hr := e_921_0
  linear_combination hr

theorem publicBatchWrapper86_f14668 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 921 7) = a (.wire 76 23) * a (.virt 14674) := by
  have c57129 := (publicBatchWrapper86_copies1785 a h).2.2.2.2.2.2.2.2.2.1
  have c57130 := (publicBatchWrapper86_copies1785 a h).2.2.2.2.2.2.2.2.2.2.1
  have c57131 := (publicBatchWrapper86_copies1785 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_921_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row921 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_921_1
  simp only [← c57129, ← c57130, ← c57131] at e_921_1
  have hr := e_921_1
  linear_combination hr

theorem publicBatchWrapper86_f14669 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 921 11) = a (.wire 76 23) * a (.virt 14675) := by
  have c57132 := (publicBatchWrapper86_copies1785 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57133 := (publicBatchWrapper86_copies1785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57134 := (publicBatchWrapper86_copies1785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_921_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row921 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_921_2
  simp only [← c57132, ← c57133, ← c57134] at e_921_2
  have hr := e_921_2
  linear_combination hr

theorem publicBatchWrapper86_f14670 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 921 15) = a (.wire 76 23) * a (.virt 14676) := by
  have c57135 := (publicBatchWrapper86_copies1785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57136 := (publicBatchWrapper86_copies1785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57137 := (publicBatchWrapper86_copies1785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_921_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row921 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_921_3
  simp only [← c57135, ← c57136, ← c57137] at e_921_3
  have hr := e_921_3
  linear_combination hr

theorem publicBatchWrapper86_f14671 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 921 19) = a (.wire 76 23) * a (.virt 14677) := by
  have c57138 := (publicBatchWrapper86_copies1785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57139 := (publicBatchWrapper86_copies1785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57140 := (publicBatchWrapper86_copies1785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_921_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row921 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_921_4
  simp only [← c57138, ← c57139, ← c57140] at e_921_4
  have hr := e_921_4
  linear_combination hr

theorem publicBatchWrapper86_f14672 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 921 23) = a (.wire 76 23) * a (.virt 14678) := by
  have c57141 := (publicBatchWrapper86_copies1785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57142 := (publicBatchWrapper86_copies1785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57143 := (publicBatchWrapper86_copies1785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_921_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row921 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_921_5
  simp only [← c57141, ← c57142, ← c57143] at e_921_5
  have hr := e_921_5
  linear_combination hr

theorem publicBatchWrapper86_f14673 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 921 27) = a (.wire 76 23) * a (.virt 14679) := by
  have c57144 := (publicBatchWrapper86_copies1785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57145 := (publicBatchWrapper86_copies1785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57146 := (publicBatchWrapper86_copies1785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_921_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row921 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_921_6
  simp only [← c57144, ← c57145, ← c57146] at e_921_6
  have hr := e_921_6
  linear_combination hr

theorem publicBatchWrapper86_f14674 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 921 31) = a (.wire 76 23) * a (.virt 14680) := by
  have c57147 := (publicBatchWrapper86_copies1785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57148 := (publicBatchWrapper86_copies1785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57149 := (publicBatchWrapper86_copies1785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_921_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row921 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_921_7
  simp only [← c57147, ← c57148, ← c57149] at e_921_7
  have hr := e_921_7
  linear_combination hr

theorem publicBatchWrapper86_f14675 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 921 35) = a (.wire 76 23) * a (.virt 14681) := by
  have c57150 := (publicBatchWrapper86_copies1785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57151 := (publicBatchWrapper86_copies1785 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c57152 := (publicBatchWrapper86_copies1786 a h).1
  have e_921_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row921 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_921_8
  simp only [← c57150, ← c57151, ← c57152] at e_921_8
  have hr := e_921_8
  linear_combination hr

theorem publicBatchWrapper86_f14676 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 921 39) = a (.wire 76 23) * a (.virt 14682) := by
  have c57153 := (publicBatchWrapper86_copies1786 a h).2.1
  have c57154 := (publicBatchWrapper86_copies1786 a h).2.2.1
  have c57155 := (publicBatchWrapper86_copies1786 a h).2.2.2.1
  have e_921_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row921 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_921_9
  simp only [← c57153, ← c57154, ← c57155] at e_921_9
  have hr := e_921_9
  linear_combination hr

theorem publicBatchWrapper86_f14677 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 921 43) = a (.wire 76 23) * a (.virt 14683) := by
  have c57156 := (publicBatchWrapper86_copies1786 a h).2.2.2.2.1
  have c57157 := (publicBatchWrapper86_copies1786 a h).2.2.2.2.2.1
  have c57158 := (publicBatchWrapper86_copies1786 a h).2.2.2.2.2.2.1
  have e_921_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row921 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_921_10
  simp only [← c57156, ← c57157, ← c57158] at e_921_10
  have hr := e_921_10
  linear_combination hr

theorem publicBatchWrapper86_f14678 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 921 47) = a (.wire 76 23) * a (.virt 14684) := by
  have c57159 := (publicBatchWrapper86_copies1786 a h).2.2.2.2.2.2.2.1
  have c57160 := (publicBatchWrapper86_copies1786 a h).2.2.2.2.2.2.2.2.1
  have c57161 := (publicBatchWrapper86_copies1786 a h).2.2.2.2.2.2.2.2.2.1
  have e_921_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row921 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_921_11
  simp only [← c57159, ← c57160, ← c57161] at e_921_11
  have hr := e_921_11
  linear_combination hr

theorem publicBatchWrapper86_f14679 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 921 51) = a (.wire 76 23) * a (.virt 14685) := by
  have c57162 := (publicBatchWrapper86_copies1786 a h).2.2.2.2.2.2.2.2.2.2.1
  have c57163 := (publicBatchWrapper86_copies1786 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c57164 := (publicBatchWrapper86_copies1786 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_921_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row921 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_921_12
  simp only [← c57162, ← c57163, ← c57164] at e_921_12
  have hr := e_921_12
  linear_combination hr

theorem publicBatchWrapper86_f14680 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 921 55) = a (.wire 76 23) * a (.virt 14686) := by
  have c57165 := (publicBatchWrapper86_copies1786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57166 := (publicBatchWrapper86_copies1786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57167 := (publicBatchWrapper86_copies1786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_921_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row921 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_921_13
  simp only [← c57165, ← c57166, ← c57167] at e_921_13
  have hr := e_921_13
  linear_combination hr

theorem publicBatchWrapper86_f14681 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 921 59) = a (.wire 76 23) * a (.virt 14687) := by
  have c57168 := (publicBatchWrapper86_copies1786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57169 := (publicBatchWrapper86_copies1786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57170 := (publicBatchWrapper86_copies1786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_921_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row921 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_921_14
  simp only [← c57168, ← c57169, ← c57170] at e_921_14
  have hr := e_921_14
  linear_combination hr

theorem publicBatchWrapper86_f14682 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 921 63) = a (.wire 76 23) * a (.virt 14688) := by
  have c57171 := (publicBatchWrapper86_copies1786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57172 := (publicBatchWrapper86_copies1786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57173 := (publicBatchWrapper86_copies1786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_921_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row921 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_921_15
  simp only [← c57171, ← c57172, ← c57173] at e_921_15
  have hr := e_921_15
  linear_combination hr

theorem publicBatchWrapper86_f14683 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 921 67) = a (.wire 76 23) * a (.virt 14689) := by
  have c57174 := (publicBatchWrapper86_copies1786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57175 := (publicBatchWrapper86_copies1786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57176 := (publicBatchWrapper86_copies1786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_921_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row921 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_921_16
  simp only [← c57174, ← c57175, ← c57176] at e_921_16
  have hr := e_921_16
  linear_combination hr

theorem publicBatchWrapper86_f14684 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 921 71) = a (.wire 76 23) * a (.virt 14690) := by
  have c57177 := (publicBatchWrapper86_copies1786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57178 := (publicBatchWrapper86_copies1786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57179 := (publicBatchWrapper86_copies1786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_921_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row921 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_921_17
  simp only [← c57177, ← c57178, ← c57179] at e_921_17
  have hr := e_921_17
  linear_combination hr

theorem publicBatchWrapper86_f14685 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 921 75) = a (.wire 76 23) * a (.virt 14691) := by
  have c57180 := (publicBatchWrapper86_copies1786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57181 := (publicBatchWrapper86_copies1786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57182 := (publicBatchWrapper86_copies1786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_921_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row921 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_921_18
  simp only [← c57180, ← c57181, ← c57182] at e_921_18
  have hr := e_921_18
  linear_combination hr

theorem publicBatchWrapper86_f14686 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 921 79) = a (.wire 76 23) * a (.virt 14692) := by
  have c57183 := (publicBatchWrapper86_copies1786 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c57184 := (publicBatchWrapper86_copies1787 a h).1
  have c57185 := (publicBatchWrapper86_copies1787 a h).2.1
  have e_921_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row921 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_921_19
  simp only [← c57183, ← c57184, ← c57185] at e_921_19
  have hr := e_921_19
  linear_combination hr

theorem publicBatchWrapper86_f14687 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 922 3) = a (.wire 76 23) * a (.virt 14693) := by
  have c57186 := (publicBatchWrapper86_copies1787 a h).2.2.1
  have c57187 := (publicBatchWrapper86_copies1787 a h).2.2.2.1
  have c57188 := (publicBatchWrapper86_copies1787 a h).2.2.2.2.1
  have e_922_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row922 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_922_0
  simp only [← c57186, ← c57187, ← c57188] at e_922_0
  have hr := e_922_0
  linear_combination hr

theorem publicBatchWrapper86_f14688 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 922 7) = a (.wire 76 23) * a (.virt 14694) := by
  have c57189 := (publicBatchWrapper86_copies1787 a h).2.2.2.2.2.1
  have c57190 := (publicBatchWrapper86_copies1787 a h).2.2.2.2.2.2.1
  have c57191 := (publicBatchWrapper86_copies1787 a h).2.2.2.2.2.2.2.1
  have e_922_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row922 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_922_1
  simp only [← c57189, ← c57190, ← c57191] at e_922_1
  have hr := e_922_1
  linear_combination hr

theorem publicBatchWrapper86_f14689 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 922 11) = a (.wire 76 23) * a (.virt 14695) := by
  have c57192 := (publicBatchWrapper86_copies1787 a h).2.2.2.2.2.2.2.2.1
  have c57193 := (publicBatchWrapper86_copies1787 a h).2.2.2.2.2.2.2.2.2.1
  have c57194 := (publicBatchWrapper86_copies1787 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_922_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row922 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_922_2
  simp only [← c57192, ← c57193, ← c57194] at e_922_2
  have hr := e_922_2
  linear_combination hr

theorem publicBatchWrapper86_f14690 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 922 15) = a (.wire 76 23) * a (.virt 14696) := by
  have c57195 := (publicBatchWrapper86_copies1787 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c57196 := (publicBatchWrapper86_copies1787 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57197 := (publicBatchWrapper86_copies1787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_922_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row922 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_922_3
  simp only [← c57195, ← c57196, ← c57197] at e_922_3
  have hr := e_922_3
  linear_combination hr

theorem publicBatchWrapper86_f14691 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 922 19) = a (.wire 76 23) * a (.virt 14697) := by
  have c57198 := (publicBatchWrapper86_copies1787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57199 := (publicBatchWrapper86_copies1787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57200 := (publicBatchWrapper86_copies1787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_922_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row922 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_922_4
  simp only [← c57198, ← c57199, ← c57200] at e_922_4
  have hr := e_922_4
  linear_combination hr

theorem publicBatchWrapper86_f14692 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 922 23) = a (.wire 76 23) * a (.virt 14698) := by
  have c57201 := (publicBatchWrapper86_copies1787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57202 := (publicBatchWrapper86_copies1787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57203 := (publicBatchWrapper86_copies1787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_922_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row922 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_922_5
  simp only [← c57201, ← c57202, ← c57203] at e_922_5
  have hr := e_922_5
  linear_combination hr

theorem publicBatchWrapper86_f14693 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 922 27) = a (.wire 76 23) * a (.virt 14699) := by
  have c57204 := (publicBatchWrapper86_copies1787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57205 := (publicBatchWrapper86_copies1787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57206 := (publicBatchWrapper86_copies1787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_922_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row922 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_922_6
  simp only [← c57204, ← c57205, ← c57206] at e_922_6
  have hr := e_922_6
  linear_combination hr

theorem publicBatchWrapper86_f14694 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 922 31) = a (.wire 76 23) * a (.virt 14700) := by
  have c57207 := (publicBatchWrapper86_copies1787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57208 := (publicBatchWrapper86_copies1787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57209 := (publicBatchWrapper86_copies1787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_922_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row922 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_922_7
  simp only [← c57207, ← c57208, ← c57209] at e_922_7
  have hr := e_922_7
  linear_combination hr

theorem publicBatchWrapper86_f14695 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 922 35) = a (.wire 76 23) * a (.virt 14701) := by
  have c57210 := (publicBatchWrapper86_copies1787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57211 := (publicBatchWrapper86_copies1787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57212 := (publicBatchWrapper86_copies1787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_922_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row922 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_922_8
  simp only [← c57210, ← c57211, ← c57212] at e_922_8
  have hr := e_922_8
  linear_combination hr

theorem publicBatchWrapper86_f14696 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 922 39) = a (.wire 76 23) * a (.virt 14702) := by
  have c57213 := (publicBatchWrapper86_copies1787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57214 := (publicBatchWrapper86_copies1787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57215 := (publicBatchWrapper86_copies1787 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_922_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row922 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_922_9
  simp only [← c57213, ← c57214, ← c57215] at e_922_9
  have hr := e_922_9
  linear_combination hr

theorem publicBatchWrapper86_f14697 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 922 43) = a (.wire 76 23) * a (.virt 14703) := by
  have c57216 := (publicBatchWrapper86_copies1788 a h).1
  have c57217 := (publicBatchWrapper86_copies1788 a h).2.1
  have c57218 := (publicBatchWrapper86_copies1788 a h).2.2.1
  have e_922_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row922 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_922_10
  simp only [← c57216, ← c57217, ← c57218] at e_922_10
  have hr := e_922_10
  linear_combination hr

theorem publicBatchWrapper86_f14698 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 922 47) = a (.wire 76 23) * a (.virt 14704) := by
  have c57219 := (publicBatchWrapper86_copies1788 a h).2.2.2.1
  have c57220 := (publicBatchWrapper86_copies1788 a h).2.2.2.2.1
  have c57221 := (publicBatchWrapper86_copies1788 a h).2.2.2.2.2.1
  have e_922_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row922 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_922_11
  simp only [← c57219, ← c57220, ← c57221] at e_922_11
  have hr := e_922_11
  linear_combination hr

theorem publicBatchWrapper86_f14699 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 922 51) = a (.wire 76 23) * a (.virt 14705) := by
  have c57222 := (publicBatchWrapper86_copies1788 a h).2.2.2.2.2.2.1
  have c57223 := (publicBatchWrapper86_copies1788 a h).2.2.2.2.2.2.2.1
  have c57224 := (publicBatchWrapper86_copies1788 a h).2.2.2.2.2.2.2.2.1
  have e_922_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row922 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_922_12
  simp only [← c57222, ← c57223, ← c57224] at e_922_12
  have hr := e_922_12
  linear_combination hr

theorem publicBatchWrapper86_f14700 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 922 55) = a (.wire 76 23) * a (.virt 14706) := by
  have c57225 := (publicBatchWrapper86_copies1788 a h).2.2.2.2.2.2.2.2.2.1
  have c57226 := (publicBatchWrapper86_copies1788 a h).2.2.2.2.2.2.2.2.2.2.1
  have c57227 := (publicBatchWrapper86_copies1788 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_922_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row922 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_922_13
  simp only [← c57225, ← c57226, ← c57227] at e_922_13
  have hr := e_922_13
  linear_combination hr

theorem publicBatchWrapper86_f14701 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 922 59) = a (.wire 76 23) * a (.virt 14707) := by
  have c57228 := (publicBatchWrapper86_copies1788 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57229 := (publicBatchWrapper86_copies1788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57230 := (publicBatchWrapper86_copies1788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_922_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row922 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_922_14
  simp only [← c57228, ← c57229, ← c57230] at e_922_14
  have hr := e_922_14
  linear_combination hr

theorem publicBatchWrapper86_f14702 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 922 63) = a (.wire 76 23) * a (.virt 14708) := by
  have c57231 := (publicBatchWrapper86_copies1788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57232 := (publicBatchWrapper86_copies1788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57233 := (publicBatchWrapper86_copies1788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_922_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row922 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_922_15
  simp only [← c57231, ← c57232, ← c57233] at e_922_15
  have hr := e_922_15
  linear_combination hr

theorem publicBatchWrapper86_f14703 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 922 67) = a (.wire 76 23) * a (.virt 14709) := by
  have c57234 := (publicBatchWrapper86_copies1788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57235 := (publicBatchWrapper86_copies1788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57236 := (publicBatchWrapper86_copies1788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_922_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row922 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_922_16
  simp only [← c57234, ← c57235, ← c57236] at e_922_16
  have hr := e_922_16
  linear_combination hr

theorem publicBatchWrapper86_f14704 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 922 71) = a (.wire 76 23) * a (.virt 14710) := by
  have c57237 := (publicBatchWrapper86_copies1788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57238 := (publicBatchWrapper86_copies1788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57239 := (publicBatchWrapper86_copies1788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_922_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row922 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_922_17
  simp only [← c57237, ← c57238, ← c57239] at e_922_17
  have hr := e_922_17
  linear_combination hr

theorem publicBatchWrapper86_f14705 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 922 75) = a (.wire 76 23) * a (.virt 14711) := by
  have c57240 := (publicBatchWrapper86_copies1788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57241 := (publicBatchWrapper86_copies1788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57242 := (publicBatchWrapper86_copies1788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_922_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row922 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_922_18
  simp only [← c57240, ← c57241, ← c57242] at e_922_18
  have hr := e_922_18
  linear_combination hr

theorem publicBatchWrapper86_f14706 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 922 79) = a (.wire 76 23) * a (.virt 14712) := by
  have c57243 := (publicBatchWrapper86_copies1788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57244 := (publicBatchWrapper86_copies1788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57245 := (publicBatchWrapper86_copies1788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_922_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row922 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_922_19
  simp only [← c57243, ← c57244, ← c57245] at e_922_19
  have hr := e_922_19
  linear_combination hr

theorem publicBatchWrapper86_f14707 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 923 3) = a (.wire 76 23) * a (.virt 14713) := by
  have c57246 := (publicBatchWrapper86_copies1788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57247 := (publicBatchWrapper86_copies1788 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c57248 := (publicBatchWrapper86_copies1789 a h).1
  have e_923_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row923 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_923_0
  simp only [← c57246, ← c57247, ← c57248] at e_923_0
  have hr := e_923_0
  linear_combination hr

theorem publicBatchWrapper86_f14708 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 923 7) = a (.wire 76 23) * a (.virt 14714) := by
  have c57249 := (publicBatchWrapper86_copies1789 a h).2.1
  have c57250 := (publicBatchWrapper86_copies1789 a h).2.2.1
  have c57251 := (publicBatchWrapper86_copies1789 a h).2.2.2.1
  have e_923_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row923 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_923_1
  simp only [← c57249, ← c57250, ← c57251] at e_923_1
  have hr := e_923_1
  linear_combination hr

theorem publicBatchWrapper86_f14709 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 923 11) = a (.wire 76 23) * a (.virt 14715) := by
  have c57252 := (publicBatchWrapper86_copies1789 a h).2.2.2.2.1
  have c57253 := (publicBatchWrapper86_copies1789 a h).2.2.2.2.2.1
  have c57254 := (publicBatchWrapper86_copies1789 a h).2.2.2.2.2.2.1
  have e_923_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row923 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_923_2
  simp only [← c57252, ← c57253, ← c57254] at e_923_2
  have hr := e_923_2
  linear_combination hr

theorem publicBatchWrapper86_f14710 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 923 15) = a (.wire 76 23) * a (.virt 14716) := by
  have c57255 := (publicBatchWrapper86_copies1789 a h).2.2.2.2.2.2.2.1
  have c57256 := (publicBatchWrapper86_copies1789 a h).2.2.2.2.2.2.2.2.1
  have c57257 := (publicBatchWrapper86_copies1789 a h).2.2.2.2.2.2.2.2.2.1
  have e_923_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row923 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_923_3
  simp only [← c57255, ← c57256, ← c57257] at e_923_3
  have hr := e_923_3
  linear_combination hr

theorem publicBatchWrapper86_f14711 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 923 19) = a (.wire 76 23) * a (.virt 14717) := by
  have c57258 := (publicBatchWrapper86_copies1789 a h).2.2.2.2.2.2.2.2.2.2.1
  have c57259 := (publicBatchWrapper86_copies1789 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c57260 := (publicBatchWrapper86_copies1789 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_923_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row923 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_923_4
  simp only [← c57258, ← c57259, ← c57260] at e_923_4
  have hr := e_923_4
  linear_combination hr

theorem publicBatchWrapper86_f14712 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 923 23) = a (.wire 76 23) * a (.virt 14718) := by
  have c57261 := (publicBatchWrapper86_copies1789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57262 := (publicBatchWrapper86_copies1789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57263 := (publicBatchWrapper86_copies1789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_923_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row923 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_923_5
  simp only [← c57261, ← c57262, ← c57263] at e_923_5
  have hr := e_923_5
  linear_combination hr

theorem publicBatchWrapper86_f14713 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 923 27) = a (.wire 76 23) * a (.virt 14719) := by
  have c57264 := (publicBatchWrapper86_copies1789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57265 := (publicBatchWrapper86_copies1789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57266 := (publicBatchWrapper86_copies1789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_923_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row923 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_923_6
  simp only [← c57264, ← c57265, ← c57266] at e_923_6
  have hr := e_923_6
  linear_combination hr

theorem publicBatchWrapper86_f14714 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 923 31) = a (.wire 76 23) * a (.virt 14720) := by
  have c57267 := (publicBatchWrapper86_copies1789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57268 := (publicBatchWrapper86_copies1789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57269 := (publicBatchWrapper86_copies1789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_923_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row923 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_923_7
  simp only [← c57267, ← c57268, ← c57269] at e_923_7
  have hr := e_923_7
  linear_combination hr

theorem publicBatchWrapper86_f14715 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 923 35) = a (.wire 76 23) * a (.virt 14721) := by
  have c57270 := (publicBatchWrapper86_copies1789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57271 := (publicBatchWrapper86_copies1789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57272 := (publicBatchWrapper86_copies1789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_923_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row923 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_923_8
  simp only [← c57270, ← c57271, ← c57272] at e_923_8
  have hr := e_923_8
  linear_combination hr

theorem publicBatchWrapper86_f14716 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 923 39) = a (.wire 76 23) * a (.virt 14722) := by
  have c57273 := (publicBatchWrapper86_copies1789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57274 := (publicBatchWrapper86_copies1789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57275 := (publicBatchWrapper86_copies1789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_923_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row923 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_923_9
  simp only [← c57273, ← c57274, ← c57275] at e_923_9
  have hr := e_923_9
  linear_combination hr

theorem publicBatchWrapper86_f14717 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 923 43) = a (.wire 76 23) * a (.virt 14723) := by
  have c57276 := (publicBatchWrapper86_copies1789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57277 := (publicBatchWrapper86_copies1789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57278 := (publicBatchWrapper86_copies1789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_923_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row923 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_923_10
  simp only [← c57276, ← c57277, ← c57278] at e_923_10
  have hr := e_923_10
  linear_combination hr

theorem publicBatchWrapper86_f14718 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 923 47) = a (.wire 76 23) * a (.virt 14724) := by
  have c57279 := (publicBatchWrapper86_copies1789 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c57280 := (publicBatchWrapper86_copies1790 a h).1
  have c57281 := (publicBatchWrapper86_copies1790 a h).2.1
  have e_923_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row923 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_923_11
  simp only [← c57279, ← c57280, ← c57281] at e_923_11
  have hr := e_923_11
  linear_combination hr

theorem publicBatchWrapper86_f14719 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 923 51) = a (.wire 76 23) * a (.virt 14725) := by
  have c57282 := (publicBatchWrapper86_copies1790 a h).2.2.1
  have c57283 := (publicBatchWrapper86_copies1790 a h).2.2.2.1
  have c57284 := (publicBatchWrapper86_copies1790 a h).2.2.2.2.1
  have e_923_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row923 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_923_12
  simp only [← c57282, ← c57283, ← c57284] at e_923_12
  have hr := e_923_12
  linear_combination hr

theorem publicBatchWrapper86_f14720 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 923 55) = a (.wire 76 23) * a (.virt 14726) := by
  have c57285 := (publicBatchWrapper86_copies1790 a h).2.2.2.2.2.1
  have c57286 := (publicBatchWrapper86_copies1790 a h).2.2.2.2.2.2.1
  have c57287 := (publicBatchWrapper86_copies1790 a h).2.2.2.2.2.2.2.1
  have e_923_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row923 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_923_13
  simp only [← c57285, ← c57286, ← c57287] at e_923_13
  have hr := e_923_13
  linear_combination hr

theorem publicBatchWrapper86_f14721 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 923 59) = a (.wire 76 23) * a (.virt 14727) := by
  have c57288 := (publicBatchWrapper86_copies1790 a h).2.2.2.2.2.2.2.2.1
  have c57289 := (publicBatchWrapper86_copies1790 a h).2.2.2.2.2.2.2.2.2.1
  have c57290 := (publicBatchWrapper86_copies1790 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_923_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row923 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_923_14
  simp only [← c57288, ← c57289, ← c57290] at e_923_14
  have hr := e_923_14
  linear_combination hr

theorem publicBatchWrapper86_f14722 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 923 63) = a (.wire 76 23) * a (.virt 14728) := by
  have c57291 := (publicBatchWrapper86_copies1790 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c57292 := (publicBatchWrapper86_copies1790 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57293 := (publicBatchWrapper86_copies1790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_923_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row923 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_923_15
  simp only [← c57291, ← c57292, ← c57293] at e_923_15
  have hr := e_923_15
  linear_combination hr

theorem publicBatchWrapper86_f14723 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 923 67) = a (.wire 76 23) * a (.virt 14729) := by
  have c57294 := (publicBatchWrapper86_copies1790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57295 := (publicBatchWrapper86_copies1790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57296 := (publicBatchWrapper86_copies1790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_923_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row923 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_923_16
  simp only [← c57294, ← c57295, ← c57296] at e_923_16
  have hr := e_923_16
  linear_combination hr

theorem publicBatchWrapper86_f14724 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 923 71) = a (.wire 76 23) * a (.virt 14730) := by
  have c57297 := (publicBatchWrapper86_copies1790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57298 := (publicBatchWrapper86_copies1790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57299 := (publicBatchWrapper86_copies1790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_923_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row923 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_923_17
  simp only [← c57297, ← c57298, ← c57299] at e_923_17
  have hr := e_923_17
  linear_combination hr

theorem publicBatchWrapper86_f14725 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 923 75) = a (.wire 76 23) * a (.virt 14731) := by
  have c57300 := (publicBatchWrapper86_copies1790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57301 := (publicBatchWrapper86_copies1790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57302 := (publicBatchWrapper86_copies1790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_923_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row923 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_923_18
  simp only [← c57300, ← c57301, ← c57302] at e_923_18
  have hr := e_923_18
  linear_combination hr

theorem publicBatchWrapper86_f14726 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 923 79) = a (.wire 76 23) * a (.virt 14732) := by
  have c57303 := (publicBatchWrapper86_copies1790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57304 := (publicBatchWrapper86_copies1790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57305 := (publicBatchWrapper86_copies1790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_923_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row923 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_923_19
  simp only [← c57303, ← c57304, ← c57305] at e_923_19
  have hr := e_923_19
  linear_combination hr

theorem publicBatchWrapper86_f14727 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 924 3) = a (.wire 76 23) * a (.virt 14733) := by
  have c57306 := (publicBatchWrapper86_copies1790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57307 := (publicBatchWrapper86_copies1790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57308 := (publicBatchWrapper86_copies1790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_924_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row924 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_924_0
  simp only [← c57306, ← c57307, ← c57308] at e_924_0
  have hr := e_924_0
  linear_combination hr

theorem publicBatchWrapper86_f14728 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 924 7) = a (.wire 76 23) * a (.virt 14734) := by
  have c57309 := (publicBatchWrapper86_copies1790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57310 := (publicBatchWrapper86_copies1790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57311 := (publicBatchWrapper86_copies1790 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_924_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row924 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_924_1
  simp only [← c57309, ← c57310, ← c57311] at e_924_1
  have hr := e_924_1
  linear_combination hr

theorem publicBatchWrapper86_f14729 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 924 11) = a (.wire 76 23) * a (.virt 14735) := by
  have c57312 := (publicBatchWrapper86_copies1791 a h).1
  have c57313 := (publicBatchWrapper86_copies1791 a h).2.1
  have c57314 := (publicBatchWrapper86_copies1791 a h).2.2.1
  have e_924_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row924 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_924_2
  simp only [← c57312, ← c57313, ← c57314] at e_924_2
  have hr := e_924_2
  linear_combination hr

theorem publicBatchWrapper86_f14730 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 924 15) = a (.wire 76 23) * a (.virt 14736) := by
  have c57315 := (publicBatchWrapper86_copies1791 a h).2.2.2.1
  have c57316 := (publicBatchWrapper86_copies1791 a h).2.2.2.2.1
  have c57317 := (publicBatchWrapper86_copies1791 a h).2.2.2.2.2.1
  have e_924_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row924 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_924_3
  simp only [← c57315, ← c57316, ← c57317] at e_924_3
  have hr := e_924_3
  linear_combination hr

theorem publicBatchWrapper86_f14731 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 924 19) = a (.wire 76 23) * a (.virt 14737) := by
  have c57318 := (publicBatchWrapper86_copies1791 a h).2.2.2.2.2.2.1
  have c57319 := (publicBatchWrapper86_copies1791 a h).2.2.2.2.2.2.2.1
  have c57320 := (publicBatchWrapper86_copies1791 a h).2.2.2.2.2.2.2.2.1
  have e_924_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row924 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_924_4
  simp only [← c57318, ← c57319, ← c57320] at e_924_4
  have hr := e_924_4
  linear_combination hr

theorem publicBatchWrapper86_f14732 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 924 23) = a (.wire 76 23) * a (.virt 14738) := by
  have c57321 := (publicBatchWrapper86_copies1791 a h).2.2.2.2.2.2.2.2.2.1
  have c57322 := (publicBatchWrapper86_copies1791 a h).2.2.2.2.2.2.2.2.2.2.1
  have c57323 := (publicBatchWrapper86_copies1791 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_924_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row924 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_924_5
  simp only [← c57321, ← c57322, ← c57323] at e_924_5
  have hr := e_924_5
  linear_combination hr

theorem publicBatchWrapper86_f14733 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 924 27) = a (.wire 76 23) * a (.virt 14739) := by
  have c57324 := (publicBatchWrapper86_copies1791 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57325 := (publicBatchWrapper86_copies1791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57326 := (publicBatchWrapper86_copies1791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_924_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row924 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_924_6
  simp only [← c57324, ← c57325, ← c57326] at e_924_6
  have hr := e_924_6
  linear_combination hr

theorem publicBatchWrapper86_f14734 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 924 31) = a (.wire 76 23) * a (.virt 14740) := by
  have c57327 := (publicBatchWrapper86_copies1791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57328 := (publicBatchWrapper86_copies1791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57329 := (publicBatchWrapper86_copies1791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_924_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row924 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_924_7
  simp only [← c57327, ← c57328, ← c57329] at e_924_7
  have hr := e_924_7
  linear_combination hr

theorem publicBatchWrapper86_f14735 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 924 35) = a (.wire 76 23) * a (.virt 14741) := by
  have c57330 := (publicBatchWrapper86_copies1791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57331 := (publicBatchWrapper86_copies1791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57332 := (publicBatchWrapper86_copies1791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_924_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row924 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_924_8
  simp only [← c57330, ← c57331, ← c57332] at e_924_8
  have hr := e_924_8
  linear_combination hr

theorem publicBatchWrapper86_f14736 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 924 39) = a (.wire 76 23) * a (.virt 14742) := by
  have c57333 := (publicBatchWrapper86_copies1791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57334 := (publicBatchWrapper86_copies1791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57335 := (publicBatchWrapper86_copies1791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_924_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row924 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_924_9
  simp only [← c57333, ← c57334, ← c57335] at e_924_9
  have hr := e_924_9
  linear_combination hr

theorem publicBatchWrapper86_f14737 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 924 43) = a (.wire 76 23) * a (.virt 14743) := by
  have c57336 := (publicBatchWrapper86_copies1791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57337 := (publicBatchWrapper86_copies1791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57338 := (publicBatchWrapper86_copies1791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_924_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row924 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_924_10
  simp only [← c57336, ← c57337, ← c57338] at e_924_10
  have hr := e_924_10
  linear_combination hr

theorem publicBatchWrapper86_f14738 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 924 47) = a (.wire 76 23) * a (.virt 14744) := by
  have c57339 := (publicBatchWrapper86_copies1791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57340 := (publicBatchWrapper86_copies1791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57341 := (publicBatchWrapper86_copies1791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_924_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row924 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_924_11
  simp only [← c57339, ← c57340, ← c57341] at e_924_11
  have hr := e_924_11
  linear_combination hr

theorem publicBatchWrapper86_f14739 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 924 51) = a (.wire 76 23) * a (.virt 14745) := by
  have c57342 := (publicBatchWrapper86_copies1791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57343 := (publicBatchWrapper86_copies1791 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c57344 := (publicBatchWrapper86_copies1792 a h).1
  have e_924_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row924 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_924_12
  simp only [← c57342, ← c57343, ← c57344] at e_924_12
  have hr := e_924_12
  linear_combination hr

theorem publicBatchWrapper86_f14740 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 924 55) = a (.wire 76 23) * a (.virt 14746) := by
  have c57345 := (publicBatchWrapper86_copies1792 a h).2.1
  have c57346 := (publicBatchWrapper86_copies1792 a h).2.2.1
  have c57347 := (publicBatchWrapper86_copies1792 a h).2.2.2.1
  have e_924_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row924 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_924_13
  simp only [← c57345, ← c57346, ← c57347] at e_924_13
  have hr := e_924_13
  linear_combination hr

theorem publicBatchWrapper86_f14741 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 924 59) = a (.wire 76 23) * a (.virt 14747) := by
  have c57348 := (publicBatchWrapper86_copies1792 a h).2.2.2.2.1
  have c57349 := (publicBatchWrapper86_copies1792 a h).2.2.2.2.2.1
  have c57350 := (publicBatchWrapper86_copies1792 a h).2.2.2.2.2.2.1
  have e_924_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row924 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_924_14
  simp only [← c57348, ← c57349, ← c57350] at e_924_14
  have hr := e_924_14
  linear_combination hr

theorem publicBatchWrapper86_f14742 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 924 63) = a (.wire 76 23) * a (.virt 14748) := by
  have c57351 := (publicBatchWrapper86_copies1792 a h).2.2.2.2.2.2.2.1
  have c57352 := (publicBatchWrapper86_copies1792 a h).2.2.2.2.2.2.2.2.1
  have c57353 := (publicBatchWrapper86_copies1792 a h).2.2.2.2.2.2.2.2.2.1
  have e_924_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row924 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_924_15
  simp only [← c57351, ← c57352, ← c57353] at e_924_15
  have hr := e_924_15
  linear_combination hr

theorem publicBatchWrapper86_f14743 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 924 67) = a (.wire 76 23) * a (.virt 14749) := by
  have c57354 := (publicBatchWrapper86_copies1792 a h).2.2.2.2.2.2.2.2.2.2.1
  have c57355 := (publicBatchWrapper86_copies1792 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c57356 := (publicBatchWrapper86_copies1792 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_924_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row924 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_924_16
  simp only [← c57354, ← c57355, ← c57356] at e_924_16
  have hr := e_924_16
  linear_combination hr

theorem publicBatchWrapper86_f14744 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 924 71) = a (.wire 76 23) * a (.virt 14750) := by
  have c57357 := (publicBatchWrapper86_copies1792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57358 := (publicBatchWrapper86_copies1792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57359 := (publicBatchWrapper86_copies1792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_924_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row924 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_924_17
  simp only [← c57357, ← c57358, ← c57359] at e_924_17
  have hr := e_924_17
  linear_combination hr

theorem publicBatchWrapper86_f14745 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 924 75) = a (.wire 76 23) * a (.virt 14751) := by
  have c57360 := (publicBatchWrapper86_copies1792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57361 := (publicBatchWrapper86_copies1792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57362 := (publicBatchWrapper86_copies1792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_924_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row924 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_924_18
  simp only [← c57360, ← c57361, ← c57362] at e_924_18
  have hr := e_924_18
  linear_combination hr

theorem publicBatchWrapper86_f14746 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 924 79) = a (.wire 76 23) * a (.virt 14752) := by
  have c57363 := (publicBatchWrapper86_copies1792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57364 := (publicBatchWrapper86_copies1792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57365 := (publicBatchWrapper86_copies1792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_924_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row924 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_924_19
  simp only [← c57363, ← c57364, ← c57365] at e_924_19
  have hr := e_924_19
  linear_combination hr

theorem publicBatchWrapper86_f14747 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 925 3) = a (.wire 76 23) * a (.virt 14753) := by
  have c57366 := (publicBatchWrapper86_copies1792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57367 := (publicBatchWrapper86_copies1792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57368 := (publicBatchWrapper86_copies1792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_925_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row925 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_925_0
  simp only [← c57366, ← c57367, ← c57368] at e_925_0
  have hr := e_925_0
  linear_combination hr

theorem publicBatchWrapper86_f14748 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 925 7) = a (.wire 76 23) * a (.virt 14754) := by
  have c57369 := (publicBatchWrapper86_copies1792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57370 := (publicBatchWrapper86_copies1792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57371 := (publicBatchWrapper86_copies1792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_925_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row925 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_925_1
  simp only [← c57369, ← c57370, ← c57371] at e_925_1
  have hr := e_925_1
  linear_combination hr

theorem publicBatchWrapper86_f14749 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 925 11) = a (.wire 76 23) * a (.virt 14755) := by
  have c57372 := (publicBatchWrapper86_copies1792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57373 := (publicBatchWrapper86_copies1792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57374 := (publicBatchWrapper86_copies1792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_925_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row925 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_925_2
  simp only [← c57372, ← c57373, ← c57374] at e_925_2
  have hr := e_925_2
  linear_combination hr

theorem publicBatchWrapper86_f14750 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 925 15) = a (.wire 76 23) * a (.virt 14756) := by
  have c57375 := (publicBatchWrapper86_copies1792 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c57376 := (publicBatchWrapper86_copies1793 a h).1
  have c57377 := (publicBatchWrapper86_copies1793 a h).2.1
  have e_925_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row925 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_925_3
  simp only [← c57375, ← c57376, ← c57377] at e_925_3
  have hr := e_925_3
  linear_combination hr

theorem publicBatchWrapper86_f14751 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 925 19) = a (.wire 76 23) * a (.virt 14757) := by
  have c57378 := (publicBatchWrapper86_copies1793 a h).2.2.1
  have c57379 := (publicBatchWrapper86_copies1793 a h).2.2.2.1
  have c57380 := (publicBatchWrapper86_copies1793 a h).2.2.2.2.1
  have e_925_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row925 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_925_4
  simp only [← c57378, ← c57379, ← c57380] at e_925_4
  have hr := e_925_4
  linear_combination hr

theorem publicBatchWrapper86_f14752 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 925 23) = a (.wire 76 23) * a (.virt 14758) := by
  have c57381 := (publicBatchWrapper86_copies1793 a h).2.2.2.2.2.1
  have c57382 := (publicBatchWrapper86_copies1793 a h).2.2.2.2.2.2.1
  have c57383 := (publicBatchWrapper86_copies1793 a h).2.2.2.2.2.2.2.1
  have e_925_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row925 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_925_5
  simp only [← c57381, ← c57382, ← c57383] at e_925_5
  have hr := e_925_5
  linear_combination hr

theorem publicBatchWrapper86_f14753 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 925 27) = a (.wire 76 23) * a (.virt 14759) := by
  have c57384 := (publicBatchWrapper86_copies1793 a h).2.2.2.2.2.2.2.2.1
  have c57385 := (publicBatchWrapper86_copies1793 a h).2.2.2.2.2.2.2.2.2.1
  have c57386 := (publicBatchWrapper86_copies1793 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_925_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row925 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_925_6
  simp only [← c57384, ← c57385, ← c57386] at e_925_6
  have hr := e_925_6
  linear_combination hr

theorem publicBatchWrapper86_f14754 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 925 31) = a (.wire 76 23) * a (.virt 14760) := by
  have c57387 := (publicBatchWrapper86_copies1793 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c57388 := (publicBatchWrapper86_copies1793 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57389 := (publicBatchWrapper86_copies1793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_925_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row925 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_925_7
  simp only [← c57387, ← c57388, ← c57389] at e_925_7
  have hr := e_925_7
  linear_combination hr

theorem publicBatchWrapper86_f14755 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 925 35) = a (.wire 76 23) * a (.virt 14761) := by
  have c57390 := (publicBatchWrapper86_copies1793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57391 := (publicBatchWrapper86_copies1793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57392 := (publicBatchWrapper86_copies1793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_925_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row925 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_925_8
  simp only [← c57390, ← c57391, ← c57392] at e_925_8
  have hr := e_925_8
  linear_combination hr

theorem publicBatchWrapper86_f14756 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 925 39) = a (.wire 76 23) * a (.virt 14762) := by
  have c57393 := (publicBatchWrapper86_copies1793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57394 := (publicBatchWrapper86_copies1793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57395 := (publicBatchWrapper86_copies1793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_925_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row925 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_925_9
  simp only [← c57393, ← c57394, ← c57395] at e_925_9
  have hr := e_925_9
  linear_combination hr

theorem publicBatchWrapper86_f14757 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 925 43) = a (.wire 76 23) * a (.virt 14763) := by
  have c57396 := (publicBatchWrapper86_copies1793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57397 := (publicBatchWrapper86_copies1793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57398 := (publicBatchWrapper86_copies1793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_925_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row925 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_925_10
  simp only [← c57396, ← c57397, ← c57398] at e_925_10
  have hr := e_925_10
  linear_combination hr

theorem publicBatchWrapper86_f14758 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 925 47) = a (.wire 76 23) * a (.virt 14764) := by
  have c57399 := (publicBatchWrapper86_copies1793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57400 := (publicBatchWrapper86_copies1793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57401 := (publicBatchWrapper86_copies1793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_925_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row925 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_925_11
  simp only [← c57399, ← c57400, ← c57401] at e_925_11
  have hr := e_925_11
  linear_combination hr

theorem publicBatchWrapper86_f14759 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 925 51) = a (.wire 76 23) * a (.virt 14765) := by
  have c57402 := (publicBatchWrapper86_copies1793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57403 := (publicBatchWrapper86_copies1793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57404 := (publicBatchWrapper86_copies1793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_925_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row925 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_925_12
  simp only [← c57402, ← c57403, ← c57404] at e_925_12
  have hr := e_925_12
  linear_combination hr

theorem publicBatchWrapper86_f14760 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 925 55) = a (.wire 76 23) * a (.virt 14766) := by
  have c57405 := (publicBatchWrapper86_copies1793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57406 := (publicBatchWrapper86_copies1793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57407 := (publicBatchWrapper86_copies1793 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_925_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row925 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_925_13
  simp only [← c57405, ← c57406, ← c57407] at e_925_13
  have hr := e_925_13
  linear_combination hr

theorem publicBatchWrapper86_f14761 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 925 59) = a (.wire 76 23) * a (.virt 14767) := by
  have c57408 := (publicBatchWrapper86_copies1794 a h).1
  have c57409 := (publicBatchWrapper86_copies1794 a h).2.1
  have c57410 := (publicBatchWrapper86_copies1794 a h).2.2.1
  have e_925_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row925 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_925_14
  simp only [← c57408, ← c57409, ← c57410] at e_925_14
  have hr := e_925_14
  linear_combination hr

theorem publicBatchWrapper86_f14762 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 925 63) = a (.wire 76 23) * a (.virt 14768) := by
  have c57411 := (publicBatchWrapper86_copies1794 a h).2.2.2.1
  have c57412 := (publicBatchWrapper86_copies1794 a h).2.2.2.2.1
  have c57413 := (publicBatchWrapper86_copies1794 a h).2.2.2.2.2.1
  have e_925_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row925 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_925_15
  simp only [← c57411, ← c57412, ← c57413] at e_925_15
  have hr := e_925_15
  linear_combination hr

theorem publicBatchWrapper86_f14763 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 925 67) = a (.wire 76 23) * a (.virt 14769) := by
  have c57414 := (publicBatchWrapper86_copies1794 a h).2.2.2.2.2.2.1
  have c57415 := (publicBatchWrapper86_copies1794 a h).2.2.2.2.2.2.2.1
  have c57416 := (publicBatchWrapper86_copies1794 a h).2.2.2.2.2.2.2.2.1
  have e_925_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row925 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_925_16
  simp only [← c57414, ← c57415, ← c57416] at e_925_16
  have hr := e_925_16
  linear_combination hr

theorem publicBatchWrapper86_f14764 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 925 71) = a (.wire 76 59) * a (.virt 14810) := by
  have c57417 := (publicBatchWrapper86_copies1794 a h).2.2.2.2.2.2.2.2.2.1
  have c57418 := (publicBatchWrapper86_copies1794 a h).2.2.2.2.2.2.2.2.2.2.1
  have c57419 := (publicBatchWrapper86_copies1794 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_925_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row925 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_925_17
  simp only [← c57417, ← c57418, ← c57419] at e_925_17
  have hr := e_925_17
  linear_combination hr

theorem publicBatchWrapper86_f14765 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 925 75) = a (.wire 76 59) * a (.virt 14811) := by
  have c57420 := (publicBatchWrapper86_copies1794 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57421 := (publicBatchWrapper86_copies1794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57422 := (publicBatchWrapper86_copies1794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_925_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row925 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_925_18
  simp only [← c57420, ← c57421, ← c57422] at e_925_18
  have hr := e_925_18
  linear_combination hr

theorem publicBatchWrapper86_f14766 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 925 79) = a (.wire 76 59) * a (.virt 14812) := by
  have c57423 := (publicBatchWrapper86_copies1794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57424 := (publicBatchWrapper86_copies1794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57425 := (publicBatchWrapper86_copies1794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_925_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row925 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_925_19
  simp only [← c57423, ← c57424, ← c57425] at e_925_19
  have hr := e_925_19
  linear_combination hr

theorem publicBatchWrapper86_f14767 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 926 3) = a (.wire 76 59) * a (.virt 14813) := by
  have c57426 := (publicBatchWrapper86_copies1794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57427 := (publicBatchWrapper86_copies1794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57428 := (publicBatchWrapper86_copies1794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_926_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row926 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_926_0
  simp only [← c57426, ← c57427, ← c57428] at e_926_0
  have hr := e_926_0
  linear_combination hr

theorem publicBatchWrapper86_f14768 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 926 7) = a (.wire 76 59) * a (.virt 14814) := by
  have c57429 := (publicBatchWrapper86_copies1794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57430 := (publicBatchWrapper86_copies1794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57431 := (publicBatchWrapper86_copies1794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_926_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row926 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_926_1
  simp only [← c57429, ← c57430, ← c57431] at e_926_1
  have hr := e_926_1
  linear_combination hr

theorem publicBatchWrapper86_f14769 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 926 11) = a (.wire 76 59) * a (.virt 14815) := by
  have c57432 := (publicBatchWrapper86_copies1794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57433 := (publicBatchWrapper86_copies1794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57434 := (publicBatchWrapper86_copies1794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_926_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row926 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_926_2
  simp only [← c57432, ← c57433, ← c57434] at e_926_2
  have hr := e_926_2
  linear_combination hr

theorem publicBatchWrapper86_f14770 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 926 15) = a (.wire 76 59) * a (.virt 14816) := by
  have c57435 := (publicBatchWrapper86_copies1794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57436 := (publicBatchWrapper86_copies1794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57437 := (publicBatchWrapper86_copies1794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_926_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row926 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_926_3
  simp only [← c57435, ← c57436, ← c57437] at e_926_3
  have hr := e_926_3
  linear_combination hr

theorem publicBatchWrapper86_f14771 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 926 19) = a (.wire 76 59) * a (.virt 14817) := by
  have c57438 := (publicBatchWrapper86_copies1794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57439 := (publicBatchWrapper86_copies1794 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c57440 := (publicBatchWrapper86_copies1795 a h).1
  have e_926_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row926 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_926_4
  simp only [← c57438, ← c57439, ← c57440] at e_926_4
  have hr := e_926_4
  linear_combination hr

theorem publicBatchWrapper86_f14772 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 926 23) = a (.wire 76 59) * a (.virt 14818) := by
  have c57441 := (publicBatchWrapper86_copies1795 a h).2.1
  have c57442 := (publicBatchWrapper86_copies1795 a h).2.2.1
  have c57443 := (publicBatchWrapper86_copies1795 a h).2.2.2.1
  have e_926_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row926 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_926_5
  simp only [← c57441, ← c57442, ← c57443] at e_926_5
  have hr := e_926_5
  linear_combination hr

theorem publicBatchWrapper86_f14773 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 926 27) = a (.wire 76 59) * a (.virt 14819) := by
  have c57444 := (publicBatchWrapper86_copies1795 a h).2.2.2.2.1
  have c57445 := (publicBatchWrapper86_copies1795 a h).2.2.2.2.2.1
  have c57446 := (publicBatchWrapper86_copies1795 a h).2.2.2.2.2.2.1
  have e_926_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row926 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_926_6
  simp only [← c57444, ← c57445, ← c57446] at e_926_6
  have hr := e_926_6
  linear_combination hr

theorem publicBatchWrapper86_f14774 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 926 31) = a (.wire 76 59) * a (.virt 14820) := by
  have c57447 := (publicBatchWrapper86_copies1795 a h).2.2.2.2.2.2.2.1
  have c57448 := (publicBatchWrapper86_copies1795 a h).2.2.2.2.2.2.2.2.1
  have c57449 := (publicBatchWrapper86_copies1795 a h).2.2.2.2.2.2.2.2.2.1
  have e_926_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row926 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_926_7
  simp only [← c57447, ← c57448, ← c57449] at e_926_7
  have hr := e_926_7
  linear_combination hr

theorem publicBatchWrapper86_f14775 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 926 35) = a (.wire 76 59) * a (.virt 14821) := by
  have c57450 := (publicBatchWrapper86_copies1795 a h).2.2.2.2.2.2.2.2.2.2.1
  have c57451 := (publicBatchWrapper86_copies1795 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c57452 := (publicBatchWrapper86_copies1795 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_926_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row926 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_926_8
  simp only [← c57450, ← c57451, ← c57452] at e_926_8
  have hr := e_926_8
  linear_combination hr

theorem publicBatchWrapper86_f14776 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 926 39) = a (.wire 76 59) * a (.virt 14822) := by
  have c57453 := (publicBatchWrapper86_copies1795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57454 := (publicBatchWrapper86_copies1795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57455 := (publicBatchWrapper86_copies1795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_926_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row926 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_926_9
  simp only [← c57453, ← c57454, ← c57455] at e_926_9
  have hr := e_926_9
  linear_combination hr

theorem publicBatchWrapper86_f14777 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 926 43) = a (.wire 76 59) * a (.virt 14823) := by
  have c57456 := (publicBatchWrapper86_copies1795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57457 := (publicBatchWrapper86_copies1795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57458 := (publicBatchWrapper86_copies1795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_926_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row926 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_926_10
  simp only [← c57456, ← c57457, ← c57458] at e_926_10
  have hr := e_926_10
  linear_combination hr

theorem publicBatchWrapper86_f14778 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 926 47) = a (.wire 76 59) * a (.virt 14824) := by
  have c57459 := (publicBatchWrapper86_copies1795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57460 := (publicBatchWrapper86_copies1795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57461 := (publicBatchWrapper86_copies1795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_926_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row926 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_926_11
  simp only [← c57459, ← c57460, ← c57461] at e_926_11
  have hr := e_926_11
  linear_combination hr

theorem publicBatchWrapper86_f14779 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 926 51) = a (.wire 76 59) * a (.virt 14825) := by
  have c57462 := (publicBatchWrapper86_copies1795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57463 := (publicBatchWrapper86_copies1795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57464 := (publicBatchWrapper86_copies1795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_926_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row926 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_926_12
  simp only [← c57462, ← c57463, ← c57464] at e_926_12
  have hr := e_926_12
  linear_combination hr

theorem publicBatchWrapper86_f14780 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 926 55) = a (.wire 76 59) * a (.virt 14826) := by
  have c57465 := (publicBatchWrapper86_copies1795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57466 := (publicBatchWrapper86_copies1795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57467 := (publicBatchWrapper86_copies1795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_926_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row926 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_926_13
  simp only [← c57465, ← c57466, ← c57467] at e_926_13
  have hr := e_926_13
  linear_combination hr

theorem publicBatchWrapper86_f14781 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 926 59) = a (.wire 76 59) * a (.virt 14827) := by
  have c57468 := (publicBatchWrapper86_copies1795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57469 := (publicBatchWrapper86_copies1795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57470 := (publicBatchWrapper86_copies1795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_926_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row926 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_926_14
  simp only [← c57468, ← c57469, ← c57470] at e_926_14
  have hr := e_926_14
  linear_combination hr

theorem publicBatchWrapper86_f14782 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 926 63) = a (.wire 76 59) * a (.virt 14828) := by
  have c57471 := (publicBatchWrapper86_copies1795 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c57472 := (publicBatchWrapper86_copies1796 a h).1
  have c57473 := (publicBatchWrapper86_copies1796 a h).2.1
  have e_926_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row926 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_926_15
  simp only [← c57471, ← c57472, ← c57473] at e_926_15
  have hr := e_926_15
  linear_combination hr

theorem publicBatchWrapper86_f14783 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 926 67) = a (.wire 76 59) * a (.virt 14829) := by
  have c57474 := (publicBatchWrapper86_copies1796 a h).2.2.1
  have c57475 := (publicBatchWrapper86_copies1796 a h).2.2.2.1
  have c57476 := (publicBatchWrapper86_copies1796 a h).2.2.2.2.1
  have e_926_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row926 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_926_16
  simp only [← c57474, ← c57475, ← c57476] at e_926_16
  have hr := e_926_16
  linear_combination hr

theorem publicBatchWrapper86_f14784 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 926 71) = a (.wire 76 59) * a (.virt 14830) := by
  have c57477 := (publicBatchWrapper86_copies1796 a h).2.2.2.2.2.1
  have c57478 := (publicBatchWrapper86_copies1796 a h).2.2.2.2.2.2.1
  have c57479 := (publicBatchWrapper86_copies1796 a h).2.2.2.2.2.2.2.1
  have e_926_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row926 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_926_17
  simp only [← c57477, ← c57478, ← c57479] at e_926_17
  have hr := e_926_17
  linear_combination hr

theorem publicBatchWrapper86_f14785 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 926 75) = a (.wire 76 59) * a (.virt 14831) := by
  have c57480 := (publicBatchWrapper86_copies1796 a h).2.2.2.2.2.2.2.2.1
  have c57481 := (publicBatchWrapper86_copies1796 a h).2.2.2.2.2.2.2.2.2.1
  have c57482 := (publicBatchWrapper86_copies1796 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_926_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row926 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_926_18
  simp only [← c57480, ← c57481, ← c57482] at e_926_18
  have hr := e_926_18
  linear_combination hr

theorem publicBatchWrapper86_f14786 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 926 79) = a (.wire 76 59) * a (.virt 14832) := by
  have c57483 := (publicBatchWrapper86_copies1796 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c57484 := (publicBatchWrapper86_copies1796 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57485 := (publicBatchWrapper86_copies1796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_926_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row926 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_926_19
  simp only [← c57483, ← c57484, ← c57485] at e_926_19
  have hr := e_926_19
  linear_combination hr

theorem publicBatchWrapper86_f14787 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 927 3) = a (.wire 76 59) * a (.virt 14833) := by
  have c57486 := (publicBatchWrapper86_copies1796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57487 := (publicBatchWrapper86_copies1796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57488 := (publicBatchWrapper86_copies1796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_927_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row927 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_927_0
  simp only [← c57486, ← c57487, ← c57488] at e_927_0
  have hr := e_927_0
  linear_combination hr

theorem publicBatchWrapper86_f14788 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 927 7) = a (.wire 76 59) * a (.virt 14834) := by
  have c57489 := (publicBatchWrapper86_copies1796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57490 := (publicBatchWrapper86_copies1796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57491 := (publicBatchWrapper86_copies1796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_927_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row927 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_927_1
  simp only [← c57489, ← c57490, ← c57491] at e_927_1
  have hr := e_927_1
  linear_combination hr

theorem publicBatchWrapper86_f14789 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 927 11) = a (.wire 76 59) * a (.virt 14835) := by
  have c57492 := (publicBatchWrapper86_copies1796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57493 := (publicBatchWrapper86_copies1796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57494 := (publicBatchWrapper86_copies1796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_927_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row927 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_927_2
  simp only [← c57492, ← c57493, ← c57494] at e_927_2
  have hr := e_927_2
  linear_combination hr

theorem publicBatchWrapper86_f14790 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 927 15) = a (.wire 76 59) * a (.virt 14836) := by
  have c57495 := (publicBatchWrapper86_copies1796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57496 := (publicBatchWrapper86_copies1796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57497 := (publicBatchWrapper86_copies1796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_927_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row927 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_927_3
  simp only [← c57495, ← c57496, ← c57497] at e_927_3
  have hr := e_927_3
  linear_combination hr

theorem publicBatchWrapper86_f14791 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 927 19) = a (.wire 76 59) * a (.virt 14837) := by
  have c57498 := (publicBatchWrapper86_copies1796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57499 := (publicBatchWrapper86_copies1796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57500 := (publicBatchWrapper86_copies1796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_927_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row927 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_927_4
  simp only [← c57498, ← c57499, ← c57500] at e_927_4
  have hr := e_927_4
  linear_combination hr

theorem publicBatchWrapper86_f14792 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 927 23) = a (.wire 76 59) * a (.virt 14838) := by
  have c57501 := (publicBatchWrapper86_copies1796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57502 := (publicBatchWrapper86_copies1796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57503 := (publicBatchWrapper86_copies1796 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_927_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row927 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_927_5
  simp only [← c57501, ← c57502, ← c57503] at e_927_5
  have hr := e_927_5
  linear_combination hr

theorem publicBatchWrapper86_f14793 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 927 27) = a (.wire 76 59) * a (.virt 14839) := by
  have c57504 := (publicBatchWrapper86_copies1797 a h).1
  have c57505 := (publicBatchWrapper86_copies1797 a h).2.1
  have c57506 := (publicBatchWrapper86_copies1797 a h).2.2.1
  have e_927_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row927 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_927_6
  simp only [← c57504, ← c57505, ← c57506] at e_927_6
  have hr := e_927_6
  linear_combination hr

theorem publicBatchWrapper86_f14794 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 927 31) = a (.wire 76 59) * a (.virt 14840) := by
  have c57507 := (publicBatchWrapper86_copies1797 a h).2.2.2.1
  have c57508 := (publicBatchWrapper86_copies1797 a h).2.2.2.2.1
  have c57509 := (publicBatchWrapper86_copies1797 a h).2.2.2.2.2.1
  have e_927_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row927 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_927_7
  simp only [← c57507, ← c57508, ← c57509] at e_927_7
  have hr := e_927_7
  linear_combination hr

theorem publicBatchWrapper86_f14795 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 927 35) = a (.wire 76 59) * a (.virt 14841) := by
  have c57510 := (publicBatchWrapper86_copies1797 a h).2.2.2.2.2.2.1
  have c57511 := (publicBatchWrapper86_copies1797 a h).2.2.2.2.2.2.2.1
  have c57512 := (publicBatchWrapper86_copies1797 a h).2.2.2.2.2.2.2.2.1
  have e_927_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row927 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_927_8
  simp only [← c57510, ← c57511, ← c57512] at e_927_8
  have hr := e_927_8
  linear_combination hr

theorem publicBatchWrapper86_f14796 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 927 39) = a (.wire 76 59) * a (.virt 14842) := by
  have c57513 := (publicBatchWrapper86_copies1797 a h).2.2.2.2.2.2.2.2.2.1
  have c57514 := (publicBatchWrapper86_copies1797 a h).2.2.2.2.2.2.2.2.2.2.1
  have c57515 := (publicBatchWrapper86_copies1797 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_927_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row927 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_927_9
  simp only [← c57513, ← c57514, ← c57515] at e_927_9
  have hr := e_927_9
  linear_combination hr

theorem publicBatchWrapper86_f14797 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 927 43) = a (.wire 76 59) * a (.virt 14843) := by
  have c57516 := (publicBatchWrapper86_copies1797 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57517 := (publicBatchWrapper86_copies1797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57518 := (publicBatchWrapper86_copies1797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_927_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row927 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_927_10
  simp only [← c57516, ← c57517, ← c57518] at e_927_10
  have hr := e_927_10
  linear_combination hr

theorem publicBatchWrapper86_f14798 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 927 47) = a (.wire 76 59) * a (.virt 14844) := by
  have c57519 := (publicBatchWrapper86_copies1797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57520 := (publicBatchWrapper86_copies1797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57521 := (publicBatchWrapper86_copies1797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_927_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row927 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_927_11
  simp only [← c57519, ← c57520, ← c57521] at e_927_11
  have hr := e_927_11
  linear_combination hr

theorem publicBatchWrapper86_f14799 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 927 51) = a (.wire 76 59) * a (.virt 14845) := by
  have c57522 := (publicBatchWrapper86_copies1797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57523 := (publicBatchWrapper86_copies1797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57524 := (publicBatchWrapper86_copies1797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_927_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row927 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_927_12
  simp only [← c57522, ← c57523, ← c57524] at e_927_12
  have hr := e_927_12
  linear_combination hr

theorem publicBatchWrapper86_f14800 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 927 55) = a (.wire 76 59) * a (.virt 14846) := by
  have c57525 := (publicBatchWrapper86_copies1797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57526 := (publicBatchWrapper86_copies1797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57527 := (publicBatchWrapper86_copies1797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_927_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row927 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_927_13
  simp only [← c57525, ← c57526, ← c57527] at e_927_13
  have hr := e_927_13
  linear_combination hr

theorem publicBatchWrapper86_f14801 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 927 59) = a (.wire 76 59) * a (.virt 14847) := by
  have c57528 := (publicBatchWrapper86_copies1797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57529 := (publicBatchWrapper86_copies1797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57530 := (publicBatchWrapper86_copies1797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_927_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row927 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_927_14
  simp only [← c57528, ← c57529, ← c57530] at e_927_14
  have hr := e_927_14
  linear_combination hr

theorem publicBatchWrapper86_f14802 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 927 63) = a (.wire 76 59) * a (.virt 14848) := by
  have c57531 := (publicBatchWrapper86_copies1797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57532 := (publicBatchWrapper86_copies1797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57533 := (publicBatchWrapper86_copies1797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_927_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row927 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_927_15
  simp only [← c57531, ← c57532, ← c57533] at e_927_15
  have hr := e_927_15
  linear_combination hr

theorem publicBatchWrapper86_f14803 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 927 67) = a (.wire 76 59) * a (.virt 14849) := by
  have c57534 := (publicBatchWrapper86_copies1797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57535 := (publicBatchWrapper86_copies1797 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c57536 := (publicBatchWrapper86_copies1798 a h).1
  have e_927_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row927 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_927_16
  simp only [← c57534, ← c57535, ← c57536] at e_927_16
  have hr := e_927_16
  linear_combination hr

theorem publicBatchWrapper86_f14804 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 927 71) = a (.wire 76 59) * a (.virt 14850) := by
  have c57537 := (publicBatchWrapper86_copies1798 a h).2.1
  have c57538 := (publicBatchWrapper86_copies1798 a h).2.2.1
  have c57539 := (publicBatchWrapper86_copies1798 a h).2.2.2.1
  have e_927_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row927 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_927_17
  simp only [← c57537, ← c57538, ← c57539] at e_927_17
  have hr := e_927_17
  linear_combination hr

theorem publicBatchWrapper86_f14805 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 927 75) = a (.wire 76 59) * a (.virt 14851) := by
  have c57540 := (publicBatchWrapper86_copies1798 a h).2.2.2.2.1
  have c57541 := (publicBatchWrapper86_copies1798 a h).2.2.2.2.2.1
  have c57542 := (publicBatchWrapper86_copies1798 a h).2.2.2.2.2.2.1
  have e_927_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row927 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_927_18
  simp only [← c57540, ← c57541, ← c57542] at e_927_18
  have hr := e_927_18
  linear_combination hr

theorem publicBatchWrapper86_f14806 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 927 79) = a (.wire 76 59) * a (.virt 14852) := by
  have c57543 := (publicBatchWrapper86_copies1798 a h).2.2.2.2.2.2.2.1
  have c57544 := (publicBatchWrapper86_copies1798 a h).2.2.2.2.2.2.2.2.1
  have c57545 := (publicBatchWrapper86_copies1798 a h).2.2.2.2.2.2.2.2.2.1
  have e_927_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row927 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_927_19
  simp only [← c57543, ← c57544, ← c57545] at e_927_19
  have hr := e_927_19
  linear_combination hr

theorem publicBatchWrapper86_f14807 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 928 3) = a (.wire 76 59) * a (.virt 14853) := by
  have c57546 := (publicBatchWrapper86_copies1798 a h).2.2.2.2.2.2.2.2.2.2.1
  have c57547 := (publicBatchWrapper86_copies1798 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c57548 := (publicBatchWrapper86_copies1798 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_928_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row928 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_928_0
  simp only [← c57546, ← c57547, ← c57548] at e_928_0
  have hr := e_928_0
  linear_combination hr

theorem publicBatchWrapper86_f14808 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 928 7) = a (.wire 76 59) * a (.virt 14854) := by
  have c57549 := (publicBatchWrapper86_copies1798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57550 := (publicBatchWrapper86_copies1798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57551 := (publicBatchWrapper86_copies1798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_928_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row928 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_928_1
  simp only [← c57549, ← c57550, ← c57551] at e_928_1
  have hr := e_928_1
  linear_combination hr

theorem publicBatchWrapper86_f14809 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 928 11) = a (.wire 76 59) * a (.virt 14855) := by
  have c57552 := (publicBatchWrapper86_copies1798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57553 := (publicBatchWrapper86_copies1798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57554 := (publicBatchWrapper86_copies1798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_928_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row928 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_928_2
  simp only [← c57552, ← c57553, ← c57554] at e_928_2
  have hr := e_928_2
  linear_combination hr

theorem publicBatchWrapper86_f14810 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 928 15) = a (.wire 76 59) * a (.virt 14856) := by
  have c57555 := (publicBatchWrapper86_copies1798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57556 := (publicBatchWrapper86_copies1798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57557 := (publicBatchWrapper86_copies1798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_928_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row928 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_928_3
  simp only [← c57555, ← c57556, ← c57557] at e_928_3
  have hr := e_928_3
  linear_combination hr

theorem publicBatchWrapper86_f14811 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 928 19) = a (.wire 76 59) * a (.virt 14857) := by
  have c57558 := (publicBatchWrapper86_copies1798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57559 := (publicBatchWrapper86_copies1798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57560 := (publicBatchWrapper86_copies1798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_928_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row928 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_928_4
  simp only [← c57558, ← c57559, ← c57560] at e_928_4
  have hr := e_928_4
  linear_combination hr

theorem publicBatchWrapper86_f14812 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 928 23) = a (.wire 76 59) * a (.virt 14858) := by
  have c57561 := (publicBatchWrapper86_copies1798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57562 := (publicBatchWrapper86_copies1798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57563 := (publicBatchWrapper86_copies1798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_928_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row928 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_928_5
  simp only [← c57561, ← c57562, ← c57563] at e_928_5
  have hr := e_928_5
  linear_combination hr

theorem publicBatchWrapper86_f14813 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 928 27) = a (.wire 76 59) * a (.virt 14859) := by
  have c57564 := (publicBatchWrapper86_copies1798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57565 := (publicBatchWrapper86_copies1798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57566 := (publicBatchWrapper86_copies1798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_928_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row928 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_928_6
  simp only [← c57564, ← c57565, ← c57566] at e_928_6
  have hr := e_928_6
  linear_combination hr

theorem publicBatchWrapper86_f14814 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 928 31) = a (.wire 76 59) * a (.virt 14860) := by
  have c57567 := (publicBatchWrapper86_copies1798 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c57568 := (publicBatchWrapper86_copies1799 a h).1
  have c57569 := (publicBatchWrapper86_copies1799 a h).2.1
  have e_928_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row928 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_928_7
  simp only [← c57567, ← c57568, ← c57569] at e_928_7
  have hr := e_928_7
  linear_combination hr

theorem publicBatchWrapper86_f14815 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 928 35) = a (.wire 76 59) * a (.virt 14861) := by
  have c57570 := (publicBatchWrapper86_copies1799 a h).2.2.1
  have c57571 := (publicBatchWrapper86_copies1799 a h).2.2.2.1
  have c57572 := (publicBatchWrapper86_copies1799 a h).2.2.2.2.1
  have e_928_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row928 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_928_8
  simp only [← c57570, ← c57571, ← c57572] at e_928_8
  have hr := e_928_8
  linear_combination hr

theorem publicBatchWrapper86_f14816 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 928 39) = a (.wire 76 59) * a (.virt 14862) := by
  have c57573 := (publicBatchWrapper86_copies1799 a h).2.2.2.2.2.1
  have c57574 := (publicBatchWrapper86_copies1799 a h).2.2.2.2.2.2.1
  have c57575 := (publicBatchWrapper86_copies1799 a h).2.2.2.2.2.2.2.1
  have e_928_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row928 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_928_9
  simp only [← c57573, ← c57574, ← c57575] at e_928_9
  have hr := e_928_9
  linear_combination hr

theorem publicBatchWrapper86_f14817 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 928 43) = a (.wire 76 59) * a (.virt 14863) := by
  have c57576 := (publicBatchWrapper86_copies1799 a h).2.2.2.2.2.2.2.2.1
  have c57577 := (publicBatchWrapper86_copies1799 a h).2.2.2.2.2.2.2.2.2.1
  have c57578 := (publicBatchWrapper86_copies1799 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_928_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row928 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_928_10
  simp only [← c57576, ← c57577, ← c57578] at e_928_10
  have hr := e_928_10
  linear_combination hr

theorem publicBatchWrapper86_f14818 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 928 47) = a (.wire 76 59) * a (.virt 14864) := by
  have c57579 := (publicBatchWrapper86_copies1799 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c57580 := (publicBatchWrapper86_copies1799 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57581 := (publicBatchWrapper86_copies1799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_928_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row928 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_928_11
  simp only [← c57579, ← c57580, ← c57581] at e_928_11
  have hr := e_928_11
  linear_combination hr

theorem publicBatchWrapper86_f14819 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 928 51) = a (.wire 76 59) * a (.virt 14865) := by
  have c57582 := (publicBatchWrapper86_copies1799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57583 := (publicBatchWrapper86_copies1799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57584 := (publicBatchWrapper86_copies1799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_928_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row928 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_928_12
  simp only [← c57582, ← c57583, ← c57584] at e_928_12
  have hr := e_928_12
  linear_combination hr

theorem publicBatchWrapper86_f14820 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 928 55) = a (.wire 76 59) * a (.virt 14866) := by
  have c57585 := (publicBatchWrapper86_copies1799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57586 := (publicBatchWrapper86_copies1799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57587 := (publicBatchWrapper86_copies1799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_928_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row928 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_928_13
  simp only [← c57585, ← c57586, ← c57587] at e_928_13
  have hr := e_928_13
  linear_combination hr

theorem publicBatchWrapper86_f14821 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 928 59) = a (.wire 76 59) * a (.virt 14867) := by
  have c57588 := (publicBatchWrapper86_copies1799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57589 := (publicBatchWrapper86_copies1799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57590 := (publicBatchWrapper86_copies1799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_928_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row928 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_928_14
  simp only [← c57588, ← c57589, ← c57590] at e_928_14
  have hr := e_928_14
  linear_combination hr

theorem publicBatchWrapper86_f14822 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 928 63) = a (.wire 76 59) * a (.virt 14868) := by
  have c57591 := (publicBatchWrapper86_copies1799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57592 := (publicBatchWrapper86_copies1799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57593 := (publicBatchWrapper86_copies1799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_928_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row928 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_928_15
  simp only [← c57591, ← c57592, ← c57593] at e_928_15
  have hr := e_928_15
  linear_combination hr

theorem publicBatchWrapper86_f14823 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 928 67) = a (.wire 76 59) * a (.virt 14869) := by
  have c57594 := (publicBatchWrapper86_copies1799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57595 := (publicBatchWrapper86_copies1799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57596 := (publicBatchWrapper86_copies1799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_928_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row928 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_928_16
  simp only [← c57594, ← c57595, ← c57596] at e_928_16
  have hr := e_928_16
  linear_combination hr

theorem publicBatchWrapper86_f14824 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 928 71) = a (.wire 76 59) * a (.virt 14870) := by
  have c57597 := (publicBatchWrapper86_copies1799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57598 := (publicBatchWrapper86_copies1799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c57599 := (publicBatchWrapper86_copies1799 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_928_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row928 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_928_17
  simp only [← c57597, ← c57598, ← c57599] at e_928_17
  have hr := e_928_17
  linear_combination hr

theorem publicBatchWrapper86_f14825 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 928 75) = a (.wire 76 59) * a (.virt 14871) := by
  have c57600 := (publicBatchWrapper86_copies1800 a h).1
  have c57601 := (publicBatchWrapper86_copies1800 a h).2.1
  have c57602 := (publicBatchWrapper86_copies1800 a h).2.2.1
  have e_928_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row928 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_928_18
  simp only [← c57600, ← c57601, ← c57602] at e_928_18
  have hr := e_928_18
  linear_combination hr

end Plonky2Spec.Generated
