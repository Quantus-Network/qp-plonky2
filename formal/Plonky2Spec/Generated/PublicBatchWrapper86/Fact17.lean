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

theorem publicBatchWrapper86_f15826 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 978 79) = a (.wire 82 35) * a (.virt 16112) := by
  have c60603 := (publicBatchWrapper86_copies1893 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60604 := (publicBatchWrapper86_copies1893 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60605 := (publicBatchWrapper86_copies1893 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_978_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row978 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_978_19
  simp only [← c60603, ← c60604, ← c60605] at e_978_19
  have hr := e_978_19
  linear_combination hr

theorem publicBatchWrapper86_f15827 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 979 3) = a (.wire 82 35) * a (.virt 16113) := by
  have c60606 := (publicBatchWrapper86_copies1893 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60607 := (publicBatchWrapper86_copies1893 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c60608 := (publicBatchWrapper86_copies1894 a h).1
  have e_979_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row979 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_979_0
  simp only [← c60606, ← c60607, ← c60608] at e_979_0
  have hr := e_979_0
  linear_combination hr

theorem publicBatchWrapper86_f15828 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 979 7) = a (.wire 82 35) * a (.virt 16114) := by
  have c60609 := (publicBatchWrapper86_copies1894 a h).2.1
  have c60610 := (publicBatchWrapper86_copies1894 a h).2.2.1
  have c60611 := (publicBatchWrapper86_copies1894 a h).2.2.2.1
  have e_979_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row979 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_979_1
  simp only [← c60609, ← c60610, ← c60611] at e_979_1
  have hr := e_979_1
  linear_combination hr

theorem publicBatchWrapper86_f15829 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 979 11) = a (.wire 82 35) * a (.virt 16115) := by
  have c60612 := (publicBatchWrapper86_copies1894 a h).2.2.2.2.1
  have c60613 := (publicBatchWrapper86_copies1894 a h).2.2.2.2.2.1
  have c60614 := (publicBatchWrapper86_copies1894 a h).2.2.2.2.2.2.1
  have e_979_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row979 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_979_2
  simp only [← c60612, ← c60613, ← c60614] at e_979_2
  have hr := e_979_2
  linear_combination hr

theorem publicBatchWrapper86_f15830 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 979 15) = a (.wire 82 35) * a (.virt 16116) := by
  have c60615 := (publicBatchWrapper86_copies1894 a h).2.2.2.2.2.2.2.1
  have c60616 := (publicBatchWrapper86_copies1894 a h).2.2.2.2.2.2.2.2.1
  have c60617 := (publicBatchWrapper86_copies1894 a h).2.2.2.2.2.2.2.2.2.1
  have e_979_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row979 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_979_3
  simp only [← c60615, ← c60616, ← c60617] at e_979_3
  have hr := e_979_3
  linear_combination hr

theorem publicBatchWrapper86_f15831 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 979 19) = a (.wire 82 35) * a (.virt 16117) := by
  have c60618 := (publicBatchWrapper86_copies1894 a h).2.2.2.2.2.2.2.2.2.2.1
  have c60619 := (publicBatchWrapper86_copies1894 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c60620 := (publicBatchWrapper86_copies1894 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_979_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row979 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_979_4
  simp only [← c60618, ← c60619, ← c60620] at e_979_4
  have hr := e_979_4
  linear_combination hr

theorem publicBatchWrapper86_f15832 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 979 23) = a (.wire 82 35) * a (.virt 16118) := by
  have c60621 := (publicBatchWrapper86_copies1894 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60622 := (publicBatchWrapper86_copies1894 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60623 := (publicBatchWrapper86_copies1894 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_979_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row979 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_979_5
  simp only [← c60621, ← c60622, ← c60623] at e_979_5
  have hr := e_979_5
  linear_combination hr

theorem publicBatchWrapper86_f15833 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 979 27) = a (.wire 82 35) * a (.virt 16119) := by
  have c60624 := (publicBatchWrapper86_copies1894 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60625 := (publicBatchWrapper86_copies1894 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60626 := (publicBatchWrapper86_copies1894 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_979_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row979 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_979_6
  simp only [← c60624, ← c60625, ← c60626] at e_979_6
  have hr := e_979_6
  linear_combination hr

theorem publicBatchWrapper86_f15834 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 979 31) = a (.wire 82 35) * a (.virt 16120) := by
  have c60627 := (publicBatchWrapper86_copies1894 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60628 := (publicBatchWrapper86_copies1894 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60629 := (publicBatchWrapper86_copies1894 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_979_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row979 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_979_7
  simp only [← c60627, ← c60628, ← c60629] at e_979_7
  have hr := e_979_7
  linear_combination hr

theorem publicBatchWrapper86_f15835 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 979 35) = a (.wire 82 35) * a (.virt 16121) := by
  have c60630 := (publicBatchWrapper86_copies1894 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60631 := (publicBatchWrapper86_copies1894 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60632 := (publicBatchWrapper86_copies1894 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_979_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row979 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_979_8
  simp only [← c60630, ← c60631, ← c60632] at e_979_8
  have hr := e_979_8
  linear_combination hr

theorem publicBatchWrapper86_f15836 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 979 39) = a (.wire 82 35) * a (.virt 16122) := by
  have c60633 := (publicBatchWrapper86_copies1894 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60634 := (publicBatchWrapper86_copies1894 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60635 := (publicBatchWrapper86_copies1894 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_979_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row979 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_979_9
  simp only [← c60633, ← c60634, ← c60635] at e_979_9
  have hr := e_979_9
  linear_combination hr

theorem publicBatchWrapper86_f15837 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 979 43) = a (.wire 82 35) * a (.virt 16123) := by
  have c60636 := (publicBatchWrapper86_copies1894 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60637 := (publicBatchWrapper86_copies1894 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60638 := (publicBatchWrapper86_copies1894 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_979_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row979 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_979_10
  simp only [← c60636, ← c60637, ← c60638] at e_979_10
  have hr := e_979_10
  linear_combination hr

theorem publicBatchWrapper86_f15838 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 979 47) = a (.wire 82 35) * a (.virt 16124) := by
  have c60639 := (publicBatchWrapper86_copies1894 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c60640 := (publicBatchWrapper86_copies1895 a h).1
  have c60641 := (publicBatchWrapper86_copies1895 a h).2.1
  have e_979_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row979 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_979_11
  simp only [← c60639, ← c60640, ← c60641] at e_979_11
  have hr := e_979_11
  linear_combination hr

theorem publicBatchWrapper86_f15839 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 979 51) = a (.wire 82 35) * a (.virt 16125) := by
  have c60642 := (publicBatchWrapper86_copies1895 a h).2.2.1
  have c60643 := (publicBatchWrapper86_copies1895 a h).2.2.2.1
  have c60644 := (publicBatchWrapper86_copies1895 a h).2.2.2.2.1
  have e_979_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row979 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_979_12
  simp only [← c60642, ← c60643, ← c60644] at e_979_12
  have hr := e_979_12
  linear_combination hr

theorem publicBatchWrapper86_f15840 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 979 55) = a (.wire 82 35) * a (.virt 16126) := by
  have c60645 := (publicBatchWrapper86_copies1895 a h).2.2.2.2.2.1
  have c60646 := (publicBatchWrapper86_copies1895 a h).2.2.2.2.2.2.1
  have c60647 := (publicBatchWrapper86_copies1895 a h).2.2.2.2.2.2.2.1
  have e_979_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row979 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_979_13
  simp only [← c60645, ← c60646, ← c60647] at e_979_13
  have hr := e_979_13
  linear_combination hr

theorem publicBatchWrapper86_f15841 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 979 59) = a (.wire 82 35) * a (.virt 16127) := by
  have c60648 := (publicBatchWrapper86_copies1895 a h).2.2.2.2.2.2.2.2.1
  have c60649 := (publicBatchWrapper86_copies1895 a h).2.2.2.2.2.2.2.2.2.1
  have c60650 := (publicBatchWrapper86_copies1895 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_979_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row979 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_979_14
  simp only [← c60648, ← c60649, ← c60650] at e_979_14
  have hr := e_979_14
  linear_combination hr

theorem publicBatchWrapper86_f15842 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 979 63) = a (.wire 82 35) * a (.virt 16128) := by
  have c60651 := (publicBatchWrapper86_copies1895 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c60652 := (publicBatchWrapper86_copies1895 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60653 := (publicBatchWrapper86_copies1895 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_979_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row979 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_979_15
  simp only [← c60651, ← c60652, ← c60653] at e_979_15
  have hr := e_979_15
  linear_combination hr

theorem publicBatchWrapper86_f15843 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 979 67) = a (.wire 82 35) * a (.virt 16129) := by
  have c60654 := (publicBatchWrapper86_copies1895 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60655 := (publicBatchWrapper86_copies1895 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60656 := (publicBatchWrapper86_copies1895 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_979_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row979 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_979_16
  simp only [← c60654, ← c60655, ← c60656] at e_979_16
  have hr := e_979_16
  linear_combination hr

theorem publicBatchWrapper86_f15844 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 979 71) = a (.wire 82 35) * a (.virt 16130) := by
  have c60657 := (publicBatchWrapper86_copies1895 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60658 := (publicBatchWrapper86_copies1895 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60659 := (publicBatchWrapper86_copies1895 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_979_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row979 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_979_17
  simp only [← c60657, ← c60658, ← c60659] at e_979_17
  have hr := e_979_17
  linear_combination hr

theorem publicBatchWrapper86_f15845 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 979 75) = a (.wire 82 35) * a (.virt 16131) := by
  have c60660 := (publicBatchWrapper86_copies1895 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60661 := (publicBatchWrapper86_copies1895 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60662 := (publicBatchWrapper86_copies1895 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_979_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row979 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_979_18
  simp only [← c60660, ← c60661, ← c60662] at e_979_18
  have hr := e_979_18
  linear_combination hr

theorem publicBatchWrapper86_f15846 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 979 79) = a (.wire 82 35) * a (.virt 16132) := by
  have c60663 := (publicBatchWrapper86_copies1895 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60664 := (publicBatchWrapper86_copies1895 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60665 := (publicBatchWrapper86_copies1895 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_979_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row979 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_979_19
  simp only [← c60663, ← c60664, ← c60665] at e_979_19
  have hr := e_979_19
  linear_combination hr

theorem publicBatchWrapper86_f15847 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 980 3) = a (.wire 82 35) * a (.virt 16133) := by
  have c60666 := (publicBatchWrapper86_copies1895 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60667 := (publicBatchWrapper86_copies1895 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60668 := (publicBatchWrapper86_copies1895 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_980_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row980 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_980_0
  simp only [← c60666, ← c60667, ← c60668] at e_980_0
  have hr := e_980_0
  linear_combination hr

theorem publicBatchWrapper86_f15848 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 980 7) = a (.wire 82 35) * a (.virt 16134) := by
  have c60669 := (publicBatchWrapper86_copies1895 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60670 := (publicBatchWrapper86_copies1895 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60671 := (publicBatchWrapper86_copies1895 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_980_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row980 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_980_1
  simp only [← c60669, ← c60670, ← c60671] at e_980_1
  have hr := e_980_1
  linear_combination hr

theorem publicBatchWrapper86_f15849 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 980 11) = a (.wire 82 35) * a (.virt 16135) := by
  have c60672 := (publicBatchWrapper86_copies1896 a h).1
  have c60673 := (publicBatchWrapper86_copies1896 a h).2.1
  have c60674 := (publicBatchWrapper86_copies1896 a h).2.2.1
  have e_980_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row980 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_980_2
  simp only [← c60672, ← c60673, ← c60674] at e_980_2
  have hr := e_980_2
  linear_combination hr

theorem publicBatchWrapper86_f15850 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 980 15) = a (.wire 82 35) * a (.virt 16136) := by
  have c60675 := (publicBatchWrapper86_copies1896 a h).2.2.2.1
  have c60676 := (publicBatchWrapper86_copies1896 a h).2.2.2.2.1
  have c60677 := (publicBatchWrapper86_copies1896 a h).2.2.2.2.2.1
  have e_980_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row980 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_980_3
  simp only [← c60675, ← c60676, ← c60677] at e_980_3
  have hr := e_980_3
  linear_combination hr

theorem publicBatchWrapper86_f15851 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 980 19) = a (.wire 82 35) * a (.virt 16137) := by
  have c60678 := (publicBatchWrapper86_copies1896 a h).2.2.2.2.2.2.1
  have c60679 := (publicBatchWrapper86_copies1896 a h).2.2.2.2.2.2.2.1
  have c60680 := (publicBatchWrapper86_copies1896 a h).2.2.2.2.2.2.2.2.1
  have e_980_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row980 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_980_4
  simp only [← c60678, ← c60679, ← c60680] at e_980_4
  have hr := e_980_4
  linear_combination hr

theorem publicBatchWrapper86_f15852 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 980 23) = a (.wire 82 35) * a (.virt 16138) := by
  have c60681 := (publicBatchWrapper86_copies1896 a h).2.2.2.2.2.2.2.2.2.1
  have c60682 := (publicBatchWrapper86_copies1896 a h).2.2.2.2.2.2.2.2.2.2.1
  have c60683 := (publicBatchWrapper86_copies1896 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_980_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row980 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_980_5
  simp only [← c60681, ← c60682, ← c60683] at e_980_5
  have hr := e_980_5
  linear_combination hr

theorem publicBatchWrapper86_f15853 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 980 27) = a (.wire 82 35) * a (.virt 16139) := by
  have c60684 := (publicBatchWrapper86_copies1896 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60685 := (publicBatchWrapper86_copies1896 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60686 := (publicBatchWrapper86_copies1896 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_980_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row980 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_980_6
  simp only [← c60684, ← c60685, ← c60686] at e_980_6
  have hr := e_980_6
  linear_combination hr

theorem publicBatchWrapper86_f15854 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 980 31) = a (.wire 82 35) * a (.virt 16140) := by
  have c60687 := (publicBatchWrapper86_copies1896 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60688 := (publicBatchWrapper86_copies1896 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60689 := (publicBatchWrapper86_copies1896 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_980_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row980 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_980_7
  simp only [← c60687, ← c60688, ← c60689] at e_980_7
  have hr := e_980_7
  linear_combination hr

theorem publicBatchWrapper86_f15855 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 980 35) = a (.wire 82 35) * a (.virt 16141) := by
  have c60690 := (publicBatchWrapper86_copies1896 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60691 := (publicBatchWrapper86_copies1896 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60692 := (publicBatchWrapper86_copies1896 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_980_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row980 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_980_8
  simp only [← c60690, ← c60691, ← c60692] at e_980_8
  have hr := e_980_8
  linear_combination hr

theorem publicBatchWrapper86_f15856 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 980 39) = a (.wire 82 35) * a (.virt 16142) := by
  have c60693 := (publicBatchWrapper86_copies1896 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60694 := (publicBatchWrapper86_copies1896 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60695 := (publicBatchWrapper86_copies1896 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_980_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row980 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_980_9
  simp only [← c60693, ← c60694, ← c60695] at e_980_9
  have hr := e_980_9
  linear_combination hr

theorem publicBatchWrapper86_f15857 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 980 43) = a (.wire 82 35) * a (.virt 16143) := by
  have c60696 := (publicBatchWrapper86_copies1896 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60697 := (publicBatchWrapper86_copies1896 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60698 := (publicBatchWrapper86_copies1896 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_980_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row980 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_980_10
  simp only [← c60696, ← c60697, ← c60698] at e_980_10
  have hr := e_980_10
  linear_combination hr

theorem publicBatchWrapper86_f15858 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 980 47) = a (.wire 82 35) * a (.virt 16144) := by
  have c60699 := (publicBatchWrapper86_copies1896 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60700 := (publicBatchWrapper86_copies1896 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60701 := (publicBatchWrapper86_copies1896 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_980_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row980 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_980_11
  simp only [← c60699, ← c60700, ← c60701] at e_980_11
  have hr := e_980_11
  linear_combination hr

theorem publicBatchWrapper86_f15859 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 980 51) = a (.wire 82 35) * a (.virt 16145) := by
  have c60702 := (publicBatchWrapper86_copies1896 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60703 := (publicBatchWrapper86_copies1896 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c60704 := (publicBatchWrapper86_copies1897 a h).1
  have e_980_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row980 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_980_12
  simp only [← c60702, ← c60703, ← c60704] at e_980_12
  have hr := e_980_12
  linear_combination hr

theorem publicBatchWrapper86_f15860 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 980 55) = a (.wire 82 35) * a (.virt 16146) := by
  have c60705 := (publicBatchWrapper86_copies1897 a h).2.1
  have c60706 := (publicBatchWrapper86_copies1897 a h).2.2.1
  have c60707 := (publicBatchWrapper86_copies1897 a h).2.2.2.1
  have e_980_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row980 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_980_13
  simp only [← c60705, ← c60706, ← c60707] at e_980_13
  have hr := e_980_13
  linear_combination hr

theorem publicBatchWrapper86_f15861 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 980 59) = a (.wire 82 35) * a (.virt 16147) := by
  have c60708 := (publicBatchWrapper86_copies1897 a h).2.2.2.2.1
  have c60709 := (publicBatchWrapper86_copies1897 a h).2.2.2.2.2.1
  have c60710 := (publicBatchWrapper86_copies1897 a h).2.2.2.2.2.2.1
  have e_980_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row980 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_980_14
  simp only [← c60708, ← c60709, ← c60710] at e_980_14
  have hr := e_980_14
  linear_combination hr

theorem publicBatchWrapper86_f15862 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 980 63) = a (.wire 82 35) * a (.virt 16148) := by
  have c60711 := (publicBatchWrapper86_copies1897 a h).2.2.2.2.2.2.2.1
  have c60712 := (publicBatchWrapper86_copies1897 a h).2.2.2.2.2.2.2.2.1
  have c60713 := (publicBatchWrapper86_copies1897 a h).2.2.2.2.2.2.2.2.2.1
  have e_980_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row980 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_980_15
  simp only [← c60711, ← c60712, ← c60713] at e_980_15
  have hr := e_980_15
  linear_combination hr

theorem publicBatchWrapper86_f15863 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 980 67) = a (.wire 82 35) * a (.virt 16149) := by
  have c60714 := (publicBatchWrapper86_copies1897 a h).2.2.2.2.2.2.2.2.2.2.1
  have c60715 := (publicBatchWrapper86_copies1897 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c60716 := (publicBatchWrapper86_copies1897 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_980_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row980 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_980_16
  simp only [← c60714, ← c60715, ← c60716] at e_980_16
  have hr := e_980_16
  linear_combination hr

theorem publicBatchWrapper86_f15864 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 980 71) = a (.wire 82 35) * a (.virt 16150) := by
  have c60717 := (publicBatchWrapper86_copies1897 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60718 := (publicBatchWrapper86_copies1897 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60719 := (publicBatchWrapper86_copies1897 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_980_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row980 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_980_17
  simp only [← c60717, ← c60718, ← c60719] at e_980_17
  have hr := e_980_17
  linear_combination hr

theorem publicBatchWrapper86_f15865 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 980 75) = a (.wire 82 35) * a (.virt 16151) := by
  have c60720 := (publicBatchWrapper86_copies1897 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60721 := (publicBatchWrapper86_copies1897 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60722 := (publicBatchWrapper86_copies1897 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_980_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row980 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_980_18
  simp only [← c60720, ← c60721, ← c60722] at e_980_18
  have hr := e_980_18
  linear_combination hr

theorem publicBatchWrapper86_f15866 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 980 79) = a (.wire 82 35) * a (.virt 16152) := by
  have c60723 := (publicBatchWrapper86_copies1897 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60724 := (publicBatchWrapper86_copies1897 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60725 := (publicBatchWrapper86_copies1897 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_980_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row980 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_980_19
  simp only [← c60723, ← c60724, ← c60725] at e_980_19
  have hr := e_980_19
  linear_combination hr

theorem publicBatchWrapper86_f15867 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 981 3) = a (.wire 82 35) * a (.virt 16153) := by
  have c60726 := (publicBatchWrapper86_copies1897 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60727 := (publicBatchWrapper86_copies1897 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60728 := (publicBatchWrapper86_copies1897 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_981_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row981 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_981_0
  simp only [← c60726, ← c60727, ← c60728] at e_981_0
  have hr := e_981_0
  linear_combination hr

theorem publicBatchWrapper86_f15868 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 981 7) = a (.wire 82 35) * a (.virt 16154) := by
  have c60729 := (publicBatchWrapper86_copies1897 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60730 := (publicBatchWrapper86_copies1897 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60731 := (publicBatchWrapper86_copies1897 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_981_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row981 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_981_1
  simp only [← c60729, ← c60730, ← c60731] at e_981_1
  have hr := e_981_1
  linear_combination hr

theorem publicBatchWrapper86_f15869 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 981 11) = a (.wire 82 35) * a (.virt 16155) := by
  have c60732 := (publicBatchWrapper86_copies1897 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60733 := (publicBatchWrapper86_copies1897 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60734 := (publicBatchWrapper86_copies1897 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_981_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row981 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_981_2
  simp only [← c60732, ← c60733, ← c60734] at e_981_2
  have hr := e_981_2
  linear_combination hr

theorem publicBatchWrapper86_f15870 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 981 15) = a (.wire 82 35) * a (.virt 16156) := by
  have c60735 := (publicBatchWrapper86_copies1897 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c60736 := (publicBatchWrapper86_copies1898 a h).1
  have c60737 := (publicBatchWrapper86_copies1898 a h).2.1
  have e_981_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row981 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_981_3
  simp only [← c60735, ← c60736, ← c60737] at e_981_3
  have hr := e_981_3
  linear_combination hr

theorem publicBatchWrapper86_f15871 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 981 19) = a (.wire 82 35) * a (.virt 16157) := by
  have c60738 := (publicBatchWrapper86_copies1898 a h).2.2.1
  have c60739 := (publicBatchWrapper86_copies1898 a h).2.2.2.1
  have c60740 := (publicBatchWrapper86_copies1898 a h).2.2.2.2.1
  have e_981_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row981 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_981_4
  simp only [← c60738, ← c60739, ← c60740] at e_981_4
  have hr := e_981_4
  linear_combination hr

theorem publicBatchWrapper86_f15872 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 981 23) = a (.wire 82 35) * a (.virt 16158) := by
  have c60741 := (publicBatchWrapper86_copies1898 a h).2.2.2.2.2.1
  have c60742 := (publicBatchWrapper86_copies1898 a h).2.2.2.2.2.2.1
  have c60743 := (publicBatchWrapper86_copies1898 a h).2.2.2.2.2.2.2.1
  have e_981_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row981 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_981_5
  simp only [← c60741, ← c60742, ← c60743] at e_981_5
  have hr := e_981_5
  linear_combination hr

theorem publicBatchWrapper86_f15873 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 981 27) = a (.wire 82 35) * a (.virt 16159) := by
  have c60744 := (publicBatchWrapper86_copies1898 a h).2.2.2.2.2.2.2.2.1
  have c60745 := (publicBatchWrapper86_copies1898 a h).2.2.2.2.2.2.2.2.2.1
  have c60746 := (publicBatchWrapper86_copies1898 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_981_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row981 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_981_6
  simp only [← c60744, ← c60745, ← c60746] at e_981_6
  have hr := e_981_6
  linear_combination hr

theorem publicBatchWrapper86_f15874 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 981 31) = a (.wire 82 35) * a (.virt 16160) := by
  have c60747 := (publicBatchWrapper86_copies1898 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c60748 := (publicBatchWrapper86_copies1898 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60749 := (publicBatchWrapper86_copies1898 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_981_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row981 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_981_7
  simp only [← c60747, ← c60748, ← c60749] at e_981_7
  have hr := e_981_7
  linear_combination hr

theorem publicBatchWrapper86_f15875 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 981 35) = a (.wire 82 35) * a (.virt 16161) := by
  have c60750 := (publicBatchWrapper86_copies1898 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60751 := (publicBatchWrapper86_copies1898 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60752 := (publicBatchWrapper86_copies1898 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_981_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row981 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_981_8
  simp only [← c60750, ← c60751, ← c60752] at e_981_8
  have hr := e_981_8
  linear_combination hr

theorem publicBatchWrapper86_f15876 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 981 39) = a (.wire 82 35) * a (.virt 16162) := by
  have c60753 := (publicBatchWrapper86_copies1898 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60754 := (publicBatchWrapper86_copies1898 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60755 := (publicBatchWrapper86_copies1898 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_981_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row981 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_981_9
  simp only [← c60753, ← c60754, ← c60755] at e_981_9
  have hr := e_981_9
  linear_combination hr

theorem publicBatchWrapper86_f15877 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 981 43) = a (.wire 82 35) * a (.virt 16163) := by
  have c60756 := (publicBatchWrapper86_copies1898 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60757 := (publicBatchWrapper86_copies1898 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60758 := (publicBatchWrapper86_copies1898 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_981_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row981 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_981_10
  simp only [← c60756, ← c60757, ← c60758] at e_981_10
  have hr := e_981_10
  linear_combination hr

theorem publicBatchWrapper86_f15878 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 981 47) = a (.wire 82 35) * a (.virt 16164) := by
  have c60759 := (publicBatchWrapper86_copies1898 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60760 := (publicBatchWrapper86_copies1898 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60761 := (publicBatchWrapper86_copies1898 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_981_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row981 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_981_11
  simp only [← c60759, ← c60760, ← c60761] at e_981_11
  have hr := e_981_11
  linear_combination hr

theorem publicBatchWrapper86_f15879 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 981 51) = a (.wire 82 35) * a (.virt 16165) := by
  have c60762 := (publicBatchWrapper86_copies1898 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60763 := (publicBatchWrapper86_copies1898 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60764 := (publicBatchWrapper86_copies1898 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_981_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row981 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_981_12
  simp only [← c60762, ← c60763, ← c60764] at e_981_12
  have hr := e_981_12
  linear_combination hr

theorem publicBatchWrapper86_f15880 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 981 55) = a (.wire 82 35) * a (.virt 16166) := by
  have c60765 := (publicBatchWrapper86_copies1898 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60766 := (publicBatchWrapper86_copies1898 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60767 := (publicBatchWrapper86_copies1898 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_981_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row981 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_981_13
  simp only [← c60765, ← c60766, ← c60767] at e_981_13
  have hr := e_981_13
  linear_combination hr

theorem publicBatchWrapper86_f15881 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 981 59) = a (.wire 82 35) * a (.virt 16167) := by
  have c60768 := (publicBatchWrapper86_copies1899 a h).1
  have c60769 := (publicBatchWrapper86_copies1899 a h).2.1
  have c60770 := (publicBatchWrapper86_copies1899 a h).2.2.1
  have e_981_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row981 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_981_14
  simp only [← c60768, ← c60769, ← c60770] at e_981_14
  have hr := e_981_14
  linear_combination hr

theorem publicBatchWrapper86_f15882 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 981 63) = a (.wire 82 35) * a (.virt 16168) := by
  have c60771 := (publicBatchWrapper86_copies1899 a h).2.2.2.1
  have c60772 := (publicBatchWrapper86_copies1899 a h).2.2.2.2.1
  have c60773 := (publicBatchWrapper86_copies1899 a h).2.2.2.2.2.1
  have e_981_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row981 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_981_15
  simp only [← c60771, ← c60772, ← c60773] at e_981_15
  have hr := e_981_15
  linear_combination hr

theorem publicBatchWrapper86_f15883 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 981 67) = a (.wire 82 35) * a (.virt 16169) := by
  have c60774 := (publicBatchWrapper86_copies1899 a h).2.2.2.2.2.2.1
  have c60775 := (publicBatchWrapper86_copies1899 a h).2.2.2.2.2.2.2.1
  have c60776 := (publicBatchWrapper86_copies1899 a h).2.2.2.2.2.2.2.2.1
  have e_981_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row981 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_981_16
  simp only [← c60774, ← c60775, ← c60776] at e_981_16
  have hr := e_981_16
  linear_combination hr

theorem publicBatchWrapper86_f15884 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 981 71) = a (.wire 82 71) * a (.virt 16210) := by
  have c60777 := (publicBatchWrapper86_copies1899 a h).2.2.2.2.2.2.2.2.2.1
  have c60778 := (publicBatchWrapper86_copies1899 a h).2.2.2.2.2.2.2.2.2.2.1
  have c60779 := (publicBatchWrapper86_copies1899 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_981_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row981 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_981_17
  simp only [← c60777, ← c60778, ← c60779] at e_981_17
  have hr := e_981_17
  linear_combination hr

theorem publicBatchWrapper86_f15885 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 981 75) = a (.wire 82 71) * a (.virt 16211) := by
  have c60780 := (publicBatchWrapper86_copies1899 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60781 := (publicBatchWrapper86_copies1899 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60782 := (publicBatchWrapper86_copies1899 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_981_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row981 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_981_18
  simp only [← c60780, ← c60781, ← c60782] at e_981_18
  have hr := e_981_18
  linear_combination hr

theorem publicBatchWrapper86_f15886 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 981 79) = a (.wire 82 71) * a (.virt 16212) := by
  have c60783 := (publicBatchWrapper86_copies1899 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60784 := (publicBatchWrapper86_copies1899 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60785 := (publicBatchWrapper86_copies1899 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_981_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row981 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_981_19
  simp only [← c60783, ← c60784, ← c60785] at e_981_19
  have hr := e_981_19
  linear_combination hr

theorem publicBatchWrapper86_f15887 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 982 3) = a (.wire 82 71) * a (.virt 16213) := by
  have c60786 := (publicBatchWrapper86_copies1899 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60787 := (publicBatchWrapper86_copies1899 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60788 := (publicBatchWrapper86_copies1899 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_982_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row982 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_982_0
  simp only [← c60786, ← c60787, ← c60788] at e_982_0
  have hr := e_982_0
  linear_combination hr

theorem publicBatchWrapper86_f15888 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 982 7) = a (.wire 82 71) * a (.virt 16214) := by
  have c60789 := (publicBatchWrapper86_copies1899 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60790 := (publicBatchWrapper86_copies1899 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60791 := (publicBatchWrapper86_copies1899 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_982_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row982 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_982_1
  simp only [← c60789, ← c60790, ← c60791] at e_982_1
  have hr := e_982_1
  linear_combination hr

theorem publicBatchWrapper86_f15889 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 982 11) = a (.wire 82 71) * a (.virt 16215) := by
  have c60792 := (publicBatchWrapper86_copies1899 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60793 := (publicBatchWrapper86_copies1899 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60794 := (publicBatchWrapper86_copies1899 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_982_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row982 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_982_2
  simp only [← c60792, ← c60793, ← c60794] at e_982_2
  have hr := e_982_2
  linear_combination hr

theorem publicBatchWrapper86_f15890 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 982 15) = a (.wire 82 71) * a (.virt 16216) := by
  have c60795 := (publicBatchWrapper86_copies1899 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60796 := (publicBatchWrapper86_copies1899 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60797 := (publicBatchWrapper86_copies1899 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_982_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row982 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_982_3
  simp only [← c60795, ← c60796, ← c60797] at e_982_3
  have hr := e_982_3
  linear_combination hr

theorem publicBatchWrapper86_f15891 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 982 19) = a (.wire 82 71) * a (.virt 16217) := by
  have c60798 := (publicBatchWrapper86_copies1899 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60799 := (publicBatchWrapper86_copies1899 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c60800 := (publicBatchWrapper86_copies1900 a h).1
  have e_982_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row982 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_982_4
  simp only [← c60798, ← c60799, ← c60800] at e_982_4
  have hr := e_982_4
  linear_combination hr

theorem publicBatchWrapper86_f15892 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 982 23) = a (.wire 82 71) * a (.virt 16218) := by
  have c60801 := (publicBatchWrapper86_copies1900 a h).2.1
  have c60802 := (publicBatchWrapper86_copies1900 a h).2.2.1
  have c60803 := (publicBatchWrapper86_copies1900 a h).2.2.2.1
  have e_982_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row982 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_982_5
  simp only [← c60801, ← c60802, ← c60803] at e_982_5
  have hr := e_982_5
  linear_combination hr

theorem publicBatchWrapper86_f15893 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 982 27) = a (.wire 82 71) * a (.virt 16219) := by
  have c60804 := (publicBatchWrapper86_copies1900 a h).2.2.2.2.1
  have c60805 := (publicBatchWrapper86_copies1900 a h).2.2.2.2.2.1
  have c60806 := (publicBatchWrapper86_copies1900 a h).2.2.2.2.2.2.1
  have e_982_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row982 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_982_6
  simp only [← c60804, ← c60805, ← c60806] at e_982_6
  have hr := e_982_6
  linear_combination hr

theorem publicBatchWrapper86_f15894 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 982 31) = a (.wire 82 71) * a (.virt 16220) := by
  have c60807 := (publicBatchWrapper86_copies1900 a h).2.2.2.2.2.2.2.1
  have c60808 := (publicBatchWrapper86_copies1900 a h).2.2.2.2.2.2.2.2.1
  have c60809 := (publicBatchWrapper86_copies1900 a h).2.2.2.2.2.2.2.2.2.1
  have e_982_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row982 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_982_7
  simp only [← c60807, ← c60808, ← c60809] at e_982_7
  have hr := e_982_7
  linear_combination hr

theorem publicBatchWrapper86_f15895 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 982 35) = a (.wire 82 71) * a (.virt 16221) := by
  have c60810 := (publicBatchWrapper86_copies1900 a h).2.2.2.2.2.2.2.2.2.2.1
  have c60811 := (publicBatchWrapper86_copies1900 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c60812 := (publicBatchWrapper86_copies1900 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_982_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row982 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_982_8
  simp only [← c60810, ← c60811, ← c60812] at e_982_8
  have hr := e_982_8
  linear_combination hr

theorem publicBatchWrapper86_f15896 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 982 39) = a (.wire 82 71) * a (.virt 16222) := by
  have c60813 := (publicBatchWrapper86_copies1900 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60814 := (publicBatchWrapper86_copies1900 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60815 := (publicBatchWrapper86_copies1900 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_982_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row982 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_982_9
  simp only [← c60813, ← c60814, ← c60815] at e_982_9
  have hr := e_982_9
  linear_combination hr

theorem publicBatchWrapper86_f15897 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 982 43) = a (.wire 82 71) * a (.virt 16223) := by
  have c60816 := (publicBatchWrapper86_copies1900 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60817 := (publicBatchWrapper86_copies1900 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60818 := (publicBatchWrapper86_copies1900 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_982_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row982 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_982_10
  simp only [← c60816, ← c60817, ← c60818] at e_982_10
  have hr := e_982_10
  linear_combination hr

theorem publicBatchWrapper86_f15898 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 982 47) = a (.wire 82 71) * a (.virt 16224) := by
  have c60819 := (publicBatchWrapper86_copies1900 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60820 := (publicBatchWrapper86_copies1900 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60821 := (publicBatchWrapper86_copies1900 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_982_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row982 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_982_11
  simp only [← c60819, ← c60820, ← c60821] at e_982_11
  have hr := e_982_11
  linear_combination hr

theorem publicBatchWrapper86_f15899 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 982 51) = a (.wire 82 71) * a (.virt 16225) := by
  have c60822 := (publicBatchWrapper86_copies1900 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60823 := (publicBatchWrapper86_copies1900 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60824 := (publicBatchWrapper86_copies1900 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_982_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row982 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_982_12
  simp only [← c60822, ← c60823, ← c60824] at e_982_12
  have hr := e_982_12
  linear_combination hr

theorem publicBatchWrapper86_f15900 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 982 55) = a (.wire 82 71) * a (.virt 16226) := by
  have c60825 := (publicBatchWrapper86_copies1900 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60826 := (publicBatchWrapper86_copies1900 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60827 := (publicBatchWrapper86_copies1900 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_982_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row982 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_982_13
  simp only [← c60825, ← c60826, ← c60827] at e_982_13
  have hr := e_982_13
  linear_combination hr

theorem publicBatchWrapper86_f15901 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 982 59) = a (.wire 82 71) * a (.virt 16227) := by
  have c60828 := (publicBatchWrapper86_copies1900 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60829 := (publicBatchWrapper86_copies1900 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60830 := (publicBatchWrapper86_copies1900 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_982_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row982 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_982_14
  simp only [← c60828, ← c60829, ← c60830] at e_982_14
  have hr := e_982_14
  linear_combination hr

theorem publicBatchWrapper86_f15902 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 982 63) = a (.wire 82 71) * a (.virt 16228) := by
  have c60831 := (publicBatchWrapper86_copies1900 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c60832 := (publicBatchWrapper86_copies1901 a h).1
  have c60833 := (publicBatchWrapper86_copies1901 a h).2.1
  have e_982_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row982 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_982_15
  simp only [← c60831, ← c60832, ← c60833] at e_982_15
  have hr := e_982_15
  linear_combination hr

theorem publicBatchWrapper86_f15903 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 982 67) = a (.wire 82 71) * a (.virt 16229) := by
  have c60834 := (publicBatchWrapper86_copies1901 a h).2.2.1
  have c60835 := (publicBatchWrapper86_copies1901 a h).2.2.2.1
  have c60836 := (publicBatchWrapper86_copies1901 a h).2.2.2.2.1
  have e_982_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row982 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_982_16
  simp only [← c60834, ← c60835, ← c60836] at e_982_16
  have hr := e_982_16
  linear_combination hr

theorem publicBatchWrapper86_f15904 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 982 71) = a (.wire 82 71) * a (.virt 16230) := by
  have c60837 := (publicBatchWrapper86_copies1901 a h).2.2.2.2.2.1
  have c60838 := (publicBatchWrapper86_copies1901 a h).2.2.2.2.2.2.1
  have c60839 := (publicBatchWrapper86_copies1901 a h).2.2.2.2.2.2.2.1
  have e_982_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row982 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_982_17
  simp only [← c60837, ← c60838, ← c60839] at e_982_17
  have hr := e_982_17
  linear_combination hr

theorem publicBatchWrapper86_f15905 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 982 75) = a (.wire 82 71) * a (.virt 16231) := by
  have c60840 := (publicBatchWrapper86_copies1901 a h).2.2.2.2.2.2.2.2.1
  have c60841 := (publicBatchWrapper86_copies1901 a h).2.2.2.2.2.2.2.2.2.1
  have c60842 := (publicBatchWrapper86_copies1901 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_982_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row982 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_982_18
  simp only [← c60840, ← c60841, ← c60842] at e_982_18
  have hr := e_982_18
  linear_combination hr

theorem publicBatchWrapper86_f15906 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 982 79) = a (.wire 82 71) * a (.virt 16232) := by
  have c60843 := (publicBatchWrapper86_copies1901 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c60844 := (publicBatchWrapper86_copies1901 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60845 := (publicBatchWrapper86_copies1901 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_982_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row982 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_982_19
  simp only [← c60843, ← c60844, ← c60845] at e_982_19
  have hr := e_982_19
  linear_combination hr

theorem publicBatchWrapper86_f15907 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 983 3) = a (.wire 82 71) * a (.virt 16233) := by
  have c60846 := (publicBatchWrapper86_copies1901 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60847 := (publicBatchWrapper86_copies1901 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60848 := (publicBatchWrapper86_copies1901 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_983_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row983 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_983_0
  simp only [← c60846, ← c60847, ← c60848] at e_983_0
  have hr := e_983_0
  linear_combination hr

theorem publicBatchWrapper86_f15908 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 983 7) = a (.wire 82 71) * a (.virt 16234) := by
  have c60849 := (publicBatchWrapper86_copies1901 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60850 := (publicBatchWrapper86_copies1901 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60851 := (publicBatchWrapper86_copies1901 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_983_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row983 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_983_1
  simp only [← c60849, ← c60850, ← c60851] at e_983_1
  have hr := e_983_1
  linear_combination hr

theorem publicBatchWrapper86_f15909 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 983 11) = a (.wire 82 71) * a (.virt 16235) := by
  have c60852 := (publicBatchWrapper86_copies1901 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60853 := (publicBatchWrapper86_copies1901 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60854 := (publicBatchWrapper86_copies1901 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_983_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row983 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_983_2
  simp only [← c60852, ← c60853, ← c60854] at e_983_2
  have hr := e_983_2
  linear_combination hr

theorem publicBatchWrapper86_f15910 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 983 15) = a (.wire 82 71) * a (.virt 16236) := by
  have c60855 := (publicBatchWrapper86_copies1901 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60856 := (publicBatchWrapper86_copies1901 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60857 := (publicBatchWrapper86_copies1901 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_983_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row983 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_983_3
  simp only [← c60855, ← c60856, ← c60857] at e_983_3
  have hr := e_983_3
  linear_combination hr

theorem publicBatchWrapper86_f15911 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 983 19) = a (.wire 82 71) * a (.virt 16237) := by
  have c60858 := (publicBatchWrapper86_copies1901 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60859 := (publicBatchWrapper86_copies1901 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60860 := (publicBatchWrapper86_copies1901 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_983_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row983 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_983_4
  simp only [← c60858, ← c60859, ← c60860] at e_983_4
  have hr := e_983_4
  linear_combination hr

theorem publicBatchWrapper86_f15912 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 983 23) = a (.wire 82 71) * a (.virt 16238) := by
  have c60861 := (publicBatchWrapper86_copies1901 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60862 := (publicBatchWrapper86_copies1901 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60863 := (publicBatchWrapper86_copies1901 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_983_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row983 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_983_5
  simp only [← c60861, ← c60862, ← c60863] at e_983_5
  have hr := e_983_5
  linear_combination hr

theorem publicBatchWrapper86_f15913 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 983 27) = a (.wire 82 71) * a (.virt 16239) := by
  have c60864 := (publicBatchWrapper86_copies1902 a h).1
  have c60865 := (publicBatchWrapper86_copies1902 a h).2.1
  have c60866 := (publicBatchWrapper86_copies1902 a h).2.2.1
  have e_983_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row983 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_983_6
  simp only [← c60864, ← c60865, ← c60866] at e_983_6
  have hr := e_983_6
  linear_combination hr

theorem publicBatchWrapper86_f15914 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 983 31) = a (.wire 82 71) * a (.virt 16240) := by
  have c60867 := (publicBatchWrapper86_copies1902 a h).2.2.2.1
  have c60868 := (publicBatchWrapper86_copies1902 a h).2.2.2.2.1
  have c60869 := (publicBatchWrapper86_copies1902 a h).2.2.2.2.2.1
  have e_983_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row983 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_983_7
  simp only [← c60867, ← c60868, ← c60869] at e_983_7
  have hr := e_983_7
  linear_combination hr

theorem publicBatchWrapper86_f15915 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 983 35) = a (.wire 82 71) * a (.virt 16241) := by
  have c60870 := (publicBatchWrapper86_copies1902 a h).2.2.2.2.2.2.1
  have c60871 := (publicBatchWrapper86_copies1902 a h).2.2.2.2.2.2.2.1
  have c60872 := (publicBatchWrapper86_copies1902 a h).2.2.2.2.2.2.2.2.1
  have e_983_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row983 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_983_8
  simp only [← c60870, ← c60871, ← c60872] at e_983_8
  have hr := e_983_8
  linear_combination hr

theorem publicBatchWrapper86_f15916 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 983 39) = a (.wire 82 71) * a (.virt 16242) := by
  have c60873 := (publicBatchWrapper86_copies1902 a h).2.2.2.2.2.2.2.2.2.1
  have c60874 := (publicBatchWrapper86_copies1902 a h).2.2.2.2.2.2.2.2.2.2.1
  have c60875 := (publicBatchWrapper86_copies1902 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_983_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row983 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_983_9
  simp only [← c60873, ← c60874, ← c60875] at e_983_9
  have hr := e_983_9
  linear_combination hr

theorem publicBatchWrapper86_f15917 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 983 43) = a (.wire 82 71) * a (.virt 16243) := by
  have c60876 := (publicBatchWrapper86_copies1902 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60877 := (publicBatchWrapper86_copies1902 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60878 := (publicBatchWrapper86_copies1902 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_983_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row983 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_983_10
  simp only [← c60876, ← c60877, ← c60878] at e_983_10
  have hr := e_983_10
  linear_combination hr

theorem publicBatchWrapper86_f15918 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 983 47) = a (.wire 82 71) * a (.virt 16244) := by
  have c60879 := (publicBatchWrapper86_copies1902 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60880 := (publicBatchWrapper86_copies1902 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60881 := (publicBatchWrapper86_copies1902 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_983_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row983 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_983_11
  simp only [← c60879, ← c60880, ← c60881] at e_983_11
  have hr := e_983_11
  linear_combination hr

theorem publicBatchWrapper86_f15919 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 983 51) = a (.wire 82 71) * a (.virt 16245) := by
  have c60882 := (publicBatchWrapper86_copies1902 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60883 := (publicBatchWrapper86_copies1902 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60884 := (publicBatchWrapper86_copies1902 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_983_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row983 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_983_12
  simp only [← c60882, ← c60883, ← c60884] at e_983_12
  have hr := e_983_12
  linear_combination hr

theorem publicBatchWrapper86_f15920 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 983 55) = a (.wire 82 71) * a (.virt 16246) := by
  have c60885 := (publicBatchWrapper86_copies1902 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60886 := (publicBatchWrapper86_copies1902 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60887 := (publicBatchWrapper86_copies1902 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_983_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row983 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_983_13
  simp only [← c60885, ← c60886, ← c60887] at e_983_13
  have hr := e_983_13
  linear_combination hr

theorem publicBatchWrapper86_f15921 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 983 59) = a (.wire 82 71) * a (.virt 16247) := by
  have c60888 := (publicBatchWrapper86_copies1902 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60889 := (publicBatchWrapper86_copies1902 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60890 := (publicBatchWrapper86_copies1902 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_983_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row983 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_983_14
  simp only [← c60888, ← c60889, ← c60890] at e_983_14
  have hr := e_983_14
  linear_combination hr

theorem publicBatchWrapper86_f15922 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 983 63) = a (.wire 82 71) * a (.virt 16248) := by
  have c60891 := (publicBatchWrapper86_copies1902 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60892 := (publicBatchWrapper86_copies1902 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60893 := (publicBatchWrapper86_copies1902 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_983_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row983 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_983_15
  simp only [← c60891, ← c60892, ← c60893] at e_983_15
  have hr := e_983_15
  linear_combination hr

theorem publicBatchWrapper86_f15923 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 983 67) = a (.wire 82 71) * a (.virt 16249) := by
  have c60894 := (publicBatchWrapper86_copies1902 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60895 := (publicBatchWrapper86_copies1902 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c60896 := (publicBatchWrapper86_copies1903 a h).1
  have e_983_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row983 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_983_16
  simp only [← c60894, ← c60895, ← c60896] at e_983_16
  have hr := e_983_16
  linear_combination hr

theorem publicBatchWrapper86_f15924 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 983 71) = a (.wire 82 71) * a (.virt 16250) := by
  have c60897 := (publicBatchWrapper86_copies1903 a h).2.1
  have c60898 := (publicBatchWrapper86_copies1903 a h).2.2.1
  have c60899 := (publicBatchWrapper86_copies1903 a h).2.2.2.1
  have e_983_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row983 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_983_17
  simp only [← c60897, ← c60898, ← c60899] at e_983_17
  have hr := e_983_17
  linear_combination hr

theorem publicBatchWrapper86_f15925 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 983 75) = a (.wire 82 71) * a (.virt 16251) := by
  have c60900 := (publicBatchWrapper86_copies1903 a h).2.2.2.2.1
  have c60901 := (publicBatchWrapper86_copies1903 a h).2.2.2.2.2.1
  have c60902 := (publicBatchWrapper86_copies1903 a h).2.2.2.2.2.2.1
  have e_983_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row983 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_983_18
  simp only [← c60900, ← c60901, ← c60902] at e_983_18
  have hr := e_983_18
  linear_combination hr

theorem publicBatchWrapper86_f15926 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 983 79) = a (.wire 82 71) * a (.virt 16252) := by
  have c60903 := (publicBatchWrapper86_copies1903 a h).2.2.2.2.2.2.2.1
  have c60904 := (publicBatchWrapper86_copies1903 a h).2.2.2.2.2.2.2.2.1
  have c60905 := (publicBatchWrapper86_copies1903 a h).2.2.2.2.2.2.2.2.2.1
  have e_983_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row983 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_983_19
  simp only [← c60903, ← c60904, ← c60905] at e_983_19
  have hr := e_983_19
  linear_combination hr

theorem publicBatchWrapper86_f15927 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 984 3) = a (.wire 82 71) * a (.virt 16253) := by
  have c60906 := (publicBatchWrapper86_copies1903 a h).2.2.2.2.2.2.2.2.2.2.1
  have c60907 := (publicBatchWrapper86_copies1903 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c60908 := (publicBatchWrapper86_copies1903 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_984_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row984 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_984_0
  simp only [← c60906, ← c60907, ← c60908] at e_984_0
  have hr := e_984_0
  linear_combination hr

theorem publicBatchWrapper86_f15928 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 984 7) = a (.wire 82 71) * a (.virt 16254) := by
  have c60909 := (publicBatchWrapper86_copies1903 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60910 := (publicBatchWrapper86_copies1903 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60911 := (publicBatchWrapper86_copies1903 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_984_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row984 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_984_1
  simp only [← c60909, ← c60910, ← c60911] at e_984_1
  have hr := e_984_1
  linear_combination hr

theorem publicBatchWrapper86_f15929 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 984 11) = a (.wire 82 71) * a (.virt 16255) := by
  have c60912 := (publicBatchWrapper86_copies1903 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60913 := (publicBatchWrapper86_copies1903 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60914 := (publicBatchWrapper86_copies1903 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_984_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row984 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_984_2
  simp only [← c60912, ← c60913, ← c60914] at e_984_2
  have hr := e_984_2
  linear_combination hr

theorem publicBatchWrapper86_f15930 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 984 15) = a (.wire 82 71) * a (.virt 16256) := by
  have c60915 := (publicBatchWrapper86_copies1903 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60916 := (publicBatchWrapper86_copies1903 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60917 := (publicBatchWrapper86_copies1903 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_984_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row984 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_984_3
  simp only [← c60915, ← c60916, ← c60917] at e_984_3
  have hr := e_984_3
  linear_combination hr

theorem publicBatchWrapper86_f15931 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 984 19) = a (.wire 82 71) * a (.virt 16257) := by
  have c60918 := (publicBatchWrapper86_copies1903 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60919 := (publicBatchWrapper86_copies1903 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60920 := (publicBatchWrapper86_copies1903 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_984_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row984 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_984_4
  simp only [← c60918, ← c60919, ← c60920] at e_984_4
  have hr := e_984_4
  linear_combination hr

theorem publicBatchWrapper86_f15932 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 984 23) = a (.wire 82 71) * a (.virt 16258) := by
  have c60921 := (publicBatchWrapper86_copies1903 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60922 := (publicBatchWrapper86_copies1903 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60923 := (publicBatchWrapper86_copies1903 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_984_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row984 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_984_5
  simp only [← c60921, ← c60922, ← c60923] at e_984_5
  have hr := e_984_5
  linear_combination hr

theorem publicBatchWrapper86_f15933 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 984 27) = a (.wire 82 71) * a (.virt 16259) := by
  have c60924 := (publicBatchWrapper86_copies1903 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60925 := (publicBatchWrapper86_copies1903 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60926 := (publicBatchWrapper86_copies1903 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_984_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row984 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_984_6
  simp only [← c60924, ← c60925, ← c60926] at e_984_6
  have hr := e_984_6
  linear_combination hr

theorem publicBatchWrapper86_f15934 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 984 31) = a (.wire 82 71) * a (.virt 16260) := by
  have c60927 := (publicBatchWrapper86_copies1903 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c60928 := (publicBatchWrapper86_copies1904 a h).1
  have c60929 := (publicBatchWrapper86_copies1904 a h).2.1
  have e_984_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row984 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_984_7
  simp only [← c60927, ← c60928, ← c60929] at e_984_7
  have hr := e_984_7
  linear_combination hr

theorem publicBatchWrapper86_f15935 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 984 35) = a (.wire 82 71) * a (.virt 16261) := by
  have c60930 := (publicBatchWrapper86_copies1904 a h).2.2.1
  have c60931 := (publicBatchWrapper86_copies1904 a h).2.2.2.1
  have c60932 := (publicBatchWrapper86_copies1904 a h).2.2.2.2.1
  have e_984_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row984 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_984_8
  simp only [← c60930, ← c60931, ← c60932] at e_984_8
  have hr := e_984_8
  linear_combination hr

theorem publicBatchWrapper86_f15936 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 984 39) = a (.wire 82 71) * a (.virt 16262) := by
  have c60933 := (publicBatchWrapper86_copies1904 a h).2.2.2.2.2.1
  have c60934 := (publicBatchWrapper86_copies1904 a h).2.2.2.2.2.2.1
  have c60935 := (publicBatchWrapper86_copies1904 a h).2.2.2.2.2.2.2.1
  have e_984_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row984 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_984_9
  simp only [← c60933, ← c60934, ← c60935] at e_984_9
  have hr := e_984_9
  linear_combination hr

theorem publicBatchWrapper86_f15937 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 984 43) = a (.wire 82 71) * a (.virt 16263) := by
  have c60936 := (publicBatchWrapper86_copies1904 a h).2.2.2.2.2.2.2.2.1
  have c60937 := (publicBatchWrapper86_copies1904 a h).2.2.2.2.2.2.2.2.2.1
  have c60938 := (publicBatchWrapper86_copies1904 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_984_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row984 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_984_10
  simp only [← c60936, ← c60937, ← c60938] at e_984_10
  have hr := e_984_10
  linear_combination hr

theorem publicBatchWrapper86_f15938 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 984 47) = a (.wire 82 71) * a (.virt 16264) := by
  have c60939 := (publicBatchWrapper86_copies1904 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c60940 := (publicBatchWrapper86_copies1904 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60941 := (publicBatchWrapper86_copies1904 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_984_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row984 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_984_11
  simp only [← c60939, ← c60940, ← c60941] at e_984_11
  have hr := e_984_11
  linear_combination hr

theorem publicBatchWrapper86_f15939 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 984 51) = a (.wire 82 71) * a (.virt 16265) := by
  have c60942 := (publicBatchWrapper86_copies1904 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60943 := (publicBatchWrapper86_copies1904 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60944 := (publicBatchWrapper86_copies1904 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_984_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row984 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_984_12
  simp only [← c60942, ← c60943, ← c60944] at e_984_12
  have hr := e_984_12
  linear_combination hr

theorem publicBatchWrapper86_f15940 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 984 55) = a (.wire 82 71) * a (.virt 16266) := by
  have c60945 := (publicBatchWrapper86_copies1904 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60946 := (publicBatchWrapper86_copies1904 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60947 := (publicBatchWrapper86_copies1904 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_984_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row984 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_984_13
  simp only [← c60945, ← c60946, ← c60947] at e_984_13
  have hr := e_984_13
  linear_combination hr

theorem publicBatchWrapper86_f15941 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 984 59) = a (.wire 82 71) * a (.virt 16267) := by
  have c60948 := (publicBatchWrapper86_copies1904 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60949 := (publicBatchWrapper86_copies1904 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60950 := (publicBatchWrapper86_copies1904 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_984_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row984 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_984_14
  simp only [← c60948, ← c60949, ← c60950] at e_984_14
  have hr := e_984_14
  linear_combination hr

theorem publicBatchWrapper86_f15942 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 984 63) = a (.wire 82 71) * a (.virt 16268) := by
  have c60951 := (publicBatchWrapper86_copies1904 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60952 := (publicBatchWrapper86_copies1904 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60953 := (publicBatchWrapper86_copies1904 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_984_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row984 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_984_15
  simp only [← c60951, ← c60952, ← c60953] at e_984_15
  have hr := e_984_15
  linear_combination hr

theorem publicBatchWrapper86_f15943 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 984 67) = a (.wire 82 71) * a (.virt 16269) := by
  have c60954 := (publicBatchWrapper86_copies1904 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60955 := (publicBatchWrapper86_copies1904 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60956 := (publicBatchWrapper86_copies1904 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_984_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row984 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_984_16
  simp only [← c60954, ← c60955, ← c60956] at e_984_16
  have hr := e_984_16
  linear_combination hr

theorem publicBatchWrapper86_f15944 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 984 71) = a (.wire 82 71) * a (.virt 16270) := by
  have c60957 := (publicBatchWrapper86_copies1904 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60958 := (publicBatchWrapper86_copies1904 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60959 := (publicBatchWrapper86_copies1904 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_984_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row984 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_984_17
  simp only [← c60957, ← c60958, ← c60959] at e_984_17
  have hr := e_984_17
  linear_combination hr

theorem publicBatchWrapper86_f15945 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 984 75) = a (.wire 82 71) * a (.virt 16271) := by
  have c60960 := (publicBatchWrapper86_copies1905 a h).1
  have c60961 := (publicBatchWrapper86_copies1905 a h).2.1
  have c60962 := (publicBatchWrapper86_copies1905 a h).2.2.1
  have e_984_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row984 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_984_18
  simp only [← c60960, ← c60961, ← c60962] at e_984_18
  have hr := e_984_18
  linear_combination hr

theorem publicBatchWrapper86_f15946 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 984 79) = a (.wire 82 71) * a (.virt 16272) := by
  have c60963 := (publicBatchWrapper86_copies1905 a h).2.2.2.1
  have c60964 := (publicBatchWrapper86_copies1905 a h).2.2.2.2.1
  have c60965 := (publicBatchWrapper86_copies1905 a h).2.2.2.2.2.1
  have e_984_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row984 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_984_19
  simp only [← c60963, ← c60964, ← c60965] at e_984_19
  have hr := e_984_19
  linear_combination hr

theorem publicBatchWrapper86_f15947 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 985 3) = a (.wire 82 71) * a (.virt 16273) := by
  have c60966 := (publicBatchWrapper86_copies1905 a h).2.2.2.2.2.2.1
  have c60967 := (publicBatchWrapper86_copies1905 a h).2.2.2.2.2.2.2.1
  have c60968 := (publicBatchWrapper86_copies1905 a h).2.2.2.2.2.2.2.2.1
  have e_985_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row985 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_985_0
  simp only [← c60966, ← c60967, ← c60968] at e_985_0
  have hr := e_985_0
  linear_combination hr

theorem publicBatchWrapper86_f15948 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 985 7) = a (.wire 82 71) * a (.virt 16274) := by
  have c60969 := (publicBatchWrapper86_copies1905 a h).2.2.2.2.2.2.2.2.2.1
  have c60970 := (publicBatchWrapper86_copies1905 a h).2.2.2.2.2.2.2.2.2.2.1
  have c60971 := (publicBatchWrapper86_copies1905 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_985_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row985 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_985_1
  simp only [← c60969, ← c60970, ← c60971] at e_985_1
  have hr := e_985_1
  linear_combination hr

theorem publicBatchWrapper86_f15949 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 985 11) = a (.wire 82 71) * a (.virt 16275) := by
  have c60972 := (publicBatchWrapper86_copies1905 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60973 := (publicBatchWrapper86_copies1905 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60974 := (publicBatchWrapper86_copies1905 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_985_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row985 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_985_2
  simp only [← c60972, ← c60973, ← c60974] at e_985_2
  have hr := e_985_2
  linear_combination hr

theorem publicBatchWrapper86_f15950 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 985 15) = a (.wire 82 71) * a (.virt 16276) := by
  have c60975 := (publicBatchWrapper86_copies1905 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60976 := (publicBatchWrapper86_copies1905 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60977 := (publicBatchWrapper86_copies1905 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_985_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row985 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_985_3
  simp only [← c60975, ← c60976, ← c60977] at e_985_3
  have hr := e_985_3
  linear_combination hr

theorem publicBatchWrapper86_f15951 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 985 19) = a (.wire 82 71) * a (.virt 16277) := by
  have c60978 := (publicBatchWrapper86_copies1905 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60979 := (publicBatchWrapper86_copies1905 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60980 := (publicBatchWrapper86_copies1905 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_985_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row985 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_985_4
  simp only [← c60978, ← c60979, ← c60980] at e_985_4
  have hr := e_985_4
  linear_combination hr

theorem publicBatchWrapper86_f15952 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 985 23) = a (.wire 82 71) * a (.virt 16278) := by
  have c60981 := (publicBatchWrapper86_copies1905 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60982 := (publicBatchWrapper86_copies1905 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60983 := (publicBatchWrapper86_copies1905 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_985_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row985 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_985_5
  simp only [← c60981, ← c60982, ← c60983] at e_985_5
  have hr := e_985_5
  linear_combination hr

theorem publicBatchWrapper86_f15953 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 985 27) = a (.wire 82 71) * a (.virt 16279) := by
  have c60984 := (publicBatchWrapper86_copies1905 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60985 := (publicBatchWrapper86_copies1905 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60986 := (publicBatchWrapper86_copies1905 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_985_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row985 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_985_6
  simp only [← c60984, ← c60985, ← c60986] at e_985_6
  have hr := e_985_6
  linear_combination hr

theorem publicBatchWrapper86_f15954 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 985 31) = a (.wire 82 71) * a (.virt 16280) := by
  have c60987 := (publicBatchWrapper86_copies1905 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60988 := (publicBatchWrapper86_copies1905 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60989 := (publicBatchWrapper86_copies1905 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_985_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row985 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_985_7
  simp only [← c60987, ← c60988, ← c60989] at e_985_7
  have hr := e_985_7
  linear_combination hr

theorem publicBatchWrapper86_f15955 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 985 35) = a (.wire 82 71) * a (.virt 16281) := by
  have c60990 := (publicBatchWrapper86_copies1905 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c60991 := (publicBatchWrapper86_copies1905 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c60992 := (publicBatchWrapper86_copies1906 a h).1
  have e_985_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row985 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_985_8
  simp only [← c60990, ← c60991, ← c60992] at e_985_8
  have hr := e_985_8
  linear_combination hr

theorem publicBatchWrapper86_f15956 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 985 39) = a (.wire 82 71) * a (.virt 16282) := by
  have c60993 := (publicBatchWrapper86_copies1906 a h).2.1
  have c60994 := (publicBatchWrapper86_copies1906 a h).2.2.1
  have c60995 := (publicBatchWrapper86_copies1906 a h).2.2.2.1
  have e_985_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row985 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_985_9
  simp only [← c60993, ← c60994, ← c60995] at e_985_9
  have hr := e_985_9
  linear_combination hr

theorem publicBatchWrapper86_f15957 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 985 43) = a (.wire 82 71) * a (.virt 16283) := by
  have c60996 := (publicBatchWrapper86_copies1906 a h).2.2.2.2.1
  have c60997 := (publicBatchWrapper86_copies1906 a h).2.2.2.2.2.1
  have c60998 := (publicBatchWrapper86_copies1906 a h).2.2.2.2.2.2.1
  have e_985_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row985 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_985_10
  simp only [← c60996, ← c60997, ← c60998] at e_985_10
  have hr := e_985_10
  linear_combination hr

theorem publicBatchWrapper86_f15958 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 985 47) = a (.wire 82 71) * a (.virt 16284) := by
  have c60999 := (publicBatchWrapper86_copies1906 a h).2.2.2.2.2.2.2.1
  have c61000 := (publicBatchWrapper86_copies1906 a h).2.2.2.2.2.2.2.2.1
  have c61001 := (publicBatchWrapper86_copies1906 a h).2.2.2.2.2.2.2.2.2.1
  have e_985_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row985 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_985_11
  simp only [← c60999, ← c61000, ← c61001] at e_985_11
  have hr := e_985_11
  linear_combination hr

theorem publicBatchWrapper86_f15959 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 985 51) = a (.wire 82 71) * a (.virt 16285) := by
  have c61002 := (publicBatchWrapper86_copies1906 a h).2.2.2.2.2.2.2.2.2.2.1
  have c61003 := (publicBatchWrapper86_copies1906 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c61004 := (publicBatchWrapper86_copies1906 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_985_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row985 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_985_12
  simp only [← c61002, ← c61003, ← c61004] at e_985_12
  have hr := e_985_12
  linear_combination hr

theorem publicBatchWrapper86_f15960 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 985 55) = a (.wire 82 71) * a (.virt 16286) := by
  have c61005 := (publicBatchWrapper86_copies1906 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61006 := (publicBatchWrapper86_copies1906 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61007 := (publicBatchWrapper86_copies1906 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_985_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row985 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_985_13
  simp only [← c61005, ← c61006, ← c61007] at e_985_13
  have hr := e_985_13
  linear_combination hr

theorem publicBatchWrapper86_f15961 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 985 59) = a (.wire 82 71) * a (.virt 16287) := by
  have c61008 := (publicBatchWrapper86_copies1906 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61009 := (publicBatchWrapper86_copies1906 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61010 := (publicBatchWrapper86_copies1906 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_985_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row985 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_985_14
  simp only [← c61008, ← c61009, ← c61010] at e_985_14
  have hr := e_985_14
  linear_combination hr

theorem publicBatchWrapper86_f15962 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 985 63) = a (.wire 82 71) * a (.virt 16288) := by
  have c61011 := (publicBatchWrapper86_copies1906 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61012 := (publicBatchWrapper86_copies1906 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61013 := (publicBatchWrapper86_copies1906 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_985_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row985 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_985_15
  simp only [← c61011, ← c61012, ← c61013] at e_985_15
  have hr := e_985_15
  linear_combination hr

theorem publicBatchWrapper86_f15963 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 985 67) = a (.wire 82 71) * a (.virt 16289) := by
  have c61014 := (publicBatchWrapper86_copies1906 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61015 := (publicBatchWrapper86_copies1906 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61016 := (publicBatchWrapper86_copies1906 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_985_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row985 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_985_16
  simp only [← c61014, ← c61015, ← c61016] at e_985_16
  have hr := e_985_16
  linear_combination hr

theorem publicBatchWrapper86_f15964 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 985 71) = a (.wire 82 71) * a (.virt 16290) := by
  have c61017 := (publicBatchWrapper86_copies1906 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61018 := (publicBatchWrapper86_copies1906 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61019 := (publicBatchWrapper86_copies1906 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_985_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row985 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_985_17
  simp only [← c61017, ← c61018, ← c61019] at e_985_17
  have hr := e_985_17
  linear_combination hr

theorem publicBatchWrapper86_f15965 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 985 75) = a (.wire 82 71) * a (.virt 16291) := by
  have c61020 := (publicBatchWrapper86_copies1906 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61021 := (publicBatchWrapper86_copies1906 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61022 := (publicBatchWrapper86_copies1906 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_985_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row985 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_985_18
  simp only [← c61020, ← c61021, ← c61022] at e_985_18
  have hr := e_985_18
  linear_combination hr

theorem publicBatchWrapper86_f15966 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 985 79) = a (.wire 82 71) * a (.virt 16292) := by
  have c61023 := (publicBatchWrapper86_copies1906 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c61024 := (publicBatchWrapper86_copies1907 a h).1
  have c61025 := (publicBatchWrapper86_copies1907 a h).2.1
  have e_985_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row985 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_985_19
  simp only [← c61023, ← c61024, ← c61025] at e_985_19
  have hr := e_985_19
  linear_combination hr

theorem publicBatchWrapper86_f15967 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 986 3) = a (.wire 82 71) * a (.virt 16293) := by
  have c61026 := (publicBatchWrapper86_copies1907 a h).2.2.1
  have c61027 := (publicBatchWrapper86_copies1907 a h).2.2.2.1
  have c61028 := (publicBatchWrapper86_copies1907 a h).2.2.2.2.1
  have e_986_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row986 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_986_0
  simp only [← c61026, ← c61027, ← c61028] at e_986_0
  have hr := e_986_0
  linear_combination hr

theorem publicBatchWrapper86_f15968 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 986 7) = a (.wire 82 71) * a (.virt 16294) := by
  have c61029 := (publicBatchWrapper86_copies1907 a h).2.2.2.2.2.1
  have c61030 := (publicBatchWrapper86_copies1907 a h).2.2.2.2.2.2.1
  have c61031 := (publicBatchWrapper86_copies1907 a h).2.2.2.2.2.2.2.1
  have e_986_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row986 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_986_1
  simp only [← c61029, ← c61030, ← c61031] at e_986_1
  have hr := e_986_1
  linear_combination hr

theorem publicBatchWrapper86_f15969 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 986 11) = a (.wire 82 71) * a (.virt 16295) := by
  have c61032 := (publicBatchWrapper86_copies1907 a h).2.2.2.2.2.2.2.2.1
  have c61033 := (publicBatchWrapper86_copies1907 a h).2.2.2.2.2.2.2.2.2.1
  have c61034 := (publicBatchWrapper86_copies1907 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_986_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row986 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_986_2
  simp only [← c61032, ← c61033, ← c61034] at e_986_2
  have hr := e_986_2
  linear_combination hr

theorem publicBatchWrapper86_f15970 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 986 15) = a (.wire 82 71) * a (.virt 16296) := by
  have c61035 := (publicBatchWrapper86_copies1907 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c61036 := (publicBatchWrapper86_copies1907 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61037 := (publicBatchWrapper86_copies1907 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_986_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row986 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_986_3
  simp only [← c61035, ← c61036, ← c61037] at e_986_3
  have hr := e_986_3
  linear_combination hr

theorem publicBatchWrapper86_f15971 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 986 19) = a (.wire 82 71) * a (.virt 16297) := by
  have c61038 := (publicBatchWrapper86_copies1907 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61039 := (publicBatchWrapper86_copies1907 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61040 := (publicBatchWrapper86_copies1907 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_986_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row986 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_986_4
  simp only [← c61038, ← c61039, ← c61040] at e_986_4
  have hr := e_986_4
  linear_combination hr

theorem publicBatchWrapper86_f15972 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 986 23) = a (.wire 82 71) * a (.virt 16298) := by
  have c61041 := (publicBatchWrapper86_copies1907 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61042 := (publicBatchWrapper86_copies1907 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61043 := (publicBatchWrapper86_copies1907 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_986_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row986 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_986_5
  simp only [← c61041, ← c61042, ← c61043] at e_986_5
  have hr := e_986_5
  linear_combination hr

theorem publicBatchWrapper86_f15973 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 986 27) = a (.wire 82 71) * a (.virt 16299) := by
  have c61044 := (publicBatchWrapper86_copies1907 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61045 := (publicBatchWrapper86_copies1907 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61046 := (publicBatchWrapper86_copies1907 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_986_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row986 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_986_6
  simp only [← c61044, ← c61045, ← c61046] at e_986_6
  have hr := e_986_6
  linear_combination hr

theorem publicBatchWrapper86_f15974 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 986 31) = a (.wire 82 71) * a (.virt 16300) := by
  have c61047 := (publicBatchWrapper86_copies1907 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61048 := (publicBatchWrapper86_copies1907 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61049 := (publicBatchWrapper86_copies1907 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_986_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row986 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_986_7
  simp only [← c61047, ← c61048, ← c61049] at e_986_7
  have hr := e_986_7
  linear_combination hr

theorem publicBatchWrapper86_f15975 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 986 35) = a (.wire 82 71) * a (.virt 16301) := by
  have c61050 := (publicBatchWrapper86_copies1907 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61051 := (publicBatchWrapper86_copies1907 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61052 := (publicBatchWrapper86_copies1907 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_986_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row986 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_986_8
  simp only [← c61050, ← c61051, ← c61052] at e_986_8
  have hr := e_986_8
  linear_combination hr

theorem publicBatchWrapper86_f15976 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 986 39) = a (.wire 82 71) * a (.virt 16302) := by
  have c61053 := (publicBatchWrapper86_copies1907 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61054 := (publicBatchWrapper86_copies1907 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61055 := (publicBatchWrapper86_copies1907 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_986_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row986 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_986_9
  simp only [← c61053, ← c61054, ← c61055] at e_986_9
  have hr := e_986_9
  linear_combination hr

theorem publicBatchWrapper86_f15977 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 986 43) = a (.wire 82 71) * a (.virt 16303) := by
  have c61056 := (publicBatchWrapper86_copies1908 a h).1
  have c61057 := (publicBatchWrapper86_copies1908 a h).2.1
  have c61058 := (publicBatchWrapper86_copies1908 a h).2.2.1
  have e_986_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row986 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_986_10
  simp only [← c61056, ← c61057, ← c61058] at e_986_10
  have hr := e_986_10
  linear_combination hr

theorem publicBatchWrapper86_f15978 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 986 47) = a (.wire 82 71) * a (.virt 16304) := by
  have c61059 := (publicBatchWrapper86_copies1908 a h).2.2.2.1
  have c61060 := (publicBatchWrapper86_copies1908 a h).2.2.2.2.1
  have c61061 := (publicBatchWrapper86_copies1908 a h).2.2.2.2.2.1
  have e_986_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row986 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_986_11
  simp only [← c61059, ← c61060, ← c61061] at e_986_11
  have hr := e_986_11
  linear_combination hr

theorem publicBatchWrapper86_f15979 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 986 51) = a (.wire 82 71) * a (.virt 16305) := by
  have c61062 := (publicBatchWrapper86_copies1908 a h).2.2.2.2.2.2.1
  have c61063 := (publicBatchWrapper86_copies1908 a h).2.2.2.2.2.2.2.1
  have c61064 := (publicBatchWrapper86_copies1908 a h).2.2.2.2.2.2.2.2.1
  have e_986_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row986 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_986_12
  simp only [← c61062, ← c61063, ← c61064] at e_986_12
  have hr := e_986_12
  linear_combination hr

theorem publicBatchWrapper86_f15980 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 986 55) = a (.wire 82 71) * a (.virt 16306) := by
  have c61065 := (publicBatchWrapper86_copies1908 a h).2.2.2.2.2.2.2.2.2.1
  have c61066 := (publicBatchWrapper86_copies1908 a h).2.2.2.2.2.2.2.2.2.2.1
  have c61067 := (publicBatchWrapper86_copies1908 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_986_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row986 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_986_13
  simp only [← c61065, ← c61066, ← c61067] at e_986_13
  have hr := e_986_13
  linear_combination hr

theorem publicBatchWrapper86_f15981 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 986 59) = a (.wire 82 71) * a (.virt 16307) := by
  have c61068 := (publicBatchWrapper86_copies1908 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61069 := (publicBatchWrapper86_copies1908 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61070 := (publicBatchWrapper86_copies1908 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_986_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row986 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_986_14
  simp only [← c61068, ← c61069, ← c61070] at e_986_14
  have hr := e_986_14
  linear_combination hr

theorem publicBatchWrapper86_f15982 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 986 63) = a (.wire 82 71) * a (.virt 16308) := by
  have c61071 := (publicBatchWrapper86_copies1908 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61072 := (publicBatchWrapper86_copies1908 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61073 := (publicBatchWrapper86_copies1908 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_986_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row986 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_986_15
  simp only [← c61071, ← c61072, ← c61073] at e_986_15
  have hr := e_986_15
  linear_combination hr

theorem publicBatchWrapper86_f15983 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 986 67) = a (.wire 82 71) * a (.virt 16309) := by
  have c61074 := (publicBatchWrapper86_copies1908 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61075 := (publicBatchWrapper86_copies1908 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61076 := (publicBatchWrapper86_copies1908 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_986_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row986 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_986_16
  simp only [← c61074, ← c61075, ← c61076] at e_986_16
  have hr := e_986_16
  linear_combination hr

theorem publicBatchWrapper86_f15984 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 986 71) = a (.wire 82 71) * a (.virt 16310) := by
  have c61077 := (publicBatchWrapper86_copies1908 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61078 := (publicBatchWrapper86_copies1908 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61079 := (publicBatchWrapper86_copies1908 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_986_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row986 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_986_17
  simp only [← c61077, ← c61078, ← c61079] at e_986_17
  have hr := e_986_17
  linear_combination hr

theorem publicBatchWrapper86_f15985 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 986 75) = a (.wire 82 71) * a (.virt 16311) := by
  have c61080 := (publicBatchWrapper86_copies1908 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61081 := (publicBatchWrapper86_copies1908 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61082 := (publicBatchWrapper86_copies1908 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_986_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row986 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_986_18
  simp only [← c61080, ← c61081, ← c61082] at e_986_18
  have hr := e_986_18
  linear_combination hr

theorem publicBatchWrapper86_f15986 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 986 79) = a (.wire 82 71) * a (.virt 16312) := by
  have c61083 := (publicBatchWrapper86_copies1908 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61084 := (publicBatchWrapper86_copies1908 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61085 := (publicBatchWrapper86_copies1908 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_986_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row986 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_986_19
  simp only [← c61083, ← c61084, ← c61085] at e_986_19
  have hr := e_986_19
  linear_combination hr

theorem publicBatchWrapper86_f15987 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 987 3) = a (.wire 82 71) * a (.virt 16313) := by
  have c61086 := (publicBatchWrapper86_copies1908 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61087 := (publicBatchWrapper86_copies1908 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c61088 := (publicBatchWrapper86_copies1909 a h).1
  have e_987_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row987 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_987_0
  simp only [← c61086, ← c61087, ← c61088] at e_987_0
  have hr := e_987_0
  linear_combination hr

theorem publicBatchWrapper86_f15988 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 987 7) = a (.wire 82 71) * a (.virt 16314) := by
  have c61089 := (publicBatchWrapper86_copies1909 a h).2.1
  have c61090 := (publicBatchWrapper86_copies1909 a h).2.2.1
  have c61091 := (publicBatchWrapper86_copies1909 a h).2.2.2.1
  have e_987_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row987 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_987_1
  simp only [← c61089, ← c61090, ← c61091] at e_987_1
  have hr := e_987_1
  linear_combination hr

theorem publicBatchWrapper86_f15989 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 987 11) = a (.wire 82 71) * a (.virt 16315) := by
  have c61092 := (publicBatchWrapper86_copies1909 a h).2.2.2.2.1
  have c61093 := (publicBatchWrapper86_copies1909 a h).2.2.2.2.2.1
  have c61094 := (publicBatchWrapper86_copies1909 a h).2.2.2.2.2.2.1
  have e_987_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row987 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_987_2
  simp only [← c61092, ← c61093, ← c61094] at e_987_2
  have hr := e_987_2
  linear_combination hr

theorem publicBatchWrapper86_f15990 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 987 15) = a (.wire 82 71) * a (.virt 16316) := by
  have c61095 := (publicBatchWrapper86_copies1909 a h).2.2.2.2.2.2.2.1
  have c61096 := (publicBatchWrapper86_copies1909 a h).2.2.2.2.2.2.2.2.1
  have c61097 := (publicBatchWrapper86_copies1909 a h).2.2.2.2.2.2.2.2.2.1
  have e_987_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row987 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_987_3
  simp only [← c61095, ← c61096, ← c61097] at e_987_3
  have hr := e_987_3
  linear_combination hr

theorem publicBatchWrapper86_f15991 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 987 19) = a (.wire 82 71) * a (.virt 16317) := by
  have c61098 := (publicBatchWrapper86_copies1909 a h).2.2.2.2.2.2.2.2.2.2.1
  have c61099 := (publicBatchWrapper86_copies1909 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c61100 := (publicBatchWrapper86_copies1909 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_987_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row987 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_987_4
  simp only [← c61098, ← c61099, ← c61100] at e_987_4
  have hr := e_987_4
  linear_combination hr

theorem publicBatchWrapper86_f15992 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 987 23) = a (.wire 82 71) * a (.virt 16318) := by
  have c61101 := (publicBatchWrapper86_copies1909 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61102 := (publicBatchWrapper86_copies1909 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61103 := (publicBatchWrapper86_copies1909 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_987_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row987 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_987_5
  simp only [← c61101, ← c61102, ← c61103] at e_987_5
  have hr := e_987_5
  linear_combination hr

theorem publicBatchWrapper86_f15993 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 987 27) = a (.wire 82 71) * a (.virt 16319) := by
  have c61104 := (publicBatchWrapper86_copies1909 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61105 := (publicBatchWrapper86_copies1909 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61106 := (publicBatchWrapper86_copies1909 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_987_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row987 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_987_6
  simp only [← c61104, ← c61105, ← c61106] at e_987_6
  have hr := e_987_6
  linear_combination hr

theorem publicBatchWrapper86_f15994 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 987 31) = a (.wire 82 71) * a (.virt 16320) := by
  have c61107 := (publicBatchWrapper86_copies1909 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61108 := (publicBatchWrapper86_copies1909 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61109 := (publicBatchWrapper86_copies1909 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_987_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row987 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_987_7
  simp only [← c61107, ← c61108, ← c61109] at e_987_7
  have hr := e_987_7
  linear_combination hr

theorem publicBatchWrapper86_f15995 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 987 35) = a (.wire 82 71) * a (.virt 16321) := by
  have c61110 := (publicBatchWrapper86_copies1909 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61111 := (publicBatchWrapper86_copies1909 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61112 := (publicBatchWrapper86_copies1909 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_987_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row987 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_987_8
  simp only [← c61110, ← c61111, ← c61112] at e_987_8
  have hr := e_987_8
  linear_combination hr

theorem publicBatchWrapper86_f15996 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 987 39) = a (.wire 82 71) * a (.virt 16322) := by
  have c61113 := (publicBatchWrapper86_copies1909 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61114 := (publicBatchWrapper86_copies1909 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61115 := (publicBatchWrapper86_copies1909 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_987_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row987 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_987_9
  simp only [← c61113, ← c61114, ← c61115] at e_987_9
  have hr := e_987_9
  linear_combination hr

theorem publicBatchWrapper86_f15997 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 987 43) = a (.wire 82 71) * a (.virt 16323) := by
  have c61116 := (publicBatchWrapper86_copies1909 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61117 := (publicBatchWrapper86_copies1909 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61118 := (publicBatchWrapper86_copies1909 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_987_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row987 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_987_10
  simp only [← c61116, ← c61117, ← c61118] at e_987_10
  have hr := e_987_10
  linear_combination hr

theorem publicBatchWrapper86_f15998 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 987 47) = a (.wire 82 71) * a (.virt 16324) := by
  have c61119 := (publicBatchWrapper86_copies1909 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c61120 := (publicBatchWrapper86_copies1910 a h).1
  have c61121 := (publicBatchWrapper86_copies1910 a h).2.1
  have e_987_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row987 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_987_11
  simp only [← c61119, ← c61120, ← c61121] at e_987_11
  have hr := e_987_11
  linear_combination hr

theorem publicBatchWrapper86_f15999 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 987 51) = a (.wire 82 71) * a (.virt 16325) := by
  have c61122 := (publicBatchWrapper86_copies1910 a h).2.2.1
  have c61123 := (publicBatchWrapper86_copies1910 a h).2.2.2.1
  have c61124 := (publicBatchWrapper86_copies1910 a h).2.2.2.2.1
  have e_987_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row987 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_987_12
  simp only [← c61122, ← c61123, ← c61124] at e_987_12
  have hr := e_987_12
  linear_combination hr

theorem publicBatchWrapper86_f16000 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 987 55) = a (.wire 82 71) * a (.virt 16326) := by
  have c61125 := (publicBatchWrapper86_copies1910 a h).2.2.2.2.2.1
  have c61126 := (publicBatchWrapper86_copies1910 a h).2.2.2.2.2.2.1
  have c61127 := (publicBatchWrapper86_copies1910 a h).2.2.2.2.2.2.2.1
  have e_987_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row987 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_987_13
  simp only [← c61125, ← c61126, ← c61127] at e_987_13
  have hr := e_987_13
  linear_combination hr

theorem publicBatchWrapper86_f16001 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 987 59) = a (.wire 82 71) * a (.virt 16327) := by
  have c61128 := (publicBatchWrapper86_copies1910 a h).2.2.2.2.2.2.2.2.1
  have c61129 := (publicBatchWrapper86_copies1910 a h).2.2.2.2.2.2.2.2.2.1
  have c61130 := (publicBatchWrapper86_copies1910 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_987_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row987 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_987_14
  simp only [← c61128, ← c61129, ← c61130] at e_987_14
  have hr := e_987_14
  linear_combination hr

theorem publicBatchWrapper86_f16002 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 987 63) = a (.wire 82 71) * a (.virt 16328) := by
  have c61131 := (publicBatchWrapper86_copies1910 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c61132 := (publicBatchWrapper86_copies1910 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61133 := (publicBatchWrapper86_copies1910 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_987_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row987 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_987_15
  simp only [← c61131, ← c61132, ← c61133] at e_987_15
  have hr := e_987_15
  linear_combination hr

theorem publicBatchWrapper86_f16003 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 987 67) = a (.wire 82 71) * a (.virt 16329) := by
  have c61134 := (publicBatchWrapper86_copies1910 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61135 := (publicBatchWrapper86_copies1910 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61136 := (publicBatchWrapper86_copies1910 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_987_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row987 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_987_16
  simp only [← c61134, ← c61135, ← c61136] at e_987_16
  have hr := e_987_16
  linear_combination hr

theorem publicBatchWrapper86_f16004 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 987 71) = a (.wire 82 71) * a (.virt 16330) := by
  have c61137 := (publicBatchWrapper86_copies1910 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61138 := (publicBatchWrapper86_copies1910 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61139 := (publicBatchWrapper86_copies1910 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_987_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row987 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_987_17
  simp only [← c61137, ← c61138, ← c61139] at e_987_17
  have hr := e_987_17
  linear_combination hr

theorem publicBatchWrapper86_f16005 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 987 75) = a (.wire 82 71) * a (.virt 16331) := by
  have c61140 := (publicBatchWrapper86_copies1910 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61141 := (publicBatchWrapper86_copies1910 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61142 := (publicBatchWrapper86_copies1910 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_987_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row987 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_987_18
  simp only [← c61140, ← c61141, ← c61142] at e_987_18
  have hr := e_987_18
  linear_combination hr

theorem publicBatchWrapper86_f16006 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 987 79) = a (.wire 82 71) * a (.virt 16332) := by
  have c61143 := (publicBatchWrapper86_copies1910 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61144 := (publicBatchWrapper86_copies1910 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61145 := (publicBatchWrapper86_copies1910 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_987_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row987 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_987_19
  simp only [← c61143, ← c61144, ← c61145] at e_987_19
  have hr := e_987_19
  linear_combination hr

theorem publicBatchWrapper86_f16007 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 988 3) = a (.wire 82 71) * a (.virt 16333) := by
  have c61146 := (publicBatchWrapper86_copies1910 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61147 := (publicBatchWrapper86_copies1910 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61148 := (publicBatchWrapper86_copies1910 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_988_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row988 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_988_0
  simp only [← c61146, ← c61147, ← c61148] at e_988_0
  have hr := e_988_0
  linear_combination hr

theorem publicBatchWrapper86_f16008 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 988 7) = a (.wire 82 71) * a (.virt 16334) := by
  have c61149 := (publicBatchWrapper86_copies1910 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61150 := (publicBatchWrapper86_copies1910 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61151 := (publicBatchWrapper86_copies1910 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_988_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row988 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_988_1
  simp only [← c61149, ← c61150, ← c61151] at e_988_1
  have hr := e_988_1
  linear_combination hr

theorem publicBatchWrapper86_f16009 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 988 11) = a (.wire 82 71) * a (.virt 16335) := by
  have c61152 := (publicBatchWrapper86_copies1911 a h).1
  have c61153 := (publicBatchWrapper86_copies1911 a h).2.1
  have c61154 := (publicBatchWrapper86_copies1911 a h).2.2.1
  have e_988_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row988 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_988_2
  simp only [← c61152, ← c61153, ← c61154] at e_988_2
  have hr := e_988_2
  linear_combination hr

theorem publicBatchWrapper86_f16010 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 988 15) = a (.wire 82 71) * a (.virt 16336) := by
  have c61155 := (publicBatchWrapper86_copies1911 a h).2.2.2.1
  have c61156 := (publicBatchWrapper86_copies1911 a h).2.2.2.2.1
  have c61157 := (publicBatchWrapper86_copies1911 a h).2.2.2.2.2.1
  have e_988_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row988 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_988_3
  simp only [← c61155, ← c61156, ← c61157] at e_988_3
  have hr := e_988_3
  linear_combination hr

theorem publicBatchWrapper86_f16011 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 988 19) = a (.wire 82 71) * a (.virt 16337) := by
  have c61158 := (publicBatchWrapper86_copies1911 a h).2.2.2.2.2.2.1
  have c61159 := (publicBatchWrapper86_copies1911 a h).2.2.2.2.2.2.2.1
  have c61160 := (publicBatchWrapper86_copies1911 a h).2.2.2.2.2.2.2.2.1
  have e_988_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row988 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_988_4
  simp only [← c61158, ← c61159, ← c61160] at e_988_4
  have hr := e_988_4
  linear_combination hr

theorem publicBatchWrapper86_f16012 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 988 23) = a (.wire 82 71) * a (.virt 16338) := by
  have c61161 := (publicBatchWrapper86_copies1911 a h).2.2.2.2.2.2.2.2.2.1
  have c61162 := (publicBatchWrapper86_copies1911 a h).2.2.2.2.2.2.2.2.2.2.1
  have c61163 := (publicBatchWrapper86_copies1911 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_988_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row988 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_988_5
  simp only [← c61161, ← c61162, ← c61163] at e_988_5
  have hr := e_988_5
  linear_combination hr

theorem publicBatchWrapper86_f16013 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 988 27) = a (.wire 82 71) * a (.virt 16339) := by
  have c61164 := (publicBatchWrapper86_copies1911 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61165 := (publicBatchWrapper86_copies1911 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61166 := (publicBatchWrapper86_copies1911 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_988_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row988 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_988_6
  simp only [← c61164, ← c61165, ← c61166] at e_988_6
  have hr := e_988_6
  linear_combination hr

theorem publicBatchWrapper86_f16014 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 988 31) = a (.wire 82 71) * a (.virt 16340) := by
  have c61167 := (publicBatchWrapper86_copies1911 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61168 := (publicBatchWrapper86_copies1911 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61169 := (publicBatchWrapper86_copies1911 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_988_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row988 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_988_7
  simp only [← c61167, ← c61168, ← c61169] at e_988_7
  have hr := e_988_7
  linear_combination hr

theorem publicBatchWrapper86_f16015 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 988 35) = a (.wire 82 71) * a (.virt 16341) := by
  have c61170 := (publicBatchWrapper86_copies1911 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61171 := (publicBatchWrapper86_copies1911 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61172 := (publicBatchWrapper86_copies1911 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_988_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row988 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_988_8
  simp only [← c61170, ← c61171, ← c61172] at e_988_8
  have hr := e_988_8
  linear_combination hr

theorem publicBatchWrapper86_f16016 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 988 39) = a (.wire 82 71) * a (.virt 16342) := by
  have c61173 := (publicBatchWrapper86_copies1911 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61174 := (publicBatchWrapper86_copies1911 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61175 := (publicBatchWrapper86_copies1911 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_988_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row988 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_988_9
  simp only [← c61173, ← c61174, ← c61175] at e_988_9
  have hr := e_988_9
  linear_combination hr

theorem publicBatchWrapper86_f16017 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 988 43) = a (.wire 82 71) * a (.virt 16343) := by
  have c61176 := (publicBatchWrapper86_copies1911 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61177 := (publicBatchWrapper86_copies1911 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61178 := (publicBatchWrapper86_copies1911 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_988_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row988 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_988_10
  simp only [← c61176, ← c61177, ← c61178] at e_988_10
  have hr := e_988_10
  linear_combination hr

theorem publicBatchWrapper86_f16018 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 988 47) = a (.wire 82 71) * a (.virt 16344) := by
  have c61179 := (publicBatchWrapper86_copies1911 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61180 := (publicBatchWrapper86_copies1911 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61181 := (publicBatchWrapper86_copies1911 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_988_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row988 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_988_11
  simp only [← c61179, ← c61180, ← c61181] at e_988_11
  have hr := e_988_11
  linear_combination hr

theorem publicBatchWrapper86_f16019 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 988 51) = a (.wire 82 71) * a (.virt 16345) := by
  have c61182 := (publicBatchWrapper86_copies1911 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61183 := (publicBatchWrapper86_copies1911 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c61184 := (publicBatchWrapper86_copies1912 a h).1
  have e_988_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row988 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_988_12
  simp only [← c61182, ← c61183, ← c61184] at e_988_12
  have hr := e_988_12
  linear_combination hr

theorem publicBatchWrapper86_f16020 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 988 55) = a (.wire 82 71) * a (.virt 16346) := by
  have c61185 := (publicBatchWrapper86_copies1912 a h).2.1
  have c61186 := (publicBatchWrapper86_copies1912 a h).2.2.1
  have c61187 := (publicBatchWrapper86_copies1912 a h).2.2.2.1
  have e_988_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row988 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_988_13
  simp only [← c61185, ← c61186, ← c61187] at e_988_13
  have hr := e_988_13
  linear_combination hr

theorem publicBatchWrapper86_f16021 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 988 59) = a (.wire 82 71) * a (.virt 16347) := by
  have c61188 := (publicBatchWrapper86_copies1912 a h).2.2.2.2.1
  have c61189 := (publicBatchWrapper86_copies1912 a h).2.2.2.2.2.1
  have c61190 := (publicBatchWrapper86_copies1912 a h).2.2.2.2.2.2.1
  have e_988_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row988 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_988_14
  simp only [← c61188, ← c61189, ← c61190] at e_988_14
  have hr := e_988_14
  linear_combination hr

theorem publicBatchWrapper86_f16022 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 988 63) = a (.wire 82 71) * a (.virt 16348) := by
  have c61191 := (publicBatchWrapper86_copies1912 a h).2.2.2.2.2.2.2.1
  have c61192 := (publicBatchWrapper86_copies1912 a h).2.2.2.2.2.2.2.2.1
  have c61193 := (publicBatchWrapper86_copies1912 a h).2.2.2.2.2.2.2.2.2.1
  have e_988_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row988 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_988_15
  simp only [← c61191, ← c61192, ← c61193] at e_988_15
  have hr := e_988_15
  linear_combination hr

theorem publicBatchWrapper86_f16023 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 988 67) = a (.wire 82 71) * a (.virt 16349) := by
  have c61194 := (publicBatchWrapper86_copies1912 a h).2.2.2.2.2.2.2.2.2.2.1
  have c61195 := (publicBatchWrapper86_copies1912 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c61196 := (publicBatchWrapper86_copies1912 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_988_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row988 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_988_16
  simp only [← c61194, ← c61195, ← c61196] at e_988_16
  have hr := e_988_16
  linear_combination hr

theorem publicBatchWrapper86_f16024 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 988 71) = a (.wire 82 71) * a (.virt 16350) := by
  have c61197 := (publicBatchWrapper86_copies1912 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61198 := (publicBatchWrapper86_copies1912 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61199 := (publicBatchWrapper86_copies1912 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_988_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row988 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_988_17
  simp only [← c61197, ← c61198, ← c61199] at e_988_17
  have hr := e_988_17
  linear_combination hr

theorem publicBatchWrapper86_f16025 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 988 75) = a (.wire 82 71) * a (.virt 16351) := by
  have c61200 := (publicBatchWrapper86_copies1912 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61201 := (publicBatchWrapper86_copies1912 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61202 := (publicBatchWrapper86_copies1912 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_988_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row988 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_988_18
  simp only [← c61200, ← c61201, ← c61202] at e_988_18
  have hr := e_988_18
  linear_combination hr

theorem publicBatchWrapper86_f16026 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 988 79) = a (.wire 82 71) * a (.virt 16352) := by
  have c61203 := (publicBatchWrapper86_copies1912 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61204 := (publicBatchWrapper86_copies1912 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61205 := (publicBatchWrapper86_copies1912 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_988_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row988 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_988_19
  simp only [← c61203, ← c61204, ← c61205] at e_988_19
  have hr := e_988_19
  linear_combination hr

theorem publicBatchWrapper86_f16027 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 989 3) = a (.wire 82 71) * a (.virt 16353) := by
  have c61206 := (publicBatchWrapper86_copies1912 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61207 := (publicBatchWrapper86_copies1912 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61208 := (publicBatchWrapper86_copies1912 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_989_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row989 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_989_0
  simp only [← c61206, ← c61207, ← c61208] at e_989_0
  have hr := e_989_0
  linear_combination hr

theorem publicBatchWrapper86_f16028 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 989 7) = a (.wire 82 71) * a (.virt 16354) := by
  have c61209 := (publicBatchWrapper86_copies1912 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61210 := (publicBatchWrapper86_copies1912 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61211 := (publicBatchWrapper86_copies1912 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_989_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row989 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_989_1
  simp only [← c61209, ← c61210, ← c61211] at e_989_1
  have hr := e_989_1
  linear_combination hr

theorem publicBatchWrapper86_f16029 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 989 11) = a (.wire 82 71) * a (.virt 16355) := by
  have c61212 := (publicBatchWrapper86_copies1912 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61213 := (publicBatchWrapper86_copies1912 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61214 := (publicBatchWrapper86_copies1912 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_989_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row989 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_989_2
  simp only [← c61212, ← c61213, ← c61214] at e_989_2
  have hr := e_989_2
  linear_combination hr

theorem publicBatchWrapper86_f16030 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 989 15) = a (.wire 82 71) * a (.virt 16356) := by
  have c61215 := (publicBatchWrapper86_copies1912 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c61216 := (publicBatchWrapper86_copies1913 a h).1
  have c61217 := (publicBatchWrapper86_copies1913 a h).2.1
  have e_989_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row989 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_989_3
  simp only [← c61215, ← c61216, ← c61217] at e_989_3
  have hr := e_989_3
  linear_combination hr

theorem publicBatchWrapper86_f16031 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 989 19) = a (.wire 82 71) * a (.virt 16357) := by
  have c61218 := (publicBatchWrapper86_copies1913 a h).2.2.1
  have c61219 := (publicBatchWrapper86_copies1913 a h).2.2.2.1
  have c61220 := (publicBatchWrapper86_copies1913 a h).2.2.2.2.1
  have e_989_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row989 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_989_4
  simp only [← c61218, ← c61219, ← c61220] at e_989_4
  have hr := e_989_4
  linear_combination hr

theorem publicBatchWrapper86_f16032 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 989 23) = a (.wire 82 71) * a (.virt 16358) := by
  have c61221 := (publicBatchWrapper86_copies1913 a h).2.2.2.2.2.1
  have c61222 := (publicBatchWrapper86_copies1913 a h).2.2.2.2.2.2.1
  have c61223 := (publicBatchWrapper86_copies1913 a h).2.2.2.2.2.2.2.1
  have e_989_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row989 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_989_5
  simp only [← c61221, ← c61222, ← c61223] at e_989_5
  have hr := e_989_5
  linear_combination hr

theorem publicBatchWrapper86_f16033 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 989 27) = a (.wire 82 71) * a (.virt 16359) := by
  have c61224 := (publicBatchWrapper86_copies1913 a h).2.2.2.2.2.2.2.2.1
  have c61225 := (publicBatchWrapper86_copies1913 a h).2.2.2.2.2.2.2.2.2.1
  have c61226 := (publicBatchWrapper86_copies1913 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_989_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row989 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_989_6
  simp only [← c61224, ← c61225, ← c61226] at e_989_6
  have hr := e_989_6
  linear_combination hr

theorem publicBatchWrapper86_f16034 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 989 31) = a (.wire 82 71) * a (.virt 16360) := by
  have c61227 := (publicBatchWrapper86_copies1913 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c61228 := (publicBatchWrapper86_copies1913 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61229 := (publicBatchWrapper86_copies1913 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_989_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row989 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_989_7
  simp only [← c61227, ← c61228, ← c61229] at e_989_7
  have hr := e_989_7
  linear_combination hr

theorem publicBatchWrapper86_f16035 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 989 35) = a (.wire 82 71) * a (.virt 16361) := by
  have c61230 := (publicBatchWrapper86_copies1913 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61231 := (publicBatchWrapper86_copies1913 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61232 := (publicBatchWrapper86_copies1913 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_989_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row989 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_989_8
  simp only [← c61230, ← c61231, ← c61232] at e_989_8
  have hr := e_989_8
  linear_combination hr

theorem publicBatchWrapper86_f16036 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 989 39) = a (.wire 82 71) * a (.virt 16362) := by
  have c61233 := (publicBatchWrapper86_copies1913 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61234 := (publicBatchWrapper86_copies1913 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61235 := (publicBatchWrapper86_copies1913 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_989_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row989 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_989_9
  simp only [← c61233, ← c61234, ← c61235] at e_989_9
  have hr := e_989_9
  linear_combination hr

theorem publicBatchWrapper86_f16037 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 989 43) = a (.wire 82 71) * a (.virt 16363) := by
  have c61236 := (publicBatchWrapper86_copies1913 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61237 := (publicBatchWrapper86_copies1913 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61238 := (publicBatchWrapper86_copies1913 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_989_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row989 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_989_10
  simp only [← c61236, ← c61237, ← c61238] at e_989_10
  have hr := e_989_10
  linear_combination hr

theorem publicBatchWrapper86_f16038 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 989 47) = a (.wire 82 71) * a (.virt 16364) := by
  have c61239 := (publicBatchWrapper86_copies1913 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61240 := (publicBatchWrapper86_copies1913 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61241 := (publicBatchWrapper86_copies1913 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_989_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row989 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_989_11
  simp only [← c61239, ← c61240, ← c61241] at e_989_11
  have hr := e_989_11
  linear_combination hr

theorem publicBatchWrapper86_f16039 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 989 51) = a (.wire 82 71) * a (.virt 16365) := by
  have c61242 := (publicBatchWrapper86_copies1913 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61243 := (publicBatchWrapper86_copies1913 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61244 := (publicBatchWrapper86_copies1913 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_989_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row989 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_989_12
  simp only [← c61242, ← c61243, ← c61244] at e_989_12
  have hr := e_989_12
  linear_combination hr

theorem publicBatchWrapper86_f16040 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 989 55) = a (.wire 82 71) * a (.virt 16366) := by
  have c61245 := (publicBatchWrapper86_copies1913 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61246 := (publicBatchWrapper86_copies1913 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61247 := (publicBatchWrapper86_copies1913 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_989_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row989 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_989_13
  simp only [← c61245, ← c61246, ← c61247] at e_989_13
  have hr := e_989_13
  linear_combination hr

theorem publicBatchWrapper86_f16041 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 989 59) = a (.wire 82 71) * a (.virt 16367) := by
  have c61248 := (publicBatchWrapper86_copies1914 a h).1
  have c61249 := (publicBatchWrapper86_copies1914 a h).2.1
  have c61250 := (publicBatchWrapper86_copies1914 a h).2.2.1
  have e_989_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row989 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_989_14
  simp only [← c61248, ← c61249, ← c61250] at e_989_14
  have hr := e_989_14
  linear_combination hr

theorem publicBatchWrapper86_f16042 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 989 63) = a (.wire 82 71) * a (.virt 16368) := by
  have c61251 := (publicBatchWrapper86_copies1914 a h).2.2.2.1
  have c61252 := (publicBatchWrapper86_copies1914 a h).2.2.2.2.1
  have c61253 := (publicBatchWrapper86_copies1914 a h).2.2.2.2.2.1
  have e_989_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row989 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_989_15
  simp only [← c61251, ← c61252, ← c61253] at e_989_15
  have hr := e_989_15
  linear_combination hr

theorem publicBatchWrapper86_f16043 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 989 67) = a (.wire 82 71) * a (.virt 16369) := by
  have c61254 := (publicBatchWrapper86_copies1914 a h).2.2.2.2.2.2.1
  have c61255 := (publicBatchWrapper86_copies1914 a h).2.2.2.2.2.2.2.1
  have c61256 := (publicBatchWrapper86_copies1914 a h).2.2.2.2.2.2.2.2.1
  have e_989_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row989 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_989_16
  simp only [← c61254, ← c61255, ← c61256] at e_989_16
  have hr := e_989_16
  linear_combination hr

theorem publicBatchWrapper86_f16044 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 989 71) = a (.wire 84 27) * a (.virt 16410) := by
  have c61257 := (publicBatchWrapper86_copies1914 a h).2.2.2.2.2.2.2.2.2.1
  have c61258 := (publicBatchWrapper86_copies1914 a h).2.2.2.2.2.2.2.2.2.2.1
  have c61259 := (publicBatchWrapper86_copies1914 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_989_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row989 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_989_17
  simp only [← c61257, ← c61258, ← c61259] at e_989_17
  have hr := e_989_17
  linear_combination hr

theorem publicBatchWrapper86_f16045 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 989 75) = a (.wire 84 27) * a (.virt 16411) := by
  have c61260 := (publicBatchWrapper86_copies1914 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61261 := (publicBatchWrapper86_copies1914 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61262 := (publicBatchWrapper86_copies1914 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_989_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row989 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_989_18
  simp only [← c61260, ← c61261, ← c61262] at e_989_18
  have hr := e_989_18
  linear_combination hr

theorem publicBatchWrapper86_f16046 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 989 79) = a (.wire 84 27) * a (.virt 16412) := by
  have c61263 := (publicBatchWrapper86_copies1914 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61264 := (publicBatchWrapper86_copies1914 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61265 := (publicBatchWrapper86_copies1914 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_989_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row989 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_989_19
  simp only [← c61263, ← c61264, ← c61265] at e_989_19
  have hr := e_989_19
  linear_combination hr

theorem publicBatchWrapper86_f16047 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 990 3) = a (.wire 84 27) * a (.virt 16413) := by
  have c61266 := (publicBatchWrapper86_copies1914 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61267 := (publicBatchWrapper86_copies1914 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61268 := (publicBatchWrapper86_copies1914 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_990_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row990 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_990_0
  simp only [← c61266, ← c61267, ← c61268] at e_990_0
  have hr := e_990_0
  linear_combination hr

theorem publicBatchWrapper86_f16048 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 990 7) = a (.wire 84 27) * a (.virt 16414) := by
  have c61269 := (publicBatchWrapper86_copies1914 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61270 := (publicBatchWrapper86_copies1914 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61271 := (publicBatchWrapper86_copies1914 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_990_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row990 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_990_1
  simp only [← c61269, ← c61270, ← c61271] at e_990_1
  have hr := e_990_1
  linear_combination hr

theorem publicBatchWrapper86_f16049 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 990 11) = a (.wire 84 27) * a (.virt 16415) := by
  have c61272 := (publicBatchWrapper86_copies1914 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61273 := (publicBatchWrapper86_copies1914 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61274 := (publicBatchWrapper86_copies1914 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_990_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row990 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_990_2
  simp only [← c61272, ← c61273, ← c61274] at e_990_2
  have hr := e_990_2
  linear_combination hr

theorem publicBatchWrapper86_f16050 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 990 15) = a (.wire 84 27) * a (.virt 16416) := by
  have c61275 := (publicBatchWrapper86_copies1914 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61276 := (publicBatchWrapper86_copies1914 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61277 := (publicBatchWrapper86_copies1914 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_990_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row990 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_990_3
  simp only [← c61275, ← c61276, ← c61277] at e_990_3
  have hr := e_990_3
  linear_combination hr

theorem publicBatchWrapper86_f16051 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 990 19) = a (.wire 84 27) * a (.virt 16417) := by
  have c61278 := (publicBatchWrapper86_copies1914 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61279 := (publicBatchWrapper86_copies1914 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c61280 := (publicBatchWrapper86_copies1915 a h).1
  have e_990_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row990 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_990_4
  simp only [← c61278, ← c61279, ← c61280] at e_990_4
  have hr := e_990_4
  linear_combination hr

theorem publicBatchWrapper86_f16052 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 990 23) = a (.wire 84 27) * a (.virt 16418) := by
  have c61281 := (publicBatchWrapper86_copies1915 a h).2.1
  have c61282 := (publicBatchWrapper86_copies1915 a h).2.2.1
  have c61283 := (publicBatchWrapper86_copies1915 a h).2.2.2.1
  have e_990_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row990 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_990_5
  simp only [← c61281, ← c61282, ← c61283] at e_990_5
  have hr := e_990_5
  linear_combination hr

theorem publicBatchWrapper86_f16053 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 990 27) = a (.wire 84 27) * a (.virt 16419) := by
  have c61284 := (publicBatchWrapper86_copies1915 a h).2.2.2.2.1
  have c61285 := (publicBatchWrapper86_copies1915 a h).2.2.2.2.2.1
  have c61286 := (publicBatchWrapper86_copies1915 a h).2.2.2.2.2.2.1
  have e_990_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row990 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_990_6
  simp only [← c61284, ← c61285, ← c61286] at e_990_6
  have hr := e_990_6
  linear_combination hr

theorem publicBatchWrapper86_f16054 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 990 31) = a (.wire 84 27) * a (.virt 16420) := by
  have c61287 := (publicBatchWrapper86_copies1915 a h).2.2.2.2.2.2.2.1
  have c61288 := (publicBatchWrapper86_copies1915 a h).2.2.2.2.2.2.2.2.1
  have c61289 := (publicBatchWrapper86_copies1915 a h).2.2.2.2.2.2.2.2.2.1
  have e_990_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row990 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_990_7
  simp only [← c61287, ← c61288, ← c61289] at e_990_7
  have hr := e_990_7
  linear_combination hr

theorem publicBatchWrapper86_f16055 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 990 35) = a (.wire 84 27) * a (.virt 16421) := by
  have c61290 := (publicBatchWrapper86_copies1915 a h).2.2.2.2.2.2.2.2.2.2.1
  have c61291 := (publicBatchWrapper86_copies1915 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c61292 := (publicBatchWrapper86_copies1915 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_990_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row990 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_990_8
  simp only [← c61290, ← c61291, ← c61292] at e_990_8
  have hr := e_990_8
  linear_combination hr

theorem publicBatchWrapper86_f16056 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 990 39) = a (.wire 84 27) * a (.virt 16422) := by
  have c61293 := (publicBatchWrapper86_copies1915 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61294 := (publicBatchWrapper86_copies1915 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61295 := (publicBatchWrapper86_copies1915 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_990_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row990 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_990_9
  simp only [← c61293, ← c61294, ← c61295] at e_990_9
  have hr := e_990_9
  linear_combination hr

theorem publicBatchWrapper86_f16057 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 990 43) = a (.wire 84 27) * a (.virt 16423) := by
  have c61296 := (publicBatchWrapper86_copies1915 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61297 := (publicBatchWrapper86_copies1915 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61298 := (publicBatchWrapper86_copies1915 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_990_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row990 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_990_10
  simp only [← c61296, ← c61297, ← c61298] at e_990_10
  have hr := e_990_10
  linear_combination hr

theorem publicBatchWrapper86_f16058 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 990 47) = a (.wire 84 27) * a (.virt 16424) := by
  have c61299 := (publicBatchWrapper86_copies1915 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61300 := (publicBatchWrapper86_copies1915 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61301 := (publicBatchWrapper86_copies1915 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_990_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row990 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_990_11
  simp only [← c61299, ← c61300, ← c61301] at e_990_11
  have hr := e_990_11
  linear_combination hr

theorem publicBatchWrapper86_f16059 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 990 51) = a (.wire 84 27) * a (.virt 16425) := by
  have c61302 := (publicBatchWrapper86_copies1915 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61303 := (publicBatchWrapper86_copies1915 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61304 := (publicBatchWrapper86_copies1915 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_990_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row990 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_990_12
  simp only [← c61302, ← c61303, ← c61304] at e_990_12
  have hr := e_990_12
  linear_combination hr

theorem publicBatchWrapper86_f16060 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 990 55) = a (.wire 84 27) * a (.virt 16426) := by
  have c61305 := (publicBatchWrapper86_copies1915 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61306 := (publicBatchWrapper86_copies1915 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61307 := (publicBatchWrapper86_copies1915 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_990_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row990 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_990_13
  simp only [← c61305, ← c61306, ← c61307] at e_990_13
  have hr := e_990_13
  linear_combination hr

theorem publicBatchWrapper86_f16061 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 990 59) = a (.wire 84 27) * a (.virt 16427) := by
  have c61308 := (publicBatchWrapper86_copies1915 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61309 := (publicBatchWrapper86_copies1915 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61310 := (publicBatchWrapper86_copies1915 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_990_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row990 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_990_14
  simp only [← c61308, ← c61309, ← c61310] at e_990_14
  have hr := e_990_14
  linear_combination hr

theorem publicBatchWrapper86_f16062 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 990 63) = a (.wire 84 27) * a (.virt 16428) := by
  have c61311 := (publicBatchWrapper86_copies1915 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c61312 := (publicBatchWrapper86_copies1916 a h).1
  have c61313 := (publicBatchWrapper86_copies1916 a h).2.1
  have e_990_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row990 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_990_15
  simp only [← c61311, ← c61312, ← c61313] at e_990_15
  have hr := e_990_15
  linear_combination hr

theorem publicBatchWrapper86_f16063 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 990 67) = a (.wire 84 27) * a (.virt 16429) := by
  have c61314 := (publicBatchWrapper86_copies1916 a h).2.2.1
  have c61315 := (publicBatchWrapper86_copies1916 a h).2.2.2.1
  have c61316 := (publicBatchWrapper86_copies1916 a h).2.2.2.2.1
  have e_990_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row990 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_990_16
  simp only [← c61314, ← c61315, ← c61316] at e_990_16
  have hr := e_990_16
  linear_combination hr

theorem publicBatchWrapper86_f16064 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 990 71) = a (.wire 84 27) * a (.virt 16430) := by
  have c61317 := (publicBatchWrapper86_copies1916 a h).2.2.2.2.2.1
  have c61318 := (publicBatchWrapper86_copies1916 a h).2.2.2.2.2.2.1
  have c61319 := (publicBatchWrapper86_copies1916 a h).2.2.2.2.2.2.2.1
  have e_990_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row990 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_990_17
  simp only [← c61317, ← c61318, ← c61319] at e_990_17
  have hr := e_990_17
  linear_combination hr

theorem publicBatchWrapper86_f16065 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 990 75) = a (.wire 84 27) * a (.virt 16431) := by
  have c61320 := (publicBatchWrapper86_copies1916 a h).2.2.2.2.2.2.2.2.1
  have c61321 := (publicBatchWrapper86_copies1916 a h).2.2.2.2.2.2.2.2.2.1
  have c61322 := (publicBatchWrapper86_copies1916 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_990_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row990 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_990_18
  simp only [← c61320, ← c61321, ← c61322] at e_990_18
  have hr := e_990_18
  linear_combination hr

theorem publicBatchWrapper86_f16066 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 990 79) = a (.wire 84 27) * a (.virt 16432) := by
  have c61323 := (publicBatchWrapper86_copies1916 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c61324 := (publicBatchWrapper86_copies1916 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61325 := (publicBatchWrapper86_copies1916 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_990_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row990 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_990_19
  simp only [← c61323, ← c61324, ← c61325] at e_990_19
  have hr := e_990_19
  linear_combination hr

theorem publicBatchWrapper86_f16067 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 991 3) = a (.wire 84 27) * a (.virt 16433) := by
  have c61326 := (publicBatchWrapper86_copies1916 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61327 := (publicBatchWrapper86_copies1916 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61328 := (publicBatchWrapper86_copies1916 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_991_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row991 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_991_0
  simp only [← c61326, ← c61327, ← c61328] at e_991_0
  have hr := e_991_0
  linear_combination hr

theorem publicBatchWrapper86_f16068 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 991 7) = a (.wire 84 27) * a (.virt 16434) := by
  have c61329 := (publicBatchWrapper86_copies1916 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61330 := (publicBatchWrapper86_copies1916 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61331 := (publicBatchWrapper86_copies1916 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_991_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row991 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_991_1
  simp only [← c61329, ← c61330, ← c61331] at e_991_1
  have hr := e_991_1
  linear_combination hr

theorem publicBatchWrapper86_f16069 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 991 11) = a (.wire 84 27) * a (.virt 16435) := by
  have c61332 := (publicBatchWrapper86_copies1916 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61333 := (publicBatchWrapper86_copies1916 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61334 := (publicBatchWrapper86_copies1916 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_991_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row991 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_991_2
  simp only [← c61332, ← c61333, ← c61334] at e_991_2
  have hr := e_991_2
  linear_combination hr

theorem publicBatchWrapper86_f16070 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 991 15) = a (.wire 84 27) * a (.virt 16436) := by
  have c61335 := (publicBatchWrapper86_copies1916 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61336 := (publicBatchWrapper86_copies1916 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61337 := (publicBatchWrapper86_copies1916 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_991_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row991 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_991_3
  simp only [← c61335, ← c61336, ← c61337] at e_991_3
  have hr := e_991_3
  linear_combination hr

theorem publicBatchWrapper86_f16071 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 991 19) = a (.wire 84 27) * a (.virt 16437) := by
  have c61338 := (publicBatchWrapper86_copies1916 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61339 := (publicBatchWrapper86_copies1916 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61340 := (publicBatchWrapper86_copies1916 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_991_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row991 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_991_4
  simp only [← c61338, ← c61339, ← c61340] at e_991_4
  have hr := e_991_4
  linear_combination hr

theorem publicBatchWrapper86_f16072 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 991 23) = a (.wire 84 27) * a (.virt 16438) := by
  have c61341 := (publicBatchWrapper86_copies1916 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61342 := (publicBatchWrapper86_copies1916 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61343 := (publicBatchWrapper86_copies1916 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_991_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row991 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_991_5
  simp only [← c61341, ← c61342, ← c61343] at e_991_5
  have hr := e_991_5
  linear_combination hr

theorem publicBatchWrapper86_f16073 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 991 27) = a (.wire 84 27) * a (.virt 16439) := by
  have c61344 := (publicBatchWrapper86_copies1917 a h).1
  have c61345 := (publicBatchWrapper86_copies1917 a h).2.1
  have c61346 := (publicBatchWrapper86_copies1917 a h).2.2.1
  have e_991_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row991 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_991_6
  simp only [← c61344, ← c61345, ← c61346] at e_991_6
  have hr := e_991_6
  linear_combination hr

theorem publicBatchWrapper86_f16074 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 991 31) = a (.wire 84 27) * a (.virt 16440) := by
  have c61347 := (publicBatchWrapper86_copies1917 a h).2.2.2.1
  have c61348 := (publicBatchWrapper86_copies1917 a h).2.2.2.2.1
  have c61349 := (publicBatchWrapper86_copies1917 a h).2.2.2.2.2.1
  have e_991_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row991 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_991_7
  simp only [← c61347, ← c61348, ← c61349] at e_991_7
  have hr := e_991_7
  linear_combination hr

theorem publicBatchWrapper86_f16075 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 991 35) = a (.wire 84 27) * a (.virt 16441) := by
  have c61350 := (publicBatchWrapper86_copies1917 a h).2.2.2.2.2.2.1
  have c61351 := (publicBatchWrapper86_copies1917 a h).2.2.2.2.2.2.2.1
  have c61352 := (publicBatchWrapper86_copies1917 a h).2.2.2.2.2.2.2.2.1
  have e_991_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row991 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_991_8
  simp only [← c61350, ← c61351, ← c61352] at e_991_8
  have hr := e_991_8
  linear_combination hr

theorem publicBatchWrapper86_f16076 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 991 39) = a (.wire 84 27) * a (.virt 16442) := by
  have c61353 := (publicBatchWrapper86_copies1917 a h).2.2.2.2.2.2.2.2.2.1
  have c61354 := (publicBatchWrapper86_copies1917 a h).2.2.2.2.2.2.2.2.2.2.1
  have c61355 := (publicBatchWrapper86_copies1917 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_991_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row991 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_991_9
  simp only [← c61353, ← c61354, ← c61355] at e_991_9
  have hr := e_991_9
  linear_combination hr

theorem publicBatchWrapper86_f16077 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 991 43) = a (.wire 84 27) * a (.virt 16443) := by
  have c61356 := (publicBatchWrapper86_copies1917 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61357 := (publicBatchWrapper86_copies1917 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61358 := (publicBatchWrapper86_copies1917 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_991_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row991 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_991_10
  simp only [← c61356, ← c61357, ← c61358] at e_991_10
  have hr := e_991_10
  linear_combination hr

theorem publicBatchWrapper86_f16078 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 991 47) = a (.wire 84 27) * a (.virt 16444) := by
  have c61359 := (publicBatchWrapper86_copies1917 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61360 := (publicBatchWrapper86_copies1917 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61361 := (publicBatchWrapper86_copies1917 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_991_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row991 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_991_11
  simp only [← c61359, ← c61360, ← c61361] at e_991_11
  have hr := e_991_11
  linear_combination hr

theorem publicBatchWrapper86_f16079 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 991 51) = a (.wire 84 27) * a (.virt 16445) := by
  have c61362 := (publicBatchWrapper86_copies1917 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61363 := (publicBatchWrapper86_copies1917 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61364 := (publicBatchWrapper86_copies1917 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_991_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row991 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_991_12
  simp only [← c61362, ← c61363, ← c61364] at e_991_12
  have hr := e_991_12
  linear_combination hr

theorem publicBatchWrapper86_f16080 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 991 55) = a (.wire 84 27) * a (.virt 16446) := by
  have c61365 := (publicBatchWrapper86_copies1917 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61366 := (publicBatchWrapper86_copies1917 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61367 := (publicBatchWrapper86_copies1917 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_991_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row991 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_991_13
  simp only [← c61365, ← c61366, ← c61367] at e_991_13
  have hr := e_991_13
  linear_combination hr

theorem publicBatchWrapper86_f16081 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 991 59) = a (.wire 84 27) * a (.virt 16447) := by
  have c61368 := (publicBatchWrapper86_copies1917 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61369 := (publicBatchWrapper86_copies1917 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61370 := (publicBatchWrapper86_copies1917 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_991_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row991 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_991_14
  simp only [← c61368, ← c61369, ← c61370] at e_991_14
  have hr := e_991_14
  linear_combination hr

theorem publicBatchWrapper86_f16082 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 991 63) = a (.wire 84 27) * a (.virt 16448) := by
  have c61371 := (publicBatchWrapper86_copies1917 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61372 := (publicBatchWrapper86_copies1917 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61373 := (publicBatchWrapper86_copies1917 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_991_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row991 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_991_15
  simp only [← c61371, ← c61372, ← c61373] at e_991_15
  have hr := e_991_15
  linear_combination hr

theorem publicBatchWrapper86_f16083 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 991 67) = a (.wire 84 27) * a (.virt 16449) := by
  have c61374 := (publicBatchWrapper86_copies1917 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61375 := (publicBatchWrapper86_copies1917 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c61376 := (publicBatchWrapper86_copies1918 a h).1
  have e_991_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row991 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_991_16
  simp only [← c61374, ← c61375, ← c61376] at e_991_16
  have hr := e_991_16
  linear_combination hr

theorem publicBatchWrapper86_f16084 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 991 71) = a (.wire 84 27) * a (.virt 16450) := by
  have c61377 := (publicBatchWrapper86_copies1918 a h).2.1
  have c61378 := (publicBatchWrapper86_copies1918 a h).2.2.1
  have c61379 := (publicBatchWrapper86_copies1918 a h).2.2.2.1
  have e_991_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row991 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_991_17
  simp only [← c61377, ← c61378, ← c61379] at e_991_17
  have hr := e_991_17
  linear_combination hr

theorem publicBatchWrapper86_f16085 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 991 75) = a (.wire 84 27) * a (.virt 16451) := by
  have c61380 := (publicBatchWrapper86_copies1918 a h).2.2.2.2.1
  have c61381 := (publicBatchWrapper86_copies1918 a h).2.2.2.2.2.1
  have c61382 := (publicBatchWrapper86_copies1918 a h).2.2.2.2.2.2.1
  have e_991_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row991 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_991_18
  simp only [← c61380, ← c61381, ← c61382] at e_991_18
  have hr := e_991_18
  linear_combination hr

theorem publicBatchWrapper86_f16086 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 991 79) = a (.wire 84 27) * a (.virt 16452) := by
  have c61383 := (publicBatchWrapper86_copies1918 a h).2.2.2.2.2.2.2.1
  have c61384 := (publicBatchWrapper86_copies1918 a h).2.2.2.2.2.2.2.2.1
  have c61385 := (publicBatchWrapper86_copies1918 a h).2.2.2.2.2.2.2.2.2.1
  have e_991_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row991 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_991_19
  simp only [← c61383, ← c61384, ← c61385] at e_991_19
  have hr := e_991_19
  linear_combination hr

theorem publicBatchWrapper86_f16087 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 992 3) = a (.wire 84 27) * a (.virt 16453) := by
  have c61386 := (publicBatchWrapper86_copies1918 a h).2.2.2.2.2.2.2.2.2.2.1
  have c61387 := (publicBatchWrapper86_copies1918 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c61388 := (publicBatchWrapper86_copies1918 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_992_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row992 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_992_0
  simp only [← c61386, ← c61387, ← c61388] at e_992_0
  have hr := e_992_0
  linear_combination hr

theorem publicBatchWrapper86_f16088 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 992 7) = a (.wire 84 27) * a (.virt 16454) := by
  have c61389 := (publicBatchWrapper86_copies1918 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61390 := (publicBatchWrapper86_copies1918 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61391 := (publicBatchWrapper86_copies1918 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_992_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row992 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_992_1
  simp only [← c61389, ← c61390, ← c61391] at e_992_1
  have hr := e_992_1
  linear_combination hr

theorem publicBatchWrapper86_f16089 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 992 11) = a (.wire 84 27) * a (.virt 16455) := by
  have c61392 := (publicBatchWrapper86_copies1918 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61393 := (publicBatchWrapper86_copies1918 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61394 := (publicBatchWrapper86_copies1918 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_992_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row992 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_992_2
  simp only [← c61392, ← c61393, ← c61394] at e_992_2
  have hr := e_992_2
  linear_combination hr

theorem publicBatchWrapper86_f16090 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 992 15) = a (.wire 84 27) * a (.virt 16456) := by
  have c61395 := (publicBatchWrapper86_copies1918 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61396 := (publicBatchWrapper86_copies1918 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61397 := (publicBatchWrapper86_copies1918 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_992_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row992 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_992_3
  simp only [← c61395, ← c61396, ← c61397] at e_992_3
  have hr := e_992_3
  linear_combination hr

theorem publicBatchWrapper86_f16091 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 992 19) = a (.wire 84 27) * a (.virt 16457) := by
  have c61398 := (publicBatchWrapper86_copies1918 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61399 := (publicBatchWrapper86_copies1918 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61400 := (publicBatchWrapper86_copies1918 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_992_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row992 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_992_4
  simp only [← c61398, ← c61399, ← c61400] at e_992_4
  have hr := e_992_4
  linear_combination hr

theorem publicBatchWrapper86_f16092 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 992 23) = a (.wire 84 27) * a (.virt 16458) := by
  have c61401 := (publicBatchWrapper86_copies1918 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61402 := (publicBatchWrapper86_copies1918 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61403 := (publicBatchWrapper86_copies1918 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_992_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row992 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_992_5
  simp only [← c61401, ← c61402, ← c61403] at e_992_5
  have hr := e_992_5
  linear_combination hr

theorem publicBatchWrapper86_f16093 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 992 27) = a (.wire 84 27) * a (.virt 16459) := by
  have c61404 := (publicBatchWrapper86_copies1918 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61405 := (publicBatchWrapper86_copies1918 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61406 := (publicBatchWrapper86_copies1918 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_992_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row992 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_992_6
  simp only [← c61404, ← c61405, ← c61406] at e_992_6
  have hr := e_992_6
  linear_combination hr

theorem publicBatchWrapper86_f16094 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 992 31) = a (.wire 84 27) * a (.virt 16460) := by
  have c61407 := (publicBatchWrapper86_copies1918 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c61408 := (publicBatchWrapper86_copies1919 a h).1
  have c61409 := (publicBatchWrapper86_copies1919 a h).2.1
  have e_992_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row992 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_992_7
  simp only [← c61407, ← c61408, ← c61409] at e_992_7
  have hr := e_992_7
  linear_combination hr

theorem publicBatchWrapper86_f16095 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 992 35) = a (.wire 84 27) * a (.virt 16461) := by
  have c61410 := (publicBatchWrapper86_copies1919 a h).2.2.1
  have c61411 := (publicBatchWrapper86_copies1919 a h).2.2.2.1
  have c61412 := (publicBatchWrapper86_copies1919 a h).2.2.2.2.1
  have e_992_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row992 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_992_8
  simp only [← c61410, ← c61411, ← c61412] at e_992_8
  have hr := e_992_8
  linear_combination hr

theorem publicBatchWrapper86_f16096 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 992 39) = a (.wire 84 27) * a (.virt 16462) := by
  have c61413 := (publicBatchWrapper86_copies1919 a h).2.2.2.2.2.1
  have c61414 := (publicBatchWrapper86_copies1919 a h).2.2.2.2.2.2.1
  have c61415 := (publicBatchWrapper86_copies1919 a h).2.2.2.2.2.2.2.1
  have e_992_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row992 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_992_9
  simp only [← c61413, ← c61414, ← c61415] at e_992_9
  have hr := e_992_9
  linear_combination hr

theorem publicBatchWrapper86_f16097 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 992 43) = a (.wire 84 27) * a (.virt 16463) := by
  have c61416 := (publicBatchWrapper86_copies1919 a h).2.2.2.2.2.2.2.2.1
  have c61417 := (publicBatchWrapper86_copies1919 a h).2.2.2.2.2.2.2.2.2.1
  have c61418 := (publicBatchWrapper86_copies1919 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_992_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row992 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_992_10
  simp only [← c61416, ← c61417, ← c61418] at e_992_10
  have hr := e_992_10
  linear_combination hr

theorem publicBatchWrapper86_f16098 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 992 47) = a (.wire 84 27) * a (.virt 16464) := by
  have c61419 := (publicBatchWrapper86_copies1919 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c61420 := (publicBatchWrapper86_copies1919 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61421 := (publicBatchWrapper86_copies1919 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_992_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row992 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_992_11
  simp only [← c61419, ← c61420, ← c61421] at e_992_11
  have hr := e_992_11
  linear_combination hr

theorem publicBatchWrapper86_f16099 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 992 51) = a (.wire 84 27) * a (.virt 16465) := by
  have c61422 := (publicBatchWrapper86_copies1919 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61423 := (publicBatchWrapper86_copies1919 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61424 := (publicBatchWrapper86_copies1919 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_992_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row992 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_992_12
  simp only [← c61422, ← c61423, ← c61424] at e_992_12
  have hr := e_992_12
  linear_combination hr

theorem publicBatchWrapper86_f16100 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 992 55) = a (.wire 84 27) * a (.virt 16466) := by
  have c61425 := (publicBatchWrapper86_copies1919 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61426 := (publicBatchWrapper86_copies1919 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61427 := (publicBatchWrapper86_copies1919 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_992_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row992 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_992_13
  simp only [← c61425, ← c61426, ← c61427] at e_992_13
  have hr := e_992_13
  linear_combination hr

theorem publicBatchWrapper86_f16101 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 992 59) = a (.wire 84 27) * a (.virt 16467) := by
  have c61428 := (publicBatchWrapper86_copies1919 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61429 := (publicBatchWrapper86_copies1919 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61430 := (publicBatchWrapper86_copies1919 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_992_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row992 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_992_14
  simp only [← c61428, ← c61429, ← c61430] at e_992_14
  have hr := e_992_14
  linear_combination hr

theorem publicBatchWrapper86_f16102 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 992 63) = a (.wire 84 27) * a (.virt 16468) := by
  have c61431 := (publicBatchWrapper86_copies1919 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61432 := (publicBatchWrapper86_copies1919 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61433 := (publicBatchWrapper86_copies1919 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_992_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row992 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_992_15
  simp only [← c61431, ← c61432, ← c61433] at e_992_15
  have hr := e_992_15
  linear_combination hr

theorem publicBatchWrapper86_f16103 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 992 67) = a (.wire 84 27) * a (.virt 16469) := by
  have c61434 := (publicBatchWrapper86_copies1919 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61435 := (publicBatchWrapper86_copies1919 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61436 := (publicBatchWrapper86_copies1919 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_992_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row992 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_992_16
  simp only [← c61434, ← c61435, ← c61436] at e_992_16
  have hr := e_992_16
  linear_combination hr

theorem publicBatchWrapper86_f16104 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 992 71) = a (.wire 84 27) * a (.virt 16470) := by
  have c61437 := (publicBatchWrapper86_copies1919 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61438 := (publicBatchWrapper86_copies1919 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61439 := (publicBatchWrapper86_copies1919 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_992_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row992 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_992_17
  simp only [← c61437, ← c61438, ← c61439] at e_992_17
  have hr := e_992_17
  linear_combination hr

theorem publicBatchWrapper86_f16105 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 992 75) = a (.wire 84 27) * a (.virt 16471) := by
  have c61440 := (publicBatchWrapper86_copies1920 a h).1
  have c61441 := (publicBatchWrapper86_copies1920 a h).2.1
  have c61442 := (publicBatchWrapper86_copies1920 a h).2.2.1
  have e_992_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row992 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_992_18
  simp only [← c61440, ← c61441, ← c61442] at e_992_18
  have hr := e_992_18
  linear_combination hr

theorem publicBatchWrapper86_f16106 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 992 79) = a (.wire 84 27) * a (.virt 16472) := by
  have c61443 := (publicBatchWrapper86_copies1920 a h).2.2.2.1
  have c61444 := (publicBatchWrapper86_copies1920 a h).2.2.2.2.1
  have c61445 := (publicBatchWrapper86_copies1920 a h).2.2.2.2.2.1
  have e_992_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row992 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_992_19
  simp only [← c61443, ← c61444, ← c61445] at e_992_19
  have hr := e_992_19
  linear_combination hr

theorem publicBatchWrapper86_f16107 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 993 3) = a (.wire 84 27) * a (.virt 16473) := by
  have c61446 := (publicBatchWrapper86_copies1920 a h).2.2.2.2.2.2.1
  have c61447 := (publicBatchWrapper86_copies1920 a h).2.2.2.2.2.2.2.1
  have c61448 := (publicBatchWrapper86_copies1920 a h).2.2.2.2.2.2.2.2.1
  have e_993_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row993 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_993_0
  simp only [← c61446, ← c61447, ← c61448] at e_993_0
  have hr := e_993_0
  linear_combination hr

theorem publicBatchWrapper86_f16108 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 993 7) = a (.wire 84 27) * a (.virt 16474) := by
  have c61449 := (publicBatchWrapper86_copies1920 a h).2.2.2.2.2.2.2.2.2.1
  have c61450 := (publicBatchWrapper86_copies1920 a h).2.2.2.2.2.2.2.2.2.2.1
  have c61451 := (publicBatchWrapper86_copies1920 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_993_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row993 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_993_1
  simp only [← c61449, ← c61450, ← c61451] at e_993_1
  have hr := e_993_1
  linear_combination hr

theorem publicBatchWrapper86_f16109 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 993 11) = a (.wire 84 27) * a (.virt 16475) := by
  have c61452 := (publicBatchWrapper86_copies1920 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61453 := (publicBatchWrapper86_copies1920 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61454 := (publicBatchWrapper86_copies1920 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_993_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row993 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_993_2
  simp only [← c61452, ← c61453, ← c61454] at e_993_2
  have hr := e_993_2
  linear_combination hr

theorem publicBatchWrapper86_f16110 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 993 15) = a (.wire 84 27) * a (.virt 16476) := by
  have c61455 := (publicBatchWrapper86_copies1920 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61456 := (publicBatchWrapper86_copies1920 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61457 := (publicBatchWrapper86_copies1920 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_993_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row993 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_993_3
  simp only [← c61455, ← c61456, ← c61457] at e_993_3
  have hr := e_993_3
  linear_combination hr

theorem publicBatchWrapper86_f16111 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 993 19) = a (.wire 84 27) * a (.virt 16477) := by
  have c61458 := (publicBatchWrapper86_copies1920 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61459 := (publicBatchWrapper86_copies1920 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61460 := (publicBatchWrapper86_copies1920 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_993_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row993 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_993_4
  simp only [← c61458, ← c61459, ← c61460] at e_993_4
  have hr := e_993_4
  linear_combination hr

theorem publicBatchWrapper86_f16112 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 993 23) = a (.wire 84 27) * a (.virt 16478) := by
  have c61461 := (publicBatchWrapper86_copies1920 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61462 := (publicBatchWrapper86_copies1920 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61463 := (publicBatchWrapper86_copies1920 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_993_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row993 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_993_5
  simp only [← c61461, ← c61462, ← c61463] at e_993_5
  have hr := e_993_5
  linear_combination hr

theorem publicBatchWrapper86_f16113 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 993 27) = a (.wire 84 27) * a (.virt 16479) := by
  have c61464 := (publicBatchWrapper86_copies1920 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61465 := (publicBatchWrapper86_copies1920 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61466 := (publicBatchWrapper86_copies1920 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_993_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row993 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_993_6
  simp only [← c61464, ← c61465, ← c61466] at e_993_6
  have hr := e_993_6
  linear_combination hr

theorem publicBatchWrapper86_f16114 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 993 31) = a (.wire 84 27) * a (.virt 16480) := by
  have c61467 := (publicBatchWrapper86_copies1920 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61468 := (publicBatchWrapper86_copies1920 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61469 := (publicBatchWrapper86_copies1920 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_993_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row993 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_993_7
  simp only [← c61467, ← c61468, ← c61469] at e_993_7
  have hr := e_993_7
  linear_combination hr

theorem publicBatchWrapper86_f16115 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 993 35) = a (.wire 84 27) * a (.virt 16481) := by
  have c61470 := (publicBatchWrapper86_copies1920 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61471 := (publicBatchWrapper86_copies1920 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c61472 := (publicBatchWrapper86_copies1921 a h).1
  have e_993_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row993 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_993_8
  simp only [← c61470, ← c61471, ← c61472] at e_993_8
  have hr := e_993_8
  linear_combination hr

theorem publicBatchWrapper86_f16116 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 993 39) = a (.wire 84 27) * a (.virt 16482) := by
  have c61473 := (publicBatchWrapper86_copies1921 a h).2.1
  have c61474 := (publicBatchWrapper86_copies1921 a h).2.2.1
  have c61475 := (publicBatchWrapper86_copies1921 a h).2.2.2.1
  have e_993_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row993 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_993_9
  simp only [← c61473, ← c61474, ← c61475] at e_993_9
  have hr := e_993_9
  linear_combination hr

theorem publicBatchWrapper86_f16117 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 993 43) = a (.wire 84 27) * a (.virt 16483) := by
  have c61476 := (publicBatchWrapper86_copies1921 a h).2.2.2.2.1
  have c61477 := (publicBatchWrapper86_copies1921 a h).2.2.2.2.2.1
  have c61478 := (publicBatchWrapper86_copies1921 a h).2.2.2.2.2.2.1
  have e_993_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row993 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_993_10
  simp only [← c61476, ← c61477, ← c61478] at e_993_10
  have hr := e_993_10
  linear_combination hr

theorem publicBatchWrapper86_f16118 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 993 47) = a (.wire 84 27) * a (.virt 16484) := by
  have c61479 := (publicBatchWrapper86_copies1921 a h).2.2.2.2.2.2.2.1
  have c61480 := (publicBatchWrapper86_copies1921 a h).2.2.2.2.2.2.2.2.1
  have c61481 := (publicBatchWrapper86_copies1921 a h).2.2.2.2.2.2.2.2.2.1
  have e_993_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row993 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_993_11
  simp only [← c61479, ← c61480, ← c61481] at e_993_11
  have hr := e_993_11
  linear_combination hr

theorem publicBatchWrapper86_f16119 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 993 51) = a (.wire 84 27) * a (.virt 16485) := by
  have c61482 := (publicBatchWrapper86_copies1921 a h).2.2.2.2.2.2.2.2.2.2.1
  have c61483 := (publicBatchWrapper86_copies1921 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c61484 := (publicBatchWrapper86_copies1921 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_993_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row993 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_993_12
  simp only [← c61482, ← c61483, ← c61484] at e_993_12
  have hr := e_993_12
  linear_combination hr

theorem publicBatchWrapper86_f16120 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 993 55) = a (.wire 84 27) * a (.virt 16486) := by
  have c61485 := (publicBatchWrapper86_copies1921 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61486 := (publicBatchWrapper86_copies1921 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61487 := (publicBatchWrapper86_copies1921 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_993_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row993 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_993_13
  simp only [← c61485, ← c61486, ← c61487] at e_993_13
  have hr := e_993_13
  linear_combination hr

theorem publicBatchWrapper86_f16121 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 993 59) = a (.wire 84 27) * a (.virt 16487) := by
  have c61488 := (publicBatchWrapper86_copies1921 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61489 := (publicBatchWrapper86_copies1921 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61490 := (publicBatchWrapper86_copies1921 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_993_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row993 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_993_14
  simp only [← c61488, ← c61489, ← c61490] at e_993_14
  have hr := e_993_14
  linear_combination hr

theorem publicBatchWrapper86_f16122 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 993 63) = a (.wire 84 27) * a (.virt 16488) := by
  have c61491 := (publicBatchWrapper86_copies1921 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61492 := (publicBatchWrapper86_copies1921 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61493 := (publicBatchWrapper86_copies1921 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_993_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row993 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_993_15
  simp only [← c61491, ← c61492, ← c61493] at e_993_15
  have hr := e_993_15
  linear_combination hr

theorem publicBatchWrapper86_f16123 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 993 67) = a (.wire 84 27) * a (.virt 16489) := by
  have c61494 := (publicBatchWrapper86_copies1921 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61495 := (publicBatchWrapper86_copies1921 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61496 := (publicBatchWrapper86_copies1921 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_993_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row993 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_993_16
  simp only [← c61494, ← c61495, ← c61496] at e_993_16
  have hr := e_993_16
  linear_combination hr

theorem publicBatchWrapper86_f16124 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 993 71) = a (.wire 84 27) * a (.virt 16490) := by
  have c61497 := (publicBatchWrapper86_copies1921 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61498 := (publicBatchWrapper86_copies1921 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61499 := (publicBatchWrapper86_copies1921 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_993_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row993 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_993_17
  simp only [← c61497, ← c61498, ← c61499] at e_993_17
  have hr := e_993_17
  linear_combination hr

theorem publicBatchWrapper86_f16125 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 993 75) = a (.wire 84 27) * a (.virt 16491) := by
  have c61500 := (publicBatchWrapper86_copies1921 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61501 := (publicBatchWrapper86_copies1921 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61502 := (publicBatchWrapper86_copies1921 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_993_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row993 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_993_18
  simp only [← c61500, ← c61501, ← c61502] at e_993_18
  have hr := e_993_18
  linear_combination hr

theorem publicBatchWrapper86_f16126 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 993 79) = a (.wire 84 27) * a (.virt 16492) := by
  have c61503 := (publicBatchWrapper86_copies1921 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c61504 := (publicBatchWrapper86_copies1922 a h).1
  have c61505 := (publicBatchWrapper86_copies1922 a h).2.1
  have e_993_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row993 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_993_19
  simp only [← c61503, ← c61504, ← c61505] at e_993_19
  have hr := e_993_19
  linear_combination hr

theorem publicBatchWrapper86_f16127 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 994 3) = a (.wire 84 27) * a (.virt 16493) := by
  have c61506 := (publicBatchWrapper86_copies1922 a h).2.2.1
  have c61507 := (publicBatchWrapper86_copies1922 a h).2.2.2.1
  have c61508 := (publicBatchWrapper86_copies1922 a h).2.2.2.2.1
  have e_994_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row994 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_994_0
  simp only [← c61506, ← c61507, ← c61508] at e_994_0
  have hr := e_994_0
  linear_combination hr

theorem publicBatchWrapper86_f16128 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 994 7) = a (.wire 84 27) * a (.virt 16494) := by
  have c61509 := (publicBatchWrapper86_copies1922 a h).2.2.2.2.2.1
  have c61510 := (publicBatchWrapper86_copies1922 a h).2.2.2.2.2.2.1
  have c61511 := (publicBatchWrapper86_copies1922 a h).2.2.2.2.2.2.2.1
  have e_994_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row994 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_994_1
  simp only [← c61509, ← c61510, ← c61511] at e_994_1
  have hr := e_994_1
  linear_combination hr

theorem publicBatchWrapper86_f16129 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 994 11) = a (.wire 84 27) * a (.virt 16495) := by
  have c61512 := (publicBatchWrapper86_copies1922 a h).2.2.2.2.2.2.2.2.1
  have c61513 := (publicBatchWrapper86_copies1922 a h).2.2.2.2.2.2.2.2.2.1
  have c61514 := (publicBatchWrapper86_copies1922 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_994_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row994 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_994_2
  simp only [← c61512, ← c61513, ← c61514] at e_994_2
  have hr := e_994_2
  linear_combination hr

theorem publicBatchWrapper86_f16130 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 994 15) = a (.wire 84 27) * a (.virt 16496) := by
  have c61515 := (publicBatchWrapper86_copies1922 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c61516 := (publicBatchWrapper86_copies1922 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61517 := (publicBatchWrapper86_copies1922 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_994_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row994 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_994_3
  simp only [← c61515, ← c61516, ← c61517] at e_994_3
  have hr := e_994_3
  linear_combination hr

theorem publicBatchWrapper86_f16131 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 994 19) = a (.wire 84 27) * a (.virt 16497) := by
  have c61518 := (publicBatchWrapper86_copies1922 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61519 := (publicBatchWrapper86_copies1922 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61520 := (publicBatchWrapper86_copies1922 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_994_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row994 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_994_4
  simp only [← c61518, ← c61519, ← c61520] at e_994_4
  have hr := e_994_4
  linear_combination hr

theorem publicBatchWrapper86_f16132 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 994 23) = a (.wire 84 27) * a (.virt 16498) := by
  have c61521 := (publicBatchWrapper86_copies1922 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61522 := (publicBatchWrapper86_copies1922 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61523 := (publicBatchWrapper86_copies1922 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_994_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row994 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_994_5
  simp only [← c61521, ← c61522, ← c61523] at e_994_5
  have hr := e_994_5
  linear_combination hr

theorem publicBatchWrapper86_f16133 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 994 27) = a (.wire 84 27) * a (.virt 16499) := by
  have c61524 := (publicBatchWrapper86_copies1922 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61525 := (publicBatchWrapper86_copies1922 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61526 := (publicBatchWrapper86_copies1922 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_994_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row994 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_994_6
  simp only [← c61524, ← c61525, ← c61526] at e_994_6
  have hr := e_994_6
  linear_combination hr

theorem publicBatchWrapper86_f16134 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 994 31) = a (.wire 84 27) * a (.virt 16500) := by
  have c61527 := (publicBatchWrapper86_copies1922 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61528 := (publicBatchWrapper86_copies1922 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61529 := (publicBatchWrapper86_copies1922 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_994_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row994 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_994_7
  simp only [← c61527, ← c61528, ← c61529] at e_994_7
  have hr := e_994_7
  linear_combination hr

theorem publicBatchWrapper86_f16135 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 994 35) = a (.wire 84 27) * a (.virt 16501) := by
  have c61530 := (publicBatchWrapper86_copies1922 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61531 := (publicBatchWrapper86_copies1922 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61532 := (publicBatchWrapper86_copies1922 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_994_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row994 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_994_8
  simp only [← c61530, ← c61531, ← c61532] at e_994_8
  have hr := e_994_8
  linear_combination hr

theorem publicBatchWrapper86_f16136 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 994 39) = a (.wire 84 27) * a (.virt 16502) := by
  have c61533 := (publicBatchWrapper86_copies1922 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61534 := (publicBatchWrapper86_copies1922 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61535 := (publicBatchWrapper86_copies1922 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_994_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row994 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_994_9
  simp only [← c61533, ← c61534, ← c61535] at e_994_9
  have hr := e_994_9
  linear_combination hr

theorem publicBatchWrapper86_f16137 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 994 43) = a (.wire 84 27) * a (.virt 16503) := by
  have c61536 := (publicBatchWrapper86_copies1923 a h).1
  have c61537 := (publicBatchWrapper86_copies1923 a h).2.1
  have c61538 := (publicBatchWrapper86_copies1923 a h).2.2.1
  have e_994_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row994 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_994_10
  simp only [← c61536, ← c61537, ← c61538] at e_994_10
  have hr := e_994_10
  linear_combination hr

theorem publicBatchWrapper86_f16138 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 994 47) = a (.wire 84 27) * a (.virt 16504) := by
  have c61539 := (publicBatchWrapper86_copies1923 a h).2.2.2.1
  have c61540 := (publicBatchWrapper86_copies1923 a h).2.2.2.2.1
  have c61541 := (publicBatchWrapper86_copies1923 a h).2.2.2.2.2.1
  have e_994_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row994 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_994_11
  simp only [← c61539, ← c61540, ← c61541] at e_994_11
  have hr := e_994_11
  linear_combination hr

theorem publicBatchWrapper86_f16139 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 994 51) = a (.wire 84 27) * a (.virt 16505) := by
  have c61542 := (publicBatchWrapper86_copies1923 a h).2.2.2.2.2.2.1
  have c61543 := (publicBatchWrapper86_copies1923 a h).2.2.2.2.2.2.2.1
  have c61544 := (publicBatchWrapper86_copies1923 a h).2.2.2.2.2.2.2.2.1
  have e_994_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row994 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_994_12
  simp only [← c61542, ← c61543, ← c61544] at e_994_12
  have hr := e_994_12
  linear_combination hr

theorem publicBatchWrapper86_f16140 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 994 55) = a (.wire 84 27) * a (.virt 16506) := by
  have c61545 := (publicBatchWrapper86_copies1923 a h).2.2.2.2.2.2.2.2.2.1
  have c61546 := (publicBatchWrapper86_copies1923 a h).2.2.2.2.2.2.2.2.2.2.1
  have c61547 := (publicBatchWrapper86_copies1923 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_994_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row994 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_994_13
  simp only [← c61545, ← c61546, ← c61547] at e_994_13
  have hr := e_994_13
  linear_combination hr

theorem publicBatchWrapper86_f16141 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 994 59) = a (.wire 84 27) * a (.virt 16507) := by
  have c61548 := (publicBatchWrapper86_copies1923 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61549 := (publicBatchWrapper86_copies1923 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61550 := (publicBatchWrapper86_copies1923 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_994_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row994 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_994_14
  simp only [← c61548, ← c61549, ← c61550] at e_994_14
  have hr := e_994_14
  linear_combination hr

theorem publicBatchWrapper86_f16142 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 994 63) = a (.wire 84 27) * a (.virt 16508) := by
  have c61551 := (publicBatchWrapper86_copies1923 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61552 := (publicBatchWrapper86_copies1923 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61553 := (publicBatchWrapper86_copies1923 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_994_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row994 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_994_15
  simp only [← c61551, ← c61552, ← c61553] at e_994_15
  have hr := e_994_15
  linear_combination hr

theorem publicBatchWrapper86_f16143 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 994 67) = a (.wire 84 27) * a (.virt 16509) := by
  have c61554 := (publicBatchWrapper86_copies1923 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61555 := (publicBatchWrapper86_copies1923 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61556 := (publicBatchWrapper86_copies1923 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_994_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row994 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_994_16
  simp only [← c61554, ← c61555, ← c61556] at e_994_16
  have hr := e_994_16
  linear_combination hr

theorem publicBatchWrapper86_f16144 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 994 71) = a (.wire 84 27) * a (.virt 16510) := by
  have c61557 := (publicBatchWrapper86_copies1923 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61558 := (publicBatchWrapper86_copies1923 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61559 := (publicBatchWrapper86_copies1923 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_994_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row994 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_994_17
  simp only [← c61557, ← c61558, ← c61559] at e_994_17
  have hr := e_994_17
  linear_combination hr

theorem publicBatchWrapper86_f16145 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 994 75) = a (.wire 84 27) * a (.virt 16511) := by
  have c61560 := (publicBatchWrapper86_copies1923 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61561 := (publicBatchWrapper86_copies1923 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61562 := (publicBatchWrapper86_copies1923 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_994_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row994 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_994_18
  simp only [← c61560, ← c61561, ← c61562] at e_994_18
  have hr := e_994_18
  linear_combination hr

theorem publicBatchWrapper86_f16146 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 994 79) = a (.wire 84 27) * a (.virt 16512) := by
  have c61563 := (publicBatchWrapper86_copies1923 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61564 := (publicBatchWrapper86_copies1923 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61565 := (publicBatchWrapper86_copies1923 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_994_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row994 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_994_19
  simp only [← c61563, ← c61564, ← c61565] at e_994_19
  have hr := e_994_19
  linear_combination hr

theorem publicBatchWrapper86_f16147 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 995 3) = a (.wire 84 27) * a (.virt 16513) := by
  have c61566 := (publicBatchWrapper86_copies1923 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61567 := (publicBatchWrapper86_copies1923 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c61568 := (publicBatchWrapper86_copies1924 a h).1
  have e_995_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row995 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_995_0
  simp only [← c61566, ← c61567, ← c61568] at e_995_0
  have hr := e_995_0
  linear_combination hr

theorem publicBatchWrapper86_f16148 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 995 7) = a (.wire 84 27) * a (.virt 16514) := by
  have c61569 := (publicBatchWrapper86_copies1924 a h).2.1
  have c61570 := (publicBatchWrapper86_copies1924 a h).2.2.1
  have c61571 := (publicBatchWrapper86_copies1924 a h).2.2.2.1
  have e_995_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row995 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_995_1
  simp only [← c61569, ← c61570, ← c61571] at e_995_1
  have hr := e_995_1
  linear_combination hr

theorem publicBatchWrapper86_f16149 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 995 11) = a (.wire 84 27) * a (.virt 16515) := by
  have c61572 := (publicBatchWrapper86_copies1924 a h).2.2.2.2.1
  have c61573 := (publicBatchWrapper86_copies1924 a h).2.2.2.2.2.1
  have c61574 := (publicBatchWrapper86_copies1924 a h).2.2.2.2.2.2.1
  have e_995_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row995 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_995_2
  simp only [← c61572, ← c61573, ← c61574] at e_995_2
  have hr := e_995_2
  linear_combination hr

theorem publicBatchWrapper86_f16150 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 995 15) = a (.wire 84 27) * a (.virt 16516) := by
  have c61575 := (publicBatchWrapper86_copies1924 a h).2.2.2.2.2.2.2.1
  have c61576 := (publicBatchWrapper86_copies1924 a h).2.2.2.2.2.2.2.2.1
  have c61577 := (publicBatchWrapper86_copies1924 a h).2.2.2.2.2.2.2.2.2.1
  have e_995_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row995 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_995_3
  simp only [← c61575, ← c61576, ← c61577] at e_995_3
  have hr := e_995_3
  linear_combination hr

theorem publicBatchWrapper86_f16151 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 995 19) = a (.wire 84 27) * a (.virt 16517) := by
  have c61578 := (publicBatchWrapper86_copies1924 a h).2.2.2.2.2.2.2.2.2.2.1
  have c61579 := (publicBatchWrapper86_copies1924 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c61580 := (publicBatchWrapper86_copies1924 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_995_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row995 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_995_4
  simp only [← c61578, ← c61579, ← c61580] at e_995_4
  have hr := e_995_4
  linear_combination hr

theorem publicBatchWrapper86_f16152 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 995 23) = a (.wire 84 27) * a (.virt 16518) := by
  have c61581 := (publicBatchWrapper86_copies1924 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61582 := (publicBatchWrapper86_copies1924 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61583 := (publicBatchWrapper86_copies1924 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_995_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row995 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_995_5
  simp only [← c61581, ← c61582, ← c61583] at e_995_5
  have hr := e_995_5
  linear_combination hr

theorem publicBatchWrapper86_f16153 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 995 27) = a (.wire 84 27) * a (.virt 16519) := by
  have c61584 := (publicBatchWrapper86_copies1924 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61585 := (publicBatchWrapper86_copies1924 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61586 := (publicBatchWrapper86_copies1924 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_995_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row995 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_995_6
  simp only [← c61584, ← c61585, ← c61586] at e_995_6
  have hr := e_995_6
  linear_combination hr

theorem publicBatchWrapper86_f16154 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 995 31) = a (.wire 84 27) * a (.virt 16520) := by
  have c61587 := (publicBatchWrapper86_copies1924 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61588 := (publicBatchWrapper86_copies1924 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61589 := (publicBatchWrapper86_copies1924 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_995_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row995 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_995_7
  simp only [← c61587, ← c61588, ← c61589] at e_995_7
  have hr := e_995_7
  linear_combination hr

theorem publicBatchWrapper86_f16155 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 995 35) = a (.wire 84 27) * a (.virt 16521) := by
  have c61590 := (publicBatchWrapper86_copies1924 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61591 := (publicBatchWrapper86_copies1924 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61592 := (publicBatchWrapper86_copies1924 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_995_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row995 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_995_8
  simp only [← c61590, ← c61591, ← c61592] at e_995_8
  have hr := e_995_8
  linear_combination hr

theorem publicBatchWrapper86_f16156 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 995 39) = a (.wire 84 27) * a (.virt 16522) := by
  have c61593 := (publicBatchWrapper86_copies1924 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61594 := (publicBatchWrapper86_copies1924 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61595 := (publicBatchWrapper86_copies1924 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_995_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row995 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_995_9
  simp only [← c61593, ← c61594, ← c61595] at e_995_9
  have hr := e_995_9
  linear_combination hr

theorem publicBatchWrapper86_f16157 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 995 43) = a (.wire 84 27) * a (.virt 16523) := by
  have c61596 := (publicBatchWrapper86_copies1924 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61597 := (publicBatchWrapper86_copies1924 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61598 := (publicBatchWrapper86_copies1924 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_995_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row995 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_995_10
  simp only [← c61596, ← c61597, ← c61598] at e_995_10
  have hr := e_995_10
  linear_combination hr

theorem publicBatchWrapper86_f16158 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 995 47) = a (.wire 84 27) * a (.virt 16524) := by
  have c61599 := (publicBatchWrapper86_copies1924 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c61600 := (publicBatchWrapper86_copies1925 a h).1
  have c61601 := (publicBatchWrapper86_copies1925 a h).2.1
  have e_995_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row995 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_995_11
  simp only [← c61599, ← c61600, ← c61601] at e_995_11
  have hr := e_995_11
  linear_combination hr

theorem publicBatchWrapper86_f16159 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 995 51) = a (.wire 84 27) * a (.virt 16525) := by
  have c61602 := (publicBatchWrapper86_copies1925 a h).2.2.1
  have c61603 := (publicBatchWrapper86_copies1925 a h).2.2.2.1
  have c61604 := (publicBatchWrapper86_copies1925 a h).2.2.2.2.1
  have e_995_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row995 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_995_12
  simp only [← c61602, ← c61603, ← c61604] at e_995_12
  have hr := e_995_12
  linear_combination hr

theorem publicBatchWrapper86_f16160 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 995 55) = a (.wire 84 27) * a (.virt 16526) := by
  have c61605 := (publicBatchWrapper86_copies1925 a h).2.2.2.2.2.1
  have c61606 := (publicBatchWrapper86_copies1925 a h).2.2.2.2.2.2.1
  have c61607 := (publicBatchWrapper86_copies1925 a h).2.2.2.2.2.2.2.1
  have e_995_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row995 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_995_13
  simp only [← c61605, ← c61606, ← c61607] at e_995_13
  have hr := e_995_13
  linear_combination hr

theorem publicBatchWrapper86_f16161 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 995 59) = a (.wire 84 27) * a (.virt 16527) := by
  have c61608 := (publicBatchWrapper86_copies1925 a h).2.2.2.2.2.2.2.2.1
  have c61609 := (publicBatchWrapper86_copies1925 a h).2.2.2.2.2.2.2.2.2.1
  have c61610 := (publicBatchWrapper86_copies1925 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_995_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row995 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_995_14
  simp only [← c61608, ← c61609, ← c61610] at e_995_14
  have hr := e_995_14
  linear_combination hr

theorem publicBatchWrapper86_f16162 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 995 63) = a (.wire 84 27) * a (.virt 16528) := by
  have c61611 := (publicBatchWrapper86_copies1925 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c61612 := (publicBatchWrapper86_copies1925 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61613 := (publicBatchWrapper86_copies1925 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_995_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row995 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_995_15
  simp only [← c61611, ← c61612, ← c61613] at e_995_15
  have hr := e_995_15
  linear_combination hr

theorem publicBatchWrapper86_f16163 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 995 67) = a (.wire 84 27) * a (.virt 16529) := by
  have c61614 := (publicBatchWrapper86_copies1925 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61615 := (publicBatchWrapper86_copies1925 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61616 := (publicBatchWrapper86_copies1925 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_995_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row995 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_995_16
  simp only [← c61614, ← c61615, ← c61616] at e_995_16
  have hr := e_995_16
  linear_combination hr

theorem publicBatchWrapper86_f16164 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 995 71) = a (.wire 84 27) * a (.virt 16530) := by
  have c61617 := (publicBatchWrapper86_copies1925 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61618 := (publicBatchWrapper86_copies1925 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61619 := (publicBatchWrapper86_copies1925 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_995_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row995 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_995_17
  simp only [← c61617, ← c61618, ← c61619] at e_995_17
  have hr := e_995_17
  linear_combination hr

theorem publicBatchWrapper86_f16165 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 995 75) = a (.wire 84 27) * a (.virt 16531) := by
  have c61620 := (publicBatchWrapper86_copies1925 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61621 := (publicBatchWrapper86_copies1925 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61622 := (publicBatchWrapper86_copies1925 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_995_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row995 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_995_18
  simp only [← c61620, ← c61621, ← c61622] at e_995_18
  have hr := e_995_18
  linear_combination hr

theorem publicBatchWrapper86_f16166 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 995 79) = a (.wire 84 27) * a (.virt 16532) := by
  have c61623 := (publicBatchWrapper86_copies1925 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61624 := (publicBatchWrapper86_copies1925 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61625 := (publicBatchWrapper86_copies1925 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_995_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row995 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_995_19
  simp only [← c61623, ← c61624, ← c61625] at e_995_19
  have hr := e_995_19
  linear_combination hr

theorem publicBatchWrapper86_f16167 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 996 3) = a (.wire 84 27) * a (.virt 16533) := by
  have c61626 := (publicBatchWrapper86_copies1925 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61627 := (publicBatchWrapper86_copies1925 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61628 := (publicBatchWrapper86_copies1925 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_996_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row996 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_996_0
  simp only [← c61626, ← c61627, ← c61628] at e_996_0
  have hr := e_996_0
  linear_combination hr

theorem publicBatchWrapper86_f16168 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 996 7) = a (.wire 84 27) * a (.virt 16534) := by
  have c61629 := (publicBatchWrapper86_copies1925 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61630 := (publicBatchWrapper86_copies1925 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61631 := (publicBatchWrapper86_copies1925 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_996_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row996 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_996_1
  simp only [← c61629, ← c61630, ← c61631] at e_996_1
  have hr := e_996_1
  linear_combination hr

theorem publicBatchWrapper86_f16169 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 996 11) = a (.wire 84 27) * a (.virt 16535) := by
  have c61632 := (publicBatchWrapper86_copies1926 a h).1
  have c61633 := (publicBatchWrapper86_copies1926 a h).2.1
  have c61634 := (publicBatchWrapper86_copies1926 a h).2.2.1
  have e_996_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row996 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_996_2
  simp only [← c61632, ← c61633, ← c61634] at e_996_2
  have hr := e_996_2
  linear_combination hr

theorem publicBatchWrapper86_f16170 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 996 15) = a (.wire 84 27) * a (.virt 16536) := by
  have c61635 := (publicBatchWrapper86_copies1926 a h).2.2.2.1
  have c61636 := (publicBatchWrapper86_copies1926 a h).2.2.2.2.1
  have c61637 := (publicBatchWrapper86_copies1926 a h).2.2.2.2.2.1
  have e_996_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row996 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_996_3
  simp only [← c61635, ← c61636, ← c61637] at e_996_3
  have hr := e_996_3
  linear_combination hr

theorem publicBatchWrapper86_f16171 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 996 19) = a (.wire 84 27) * a (.virt 16537) := by
  have c61638 := (publicBatchWrapper86_copies1926 a h).2.2.2.2.2.2.1
  have c61639 := (publicBatchWrapper86_copies1926 a h).2.2.2.2.2.2.2.1
  have c61640 := (publicBatchWrapper86_copies1926 a h).2.2.2.2.2.2.2.2.1
  have e_996_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row996 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_996_4
  simp only [← c61638, ← c61639, ← c61640] at e_996_4
  have hr := e_996_4
  linear_combination hr

theorem publicBatchWrapper86_f16172 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 996 23) = a (.wire 84 27) * a (.virt 16538) := by
  have c61641 := (publicBatchWrapper86_copies1926 a h).2.2.2.2.2.2.2.2.2.1
  have c61642 := (publicBatchWrapper86_copies1926 a h).2.2.2.2.2.2.2.2.2.2.1
  have c61643 := (publicBatchWrapper86_copies1926 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_996_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row996 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_996_5
  simp only [← c61641, ← c61642, ← c61643] at e_996_5
  have hr := e_996_5
  linear_combination hr

theorem publicBatchWrapper86_f16173 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 996 27) = a (.wire 84 27) * a (.virt 16539) := by
  have c61644 := (publicBatchWrapper86_copies1926 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61645 := (publicBatchWrapper86_copies1926 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61646 := (publicBatchWrapper86_copies1926 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_996_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row996 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_996_6
  simp only [← c61644, ← c61645, ← c61646] at e_996_6
  have hr := e_996_6
  linear_combination hr

theorem publicBatchWrapper86_f16174 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 996 31) = a (.wire 84 27) * a (.virt 16540) := by
  have c61647 := (publicBatchWrapper86_copies1926 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61648 := (publicBatchWrapper86_copies1926 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61649 := (publicBatchWrapper86_copies1926 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_996_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row996 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_996_7
  simp only [← c61647, ← c61648, ← c61649] at e_996_7
  have hr := e_996_7
  linear_combination hr

theorem publicBatchWrapper86_f16175 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 996 35) = a (.wire 84 27) * a (.virt 16541) := by
  have c61650 := (publicBatchWrapper86_copies1926 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61651 := (publicBatchWrapper86_copies1926 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61652 := (publicBatchWrapper86_copies1926 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_996_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row996 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_996_8
  simp only [← c61650, ← c61651, ← c61652] at e_996_8
  have hr := e_996_8
  linear_combination hr

theorem publicBatchWrapper86_f16176 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 996 39) = a (.wire 84 27) * a (.virt 16542) := by
  have c61653 := (publicBatchWrapper86_copies1926 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61654 := (publicBatchWrapper86_copies1926 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61655 := (publicBatchWrapper86_copies1926 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_996_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row996 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_996_9
  simp only [← c61653, ← c61654, ← c61655] at e_996_9
  have hr := e_996_9
  linear_combination hr

theorem publicBatchWrapper86_f16177 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 996 43) = a (.wire 84 27) * a (.virt 16543) := by
  have c61656 := (publicBatchWrapper86_copies1926 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61657 := (publicBatchWrapper86_copies1926 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61658 := (publicBatchWrapper86_copies1926 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_996_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row996 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_996_10
  simp only [← c61656, ← c61657, ← c61658] at e_996_10
  have hr := e_996_10
  linear_combination hr

theorem publicBatchWrapper86_f16178 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 996 47) = a (.wire 84 27) * a (.virt 16544) := by
  have c61659 := (publicBatchWrapper86_copies1926 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61660 := (publicBatchWrapper86_copies1926 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61661 := (publicBatchWrapper86_copies1926 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_996_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row996 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_996_11
  simp only [← c61659, ← c61660, ← c61661] at e_996_11
  have hr := e_996_11
  linear_combination hr

theorem publicBatchWrapper86_f16179 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 996 51) = a (.wire 84 27) * a (.virt 16545) := by
  have c61662 := (publicBatchWrapper86_copies1926 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61663 := (publicBatchWrapper86_copies1926 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c61664 := (publicBatchWrapper86_copies1927 a h).1
  have e_996_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row996 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_996_12
  simp only [← c61662, ← c61663, ← c61664] at e_996_12
  have hr := e_996_12
  linear_combination hr

theorem publicBatchWrapper86_f16180 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 996 55) = a (.wire 84 27) * a (.virt 16546) := by
  have c61665 := (publicBatchWrapper86_copies1927 a h).2.1
  have c61666 := (publicBatchWrapper86_copies1927 a h).2.2.1
  have c61667 := (publicBatchWrapper86_copies1927 a h).2.2.2.1
  have e_996_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row996 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_996_13
  simp only [← c61665, ← c61666, ← c61667] at e_996_13
  have hr := e_996_13
  linear_combination hr

theorem publicBatchWrapper86_f16181 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 996 59) = a (.wire 84 27) * a (.virt 16547) := by
  have c61668 := (publicBatchWrapper86_copies1927 a h).2.2.2.2.1
  have c61669 := (publicBatchWrapper86_copies1927 a h).2.2.2.2.2.1
  have c61670 := (publicBatchWrapper86_copies1927 a h).2.2.2.2.2.2.1
  have e_996_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row996 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_996_14
  simp only [← c61668, ← c61669, ← c61670] at e_996_14
  have hr := e_996_14
  linear_combination hr

theorem publicBatchWrapper86_f16182 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 996 63) = a (.wire 84 27) * a (.virt 16548) := by
  have c61671 := (publicBatchWrapper86_copies1927 a h).2.2.2.2.2.2.2.1
  have c61672 := (publicBatchWrapper86_copies1927 a h).2.2.2.2.2.2.2.2.1
  have c61673 := (publicBatchWrapper86_copies1927 a h).2.2.2.2.2.2.2.2.2.1
  have e_996_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row996 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_996_15
  simp only [← c61671, ← c61672, ← c61673] at e_996_15
  have hr := e_996_15
  linear_combination hr

theorem publicBatchWrapper86_f16183 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 996 67) = a (.wire 84 27) * a (.virt 16549) := by
  have c61674 := (publicBatchWrapper86_copies1927 a h).2.2.2.2.2.2.2.2.2.2.1
  have c61675 := (publicBatchWrapper86_copies1927 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c61676 := (publicBatchWrapper86_copies1927 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_996_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row996 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_996_16
  simp only [← c61674, ← c61675, ← c61676] at e_996_16
  have hr := e_996_16
  linear_combination hr

theorem publicBatchWrapper86_f16184 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 996 71) = a (.wire 84 27) * a (.virt 16550) := by
  have c61677 := (publicBatchWrapper86_copies1927 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61678 := (publicBatchWrapper86_copies1927 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61679 := (publicBatchWrapper86_copies1927 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_996_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row996 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_996_17
  simp only [← c61677, ← c61678, ← c61679] at e_996_17
  have hr := e_996_17
  linear_combination hr

theorem publicBatchWrapper86_f16185 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 996 75) = a (.wire 84 27) * a (.virt 16551) := by
  have c61680 := (publicBatchWrapper86_copies1927 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61681 := (publicBatchWrapper86_copies1927 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61682 := (publicBatchWrapper86_copies1927 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_996_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row996 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_996_18
  simp only [← c61680, ← c61681, ← c61682] at e_996_18
  have hr := e_996_18
  linear_combination hr

theorem publicBatchWrapper86_f16186 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 996 79) = a (.wire 84 27) * a (.virt 16552) := by
  have c61683 := (publicBatchWrapper86_copies1927 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61684 := (publicBatchWrapper86_copies1927 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61685 := (publicBatchWrapper86_copies1927 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_996_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row996 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_996_19
  simp only [← c61683, ← c61684, ← c61685] at e_996_19
  have hr := e_996_19
  linear_combination hr

theorem publicBatchWrapper86_f16187 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 997 3) = a (.wire 84 27) * a (.virt 16553) := by
  have c61686 := (publicBatchWrapper86_copies1927 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61687 := (publicBatchWrapper86_copies1927 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61688 := (publicBatchWrapper86_copies1927 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_997_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row997 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_997_0
  simp only [← c61686, ← c61687, ← c61688] at e_997_0
  have hr := e_997_0
  linear_combination hr

theorem publicBatchWrapper86_f16188 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 997 7) = a (.wire 84 27) * a (.virt 16554) := by
  have c61689 := (publicBatchWrapper86_copies1927 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61690 := (publicBatchWrapper86_copies1927 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61691 := (publicBatchWrapper86_copies1927 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_997_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row997 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_997_1
  simp only [← c61689, ← c61690, ← c61691] at e_997_1
  have hr := e_997_1
  linear_combination hr

theorem publicBatchWrapper86_f16189 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 997 11) = a (.wire 84 27) * a (.virt 16555) := by
  have c61692 := (publicBatchWrapper86_copies1927 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61693 := (publicBatchWrapper86_copies1927 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61694 := (publicBatchWrapper86_copies1927 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_997_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row997 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_997_2
  simp only [← c61692, ← c61693, ← c61694] at e_997_2
  have hr := e_997_2
  linear_combination hr

theorem publicBatchWrapper86_f16190 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 997 15) = a (.wire 84 27) * a (.virt 16556) := by
  have c61695 := (publicBatchWrapper86_copies1927 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c61696 := (publicBatchWrapper86_copies1928 a h).1
  have c61697 := (publicBatchWrapper86_copies1928 a h).2.1
  have e_997_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row997 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_997_3
  simp only [← c61695, ← c61696, ← c61697] at e_997_3
  have hr := e_997_3
  linear_combination hr

theorem publicBatchWrapper86_f16191 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 997 19) = a (.wire 84 27) * a (.virt 16557) := by
  have c61698 := (publicBatchWrapper86_copies1928 a h).2.2.1
  have c61699 := (publicBatchWrapper86_copies1928 a h).2.2.2.1
  have c61700 := (publicBatchWrapper86_copies1928 a h).2.2.2.2.1
  have e_997_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row997 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_997_4
  simp only [← c61698, ← c61699, ← c61700] at e_997_4
  have hr := e_997_4
  linear_combination hr

theorem publicBatchWrapper86_f16192 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 997 23) = a (.wire 84 27) * a (.virt 16558) := by
  have c61701 := (publicBatchWrapper86_copies1928 a h).2.2.2.2.2.1
  have c61702 := (publicBatchWrapper86_copies1928 a h).2.2.2.2.2.2.1
  have c61703 := (publicBatchWrapper86_copies1928 a h).2.2.2.2.2.2.2.1
  have e_997_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row997 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_997_5
  simp only [← c61701, ← c61702, ← c61703] at e_997_5
  have hr := e_997_5
  linear_combination hr

theorem publicBatchWrapper86_f16193 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 997 27) = a (.wire 84 27) * a (.virt 16559) := by
  have c61704 := (publicBatchWrapper86_copies1928 a h).2.2.2.2.2.2.2.2.1
  have c61705 := (publicBatchWrapper86_copies1928 a h).2.2.2.2.2.2.2.2.2.1
  have c61706 := (publicBatchWrapper86_copies1928 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_997_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row997 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_997_6
  simp only [← c61704, ← c61705, ← c61706] at e_997_6
  have hr := e_997_6
  linear_combination hr

theorem publicBatchWrapper86_f16194 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 997 31) = a (.wire 84 27) * a (.virt 16560) := by
  have c61707 := (publicBatchWrapper86_copies1928 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c61708 := (publicBatchWrapper86_copies1928 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61709 := (publicBatchWrapper86_copies1928 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_997_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row997 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_997_7
  simp only [← c61707, ← c61708, ← c61709] at e_997_7
  have hr := e_997_7
  linear_combination hr

theorem publicBatchWrapper86_f16195 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 997 35) = a (.wire 84 27) * a (.virt 16561) := by
  have c61710 := (publicBatchWrapper86_copies1928 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61711 := (publicBatchWrapper86_copies1928 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61712 := (publicBatchWrapper86_copies1928 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_997_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row997 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_997_8
  simp only [← c61710, ← c61711, ← c61712] at e_997_8
  have hr := e_997_8
  linear_combination hr

theorem publicBatchWrapper86_f16196 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 997 39) = a (.wire 84 27) * a (.virt 16562) := by
  have c61713 := (publicBatchWrapper86_copies1928 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61714 := (publicBatchWrapper86_copies1928 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61715 := (publicBatchWrapper86_copies1928 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_997_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row997 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_997_9
  simp only [← c61713, ← c61714, ← c61715] at e_997_9
  have hr := e_997_9
  linear_combination hr

theorem publicBatchWrapper86_f16197 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 997 43) = a (.wire 84 27) * a (.virt 16563) := by
  have c61716 := (publicBatchWrapper86_copies1928 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61717 := (publicBatchWrapper86_copies1928 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61718 := (publicBatchWrapper86_copies1928 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_997_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row997 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_997_10
  simp only [← c61716, ← c61717, ← c61718] at e_997_10
  have hr := e_997_10
  linear_combination hr

theorem publicBatchWrapper86_f16198 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 997 47) = a (.wire 84 27) * a (.virt 16564) := by
  have c61719 := (publicBatchWrapper86_copies1928 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61720 := (publicBatchWrapper86_copies1928 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61721 := (publicBatchWrapper86_copies1928 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_997_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row997 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_997_11
  simp only [← c61719, ← c61720, ← c61721] at e_997_11
  have hr := e_997_11
  linear_combination hr

theorem publicBatchWrapper86_f16199 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 997 51) = a (.wire 84 27) * a (.virt 16565) := by
  have c61722 := (publicBatchWrapper86_copies1928 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61723 := (publicBatchWrapper86_copies1928 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61724 := (publicBatchWrapper86_copies1928 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_997_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row997 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_997_12
  simp only [← c61722, ← c61723, ← c61724] at e_997_12
  have hr := e_997_12
  linear_combination hr

theorem publicBatchWrapper86_f16200 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 997 55) = a (.wire 84 27) * a (.virt 16566) := by
  have c61725 := (publicBatchWrapper86_copies1928 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61726 := (publicBatchWrapper86_copies1928 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61727 := (publicBatchWrapper86_copies1928 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_997_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row997 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_997_13
  simp only [← c61725, ← c61726, ← c61727] at e_997_13
  have hr := e_997_13
  linear_combination hr

theorem publicBatchWrapper86_f16201 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 997 59) = a (.wire 84 27) * a (.virt 16567) := by
  have c61728 := (publicBatchWrapper86_copies1929 a h).1
  have c61729 := (publicBatchWrapper86_copies1929 a h).2.1
  have c61730 := (publicBatchWrapper86_copies1929 a h).2.2.1
  have e_997_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row997 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_997_14
  simp only [← c61728, ← c61729, ← c61730] at e_997_14
  have hr := e_997_14
  linear_combination hr

theorem publicBatchWrapper86_f16202 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 997 63) = a (.wire 84 27) * a (.virt 16568) := by
  have c61731 := (publicBatchWrapper86_copies1929 a h).2.2.2.1
  have c61732 := (publicBatchWrapper86_copies1929 a h).2.2.2.2.1
  have c61733 := (publicBatchWrapper86_copies1929 a h).2.2.2.2.2.1
  have e_997_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row997 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_997_15
  simp only [← c61731, ← c61732, ← c61733] at e_997_15
  have hr := e_997_15
  linear_combination hr

theorem publicBatchWrapper86_f16203 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 997 67) = a (.wire 84 27) * a (.virt 16569) := by
  have c61734 := (publicBatchWrapper86_copies1929 a h).2.2.2.2.2.2.1
  have c61735 := (publicBatchWrapper86_copies1929 a h).2.2.2.2.2.2.2.1
  have c61736 := (publicBatchWrapper86_copies1929 a h).2.2.2.2.2.2.2.2.1
  have e_997_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row997 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_997_16
  simp only [← c61734, ← c61735, ← c61736] at e_997_16
  have hr := e_997_16
  linear_combination hr

theorem publicBatchWrapper86_f16204 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 997 71) = a (.wire 84 63) * a (.virt 16610) := by
  have c61737 := (publicBatchWrapper86_copies1929 a h).2.2.2.2.2.2.2.2.2.1
  have c61738 := (publicBatchWrapper86_copies1929 a h).2.2.2.2.2.2.2.2.2.2.1
  have c61739 := (publicBatchWrapper86_copies1929 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_997_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row997 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_997_17
  simp only [← c61737, ← c61738, ← c61739] at e_997_17
  have hr := e_997_17
  linear_combination hr

theorem publicBatchWrapper86_f16205 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 997 75) = a (.wire 84 63) * a (.virt 16611) := by
  have c61740 := (publicBatchWrapper86_copies1929 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61741 := (publicBatchWrapper86_copies1929 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61742 := (publicBatchWrapper86_copies1929 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_997_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row997 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_997_18
  simp only [← c61740, ← c61741, ← c61742] at e_997_18
  have hr := e_997_18
  linear_combination hr

theorem publicBatchWrapper86_f16206 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 997 79) = a (.wire 84 63) * a (.virt 16612) := by
  have c61743 := (publicBatchWrapper86_copies1929 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61744 := (publicBatchWrapper86_copies1929 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61745 := (publicBatchWrapper86_copies1929 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_997_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row997 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_997_19
  simp only [← c61743, ← c61744, ← c61745] at e_997_19
  have hr := e_997_19
  linear_combination hr

theorem publicBatchWrapper86_f16207 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 998 3) = a (.wire 84 63) * a (.virt 16613) := by
  have c61746 := (publicBatchWrapper86_copies1929 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61747 := (publicBatchWrapper86_copies1929 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61748 := (publicBatchWrapper86_copies1929 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_998_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row998 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_998_0
  simp only [← c61746, ← c61747, ← c61748] at e_998_0
  have hr := e_998_0
  linear_combination hr

theorem publicBatchWrapper86_f16208 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 998 7) = a (.wire 84 63) * a (.virt 16614) := by
  have c61749 := (publicBatchWrapper86_copies1929 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61750 := (publicBatchWrapper86_copies1929 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61751 := (publicBatchWrapper86_copies1929 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_998_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row998 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_998_1
  simp only [← c61749, ← c61750, ← c61751] at e_998_1
  have hr := e_998_1
  linear_combination hr

theorem publicBatchWrapper86_f16209 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 998 11) = a (.wire 84 63) * a (.virt 16615) := by
  have c61752 := (publicBatchWrapper86_copies1929 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61753 := (publicBatchWrapper86_copies1929 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61754 := (publicBatchWrapper86_copies1929 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_998_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row998 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_998_2
  simp only [← c61752, ← c61753, ← c61754] at e_998_2
  have hr := e_998_2
  linear_combination hr

theorem publicBatchWrapper86_f16210 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 998 15) = a (.wire 84 63) * a (.virt 16616) := by
  have c61755 := (publicBatchWrapper86_copies1929 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61756 := (publicBatchWrapper86_copies1929 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61757 := (publicBatchWrapper86_copies1929 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_998_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row998 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_998_3
  simp only [← c61755, ← c61756, ← c61757] at e_998_3
  have hr := e_998_3
  linear_combination hr

theorem publicBatchWrapper86_f16211 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 998 19) = a (.wire 84 63) * a (.virt 16617) := by
  have c61758 := (publicBatchWrapper86_copies1929 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61759 := (publicBatchWrapper86_copies1929 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c61760 := (publicBatchWrapper86_copies1930 a h).1
  have e_998_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row998 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_998_4
  simp only [← c61758, ← c61759, ← c61760] at e_998_4
  have hr := e_998_4
  linear_combination hr

theorem publicBatchWrapper86_f16212 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 998 23) = a (.wire 84 63) * a (.virt 16618) := by
  have c61761 := (publicBatchWrapper86_copies1930 a h).2.1
  have c61762 := (publicBatchWrapper86_copies1930 a h).2.2.1
  have c61763 := (publicBatchWrapper86_copies1930 a h).2.2.2.1
  have e_998_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row998 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_998_5
  simp only [← c61761, ← c61762, ← c61763] at e_998_5
  have hr := e_998_5
  linear_combination hr

theorem publicBatchWrapper86_f16213 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 998 27) = a (.wire 84 63) * a (.virt 16619) := by
  have c61764 := (publicBatchWrapper86_copies1930 a h).2.2.2.2.1
  have c61765 := (publicBatchWrapper86_copies1930 a h).2.2.2.2.2.1
  have c61766 := (publicBatchWrapper86_copies1930 a h).2.2.2.2.2.2.1
  have e_998_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row998 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_998_6
  simp only [← c61764, ← c61765, ← c61766] at e_998_6
  have hr := e_998_6
  linear_combination hr

theorem publicBatchWrapper86_f16214 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 998 31) = a (.wire 84 63) * a (.virt 16620) := by
  have c61767 := (publicBatchWrapper86_copies1930 a h).2.2.2.2.2.2.2.1
  have c61768 := (publicBatchWrapper86_copies1930 a h).2.2.2.2.2.2.2.2.1
  have c61769 := (publicBatchWrapper86_copies1930 a h).2.2.2.2.2.2.2.2.2.1
  have e_998_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row998 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_998_7
  simp only [← c61767, ← c61768, ← c61769] at e_998_7
  have hr := e_998_7
  linear_combination hr

theorem publicBatchWrapper86_f16215 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 998 35) = a (.wire 84 63) * a (.virt 16621) := by
  have c61770 := (publicBatchWrapper86_copies1930 a h).2.2.2.2.2.2.2.2.2.2.1
  have c61771 := (publicBatchWrapper86_copies1930 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c61772 := (publicBatchWrapper86_copies1930 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_998_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row998 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_998_8
  simp only [← c61770, ← c61771, ← c61772] at e_998_8
  have hr := e_998_8
  linear_combination hr

theorem publicBatchWrapper86_f16216 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 998 39) = a (.wire 84 63) * a (.virt 16622) := by
  have c61773 := (publicBatchWrapper86_copies1930 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61774 := (publicBatchWrapper86_copies1930 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61775 := (publicBatchWrapper86_copies1930 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_998_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row998 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_998_9
  simp only [← c61773, ← c61774, ← c61775] at e_998_9
  have hr := e_998_9
  linear_combination hr

theorem publicBatchWrapper86_f16217 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 998 43) = a (.wire 84 63) * a (.virt 16623) := by
  have c61776 := (publicBatchWrapper86_copies1930 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61777 := (publicBatchWrapper86_copies1930 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61778 := (publicBatchWrapper86_copies1930 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_998_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row998 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_998_10
  simp only [← c61776, ← c61777, ← c61778] at e_998_10
  have hr := e_998_10
  linear_combination hr

theorem publicBatchWrapper86_f16218 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 998 47) = a (.wire 84 63) * a (.virt 16624) := by
  have c61779 := (publicBatchWrapper86_copies1930 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61780 := (publicBatchWrapper86_copies1930 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61781 := (publicBatchWrapper86_copies1930 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_998_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row998 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_998_11
  simp only [← c61779, ← c61780, ← c61781] at e_998_11
  have hr := e_998_11
  linear_combination hr

theorem publicBatchWrapper86_f16219 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 998 51) = a (.wire 84 63) * a (.virt 16625) := by
  have c61782 := (publicBatchWrapper86_copies1930 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61783 := (publicBatchWrapper86_copies1930 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61784 := (publicBatchWrapper86_copies1930 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_998_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row998 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_998_12
  simp only [← c61782, ← c61783, ← c61784] at e_998_12
  have hr := e_998_12
  linear_combination hr

theorem publicBatchWrapper86_f16220 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 998 55) = a (.wire 84 63) * a (.virt 16626) := by
  have c61785 := (publicBatchWrapper86_copies1930 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61786 := (publicBatchWrapper86_copies1930 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61787 := (publicBatchWrapper86_copies1930 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_998_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row998 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_998_13
  simp only [← c61785, ← c61786, ← c61787] at e_998_13
  have hr := e_998_13
  linear_combination hr

theorem publicBatchWrapper86_f16221 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 998 59) = a (.wire 84 63) * a (.virt 16627) := by
  have c61788 := (publicBatchWrapper86_copies1930 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61789 := (publicBatchWrapper86_copies1930 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61790 := (publicBatchWrapper86_copies1930 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_998_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row998 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_998_14
  simp only [← c61788, ← c61789, ← c61790] at e_998_14
  have hr := e_998_14
  linear_combination hr

theorem publicBatchWrapper86_f16222 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 998 63) = a (.wire 84 63) * a (.virt 16628) := by
  have c61791 := (publicBatchWrapper86_copies1930 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c61792 := (publicBatchWrapper86_copies1931 a h).1
  have c61793 := (publicBatchWrapper86_copies1931 a h).2.1
  have e_998_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row998 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_998_15
  simp only [← c61791, ← c61792, ← c61793] at e_998_15
  have hr := e_998_15
  linear_combination hr

theorem publicBatchWrapper86_f16223 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 998 67) = a (.wire 84 63) * a (.virt 16629) := by
  have c61794 := (publicBatchWrapper86_copies1931 a h).2.2.1
  have c61795 := (publicBatchWrapper86_copies1931 a h).2.2.2.1
  have c61796 := (publicBatchWrapper86_copies1931 a h).2.2.2.2.1
  have e_998_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row998 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_998_16
  simp only [← c61794, ← c61795, ← c61796] at e_998_16
  have hr := e_998_16
  linear_combination hr

theorem publicBatchWrapper86_f16224 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 998 71) = a (.wire 84 63) * a (.virt 16630) := by
  have c61797 := (publicBatchWrapper86_copies1931 a h).2.2.2.2.2.1
  have c61798 := (publicBatchWrapper86_copies1931 a h).2.2.2.2.2.2.1
  have c61799 := (publicBatchWrapper86_copies1931 a h).2.2.2.2.2.2.2.1
  have e_998_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row998 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_998_17
  simp only [← c61797, ← c61798, ← c61799] at e_998_17
  have hr := e_998_17
  linear_combination hr

theorem publicBatchWrapper86_f16225 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 998 75) = a (.wire 84 63) * a (.virt 16631) := by
  have c61800 := (publicBatchWrapper86_copies1931 a h).2.2.2.2.2.2.2.2.1
  have c61801 := (publicBatchWrapper86_copies1931 a h).2.2.2.2.2.2.2.2.2.1
  have c61802 := (publicBatchWrapper86_copies1931 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_998_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row998 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_998_18
  simp only [← c61800, ← c61801, ← c61802] at e_998_18
  have hr := e_998_18
  linear_combination hr

theorem publicBatchWrapper86_f16226 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 998 79) = a (.wire 84 63) * a (.virt 16632) := by
  have c61803 := (publicBatchWrapper86_copies1931 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c61804 := (publicBatchWrapper86_copies1931 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61805 := (publicBatchWrapper86_copies1931 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_998_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row998 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_998_19
  simp only [← c61803, ← c61804, ← c61805] at e_998_19
  have hr := e_998_19
  linear_combination hr

theorem publicBatchWrapper86_f16227 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 999 3) = a (.wire 84 63) * a (.virt 16633) := by
  have c61806 := (publicBatchWrapper86_copies1931 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61807 := (publicBatchWrapper86_copies1931 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61808 := (publicBatchWrapper86_copies1931 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_999_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row999 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_999_0
  simp only [← c61806, ← c61807, ← c61808] at e_999_0
  have hr := e_999_0
  linear_combination hr

theorem publicBatchWrapper86_f16228 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 999 7) = a (.wire 84 63) * a (.virt 16634) := by
  have c61809 := (publicBatchWrapper86_copies1931 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61810 := (publicBatchWrapper86_copies1931 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61811 := (publicBatchWrapper86_copies1931 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_999_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row999 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_999_1
  simp only [← c61809, ← c61810, ← c61811] at e_999_1
  have hr := e_999_1
  linear_combination hr

theorem publicBatchWrapper86_f16229 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 999 11) = a (.wire 84 63) * a (.virt 16635) := by
  have c61812 := (publicBatchWrapper86_copies1931 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61813 := (publicBatchWrapper86_copies1931 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61814 := (publicBatchWrapper86_copies1931 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_999_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row999 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_999_2
  simp only [← c61812, ← c61813, ← c61814] at e_999_2
  have hr := e_999_2
  linear_combination hr

theorem publicBatchWrapper86_f16230 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 999 15) = a (.wire 84 63) * a (.virt 16636) := by
  have c61815 := (publicBatchWrapper86_copies1931 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61816 := (publicBatchWrapper86_copies1931 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61817 := (publicBatchWrapper86_copies1931 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_999_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row999 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_999_3
  simp only [← c61815, ← c61816, ← c61817] at e_999_3
  have hr := e_999_3
  linear_combination hr

theorem publicBatchWrapper86_f16231 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 999 19) = a (.wire 84 63) * a (.virt 16637) := by
  have c61818 := (publicBatchWrapper86_copies1931 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61819 := (publicBatchWrapper86_copies1931 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61820 := (publicBatchWrapper86_copies1931 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_999_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row999 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_999_4
  simp only [← c61818, ← c61819, ← c61820] at e_999_4
  have hr := e_999_4
  linear_combination hr

theorem publicBatchWrapper86_f16232 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 999 23) = a (.wire 84 63) * a (.virt 16638) := by
  have c61821 := (publicBatchWrapper86_copies1931 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61822 := (publicBatchWrapper86_copies1931 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61823 := (publicBatchWrapper86_copies1931 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_999_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row999 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_999_5
  simp only [← c61821, ← c61822, ← c61823] at e_999_5
  have hr := e_999_5
  linear_combination hr

theorem publicBatchWrapper86_f16233 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 999 27) = a (.wire 84 63) * a (.virt 16639) := by
  have c61824 := (publicBatchWrapper86_copies1932 a h).1
  have c61825 := (publicBatchWrapper86_copies1932 a h).2.1
  have c61826 := (publicBatchWrapper86_copies1932 a h).2.2.1
  have e_999_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row999 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_999_6
  simp only [← c61824, ← c61825, ← c61826] at e_999_6
  have hr := e_999_6
  linear_combination hr

theorem publicBatchWrapper86_f16234 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 999 31) = a (.wire 84 63) * a (.virt 16640) := by
  have c61827 := (publicBatchWrapper86_copies1932 a h).2.2.2.1
  have c61828 := (publicBatchWrapper86_copies1932 a h).2.2.2.2.1
  have c61829 := (publicBatchWrapper86_copies1932 a h).2.2.2.2.2.1
  have e_999_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row999 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_999_7
  simp only [← c61827, ← c61828, ← c61829] at e_999_7
  have hr := e_999_7
  linear_combination hr

theorem publicBatchWrapper86_f16235 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 999 35) = a (.wire 84 63) * a (.virt 16641) := by
  have c61830 := (publicBatchWrapper86_copies1932 a h).2.2.2.2.2.2.1
  have c61831 := (publicBatchWrapper86_copies1932 a h).2.2.2.2.2.2.2.1
  have c61832 := (publicBatchWrapper86_copies1932 a h).2.2.2.2.2.2.2.2.1
  have e_999_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row999 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_999_8
  simp only [← c61830, ← c61831, ← c61832] at e_999_8
  have hr := e_999_8
  linear_combination hr

theorem publicBatchWrapper86_f16236 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 999 39) = a (.wire 84 63) * a (.virt 16642) := by
  have c61833 := (publicBatchWrapper86_copies1932 a h).2.2.2.2.2.2.2.2.2.1
  have c61834 := (publicBatchWrapper86_copies1932 a h).2.2.2.2.2.2.2.2.2.2.1
  have c61835 := (publicBatchWrapper86_copies1932 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_999_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row999 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_999_9
  simp only [← c61833, ← c61834, ← c61835] at e_999_9
  have hr := e_999_9
  linear_combination hr

theorem publicBatchWrapper86_f16237 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 999 43) = a (.wire 84 63) * a (.virt 16643) := by
  have c61836 := (publicBatchWrapper86_copies1932 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61837 := (publicBatchWrapper86_copies1932 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61838 := (publicBatchWrapper86_copies1932 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_999_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row999 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_999_10
  simp only [← c61836, ← c61837, ← c61838] at e_999_10
  have hr := e_999_10
  linear_combination hr

theorem publicBatchWrapper86_f16238 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 999 47) = a (.wire 84 63) * a (.virt 16644) := by
  have c61839 := (publicBatchWrapper86_copies1932 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61840 := (publicBatchWrapper86_copies1932 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61841 := (publicBatchWrapper86_copies1932 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_999_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row999 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_999_11
  simp only [← c61839, ← c61840, ← c61841] at e_999_11
  have hr := e_999_11
  linear_combination hr

theorem publicBatchWrapper86_f16239 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 999 51) = a (.wire 84 63) * a (.virt 16645) := by
  have c61842 := (publicBatchWrapper86_copies1932 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61843 := (publicBatchWrapper86_copies1932 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61844 := (publicBatchWrapper86_copies1932 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_999_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row999 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_999_12
  simp only [← c61842, ← c61843, ← c61844] at e_999_12
  have hr := e_999_12
  linear_combination hr

theorem publicBatchWrapper86_f16240 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 999 55) = a (.wire 84 63) * a (.virt 16646) := by
  have c61845 := (publicBatchWrapper86_copies1932 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61846 := (publicBatchWrapper86_copies1932 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61847 := (publicBatchWrapper86_copies1932 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_999_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row999 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_999_13
  simp only [← c61845, ← c61846, ← c61847] at e_999_13
  have hr := e_999_13
  linear_combination hr

theorem publicBatchWrapper86_f16241 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 999 59) = a (.wire 84 63) * a (.virt 16647) := by
  have c61848 := (publicBatchWrapper86_copies1932 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61849 := (publicBatchWrapper86_copies1932 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61850 := (publicBatchWrapper86_copies1932 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_999_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row999 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_999_14
  simp only [← c61848, ← c61849, ← c61850] at e_999_14
  have hr := e_999_14
  linear_combination hr

theorem publicBatchWrapper86_f16242 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 999 63) = a (.wire 84 63) * a (.virt 16648) := by
  have c61851 := (publicBatchWrapper86_copies1932 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61852 := (publicBatchWrapper86_copies1932 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61853 := (publicBatchWrapper86_copies1932 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_999_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row999 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_999_15
  simp only [← c61851, ← c61852, ← c61853] at e_999_15
  have hr := e_999_15
  linear_combination hr

theorem publicBatchWrapper86_f16243 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 999 67) = a (.wire 84 63) * a (.virt 16649) := by
  have c61854 := (publicBatchWrapper86_copies1932 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61855 := (publicBatchWrapper86_copies1932 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c61856 := (publicBatchWrapper86_copies1933 a h).1
  have e_999_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row999 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_999_16
  simp only [← c61854, ← c61855, ← c61856] at e_999_16
  have hr := e_999_16
  linear_combination hr

theorem publicBatchWrapper86_f16244 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 999 71) = a (.wire 84 63) * a (.virt 16650) := by
  have c61857 := (publicBatchWrapper86_copies1933 a h).2.1
  have c61858 := (publicBatchWrapper86_copies1933 a h).2.2.1
  have c61859 := (publicBatchWrapper86_copies1933 a h).2.2.2.1
  have e_999_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row999 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_999_17
  simp only [← c61857, ← c61858, ← c61859] at e_999_17
  have hr := e_999_17
  linear_combination hr

theorem publicBatchWrapper86_f16245 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 999 75) = a (.wire 84 63) * a (.virt 16651) := by
  have c61860 := (publicBatchWrapper86_copies1933 a h).2.2.2.2.1
  have c61861 := (publicBatchWrapper86_copies1933 a h).2.2.2.2.2.1
  have c61862 := (publicBatchWrapper86_copies1933 a h).2.2.2.2.2.2.1
  have e_999_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row999 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_999_18
  simp only [← c61860, ← c61861, ← c61862] at e_999_18
  have hr := e_999_18
  linear_combination hr

theorem publicBatchWrapper86_f16246 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 999 79) = a (.wire 84 63) * a (.virt 16652) := by
  have c61863 := (publicBatchWrapper86_copies1933 a h).2.2.2.2.2.2.2.1
  have c61864 := (publicBatchWrapper86_copies1933 a h).2.2.2.2.2.2.2.2.1
  have c61865 := (publicBatchWrapper86_copies1933 a h).2.2.2.2.2.2.2.2.2.1
  have e_999_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row999 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_999_19
  simp only [← c61863, ← c61864, ← c61865] at e_999_19
  have hr := e_999_19
  linear_combination hr

theorem publicBatchWrapper86_f16247 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1000 3) = a (.wire 84 63) * a (.virt 16653) := by
  have c61866 := (publicBatchWrapper86_copies1933 a h).2.2.2.2.2.2.2.2.2.2.1
  have c61867 := (publicBatchWrapper86_copies1933 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c61868 := (publicBatchWrapper86_copies1933 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1000_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1000 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1000_0
  simp only [← c61866, ← c61867, ← c61868] at e_1000_0
  have hr := e_1000_0
  linear_combination hr

theorem publicBatchWrapper86_f16248 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1000 7) = a (.wire 84 63) * a (.virt 16654) := by
  have c61869 := (publicBatchWrapper86_copies1933 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61870 := (publicBatchWrapper86_copies1933 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61871 := (publicBatchWrapper86_copies1933 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1000_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1000 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1000_1
  simp only [← c61869, ← c61870, ← c61871] at e_1000_1
  have hr := e_1000_1
  linear_combination hr

theorem publicBatchWrapper86_f16249 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1000 11) = a (.wire 84 63) * a (.virt 16655) := by
  have c61872 := (publicBatchWrapper86_copies1933 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61873 := (publicBatchWrapper86_copies1933 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61874 := (publicBatchWrapper86_copies1933 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1000_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1000 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1000_2
  simp only [← c61872, ← c61873, ← c61874] at e_1000_2
  have hr := e_1000_2
  linear_combination hr

theorem publicBatchWrapper86_f16250 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1000 15) = a (.wire 84 63) * a (.virt 16656) := by
  have c61875 := (publicBatchWrapper86_copies1933 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61876 := (publicBatchWrapper86_copies1933 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61877 := (publicBatchWrapper86_copies1933 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1000_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1000 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1000_3
  simp only [← c61875, ← c61876, ← c61877] at e_1000_3
  have hr := e_1000_3
  linear_combination hr

theorem publicBatchWrapper86_f16251 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1000 19) = a (.wire 84 63) * a (.virt 16657) := by
  have c61878 := (publicBatchWrapper86_copies1933 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61879 := (publicBatchWrapper86_copies1933 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61880 := (publicBatchWrapper86_copies1933 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1000_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1000 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1000_4
  simp only [← c61878, ← c61879, ← c61880] at e_1000_4
  have hr := e_1000_4
  linear_combination hr

theorem publicBatchWrapper86_f16252 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1000 23) = a (.wire 84 63) * a (.virt 16658) := by
  have c61881 := (publicBatchWrapper86_copies1933 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61882 := (publicBatchWrapper86_copies1933 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61883 := (publicBatchWrapper86_copies1933 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1000_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1000 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1000_5
  simp only [← c61881, ← c61882, ← c61883] at e_1000_5
  have hr := e_1000_5
  linear_combination hr

theorem publicBatchWrapper86_f16253 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1000 27) = a (.wire 84 63) * a (.virt 16659) := by
  have c61884 := (publicBatchWrapper86_copies1933 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61885 := (publicBatchWrapper86_copies1933 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61886 := (publicBatchWrapper86_copies1933 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1000_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1000 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1000_6
  simp only [← c61884, ← c61885, ← c61886] at e_1000_6
  have hr := e_1000_6
  linear_combination hr

theorem publicBatchWrapper86_f16254 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1000 31) = a (.wire 84 63) * a (.virt 16660) := by
  have c61887 := (publicBatchWrapper86_copies1933 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c61888 := (publicBatchWrapper86_copies1934 a h).1
  have c61889 := (publicBatchWrapper86_copies1934 a h).2.1
  have e_1000_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1000 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1000_7
  simp only [← c61887, ← c61888, ← c61889] at e_1000_7
  have hr := e_1000_7
  linear_combination hr

theorem publicBatchWrapper86_f16255 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1000 35) = a (.wire 84 63) * a (.virt 16661) := by
  have c61890 := (publicBatchWrapper86_copies1934 a h).2.2.1
  have c61891 := (publicBatchWrapper86_copies1934 a h).2.2.2.1
  have c61892 := (publicBatchWrapper86_copies1934 a h).2.2.2.2.1
  have e_1000_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1000 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1000_8
  simp only [← c61890, ← c61891, ← c61892] at e_1000_8
  have hr := e_1000_8
  linear_combination hr

theorem publicBatchWrapper86_f16256 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1000 39) = a (.wire 84 63) * a (.virt 16662) := by
  have c61893 := (publicBatchWrapper86_copies1934 a h).2.2.2.2.2.1
  have c61894 := (publicBatchWrapper86_copies1934 a h).2.2.2.2.2.2.1
  have c61895 := (publicBatchWrapper86_copies1934 a h).2.2.2.2.2.2.2.1
  have e_1000_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1000 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1000_9
  simp only [← c61893, ← c61894, ← c61895] at e_1000_9
  have hr := e_1000_9
  linear_combination hr

theorem publicBatchWrapper86_f16257 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1000 43) = a (.wire 84 63) * a (.virt 16663) := by
  have c61896 := (publicBatchWrapper86_copies1934 a h).2.2.2.2.2.2.2.2.1
  have c61897 := (publicBatchWrapper86_copies1934 a h).2.2.2.2.2.2.2.2.2.1
  have c61898 := (publicBatchWrapper86_copies1934 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1000_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1000 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1000_10
  simp only [← c61896, ← c61897, ← c61898] at e_1000_10
  have hr := e_1000_10
  linear_combination hr

theorem publicBatchWrapper86_f16258 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1000 47) = a (.wire 84 63) * a (.virt 16664) := by
  have c61899 := (publicBatchWrapper86_copies1934 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c61900 := (publicBatchWrapper86_copies1934 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61901 := (publicBatchWrapper86_copies1934 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1000_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1000 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1000_11
  simp only [← c61899, ← c61900, ← c61901] at e_1000_11
  have hr := e_1000_11
  linear_combination hr

theorem publicBatchWrapper86_f16259 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1000 51) = a (.wire 84 63) * a (.virt 16665) := by
  have c61902 := (publicBatchWrapper86_copies1934 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61903 := (publicBatchWrapper86_copies1934 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61904 := (publicBatchWrapper86_copies1934 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1000_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1000 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1000_12
  simp only [← c61902, ← c61903, ← c61904] at e_1000_12
  have hr := e_1000_12
  linear_combination hr

theorem publicBatchWrapper86_f16260 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1000 55) = a (.wire 84 63) * a (.virt 16666) := by
  have c61905 := (publicBatchWrapper86_copies1934 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61906 := (publicBatchWrapper86_copies1934 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61907 := (publicBatchWrapper86_copies1934 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1000_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1000 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1000_13
  simp only [← c61905, ← c61906, ← c61907] at e_1000_13
  have hr := e_1000_13
  linear_combination hr

theorem publicBatchWrapper86_f16261 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1000 59) = a (.wire 84 63) * a (.virt 16667) := by
  have c61908 := (publicBatchWrapper86_copies1934 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61909 := (publicBatchWrapper86_copies1934 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61910 := (publicBatchWrapper86_copies1934 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1000_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1000 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1000_14
  simp only [← c61908, ← c61909, ← c61910] at e_1000_14
  have hr := e_1000_14
  linear_combination hr

theorem publicBatchWrapper86_f16262 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1000 63) = a (.wire 84 63) * a (.virt 16668) := by
  have c61911 := (publicBatchWrapper86_copies1934 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61912 := (publicBatchWrapper86_copies1934 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61913 := (publicBatchWrapper86_copies1934 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1000_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1000 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1000_15
  simp only [← c61911, ← c61912, ← c61913] at e_1000_15
  have hr := e_1000_15
  linear_combination hr

theorem publicBatchWrapper86_f16263 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1000 67) = a (.wire 84 63) * a (.virt 16669) := by
  have c61914 := (publicBatchWrapper86_copies1934 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61915 := (publicBatchWrapper86_copies1934 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61916 := (publicBatchWrapper86_copies1934 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1000_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1000 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1000_16
  simp only [← c61914, ← c61915, ← c61916] at e_1000_16
  have hr := e_1000_16
  linear_combination hr

theorem publicBatchWrapper86_f16264 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1000 71) = a (.wire 84 63) * a (.virt 16670) := by
  have c61917 := (publicBatchWrapper86_copies1934 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61918 := (publicBatchWrapper86_copies1934 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61919 := (publicBatchWrapper86_copies1934 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1000_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1000 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1000_17
  simp only [← c61917, ← c61918, ← c61919] at e_1000_17
  have hr := e_1000_17
  linear_combination hr

theorem publicBatchWrapper86_f16265 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1000 75) = a (.wire 84 63) * a (.virt 16671) := by
  have c61920 := (publicBatchWrapper86_copies1935 a h).1
  have c61921 := (publicBatchWrapper86_copies1935 a h).2.1
  have c61922 := (publicBatchWrapper86_copies1935 a h).2.2.1
  have e_1000_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1000 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1000_18
  simp only [← c61920, ← c61921, ← c61922] at e_1000_18
  have hr := e_1000_18
  linear_combination hr

theorem publicBatchWrapper86_f16266 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1000 79) = a (.wire 84 63) * a (.virt 16672) := by
  have c61923 := (publicBatchWrapper86_copies1935 a h).2.2.2.1
  have c61924 := (publicBatchWrapper86_copies1935 a h).2.2.2.2.1
  have c61925 := (publicBatchWrapper86_copies1935 a h).2.2.2.2.2.1
  have e_1000_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1000 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1000_19
  simp only [← c61923, ← c61924, ← c61925] at e_1000_19
  have hr := e_1000_19
  linear_combination hr

theorem publicBatchWrapper86_f16267 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1001 3) = a (.wire 84 63) * a (.virt 16673) := by
  have c61926 := (publicBatchWrapper86_copies1935 a h).2.2.2.2.2.2.1
  have c61927 := (publicBatchWrapper86_copies1935 a h).2.2.2.2.2.2.2.1
  have c61928 := (publicBatchWrapper86_copies1935 a h).2.2.2.2.2.2.2.2.1
  have e_1001_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1001 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1001_0
  simp only [← c61926, ← c61927, ← c61928] at e_1001_0
  have hr := e_1001_0
  linear_combination hr

theorem publicBatchWrapper86_f16268 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1001 7) = a (.wire 84 63) * a (.virt 16674) := by
  have c61929 := (publicBatchWrapper86_copies1935 a h).2.2.2.2.2.2.2.2.2.1
  have c61930 := (publicBatchWrapper86_copies1935 a h).2.2.2.2.2.2.2.2.2.2.1
  have c61931 := (publicBatchWrapper86_copies1935 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1001_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1001 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1001_1
  simp only [← c61929, ← c61930, ← c61931] at e_1001_1
  have hr := e_1001_1
  linear_combination hr

theorem publicBatchWrapper86_f16269 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1001 11) = a (.wire 84 63) * a (.virt 16675) := by
  have c61932 := (publicBatchWrapper86_copies1935 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61933 := (publicBatchWrapper86_copies1935 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61934 := (publicBatchWrapper86_copies1935 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1001_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1001 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1001_2
  simp only [← c61932, ← c61933, ← c61934] at e_1001_2
  have hr := e_1001_2
  linear_combination hr

theorem publicBatchWrapper86_f16270 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1001 15) = a (.wire 84 63) * a (.virt 16676) := by
  have c61935 := (publicBatchWrapper86_copies1935 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61936 := (publicBatchWrapper86_copies1935 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61937 := (publicBatchWrapper86_copies1935 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1001_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1001 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1001_3
  simp only [← c61935, ← c61936, ← c61937] at e_1001_3
  have hr := e_1001_3
  linear_combination hr

theorem publicBatchWrapper86_f16271 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1001 19) = a (.wire 84 63) * a (.virt 16677) := by
  have c61938 := (publicBatchWrapper86_copies1935 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61939 := (publicBatchWrapper86_copies1935 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61940 := (publicBatchWrapper86_copies1935 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1001_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1001 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1001_4
  simp only [← c61938, ← c61939, ← c61940] at e_1001_4
  have hr := e_1001_4
  linear_combination hr

theorem publicBatchWrapper86_f16272 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1001 23) = a (.wire 84 63) * a (.virt 16678) := by
  have c61941 := (publicBatchWrapper86_copies1935 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61942 := (publicBatchWrapper86_copies1935 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61943 := (publicBatchWrapper86_copies1935 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1001_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1001 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1001_5
  simp only [← c61941, ← c61942, ← c61943] at e_1001_5
  have hr := e_1001_5
  linear_combination hr

theorem publicBatchWrapper86_f16273 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1001 27) = a (.wire 84 63) * a (.virt 16679) := by
  have c61944 := (publicBatchWrapper86_copies1935 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61945 := (publicBatchWrapper86_copies1935 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61946 := (publicBatchWrapper86_copies1935 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1001_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1001 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1001_6
  simp only [← c61944, ← c61945, ← c61946] at e_1001_6
  have hr := e_1001_6
  linear_combination hr

theorem publicBatchWrapper86_f16274 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1001 31) = a (.wire 84 63) * a (.virt 16680) := by
  have c61947 := (publicBatchWrapper86_copies1935 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61948 := (publicBatchWrapper86_copies1935 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61949 := (publicBatchWrapper86_copies1935 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1001_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1001 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1001_7
  simp only [← c61947, ← c61948, ← c61949] at e_1001_7
  have hr := e_1001_7
  linear_combination hr

theorem publicBatchWrapper86_f16275 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1001 35) = a (.wire 84 63) * a (.virt 16681) := by
  have c61950 := (publicBatchWrapper86_copies1935 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61951 := (publicBatchWrapper86_copies1935 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c61952 := (publicBatchWrapper86_copies1936 a h).1
  have e_1001_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1001 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1001_8
  simp only [← c61950, ← c61951, ← c61952] at e_1001_8
  have hr := e_1001_8
  linear_combination hr

theorem publicBatchWrapper86_f16276 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1001 39) = a (.wire 84 63) * a (.virt 16682) := by
  have c61953 := (publicBatchWrapper86_copies1936 a h).2.1
  have c61954 := (publicBatchWrapper86_copies1936 a h).2.2.1
  have c61955 := (publicBatchWrapper86_copies1936 a h).2.2.2.1
  have e_1001_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1001 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1001_9
  simp only [← c61953, ← c61954, ← c61955] at e_1001_9
  have hr := e_1001_9
  linear_combination hr

theorem publicBatchWrapper86_f16277 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1001 43) = a (.wire 84 63) * a (.virt 16683) := by
  have c61956 := (publicBatchWrapper86_copies1936 a h).2.2.2.2.1
  have c61957 := (publicBatchWrapper86_copies1936 a h).2.2.2.2.2.1
  have c61958 := (publicBatchWrapper86_copies1936 a h).2.2.2.2.2.2.1
  have e_1001_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1001 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1001_10
  simp only [← c61956, ← c61957, ← c61958] at e_1001_10
  have hr := e_1001_10
  linear_combination hr

theorem publicBatchWrapper86_f16278 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1001 47) = a (.wire 84 63) * a (.virt 16684) := by
  have c61959 := (publicBatchWrapper86_copies1936 a h).2.2.2.2.2.2.2.1
  have c61960 := (publicBatchWrapper86_copies1936 a h).2.2.2.2.2.2.2.2.1
  have c61961 := (publicBatchWrapper86_copies1936 a h).2.2.2.2.2.2.2.2.2.1
  have e_1001_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1001 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1001_11
  simp only [← c61959, ← c61960, ← c61961] at e_1001_11
  have hr := e_1001_11
  linear_combination hr

theorem publicBatchWrapper86_f16279 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1001 51) = a (.wire 84 63) * a (.virt 16685) := by
  have c61962 := (publicBatchWrapper86_copies1936 a h).2.2.2.2.2.2.2.2.2.2.1
  have c61963 := (publicBatchWrapper86_copies1936 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c61964 := (publicBatchWrapper86_copies1936 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1001_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1001 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1001_12
  simp only [← c61962, ← c61963, ← c61964] at e_1001_12
  have hr := e_1001_12
  linear_combination hr

theorem publicBatchWrapper86_f16280 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1001 55) = a (.wire 84 63) * a (.virt 16686) := by
  have c61965 := (publicBatchWrapper86_copies1936 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61966 := (publicBatchWrapper86_copies1936 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61967 := (publicBatchWrapper86_copies1936 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1001_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1001 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1001_13
  simp only [← c61965, ← c61966, ← c61967] at e_1001_13
  have hr := e_1001_13
  linear_combination hr

theorem publicBatchWrapper86_f16281 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1001 59) = a (.wire 84 63) * a (.virt 16687) := by
  have c61968 := (publicBatchWrapper86_copies1936 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61969 := (publicBatchWrapper86_copies1936 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61970 := (publicBatchWrapper86_copies1936 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1001_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1001 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1001_14
  simp only [← c61968, ← c61969, ← c61970] at e_1001_14
  have hr := e_1001_14
  linear_combination hr

theorem publicBatchWrapper86_f16282 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1001 63) = a (.wire 84 63) * a (.virt 16688) := by
  have c61971 := (publicBatchWrapper86_copies1936 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61972 := (publicBatchWrapper86_copies1936 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61973 := (publicBatchWrapper86_copies1936 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1001_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1001 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1001_15
  simp only [← c61971, ← c61972, ← c61973] at e_1001_15
  have hr := e_1001_15
  linear_combination hr

theorem publicBatchWrapper86_f16283 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1001 67) = a (.wire 84 63) * a (.virt 16689) := by
  have c61974 := (publicBatchWrapper86_copies1936 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61975 := (publicBatchWrapper86_copies1936 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61976 := (publicBatchWrapper86_copies1936 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1001_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1001 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1001_16
  simp only [← c61974, ← c61975, ← c61976] at e_1001_16
  have hr := e_1001_16
  linear_combination hr

theorem publicBatchWrapper86_f16284 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1001 71) = a (.wire 84 63) * a (.virt 16690) := by
  have c61977 := (publicBatchWrapper86_copies1936 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61978 := (publicBatchWrapper86_copies1936 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61979 := (publicBatchWrapper86_copies1936 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1001_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1001 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1001_17
  simp only [← c61977, ← c61978, ← c61979] at e_1001_17
  have hr := e_1001_17
  linear_combination hr

theorem publicBatchWrapper86_f16285 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1001 75) = a (.wire 84 63) * a (.virt 16691) := by
  have c61980 := (publicBatchWrapper86_copies1936 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61981 := (publicBatchWrapper86_copies1936 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61982 := (publicBatchWrapper86_copies1936 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1001_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1001 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1001_18
  simp only [← c61980, ← c61981, ← c61982] at e_1001_18
  have hr := e_1001_18
  linear_combination hr

theorem publicBatchWrapper86_f16286 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1001 79) = a (.wire 84 63) * a (.virt 16692) := by
  have c61983 := (publicBatchWrapper86_copies1936 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c61984 := (publicBatchWrapper86_copies1937 a h).1
  have c61985 := (publicBatchWrapper86_copies1937 a h).2.1
  have e_1001_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1001 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1001_19
  simp only [← c61983, ← c61984, ← c61985] at e_1001_19
  have hr := e_1001_19
  linear_combination hr

theorem publicBatchWrapper86_f16287 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1002 3) = a (.wire 84 63) * a (.virt 16693) := by
  have c61986 := (publicBatchWrapper86_copies1937 a h).2.2.1
  have c61987 := (publicBatchWrapper86_copies1937 a h).2.2.2.1
  have c61988 := (publicBatchWrapper86_copies1937 a h).2.2.2.2.1
  have e_1002_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1002 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1002_0
  simp only [← c61986, ← c61987, ← c61988] at e_1002_0
  have hr := e_1002_0
  linear_combination hr

theorem publicBatchWrapper86_f16288 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1002 7) = a (.wire 84 63) * a (.virt 16694) := by
  have c61989 := (publicBatchWrapper86_copies1937 a h).2.2.2.2.2.1
  have c61990 := (publicBatchWrapper86_copies1937 a h).2.2.2.2.2.2.1
  have c61991 := (publicBatchWrapper86_copies1937 a h).2.2.2.2.2.2.2.1
  have e_1002_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1002 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1002_1
  simp only [← c61989, ← c61990, ← c61991] at e_1002_1
  have hr := e_1002_1
  linear_combination hr

theorem publicBatchWrapper86_f16289 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1002 11) = a (.wire 84 63) * a (.virt 16695) := by
  have c61992 := (publicBatchWrapper86_copies1937 a h).2.2.2.2.2.2.2.2.1
  have c61993 := (publicBatchWrapper86_copies1937 a h).2.2.2.2.2.2.2.2.2.1
  have c61994 := (publicBatchWrapper86_copies1937 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1002_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1002 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1002_2
  simp only [← c61992, ← c61993, ← c61994] at e_1002_2
  have hr := e_1002_2
  linear_combination hr

theorem publicBatchWrapper86_f16290 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1002 15) = a (.wire 84 63) * a (.virt 16696) := by
  have c61995 := (publicBatchWrapper86_copies1937 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c61996 := (publicBatchWrapper86_copies1937 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61997 := (publicBatchWrapper86_copies1937 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1002_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1002 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1002_3
  simp only [← c61995, ← c61996, ← c61997] at e_1002_3
  have hr := e_1002_3
  linear_combination hr

theorem publicBatchWrapper86_f16291 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1002 19) = a (.wire 84 63) * a (.virt 16697) := by
  have c61998 := (publicBatchWrapper86_copies1937 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c61999 := (publicBatchWrapper86_copies1937 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62000 := (publicBatchWrapper86_copies1937 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1002_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1002 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1002_4
  simp only [← c61998, ← c61999, ← c62000] at e_1002_4
  have hr := e_1002_4
  linear_combination hr

theorem publicBatchWrapper86_f16292 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1002 23) = a (.wire 84 63) * a (.virt 16698) := by
  have c62001 := (publicBatchWrapper86_copies1937 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62002 := (publicBatchWrapper86_copies1937 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62003 := (publicBatchWrapper86_copies1937 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1002_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1002 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1002_5
  simp only [← c62001, ← c62002, ← c62003] at e_1002_5
  have hr := e_1002_5
  linear_combination hr

theorem publicBatchWrapper86_f16293 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1002 27) = a (.wire 84 63) * a (.virt 16699) := by
  have c62004 := (publicBatchWrapper86_copies1937 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62005 := (publicBatchWrapper86_copies1937 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62006 := (publicBatchWrapper86_copies1937 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1002_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1002 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1002_6
  simp only [← c62004, ← c62005, ← c62006] at e_1002_6
  have hr := e_1002_6
  linear_combination hr

theorem publicBatchWrapper86_f16294 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1002 31) = a (.wire 84 63) * a (.virt 16700) := by
  have c62007 := (publicBatchWrapper86_copies1937 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62008 := (publicBatchWrapper86_copies1937 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62009 := (publicBatchWrapper86_copies1937 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1002_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1002 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1002_7
  simp only [← c62007, ← c62008, ← c62009] at e_1002_7
  have hr := e_1002_7
  linear_combination hr

theorem publicBatchWrapper86_f16295 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1002 35) = a (.wire 84 63) * a (.virt 16701) := by
  have c62010 := (publicBatchWrapper86_copies1937 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62011 := (publicBatchWrapper86_copies1937 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62012 := (publicBatchWrapper86_copies1937 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1002_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1002 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1002_8
  simp only [← c62010, ← c62011, ← c62012] at e_1002_8
  have hr := e_1002_8
  linear_combination hr

theorem publicBatchWrapper86_f16296 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1002 39) = a (.wire 84 63) * a (.virt 16702) := by
  have c62013 := (publicBatchWrapper86_copies1937 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62014 := (publicBatchWrapper86_copies1937 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62015 := (publicBatchWrapper86_copies1937 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1002_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1002 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1002_9
  simp only [← c62013, ← c62014, ← c62015] at e_1002_9
  have hr := e_1002_9
  linear_combination hr

theorem publicBatchWrapper86_f16297 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1002 43) = a (.wire 84 63) * a (.virt 16703) := by
  have c62016 := (publicBatchWrapper86_copies1938 a h).1
  have c62017 := (publicBatchWrapper86_copies1938 a h).2.1
  have c62018 := (publicBatchWrapper86_copies1938 a h).2.2.1
  have e_1002_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1002 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1002_10
  simp only [← c62016, ← c62017, ← c62018] at e_1002_10
  have hr := e_1002_10
  linear_combination hr

theorem publicBatchWrapper86_f16298 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1002 47) = a (.wire 84 63) * a (.virt 16704) := by
  have c62019 := (publicBatchWrapper86_copies1938 a h).2.2.2.1
  have c62020 := (publicBatchWrapper86_copies1938 a h).2.2.2.2.1
  have c62021 := (publicBatchWrapper86_copies1938 a h).2.2.2.2.2.1
  have e_1002_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1002 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1002_11
  simp only [← c62019, ← c62020, ← c62021] at e_1002_11
  have hr := e_1002_11
  linear_combination hr

theorem publicBatchWrapper86_f16299 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1002 51) = a (.wire 84 63) * a (.virt 16705) := by
  have c62022 := (publicBatchWrapper86_copies1938 a h).2.2.2.2.2.2.1
  have c62023 := (publicBatchWrapper86_copies1938 a h).2.2.2.2.2.2.2.1
  have c62024 := (publicBatchWrapper86_copies1938 a h).2.2.2.2.2.2.2.2.1
  have e_1002_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1002 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1002_12
  simp only [← c62022, ← c62023, ← c62024] at e_1002_12
  have hr := e_1002_12
  linear_combination hr

theorem publicBatchWrapper86_f16300 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1002 55) = a (.wire 84 63) * a (.virt 16706) := by
  have c62025 := (publicBatchWrapper86_copies1938 a h).2.2.2.2.2.2.2.2.2.1
  have c62026 := (publicBatchWrapper86_copies1938 a h).2.2.2.2.2.2.2.2.2.2.1
  have c62027 := (publicBatchWrapper86_copies1938 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1002_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1002 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1002_13
  simp only [← c62025, ← c62026, ← c62027] at e_1002_13
  have hr := e_1002_13
  linear_combination hr

theorem publicBatchWrapper86_f16301 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1002 59) = a (.wire 84 63) * a (.virt 16707) := by
  have c62028 := (publicBatchWrapper86_copies1938 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62029 := (publicBatchWrapper86_copies1938 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62030 := (publicBatchWrapper86_copies1938 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1002_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1002 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1002_14
  simp only [← c62028, ← c62029, ← c62030] at e_1002_14
  have hr := e_1002_14
  linear_combination hr

theorem publicBatchWrapper86_f16302 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1002 63) = a (.wire 84 63) * a (.virt 16708) := by
  have c62031 := (publicBatchWrapper86_copies1938 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62032 := (publicBatchWrapper86_copies1938 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62033 := (publicBatchWrapper86_copies1938 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1002_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1002 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1002_15
  simp only [← c62031, ← c62032, ← c62033] at e_1002_15
  have hr := e_1002_15
  linear_combination hr

theorem publicBatchWrapper86_f16303 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1002 67) = a (.wire 84 63) * a (.virt 16709) := by
  have c62034 := (publicBatchWrapper86_copies1938 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62035 := (publicBatchWrapper86_copies1938 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62036 := (publicBatchWrapper86_copies1938 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1002_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1002 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1002_16
  simp only [← c62034, ← c62035, ← c62036] at e_1002_16
  have hr := e_1002_16
  linear_combination hr

theorem publicBatchWrapper86_f16304 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1002 71) = a (.wire 84 63) * a (.virt 16710) := by
  have c62037 := (publicBatchWrapper86_copies1938 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62038 := (publicBatchWrapper86_copies1938 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62039 := (publicBatchWrapper86_copies1938 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1002_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1002 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1002_17
  simp only [← c62037, ← c62038, ← c62039] at e_1002_17
  have hr := e_1002_17
  linear_combination hr

theorem publicBatchWrapper86_f16305 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1002 75) = a (.wire 84 63) * a (.virt 16711) := by
  have c62040 := (publicBatchWrapper86_copies1938 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62041 := (publicBatchWrapper86_copies1938 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62042 := (publicBatchWrapper86_copies1938 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1002_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1002 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1002_18
  simp only [← c62040, ← c62041, ← c62042] at e_1002_18
  have hr := e_1002_18
  linear_combination hr

theorem publicBatchWrapper86_f16306 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1002 79) = a (.wire 84 63) * a (.virt 16712) := by
  have c62043 := (publicBatchWrapper86_copies1938 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62044 := (publicBatchWrapper86_copies1938 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62045 := (publicBatchWrapper86_copies1938 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1002_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1002 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1002_19
  simp only [← c62043, ← c62044, ← c62045] at e_1002_19
  have hr := e_1002_19
  linear_combination hr

theorem publicBatchWrapper86_f16307 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1003 3) = a (.wire 84 63) * a (.virt 16713) := by
  have c62046 := (publicBatchWrapper86_copies1938 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62047 := (publicBatchWrapper86_copies1938 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c62048 := (publicBatchWrapper86_copies1939 a h).1
  have e_1003_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1003 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1003_0
  simp only [← c62046, ← c62047, ← c62048] at e_1003_0
  have hr := e_1003_0
  linear_combination hr

theorem publicBatchWrapper86_f16308 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1003 7) = a (.wire 84 63) * a (.virt 16714) := by
  have c62049 := (publicBatchWrapper86_copies1939 a h).2.1
  have c62050 := (publicBatchWrapper86_copies1939 a h).2.2.1
  have c62051 := (publicBatchWrapper86_copies1939 a h).2.2.2.1
  have e_1003_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1003 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1003_1
  simp only [← c62049, ← c62050, ← c62051] at e_1003_1
  have hr := e_1003_1
  linear_combination hr

theorem publicBatchWrapper86_f16309 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1003 11) = a (.wire 84 63) * a (.virt 16715) := by
  have c62052 := (publicBatchWrapper86_copies1939 a h).2.2.2.2.1
  have c62053 := (publicBatchWrapper86_copies1939 a h).2.2.2.2.2.1
  have c62054 := (publicBatchWrapper86_copies1939 a h).2.2.2.2.2.2.1
  have e_1003_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1003 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1003_2
  simp only [← c62052, ← c62053, ← c62054] at e_1003_2
  have hr := e_1003_2
  linear_combination hr

theorem publicBatchWrapper86_f16310 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1003 15) = a (.wire 84 63) * a (.virt 16716) := by
  have c62055 := (publicBatchWrapper86_copies1939 a h).2.2.2.2.2.2.2.1
  have c62056 := (publicBatchWrapper86_copies1939 a h).2.2.2.2.2.2.2.2.1
  have c62057 := (publicBatchWrapper86_copies1939 a h).2.2.2.2.2.2.2.2.2.1
  have e_1003_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1003 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1003_3
  simp only [← c62055, ← c62056, ← c62057] at e_1003_3
  have hr := e_1003_3
  linear_combination hr

theorem publicBatchWrapper86_f16311 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1003 19) = a (.wire 84 63) * a (.virt 16717) := by
  have c62058 := (publicBatchWrapper86_copies1939 a h).2.2.2.2.2.2.2.2.2.2.1
  have c62059 := (publicBatchWrapper86_copies1939 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c62060 := (publicBatchWrapper86_copies1939 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1003_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1003 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1003_4
  simp only [← c62058, ← c62059, ← c62060] at e_1003_4
  have hr := e_1003_4
  linear_combination hr

theorem publicBatchWrapper86_f16312 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1003 23) = a (.wire 84 63) * a (.virt 16718) := by
  have c62061 := (publicBatchWrapper86_copies1939 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62062 := (publicBatchWrapper86_copies1939 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62063 := (publicBatchWrapper86_copies1939 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1003_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1003 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1003_5
  simp only [← c62061, ← c62062, ← c62063] at e_1003_5
  have hr := e_1003_5
  linear_combination hr

theorem publicBatchWrapper86_f16313 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1003 27) = a (.wire 84 63) * a (.virt 16719) := by
  have c62064 := (publicBatchWrapper86_copies1939 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62065 := (publicBatchWrapper86_copies1939 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62066 := (publicBatchWrapper86_copies1939 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1003_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1003 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1003_6
  simp only [← c62064, ← c62065, ← c62066] at e_1003_6
  have hr := e_1003_6
  linear_combination hr

theorem publicBatchWrapper86_f16314 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1003 31) = a (.wire 84 63) * a (.virt 16720) := by
  have c62067 := (publicBatchWrapper86_copies1939 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62068 := (publicBatchWrapper86_copies1939 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62069 := (publicBatchWrapper86_copies1939 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1003_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1003 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1003_7
  simp only [← c62067, ← c62068, ← c62069] at e_1003_7
  have hr := e_1003_7
  linear_combination hr

theorem publicBatchWrapper86_f16315 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1003 35) = a (.wire 84 63) * a (.virt 16721) := by
  have c62070 := (publicBatchWrapper86_copies1939 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62071 := (publicBatchWrapper86_copies1939 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62072 := (publicBatchWrapper86_copies1939 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1003_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1003 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1003_8
  simp only [← c62070, ← c62071, ← c62072] at e_1003_8
  have hr := e_1003_8
  linear_combination hr

theorem publicBatchWrapper86_f16316 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1003 39) = a (.wire 84 63) * a (.virt 16722) := by
  have c62073 := (publicBatchWrapper86_copies1939 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62074 := (publicBatchWrapper86_copies1939 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62075 := (publicBatchWrapper86_copies1939 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1003_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1003 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1003_9
  simp only [← c62073, ← c62074, ← c62075] at e_1003_9
  have hr := e_1003_9
  linear_combination hr

theorem publicBatchWrapper86_f16317 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1003 43) = a (.wire 84 63) * a (.virt 16723) := by
  have c62076 := (publicBatchWrapper86_copies1939 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62077 := (publicBatchWrapper86_copies1939 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62078 := (publicBatchWrapper86_copies1939 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1003_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1003 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1003_10
  simp only [← c62076, ← c62077, ← c62078] at e_1003_10
  have hr := e_1003_10
  linear_combination hr

theorem publicBatchWrapper86_f16318 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1003 47) = a (.wire 84 63) * a (.virt 16724) := by
  have c62079 := (publicBatchWrapper86_copies1939 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c62080 := (publicBatchWrapper86_copies1940 a h).1
  have c62081 := (publicBatchWrapper86_copies1940 a h).2.1
  have e_1003_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1003 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1003_11
  simp only [← c62079, ← c62080, ← c62081] at e_1003_11
  have hr := e_1003_11
  linear_combination hr

theorem publicBatchWrapper86_f16319 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1003 51) = a (.wire 84 63) * a (.virt 16725) := by
  have c62082 := (publicBatchWrapper86_copies1940 a h).2.2.1
  have c62083 := (publicBatchWrapper86_copies1940 a h).2.2.2.1
  have c62084 := (publicBatchWrapper86_copies1940 a h).2.2.2.2.1
  have e_1003_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1003 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1003_12
  simp only [← c62082, ← c62083, ← c62084] at e_1003_12
  have hr := e_1003_12
  linear_combination hr

theorem publicBatchWrapper86_f16320 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1003 55) = a (.wire 84 63) * a (.virt 16726) := by
  have c62085 := (publicBatchWrapper86_copies1940 a h).2.2.2.2.2.1
  have c62086 := (publicBatchWrapper86_copies1940 a h).2.2.2.2.2.2.1
  have c62087 := (publicBatchWrapper86_copies1940 a h).2.2.2.2.2.2.2.1
  have e_1003_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1003 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1003_13
  simp only [← c62085, ← c62086, ← c62087] at e_1003_13
  have hr := e_1003_13
  linear_combination hr

theorem publicBatchWrapper86_f16321 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1003 59) = a (.wire 84 63) * a (.virt 16727) := by
  have c62088 := (publicBatchWrapper86_copies1940 a h).2.2.2.2.2.2.2.2.1
  have c62089 := (publicBatchWrapper86_copies1940 a h).2.2.2.2.2.2.2.2.2.1
  have c62090 := (publicBatchWrapper86_copies1940 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1003_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1003 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1003_14
  simp only [← c62088, ← c62089, ← c62090] at e_1003_14
  have hr := e_1003_14
  linear_combination hr

theorem publicBatchWrapper86_f16322 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1003 63) = a (.wire 84 63) * a (.virt 16728) := by
  have c62091 := (publicBatchWrapper86_copies1940 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c62092 := (publicBatchWrapper86_copies1940 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62093 := (publicBatchWrapper86_copies1940 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1003_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1003 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1003_15
  simp only [← c62091, ← c62092, ← c62093] at e_1003_15
  have hr := e_1003_15
  linear_combination hr

theorem publicBatchWrapper86_f16323 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1003 67) = a (.wire 84 63) * a (.virt 16729) := by
  have c62094 := (publicBatchWrapper86_copies1940 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62095 := (publicBatchWrapper86_copies1940 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62096 := (publicBatchWrapper86_copies1940 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1003_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1003 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1003_16
  simp only [← c62094, ← c62095, ← c62096] at e_1003_16
  have hr := e_1003_16
  linear_combination hr

theorem publicBatchWrapper86_f16324 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1003 71) = a (.wire 84 63) * a (.virt 16730) := by
  have c62097 := (publicBatchWrapper86_copies1940 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62098 := (publicBatchWrapper86_copies1940 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62099 := (publicBatchWrapper86_copies1940 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1003_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1003 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1003_17
  simp only [← c62097, ← c62098, ← c62099] at e_1003_17
  have hr := e_1003_17
  linear_combination hr

theorem publicBatchWrapper86_f16325 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1003 75) = a (.wire 84 63) * a (.virt 16731) := by
  have c62100 := (publicBatchWrapper86_copies1940 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62101 := (publicBatchWrapper86_copies1940 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62102 := (publicBatchWrapper86_copies1940 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1003_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1003 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1003_18
  simp only [← c62100, ← c62101, ← c62102] at e_1003_18
  have hr := e_1003_18
  linear_combination hr

theorem publicBatchWrapper86_f16326 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1003 79) = a (.wire 84 63) * a (.virt 16732) := by
  have c62103 := (publicBatchWrapper86_copies1940 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62104 := (publicBatchWrapper86_copies1940 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62105 := (publicBatchWrapper86_copies1940 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1003_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1003 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1003_19
  simp only [← c62103, ← c62104, ← c62105] at e_1003_19
  have hr := e_1003_19
  linear_combination hr

theorem publicBatchWrapper86_f16327 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1004 3) = a (.wire 84 63) * a (.virt 16733) := by
  have c62106 := (publicBatchWrapper86_copies1940 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62107 := (publicBatchWrapper86_copies1940 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62108 := (publicBatchWrapper86_copies1940 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1004_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1004 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1004_0
  simp only [← c62106, ← c62107, ← c62108] at e_1004_0
  have hr := e_1004_0
  linear_combination hr

theorem publicBatchWrapper86_f16328 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1004 7) = a (.wire 84 63) * a (.virt 16734) := by
  have c62109 := (publicBatchWrapper86_copies1940 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62110 := (publicBatchWrapper86_copies1940 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62111 := (publicBatchWrapper86_copies1940 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1004_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1004 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1004_1
  simp only [← c62109, ← c62110, ← c62111] at e_1004_1
  have hr := e_1004_1
  linear_combination hr

theorem publicBatchWrapper86_f16329 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1004 11) = a (.wire 84 63) * a (.virt 16735) := by
  have c62112 := (publicBatchWrapper86_copies1941 a h).1
  have c62113 := (publicBatchWrapper86_copies1941 a h).2.1
  have c62114 := (publicBatchWrapper86_copies1941 a h).2.2.1
  have e_1004_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1004 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1004_2
  simp only [← c62112, ← c62113, ← c62114] at e_1004_2
  have hr := e_1004_2
  linear_combination hr

theorem publicBatchWrapper86_f16330 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1004 15) = a (.wire 84 63) * a (.virt 16736) := by
  have c62115 := (publicBatchWrapper86_copies1941 a h).2.2.2.1
  have c62116 := (publicBatchWrapper86_copies1941 a h).2.2.2.2.1
  have c62117 := (publicBatchWrapper86_copies1941 a h).2.2.2.2.2.1
  have e_1004_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1004 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1004_3
  simp only [← c62115, ← c62116, ← c62117] at e_1004_3
  have hr := e_1004_3
  linear_combination hr

theorem publicBatchWrapper86_f16331 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1004 19) = a (.wire 84 63) * a (.virt 16737) := by
  have c62118 := (publicBatchWrapper86_copies1941 a h).2.2.2.2.2.2.1
  have c62119 := (publicBatchWrapper86_copies1941 a h).2.2.2.2.2.2.2.1
  have c62120 := (publicBatchWrapper86_copies1941 a h).2.2.2.2.2.2.2.2.1
  have e_1004_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1004 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1004_4
  simp only [← c62118, ← c62119, ← c62120] at e_1004_4
  have hr := e_1004_4
  linear_combination hr

theorem publicBatchWrapper86_f16332 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1004 23) = a (.wire 84 63) * a (.virt 16738) := by
  have c62121 := (publicBatchWrapper86_copies1941 a h).2.2.2.2.2.2.2.2.2.1
  have c62122 := (publicBatchWrapper86_copies1941 a h).2.2.2.2.2.2.2.2.2.2.1
  have c62123 := (publicBatchWrapper86_copies1941 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1004_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1004 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1004_5
  simp only [← c62121, ← c62122, ← c62123] at e_1004_5
  have hr := e_1004_5
  linear_combination hr

theorem publicBatchWrapper86_f16333 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1004 27) = a (.wire 84 63) * a (.virt 16739) := by
  have c62124 := (publicBatchWrapper86_copies1941 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62125 := (publicBatchWrapper86_copies1941 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62126 := (publicBatchWrapper86_copies1941 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1004_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1004 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1004_6
  simp only [← c62124, ← c62125, ← c62126] at e_1004_6
  have hr := e_1004_6
  linear_combination hr

theorem publicBatchWrapper86_f16334 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1004 31) = a (.wire 84 63) * a (.virt 16740) := by
  have c62127 := (publicBatchWrapper86_copies1941 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62128 := (publicBatchWrapper86_copies1941 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62129 := (publicBatchWrapper86_copies1941 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1004_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1004 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1004_7
  simp only [← c62127, ← c62128, ← c62129] at e_1004_7
  have hr := e_1004_7
  linear_combination hr

theorem publicBatchWrapper86_f16335 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1004 35) = a (.wire 84 63) * a (.virt 16741) := by
  have c62130 := (publicBatchWrapper86_copies1941 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62131 := (publicBatchWrapper86_copies1941 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62132 := (publicBatchWrapper86_copies1941 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1004_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1004 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1004_8
  simp only [← c62130, ← c62131, ← c62132] at e_1004_8
  have hr := e_1004_8
  linear_combination hr

theorem publicBatchWrapper86_f16336 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1004 39) = a (.wire 84 63) * a (.virt 16742) := by
  have c62133 := (publicBatchWrapper86_copies1941 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62134 := (publicBatchWrapper86_copies1941 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62135 := (publicBatchWrapper86_copies1941 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1004_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1004 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1004_9
  simp only [← c62133, ← c62134, ← c62135] at e_1004_9
  have hr := e_1004_9
  linear_combination hr

theorem publicBatchWrapper86_f16337 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1004 43) = a (.wire 84 63) * a (.virt 16743) := by
  have c62136 := (publicBatchWrapper86_copies1941 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62137 := (publicBatchWrapper86_copies1941 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62138 := (publicBatchWrapper86_copies1941 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1004_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1004 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1004_10
  simp only [← c62136, ← c62137, ← c62138] at e_1004_10
  have hr := e_1004_10
  linear_combination hr

theorem publicBatchWrapper86_f16338 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1004 47) = a (.wire 84 63) * a (.virt 16744) := by
  have c62139 := (publicBatchWrapper86_copies1941 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62140 := (publicBatchWrapper86_copies1941 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62141 := (publicBatchWrapper86_copies1941 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1004_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1004 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1004_11
  simp only [← c62139, ← c62140, ← c62141] at e_1004_11
  have hr := e_1004_11
  linear_combination hr

theorem publicBatchWrapper86_f16339 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1004 51) = a (.wire 84 63) * a (.virt 16745) := by
  have c62142 := (publicBatchWrapper86_copies1941 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62143 := (publicBatchWrapper86_copies1941 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c62144 := (publicBatchWrapper86_copies1942 a h).1
  have e_1004_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1004 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1004_12
  simp only [← c62142, ← c62143, ← c62144] at e_1004_12
  have hr := e_1004_12
  linear_combination hr

theorem publicBatchWrapper86_f16340 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1004 55) = a (.wire 84 63) * a (.virt 16746) := by
  have c62145 := (publicBatchWrapper86_copies1942 a h).2.1
  have c62146 := (publicBatchWrapper86_copies1942 a h).2.2.1
  have c62147 := (publicBatchWrapper86_copies1942 a h).2.2.2.1
  have e_1004_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1004 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1004_13
  simp only [← c62145, ← c62146, ← c62147] at e_1004_13
  have hr := e_1004_13
  linear_combination hr

theorem publicBatchWrapper86_f16341 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1004 59) = a (.wire 84 63) * a (.virt 16747) := by
  have c62148 := (publicBatchWrapper86_copies1942 a h).2.2.2.2.1
  have c62149 := (publicBatchWrapper86_copies1942 a h).2.2.2.2.2.1
  have c62150 := (publicBatchWrapper86_copies1942 a h).2.2.2.2.2.2.1
  have e_1004_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1004 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1004_14
  simp only [← c62148, ← c62149, ← c62150] at e_1004_14
  have hr := e_1004_14
  linear_combination hr

theorem publicBatchWrapper86_f16342 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1004 63) = a (.wire 84 63) * a (.virt 16748) := by
  have c62151 := (publicBatchWrapper86_copies1942 a h).2.2.2.2.2.2.2.1
  have c62152 := (publicBatchWrapper86_copies1942 a h).2.2.2.2.2.2.2.2.1
  have c62153 := (publicBatchWrapper86_copies1942 a h).2.2.2.2.2.2.2.2.2.1
  have e_1004_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1004 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1004_15
  simp only [← c62151, ← c62152, ← c62153] at e_1004_15
  have hr := e_1004_15
  linear_combination hr

theorem publicBatchWrapper86_f16343 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1004 67) = a (.wire 84 63) * a (.virt 16749) := by
  have c62154 := (publicBatchWrapper86_copies1942 a h).2.2.2.2.2.2.2.2.2.2.1
  have c62155 := (publicBatchWrapper86_copies1942 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c62156 := (publicBatchWrapper86_copies1942 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1004_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1004 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1004_16
  simp only [← c62154, ← c62155, ← c62156] at e_1004_16
  have hr := e_1004_16
  linear_combination hr

theorem publicBatchWrapper86_f16344 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1004 71) = a (.wire 84 63) * a (.virt 16750) := by
  have c62157 := (publicBatchWrapper86_copies1942 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62158 := (publicBatchWrapper86_copies1942 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62159 := (publicBatchWrapper86_copies1942 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1004_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1004 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1004_17
  simp only [← c62157, ← c62158, ← c62159] at e_1004_17
  have hr := e_1004_17
  linear_combination hr

theorem publicBatchWrapper86_f16345 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1004 75) = a (.wire 84 63) * a (.virt 16751) := by
  have c62160 := (publicBatchWrapper86_copies1942 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62161 := (publicBatchWrapper86_copies1942 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62162 := (publicBatchWrapper86_copies1942 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1004_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1004 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1004_18
  simp only [← c62160, ← c62161, ← c62162] at e_1004_18
  have hr := e_1004_18
  linear_combination hr

theorem publicBatchWrapper86_f16346 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1004 79) = a (.wire 84 63) * a (.virt 16752) := by
  have c62163 := (publicBatchWrapper86_copies1942 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62164 := (publicBatchWrapper86_copies1942 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62165 := (publicBatchWrapper86_copies1942 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1004_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1004 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1004_19
  simp only [← c62163, ← c62164, ← c62165] at e_1004_19
  have hr := e_1004_19
  linear_combination hr

theorem publicBatchWrapper86_f16347 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1005 3) = a (.wire 84 63) * a (.virt 16753) := by
  have c62166 := (publicBatchWrapper86_copies1942 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62167 := (publicBatchWrapper86_copies1942 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62168 := (publicBatchWrapper86_copies1942 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1005_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1005 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1005_0
  simp only [← c62166, ← c62167, ← c62168] at e_1005_0
  have hr := e_1005_0
  linear_combination hr

theorem publicBatchWrapper86_f16348 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1005 7) = a (.wire 84 63) * a (.virt 16754) := by
  have c62169 := (publicBatchWrapper86_copies1942 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62170 := (publicBatchWrapper86_copies1942 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62171 := (publicBatchWrapper86_copies1942 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1005_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1005 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1005_1
  simp only [← c62169, ← c62170, ← c62171] at e_1005_1
  have hr := e_1005_1
  linear_combination hr

theorem publicBatchWrapper86_f16349 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1005 11) = a (.wire 84 63) * a (.virt 16755) := by
  have c62172 := (publicBatchWrapper86_copies1942 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62173 := (publicBatchWrapper86_copies1942 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62174 := (publicBatchWrapper86_copies1942 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1005_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1005 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1005_2
  simp only [← c62172, ← c62173, ← c62174] at e_1005_2
  have hr := e_1005_2
  linear_combination hr

theorem publicBatchWrapper86_f16350 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1005 15) = a (.wire 84 63) * a (.virt 16756) := by
  have c62175 := (publicBatchWrapper86_copies1942 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c62176 := (publicBatchWrapper86_copies1943 a h).1
  have c62177 := (publicBatchWrapper86_copies1943 a h).2.1
  have e_1005_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1005 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1005_3
  simp only [← c62175, ← c62176, ← c62177] at e_1005_3
  have hr := e_1005_3
  linear_combination hr

theorem publicBatchWrapper86_f16351 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1005 19) = a (.wire 84 63) * a (.virt 16757) := by
  have c62178 := (publicBatchWrapper86_copies1943 a h).2.2.1
  have c62179 := (publicBatchWrapper86_copies1943 a h).2.2.2.1
  have c62180 := (publicBatchWrapper86_copies1943 a h).2.2.2.2.1
  have e_1005_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1005 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1005_4
  simp only [← c62178, ← c62179, ← c62180] at e_1005_4
  have hr := e_1005_4
  linear_combination hr

theorem publicBatchWrapper86_f16352 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1005 23) = a (.wire 84 63) * a (.virt 16758) := by
  have c62181 := (publicBatchWrapper86_copies1943 a h).2.2.2.2.2.1
  have c62182 := (publicBatchWrapper86_copies1943 a h).2.2.2.2.2.2.1
  have c62183 := (publicBatchWrapper86_copies1943 a h).2.2.2.2.2.2.2.1
  have e_1005_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1005 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1005_5
  simp only [← c62181, ← c62182, ← c62183] at e_1005_5
  have hr := e_1005_5
  linear_combination hr

theorem publicBatchWrapper86_f16353 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1005 27) = a (.wire 84 63) * a (.virt 16759) := by
  have c62184 := (publicBatchWrapper86_copies1943 a h).2.2.2.2.2.2.2.2.1
  have c62185 := (publicBatchWrapper86_copies1943 a h).2.2.2.2.2.2.2.2.2.1
  have c62186 := (publicBatchWrapper86_copies1943 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1005_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1005 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1005_6
  simp only [← c62184, ← c62185, ← c62186] at e_1005_6
  have hr := e_1005_6
  linear_combination hr

theorem publicBatchWrapper86_f16354 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1005 31) = a (.wire 84 63) * a (.virt 16760) := by
  have c62187 := (publicBatchWrapper86_copies1943 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c62188 := (publicBatchWrapper86_copies1943 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62189 := (publicBatchWrapper86_copies1943 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1005_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1005 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1005_7
  simp only [← c62187, ← c62188, ← c62189] at e_1005_7
  have hr := e_1005_7
  linear_combination hr

theorem publicBatchWrapper86_f16355 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1005 35) = a (.wire 84 63) * a (.virt 16761) := by
  have c62190 := (publicBatchWrapper86_copies1943 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62191 := (publicBatchWrapper86_copies1943 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62192 := (publicBatchWrapper86_copies1943 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1005_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1005 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1005_8
  simp only [← c62190, ← c62191, ← c62192] at e_1005_8
  have hr := e_1005_8
  linear_combination hr

theorem publicBatchWrapper86_f16356 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1005 39) = a (.wire 84 63) * a (.virt 16762) := by
  have c62193 := (publicBatchWrapper86_copies1943 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62194 := (publicBatchWrapper86_copies1943 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62195 := (publicBatchWrapper86_copies1943 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1005_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1005 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1005_9
  simp only [← c62193, ← c62194, ← c62195] at e_1005_9
  have hr := e_1005_9
  linear_combination hr

theorem publicBatchWrapper86_f16357 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1005 43) = a (.wire 84 63) * a (.virt 16763) := by
  have c62196 := (publicBatchWrapper86_copies1943 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62197 := (publicBatchWrapper86_copies1943 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62198 := (publicBatchWrapper86_copies1943 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1005_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1005 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1005_10
  simp only [← c62196, ← c62197, ← c62198] at e_1005_10
  have hr := e_1005_10
  linear_combination hr

theorem publicBatchWrapper86_f16358 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1005 47) = a (.wire 84 63) * a (.virt 16764) := by
  have c62199 := (publicBatchWrapper86_copies1943 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62200 := (publicBatchWrapper86_copies1943 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62201 := (publicBatchWrapper86_copies1943 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1005_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1005 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1005_11
  simp only [← c62199, ← c62200, ← c62201] at e_1005_11
  have hr := e_1005_11
  linear_combination hr

theorem publicBatchWrapper86_f16359 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1005 51) = a (.wire 84 63) * a (.virt 16765) := by
  have c62202 := (publicBatchWrapper86_copies1943 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62203 := (publicBatchWrapper86_copies1943 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62204 := (publicBatchWrapper86_copies1943 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1005_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1005 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1005_12
  simp only [← c62202, ← c62203, ← c62204] at e_1005_12
  have hr := e_1005_12
  linear_combination hr

theorem publicBatchWrapper86_f16360 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1005 55) = a (.wire 84 63) * a (.virt 16766) := by
  have c62205 := (publicBatchWrapper86_copies1943 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62206 := (publicBatchWrapper86_copies1943 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62207 := (publicBatchWrapper86_copies1943 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1005_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1005 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1005_13
  simp only [← c62205, ← c62206, ← c62207] at e_1005_13
  have hr := e_1005_13
  linear_combination hr

theorem publicBatchWrapper86_f16361 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1005 59) = a (.wire 84 63) * a (.virt 16767) := by
  have c62208 := (publicBatchWrapper86_copies1944 a h).1
  have c62209 := (publicBatchWrapper86_copies1944 a h).2.1
  have c62210 := (publicBatchWrapper86_copies1944 a h).2.2.1
  have e_1005_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1005 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1005_14
  simp only [← c62208, ← c62209, ← c62210] at e_1005_14
  have hr := e_1005_14
  linear_combination hr

theorem publicBatchWrapper86_f16362 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1005 63) = a (.wire 84 63) * a (.virt 16768) := by
  have c62211 := (publicBatchWrapper86_copies1944 a h).2.2.2.1
  have c62212 := (publicBatchWrapper86_copies1944 a h).2.2.2.2.1
  have c62213 := (publicBatchWrapper86_copies1944 a h).2.2.2.2.2.1
  have e_1005_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1005 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1005_15
  simp only [← c62211, ← c62212, ← c62213] at e_1005_15
  have hr := e_1005_15
  linear_combination hr

theorem publicBatchWrapper86_f16363 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1005 67) = a (.wire 84 63) * a (.virt 16769) := by
  have c62214 := (publicBatchWrapper86_copies1944 a h).2.2.2.2.2.2.1
  have c62215 := (publicBatchWrapper86_copies1944 a h).2.2.2.2.2.2.2.1
  have c62216 := (publicBatchWrapper86_copies1944 a h).2.2.2.2.2.2.2.2.1
  have e_1005_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1005 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1005_16
  simp only [← c62214, ← c62215, ← c62216] at e_1005_16
  have hr := e_1005_16
  linear_combination hr

theorem publicBatchWrapper86_f16364 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1005 71) = a (.wire 87 19) * a (.virt 16810) := by
  have c62217 := (publicBatchWrapper86_copies1944 a h).2.2.2.2.2.2.2.2.2.1
  have c62218 := (publicBatchWrapper86_copies1944 a h).2.2.2.2.2.2.2.2.2.2.1
  have c62219 := (publicBatchWrapper86_copies1944 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1005_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1005 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1005_17
  simp only [← c62217, ← c62218, ← c62219] at e_1005_17
  have hr := e_1005_17
  linear_combination hr

theorem publicBatchWrapper86_f16365 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1005 75) = a (.wire 87 19) * a (.virt 16811) := by
  have c62220 := (publicBatchWrapper86_copies1944 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62221 := (publicBatchWrapper86_copies1944 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62222 := (publicBatchWrapper86_copies1944 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1005_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1005 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1005_18
  simp only [← c62220, ← c62221, ← c62222] at e_1005_18
  have hr := e_1005_18
  linear_combination hr

theorem publicBatchWrapper86_f16366 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1005 79) = a (.wire 87 19) * a (.virt 16812) := by
  have c62223 := (publicBatchWrapper86_copies1944 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62224 := (publicBatchWrapper86_copies1944 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62225 := (publicBatchWrapper86_copies1944 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1005_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1005 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1005_19
  simp only [← c62223, ← c62224, ← c62225] at e_1005_19
  have hr := e_1005_19
  linear_combination hr

theorem publicBatchWrapper86_f16367 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1006 3) = a (.wire 87 19) * a (.virt 16813) := by
  have c62226 := (publicBatchWrapper86_copies1944 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62227 := (publicBatchWrapper86_copies1944 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62228 := (publicBatchWrapper86_copies1944 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1006_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1006 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1006_0
  simp only [← c62226, ← c62227, ← c62228] at e_1006_0
  have hr := e_1006_0
  linear_combination hr

theorem publicBatchWrapper86_f16368 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1006 7) = a (.wire 87 19) * a (.virt 16814) := by
  have c62229 := (publicBatchWrapper86_copies1944 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62230 := (publicBatchWrapper86_copies1944 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62231 := (publicBatchWrapper86_copies1944 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1006_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1006 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1006_1
  simp only [← c62229, ← c62230, ← c62231] at e_1006_1
  have hr := e_1006_1
  linear_combination hr

theorem publicBatchWrapper86_f16369 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1006 11) = a (.wire 87 19) * a (.virt 16815) := by
  have c62232 := (publicBatchWrapper86_copies1944 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62233 := (publicBatchWrapper86_copies1944 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62234 := (publicBatchWrapper86_copies1944 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1006_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1006 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1006_2
  simp only [← c62232, ← c62233, ← c62234] at e_1006_2
  have hr := e_1006_2
  linear_combination hr

theorem publicBatchWrapper86_f16370 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1006 15) = a (.wire 87 19) * a (.virt 16816) := by
  have c62235 := (publicBatchWrapper86_copies1944 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62236 := (publicBatchWrapper86_copies1944 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62237 := (publicBatchWrapper86_copies1944 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1006_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1006 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1006_3
  simp only [← c62235, ← c62236, ← c62237] at e_1006_3
  have hr := e_1006_3
  linear_combination hr

theorem publicBatchWrapper86_f16371 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1006 19) = a (.wire 87 19) * a (.virt 16817) := by
  have c62238 := (publicBatchWrapper86_copies1944 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62239 := (publicBatchWrapper86_copies1944 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c62240 := (publicBatchWrapper86_copies1945 a h).1
  have e_1006_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1006 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1006_4
  simp only [← c62238, ← c62239, ← c62240] at e_1006_4
  have hr := e_1006_4
  linear_combination hr

theorem publicBatchWrapper86_f16372 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1006 23) = a (.wire 87 19) * a (.virt 16818) := by
  have c62241 := (publicBatchWrapper86_copies1945 a h).2.1
  have c62242 := (publicBatchWrapper86_copies1945 a h).2.2.1
  have c62243 := (publicBatchWrapper86_copies1945 a h).2.2.2.1
  have e_1006_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1006 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1006_5
  simp only [← c62241, ← c62242, ← c62243] at e_1006_5
  have hr := e_1006_5
  linear_combination hr

theorem publicBatchWrapper86_f16373 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1006 27) = a (.wire 87 19) * a (.virt 16819) := by
  have c62244 := (publicBatchWrapper86_copies1945 a h).2.2.2.2.1
  have c62245 := (publicBatchWrapper86_copies1945 a h).2.2.2.2.2.1
  have c62246 := (publicBatchWrapper86_copies1945 a h).2.2.2.2.2.2.1
  have e_1006_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1006 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1006_6
  simp only [← c62244, ← c62245, ← c62246] at e_1006_6
  have hr := e_1006_6
  linear_combination hr

theorem publicBatchWrapper86_f16374 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1006 31) = a (.wire 87 19) * a (.virt 16820) := by
  have c62247 := (publicBatchWrapper86_copies1945 a h).2.2.2.2.2.2.2.1
  have c62248 := (publicBatchWrapper86_copies1945 a h).2.2.2.2.2.2.2.2.1
  have c62249 := (publicBatchWrapper86_copies1945 a h).2.2.2.2.2.2.2.2.2.1
  have e_1006_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1006 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1006_7
  simp only [← c62247, ← c62248, ← c62249] at e_1006_7
  have hr := e_1006_7
  linear_combination hr

theorem publicBatchWrapper86_f16375 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1006 35) = a (.wire 87 19) * a (.virt 16821) := by
  have c62250 := (publicBatchWrapper86_copies1945 a h).2.2.2.2.2.2.2.2.2.2.1
  have c62251 := (publicBatchWrapper86_copies1945 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c62252 := (publicBatchWrapper86_copies1945 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1006_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1006 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1006_8
  simp only [← c62250, ← c62251, ← c62252] at e_1006_8
  have hr := e_1006_8
  linear_combination hr

theorem publicBatchWrapper86_f16376 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1006 39) = a (.wire 87 19) * a (.virt 16822) := by
  have c62253 := (publicBatchWrapper86_copies1945 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62254 := (publicBatchWrapper86_copies1945 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62255 := (publicBatchWrapper86_copies1945 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1006_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1006 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1006_9
  simp only [← c62253, ← c62254, ← c62255] at e_1006_9
  have hr := e_1006_9
  linear_combination hr

theorem publicBatchWrapper86_f16377 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1006 43) = a (.wire 87 19) * a (.virt 16823) := by
  have c62256 := (publicBatchWrapper86_copies1945 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62257 := (publicBatchWrapper86_copies1945 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62258 := (publicBatchWrapper86_copies1945 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1006_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1006 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1006_10
  simp only [← c62256, ← c62257, ← c62258] at e_1006_10
  have hr := e_1006_10
  linear_combination hr

theorem publicBatchWrapper86_f16378 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1006 47) = a (.wire 87 19) * a (.virt 16824) := by
  have c62259 := (publicBatchWrapper86_copies1945 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62260 := (publicBatchWrapper86_copies1945 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62261 := (publicBatchWrapper86_copies1945 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1006_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1006 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1006_11
  simp only [← c62259, ← c62260, ← c62261] at e_1006_11
  have hr := e_1006_11
  linear_combination hr

theorem publicBatchWrapper86_f16379 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1006 51) = a (.wire 87 19) * a (.virt 16825) := by
  have c62262 := (publicBatchWrapper86_copies1945 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62263 := (publicBatchWrapper86_copies1945 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62264 := (publicBatchWrapper86_copies1945 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1006_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1006 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1006_12
  simp only [← c62262, ← c62263, ← c62264] at e_1006_12
  have hr := e_1006_12
  linear_combination hr

theorem publicBatchWrapper86_f16380 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1006 55) = a (.wire 87 19) * a (.virt 16826) := by
  have c62265 := (publicBatchWrapper86_copies1945 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62266 := (publicBatchWrapper86_copies1945 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62267 := (publicBatchWrapper86_copies1945 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1006_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1006 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1006_13
  simp only [← c62265, ← c62266, ← c62267] at e_1006_13
  have hr := e_1006_13
  linear_combination hr

theorem publicBatchWrapper86_f16381 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1006 59) = a (.wire 87 19) * a (.virt 16827) := by
  have c62268 := (publicBatchWrapper86_copies1945 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62269 := (publicBatchWrapper86_copies1945 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62270 := (publicBatchWrapper86_copies1945 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1006_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1006 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1006_14
  simp only [← c62268, ← c62269, ← c62270] at e_1006_14
  have hr := e_1006_14
  linear_combination hr

theorem publicBatchWrapper86_f16382 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1006 63) = a (.wire 87 19) * a (.virt 16828) := by
  have c62271 := (publicBatchWrapper86_copies1945 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c62272 := (publicBatchWrapper86_copies1946 a h).1
  have c62273 := (publicBatchWrapper86_copies1946 a h).2.1
  have e_1006_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1006 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1006_15
  simp only [← c62271, ← c62272, ← c62273] at e_1006_15
  have hr := e_1006_15
  linear_combination hr

theorem publicBatchWrapper86_f16383 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1006 67) = a (.wire 87 19) * a (.virt 16829) := by
  have c62274 := (publicBatchWrapper86_copies1946 a h).2.2.1
  have c62275 := (publicBatchWrapper86_copies1946 a h).2.2.2.1
  have c62276 := (publicBatchWrapper86_copies1946 a h).2.2.2.2.1
  have e_1006_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1006 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1006_16
  simp only [← c62274, ← c62275, ← c62276] at e_1006_16
  have hr := e_1006_16
  linear_combination hr

theorem publicBatchWrapper86_f16384 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1006 71) = a (.wire 87 19) * a (.virt 16830) := by
  have c62277 := (publicBatchWrapper86_copies1946 a h).2.2.2.2.2.1
  have c62278 := (publicBatchWrapper86_copies1946 a h).2.2.2.2.2.2.1
  have c62279 := (publicBatchWrapper86_copies1946 a h).2.2.2.2.2.2.2.1
  have e_1006_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1006 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1006_17
  simp only [← c62277, ← c62278, ← c62279] at e_1006_17
  have hr := e_1006_17
  linear_combination hr

theorem publicBatchWrapper86_f16385 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1006 75) = a (.wire 87 19) * a (.virt 16831) := by
  have c62280 := (publicBatchWrapper86_copies1946 a h).2.2.2.2.2.2.2.2.1
  have c62281 := (publicBatchWrapper86_copies1946 a h).2.2.2.2.2.2.2.2.2.1
  have c62282 := (publicBatchWrapper86_copies1946 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1006_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1006 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1006_18
  simp only [← c62280, ← c62281, ← c62282] at e_1006_18
  have hr := e_1006_18
  linear_combination hr

theorem publicBatchWrapper86_f16386 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1006 79) = a (.wire 87 19) * a (.virt 16832) := by
  have c62283 := (publicBatchWrapper86_copies1946 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c62284 := (publicBatchWrapper86_copies1946 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62285 := (publicBatchWrapper86_copies1946 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1006_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1006 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1006_19
  simp only [← c62283, ← c62284, ← c62285] at e_1006_19
  have hr := e_1006_19
  linear_combination hr

theorem publicBatchWrapper86_f16387 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1007 3) = a (.wire 87 19) * a (.virt 16833) := by
  have c62286 := (publicBatchWrapper86_copies1946 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62287 := (publicBatchWrapper86_copies1946 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62288 := (publicBatchWrapper86_copies1946 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1007_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1007 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1007_0
  simp only [← c62286, ← c62287, ← c62288] at e_1007_0
  have hr := e_1007_0
  linear_combination hr

theorem publicBatchWrapper86_f16388 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1007 7) = a (.wire 87 19) * a (.virt 16834) := by
  have c62289 := (publicBatchWrapper86_copies1946 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62290 := (publicBatchWrapper86_copies1946 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62291 := (publicBatchWrapper86_copies1946 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1007_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1007 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1007_1
  simp only [← c62289, ← c62290, ← c62291] at e_1007_1
  have hr := e_1007_1
  linear_combination hr

theorem publicBatchWrapper86_f16389 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1007 11) = a (.wire 87 19) * a (.virt 16835) := by
  have c62292 := (publicBatchWrapper86_copies1946 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62293 := (publicBatchWrapper86_copies1946 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62294 := (publicBatchWrapper86_copies1946 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1007_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1007 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1007_2
  simp only [← c62292, ← c62293, ← c62294] at e_1007_2
  have hr := e_1007_2
  linear_combination hr

theorem publicBatchWrapper86_f16390 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1007 15) = a (.wire 87 19) * a (.virt 16836) := by
  have c62295 := (publicBatchWrapper86_copies1946 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62296 := (publicBatchWrapper86_copies1946 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62297 := (publicBatchWrapper86_copies1946 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1007_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1007 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1007_3
  simp only [← c62295, ← c62296, ← c62297] at e_1007_3
  have hr := e_1007_3
  linear_combination hr

theorem publicBatchWrapper86_f16391 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1007 19) = a (.wire 87 19) * a (.virt 16837) := by
  have c62298 := (publicBatchWrapper86_copies1946 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62299 := (publicBatchWrapper86_copies1946 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62300 := (publicBatchWrapper86_copies1946 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1007_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1007 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1007_4
  simp only [← c62298, ← c62299, ← c62300] at e_1007_4
  have hr := e_1007_4
  linear_combination hr

theorem publicBatchWrapper86_f16392 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1007 23) = a (.wire 87 19) * a (.virt 16838) := by
  have c62301 := (publicBatchWrapper86_copies1946 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62302 := (publicBatchWrapper86_copies1946 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62303 := (publicBatchWrapper86_copies1946 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1007_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1007 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1007_5
  simp only [← c62301, ← c62302, ← c62303] at e_1007_5
  have hr := e_1007_5
  linear_combination hr

theorem publicBatchWrapper86_f16393 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1007 27) = a (.wire 87 19) * a (.virt 16839) := by
  have c62304 := (publicBatchWrapper86_copies1947 a h).1
  have c62305 := (publicBatchWrapper86_copies1947 a h).2.1
  have c62306 := (publicBatchWrapper86_copies1947 a h).2.2.1
  have e_1007_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1007 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1007_6
  simp only [← c62304, ← c62305, ← c62306] at e_1007_6
  have hr := e_1007_6
  linear_combination hr

theorem publicBatchWrapper86_f16394 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1007 31) = a (.wire 87 19) * a (.virt 16840) := by
  have c62307 := (publicBatchWrapper86_copies1947 a h).2.2.2.1
  have c62308 := (publicBatchWrapper86_copies1947 a h).2.2.2.2.1
  have c62309 := (publicBatchWrapper86_copies1947 a h).2.2.2.2.2.1
  have e_1007_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1007 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1007_7
  simp only [← c62307, ← c62308, ← c62309] at e_1007_7
  have hr := e_1007_7
  linear_combination hr

theorem publicBatchWrapper86_f16395 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1007 35) = a (.wire 87 19) * a (.virt 16841) := by
  have c62310 := (publicBatchWrapper86_copies1947 a h).2.2.2.2.2.2.1
  have c62311 := (publicBatchWrapper86_copies1947 a h).2.2.2.2.2.2.2.1
  have c62312 := (publicBatchWrapper86_copies1947 a h).2.2.2.2.2.2.2.2.1
  have e_1007_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1007 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1007_8
  simp only [← c62310, ← c62311, ← c62312] at e_1007_8
  have hr := e_1007_8
  linear_combination hr

theorem publicBatchWrapper86_f16396 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1007 39) = a (.wire 87 19) * a (.virt 16842) := by
  have c62313 := (publicBatchWrapper86_copies1947 a h).2.2.2.2.2.2.2.2.2.1
  have c62314 := (publicBatchWrapper86_copies1947 a h).2.2.2.2.2.2.2.2.2.2.1
  have c62315 := (publicBatchWrapper86_copies1947 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1007_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1007 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1007_9
  simp only [← c62313, ← c62314, ← c62315] at e_1007_9
  have hr := e_1007_9
  linear_combination hr

theorem publicBatchWrapper86_f16397 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1007 43) = a (.wire 87 19) * a (.virt 16843) := by
  have c62316 := (publicBatchWrapper86_copies1947 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62317 := (publicBatchWrapper86_copies1947 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62318 := (publicBatchWrapper86_copies1947 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1007_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1007 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1007_10
  simp only [← c62316, ← c62317, ← c62318] at e_1007_10
  have hr := e_1007_10
  linear_combination hr

theorem publicBatchWrapper86_f16398 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1007 47) = a (.wire 87 19) * a (.virt 16844) := by
  have c62319 := (publicBatchWrapper86_copies1947 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62320 := (publicBatchWrapper86_copies1947 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62321 := (publicBatchWrapper86_copies1947 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1007_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1007 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1007_11
  simp only [← c62319, ← c62320, ← c62321] at e_1007_11
  have hr := e_1007_11
  linear_combination hr

theorem publicBatchWrapper86_f16399 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1007 51) = a (.wire 87 19) * a (.virt 16845) := by
  have c62322 := (publicBatchWrapper86_copies1947 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62323 := (publicBatchWrapper86_copies1947 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62324 := (publicBatchWrapper86_copies1947 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1007_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1007 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1007_12
  simp only [← c62322, ← c62323, ← c62324] at e_1007_12
  have hr := e_1007_12
  linear_combination hr

theorem publicBatchWrapper86_f16400 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1007 55) = a (.wire 87 19) * a (.virt 16846) := by
  have c62325 := (publicBatchWrapper86_copies1947 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62326 := (publicBatchWrapper86_copies1947 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62327 := (publicBatchWrapper86_copies1947 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1007_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1007 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1007_13
  simp only [← c62325, ← c62326, ← c62327] at e_1007_13
  have hr := e_1007_13
  linear_combination hr

theorem publicBatchWrapper86_f16401 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1007 59) = a (.wire 87 19) * a (.virt 16847) := by
  have c62328 := (publicBatchWrapper86_copies1947 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62329 := (publicBatchWrapper86_copies1947 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62330 := (publicBatchWrapper86_copies1947 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1007_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1007 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1007_14
  simp only [← c62328, ← c62329, ← c62330] at e_1007_14
  have hr := e_1007_14
  linear_combination hr

theorem publicBatchWrapper86_f16402 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1007 63) = a (.wire 87 19) * a (.virt 16848) := by
  have c62331 := (publicBatchWrapper86_copies1947 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62332 := (publicBatchWrapper86_copies1947 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62333 := (publicBatchWrapper86_copies1947 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1007_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1007 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1007_15
  simp only [← c62331, ← c62332, ← c62333] at e_1007_15
  have hr := e_1007_15
  linear_combination hr

theorem publicBatchWrapper86_f16403 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1007 67) = a (.wire 87 19) * a (.virt 16849) := by
  have c62334 := (publicBatchWrapper86_copies1947 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62335 := (publicBatchWrapper86_copies1947 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c62336 := (publicBatchWrapper86_copies1948 a h).1
  have e_1007_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1007 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1007_16
  simp only [← c62334, ← c62335, ← c62336] at e_1007_16
  have hr := e_1007_16
  linear_combination hr

theorem publicBatchWrapper86_f16404 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1007 71) = a (.wire 87 19) * a (.virt 16850) := by
  have c62337 := (publicBatchWrapper86_copies1948 a h).2.1
  have c62338 := (publicBatchWrapper86_copies1948 a h).2.2.1
  have c62339 := (publicBatchWrapper86_copies1948 a h).2.2.2.1
  have e_1007_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1007 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1007_17
  simp only [← c62337, ← c62338, ← c62339] at e_1007_17
  have hr := e_1007_17
  linear_combination hr

theorem publicBatchWrapper86_f16405 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1007 75) = a (.wire 87 19) * a (.virt 16851) := by
  have c62340 := (publicBatchWrapper86_copies1948 a h).2.2.2.2.1
  have c62341 := (publicBatchWrapper86_copies1948 a h).2.2.2.2.2.1
  have c62342 := (publicBatchWrapper86_copies1948 a h).2.2.2.2.2.2.1
  have e_1007_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1007 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1007_18
  simp only [← c62340, ← c62341, ← c62342] at e_1007_18
  have hr := e_1007_18
  linear_combination hr

theorem publicBatchWrapper86_f16406 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1007 79) = a (.wire 87 19) * a (.virt 16852) := by
  have c62343 := (publicBatchWrapper86_copies1948 a h).2.2.2.2.2.2.2.1
  have c62344 := (publicBatchWrapper86_copies1948 a h).2.2.2.2.2.2.2.2.1
  have c62345 := (publicBatchWrapper86_copies1948 a h).2.2.2.2.2.2.2.2.2.1
  have e_1007_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1007 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1007_19
  simp only [← c62343, ← c62344, ← c62345] at e_1007_19
  have hr := e_1007_19
  linear_combination hr

theorem publicBatchWrapper86_f16407 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1008 3) = a (.wire 87 19) * a (.virt 16853) := by
  have c62346 := (publicBatchWrapper86_copies1948 a h).2.2.2.2.2.2.2.2.2.2.1
  have c62347 := (publicBatchWrapper86_copies1948 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c62348 := (publicBatchWrapper86_copies1948 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1008_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1008 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1008_0
  simp only [← c62346, ← c62347, ← c62348] at e_1008_0
  have hr := e_1008_0
  linear_combination hr

theorem publicBatchWrapper86_f16408 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1008 7) = a (.wire 87 19) * a (.virt 16854) := by
  have c62349 := (publicBatchWrapper86_copies1948 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62350 := (publicBatchWrapper86_copies1948 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62351 := (publicBatchWrapper86_copies1948 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1008_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1008 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1008_1
  simp only [← c62349, ← c62350, ← c62351] at e_1008_1
  have hr := e_1008_1
  linear_combination hr

theorem publicBatchWrapper86_f16409 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1008 11) = a (.wire 87 19) * a (.virt 16855) := by
  have c62352 := (publicBatchWrapper86_copies1948 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62353 := (publicBatchWrapper86_copies1948 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62354 := (publicBatchWrapper86_copies1948 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1008_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1008 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1008_2
  simp only [← c62352, ← c62353, ← c62354] at e_1008_2
  have hr := e_1008_2
  linear_combination hr

theorem publicBatchWrapper86_f16410 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1008 15) = a (.wire 87 19) * a (.virt 16856) := by
  have c62355 := (publicBatchWrapper86_copies1948 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62356 := (publicBatchWrapper86_copies1948 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62357 := (publicBatchWrapper86_copies1948 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1008_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1008 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1008_3
  simp only [← c62355, ← c62356, ← c62357] at e_1008_3
  have hr := e_1008_3
  linear_combination hr

theorem publicBatchWrapper86_f16411 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1008 19) = a (.wire 87 19) * a (.virt 16857) := by
  have c62358 := (publicBatchWrapper86_copies1948 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62359 := (publicBatchWrapper86_copies1948 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62360 := (publicBatchWrapper86_copies1948 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1008_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1008 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1008_4
  simp only [← c62358, ← c62359, ← c62360] at e_1008_4
  have hr := e_1008_4
  linear_combination hr

theorem publicBatchWrapper86_f16412 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1008 23) = a (.wire 87 19) * a (.virt 16858) := by
  have c62361 := (publicBatchWrapper86_copies1948 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62362 := (publicBatchWrapper86_copies1948 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62363 := (publicBatchWrapper86_copies1948 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1008_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1008 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1008_5
  simp only [← c62361, ← c62362, ← c62363] at e_1008_5
  have hr := e_1008_5
  linear_combination hr

theorem publicBatchWrapper86_f16413 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1008 27) = a (.wire 87 19) * a (.virt 16859) := by
  have c62364 := (publicBatchWrapper86_copies1948 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62365 := (publicBatchWrapper86_copies1948 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62366 := (publicBatchWrapper86_copies1948 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1008_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1008 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1008_6
  simp only [← c62364, ← c62365, ← c62366] at e_1008_6
  have hr := e_1008_6
  linear_combination hr

theorem publicBatchWrapper86_f16414 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1008 31) = a (.wire 87 19) * a (.virt 16860) := by
  have c62367 := (publicBatchWrapper86_copies1948 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c62368 := (publicBatchWrapper86_copies1949 a h).1
  have c62369 := (publicBatchWrapper86_copies1949 a h).2.1
  have e_1008_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1008 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1008_7
  simp only [← c62367, ← c62368, ← c62369] at e_1008_7
  have hr := e_1008_7
  linear_combination hr

theorem publicBatchWrapper86_f16415 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1008 35) = a (.wire 87 19) * a (.virt 16861) := by
  have c62370 := (publicBatchWrapper86_copies1949 a h).2.2.1
  have c62371 := (publicBatchWrapper86_copies1949 a h).2.2.2.1
  have c62372 := (publicBatchWrapper86_copies1949 a h).2.2.2.2.1
  have e_1008_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1008 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1008_8
  simp only [← c62370, ← c62371, ← c62372] at e_1008_8
  have hr := e_1008_8
  linear_combination hr

theorem publicBatchWrapper86_f16416 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1008 39) = a (.wire 87 19) * a (.virt 16862) := by
  have c62373 := (publicBatchWrapper86_copies1949 a h).2.2.2.2.2.1
  have c62374 := (publicBatchWrapper86_copies1949 a h).2.2.2.2.2.2.1
  have c62375 := (publicBatchWrapper86_copies1949 a h).2.2.2.2.2.2.2.1
  have e_1008_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1008 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1008_9
  simp only [← c62373, ← c62374, ← c62375] at e_1008_9
  have hr := e_1008_9
  linear_combination hr

theorem publicBatchWrapper86_f16417 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1008 43) = a (.wire 87 19) * a (.virt 16863) := by
  have c62376 := (publicBatchWrapper86_copies1949 a h).2.2.2.2.2.2.2.2.1
  have c62377 := (publicBatchWrapper86_copies1949 a h).2.2.2.2.2.2.2.2.2.1
  have c62378 := (publicBatchWrapper86_copies1949 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1008_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1008 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1008_10
  simp only [← c62376, ← c62377, ← c62378] at e_1008_10
  have hr := e_1008_10
  linear_combination hr

theorem publicBatchWrapper86_f16418 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1008 47) = a (.wire 87 19) * a (.virt 16864) := by
  have c62379 := (publicBatchWrapper86_copies1949 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c62380 := (publicBatchWrapper86_copies1949 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62381 := (publicBatchWrapper86_copies1949 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1008_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1008 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1008_11
  simp only [← c62379, ← c62380, ← c62381] at e_1008_11
  have hr := e_1008_11
  linear_combination hr

theorem publicBatchWrapper86_f16419 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1008 51) = a (.wire 87 19) * a (.virt 16865) := by
  have c62382 := (publicBatchWrapper86_copies1949 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62383 := (publicBatchWrapper86_copies1949 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62384 := (publicBatchWrapper86_copies1949 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1008_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1008 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1008_12
  simp only [← c62382, ← c62383, ← c62384] at e_1008_12
  have hr := e_1008_12
  linear_combination hr

theorem publicBatchWrapper86_f16420 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1008 55) = a (.wire 87 19) * a (.virt 16866) := by
  have c62385 := (publicBatchWrapper86_copies1949 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62386 := (publicBatchWrapper86_copies1949 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62387 := (publicBatchWrapper86_copies1949 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1008_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1008 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1008_13
  simp only [← c62385, ← c62386, ← c62387] at e_1008_13
  have hr := e_1008_13
  linear_combination hr

theorem publicBatchWrapper86_f16421 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1008 59) = a (.wire 87 19) * a (.virt 16867) := by
  have c62388 := (publicBatchWrapper86_copies1949 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62389 := (publicBatchWrapper86_copies1949 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62390 := (publicBatchWrapper86_copies1949 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1008_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1008 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1008_14
  simp only [← c62388, ← c62389, ← c62390] at e_1008_14
  have hr := e_1008_14
  linear_combination hr

theorem publicBatchWrapper86_f16422 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1008 63) = a (.wire 87 19) * a (.virt 16868) := by
  have c62391 := (publicBatchWrapper86_copies1949 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62392 := (publicBatchWrapper86_copies1949 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62393 := (publicBatchWrapper86_copies1949 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1008_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1008 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1008_15
  simp only [← c62391, ← c62392, ← c62393] at e_1008_15
  have hr := e_1008_15
  linear_combination hr

theorem publicBatchWrapper86_f16423 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1008 67) = a (.wire 87 19) * a (.virt 16869) := by
  have c62394 := (publicBatchWrapper86_copies1949 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62395 := (publicBatchWrapper86_copies1949 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62396 := (publicBatchWrapper86_copies1949 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1008_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1008 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1008_16
  simp only [← c62394, ← c62395, ← c62396] at e_1008_16
  have hr := e_1008_16
  linear_combination hr

theorem publicBatchWrapper86_f16424 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1008 71) = a (.wire 87 19) * a (.virt 16870) := by
  have c62397 := (publicBatchWrapper86_copies1949 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62398 := (publicBatchWrapper86_copies1949 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62399 := (publicBatchWrapper86_copies1949 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1008_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1008 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1008_17
  simp only [← c62397, ← c62398, ← c62399] at e_1008_17
  have hr := e_1008_17
  linear_combination hr

theorem publicBatchWrapper86_f16425 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1008 75) = a (.wire 87 19) * a (.virt 16871) := by
  have c62400 := (publicBatchWrapper86_copies1950 a h).1
  have c62401 := (publicBatchWrapper86_copies1950 a h).2.1
  have c62402 := (publicBatchWrapper86_copies1950 a h).2.2.1
  have e_1008_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1008 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1008_18
  simp only [← c62400, ← c62401, ← c62402] at e_1008_18
  have hr := e_1008_18
  linear_combination hr

theorem publicBatchWrapper86_f16426 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1008 79) = a (.wire 87 19) * a (.virt 16872) := by
  have c62403 := (publicBatchWrapper86_copies1950 a h).2.2.2.1
  have c62404 := (publicBatchWrapper86_copies1950 a h).2.2.2.2.1
  have c62405 := (publicBatchWrapper86_copies1950 a h).2.2.2.2.2.1
  have e_1008_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1008 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1008_19
  simp only [← c62403, ← c62404, ← c62405] at e_1008_19
  have hr := e_1008_19
  linear_combination hr

theorem publicBatchWrapper86_f16427 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1009 3) = a (.wire 87 19) * a (.virt 16873) := by
  have c62406 := (publicBatchWrapper86_copies1950 a h).2.2.2.2.2.2.1
  have c62407 := (publicBatchWrapper86_copies1950 a h).2.2.2.2.2.2.2.1
  have c62408 := (publicBatchWrapper86_copies1950 a h).2.2.2.2.2.2.2.2.1
  have e_1009_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1009 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1009_0
  simp only [← c62406, ← c62407, ← c62408] at e_1009_0
  have hr := e_1009_0
  linear_combination hr

theorem publicBatchWrapper86_f16428 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1009 7) = a (.wire 87 19) * a (.virt 16874) := by
  have c62409 := (publicBatchWrapper86_copies1950 a h).2.2.2.2.2.2.2.2.2.1
  have c62410 := (publicBatchWrapper86_copies1950 a h).2.2.2.2.2.2.2.2.2.2.1
  have c62411 := (publicBatchWrapper86_copies1950 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1009_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1009 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1009_1
  simp only [← c62409, ← c62410, ← c62411] at e_1009_1
  have hr := e_1009_1
  linear_combination hr

theorem publicBatchWrapper86_f16429 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1009 11) = a (.wire 87 19) * a (.virt 16875) := by
  have c62412 := (publicBatchWrapper86_copies1950 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62413 := (publicBatchWrapper86_copies1950 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62414 := (publicBatchWrapper86_copies1950 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1009_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1009 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1009_2
  simp only [← c62412, ← c62413, ← c62414] at e_1009_2
  have hr := e_1009_2
  linear_combination hr

theorem publicBatchWrapper86_f16430 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1009 15) = a (.wire 87 19) * a (.virt 16876) := by
  have c62415 := (publicBatchWrapper86_copies1950 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62416 := (publicBatchWrapper86_copies1950 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62417 := (publicBatchWrapper86_copies1950 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1009_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1009 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1009_3
  simp only [← c62415, ← c62416, ← c62417] at e_1009_3
  have hr := e_1009_3
  linear_combination hr

theorem publicBatchWrapper86_f16431 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1009 19) = a (.wire 87 19) * a (.virt 16877) := by
  have c62418 := (publicBatchWrapper86_copies1950 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62419 := (publicBatchWrapper86_copies1950 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62420 := (publicBatchWrapper86_copies1950 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1009_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1009 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1009_4
  simp only [← c62418, ← c62419, ← c62420] at e_1009_4
  have hr := e_1009_4
  linear_combination hr

theorem publicBatchWrapper86_f16432 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1009 23) = a (.wire 87 19) * a (.virt 16878) := by
  have c62421 := (publicBatchWrapper86_copies1950 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62422 := (publicBatchWrapper86_copies1950 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62423 := (publicBatchWrapper86_copies1950 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1009_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1009 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1009_5
  simp only [← c62421, ← c62422, ← c62423] at e_1009_5
  have hr := e_1009_5
  linear_combination hr

theorem publicBatchWrapper86_f16433 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1009 27) = a (.wire 87 19) * a (.virt 16879) := by
  have c62424 := (publicBatchWrapper86_copies1950 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62425 := (publicBatchWrapper86_copies1950 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62426 := (publicBatchWrapper86_copies1950 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1009_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1009 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1009_6
  simp only [← c62424, ← c62425, ← c62426] at e_1009_6
  have hr := e_1009_6
  linear_combination hr

theorem publicBatchWrapper86_f16434 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1009 31) = a (.wire 87 19) * a (.virt 16880) := by
  have c62427 := (publicBatchWrapper86_copies1950 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62428 := (publicBatchWrapper86_copies1950 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62429 := (publicBatchWrapper86_copies1950 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1009_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1009 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1009_7
  simp only [← c62427, ← c62428, ← c62429] at e_1009_7
  have hr := e_1009_7
  linear_combination hr

theorem publicBatchWrapper86_f16435 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1009 35) = a (.wire 87 19) * a (.virt 16881) := by
  have c62430 := (publicBatchWrapper86_copies1950 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62431 := (publicBatchWrapper86_copies1950 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c62432 := (publicBatchWrapper86_copies1951 a h).1
  have e_1009_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1009 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1009_8
  simp only [← c62430, ← c62431, ← c62432] at e_1009_8
  have hr := e_1009_8
  linear_combination hr

theorem publicBatchWrapper86_f16436 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1009 39) = a (.wire 87 19) * a (.virt 16882) := by
  have c62433 := (publicBatchWrapper86_copies1951 a h).2.1
  have c62434 := (publicBatchWrapper86_copies1951 a h).2.2.1
  have c62435 := (publicBatchWrapper86_copies1951 a h).2.2.2.1
  have e_1009_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1009 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1009_9
  simp only [← c62433, ← c62434, ← c62435] at e_1009_9
  have hr := e_1009_9
  linear_combination hr

theorem publicBatchWrapper86_f16437 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1009 43) = a (.wire 87 19) * a (.virt 16883) := by
  have c62436 := (publicBatchWrapper86_copies1951 a h).2.2.2.2.1
  have c62437 := (publicBatchWrapper86_copies1951 a h).2.2.2.2.2.1
  have c62438 := (publicBatchWrapper86_copies1951 a h).2.2.2.2.2.2.1
  have e_1009_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1009 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1009_10
  simp only [← c62436, ← c62437, ← c62438] at e_1009_10
  have hr := e_1009_10
  linear_combination hr

theorem publicBatchWrapper86_f16438 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1009 47) = a (.wire 87 19) * a (.virt 16884) := by
  have c62439 := (publicBatchWrapper86_copies1951 a h).2.2.2.2.2.2.2.1
  have c62440 := (publicBatchWrapper86_copies1951 a h).2.2.2.2.2.2.2.2.1
  have c62441 := (publicBatchWrapper86_copies1951 a h).2.2.2.2.2.2.2.2.2.1
  have e_1009_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1009 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1009_11
  simp only [← c62439, ← c62440, ← c62441] at e_1009_11
  have hr := e_1009_11
  linear_combination hr

theorem publicBatchWrapper86_f16439 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1009 51) = a (.wire 87 19) * a (.virt 16885) := by
  have c62442 := (publicBatchWrapper86_copies1951 a h).2.2.2.2.2.2.2.2.2.2.1
  have c62443 := (publicBatchWrapper86_copies1951 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c62444 := (publicBatchWrapper86_copies1951 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1009_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1009 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1009_12
  simp only [← c62442, ← c62443, ← c62444] at e_1009_12
  have hr := e_1009_12
  linear_combination hr

theorem publicBatchWrapper86_f16440 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1009 55) = a (.wire 87 19) * a (.virt 16886) := by
  have c62445 := (publicBatchWrapper86_copies1951 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62446 := (publicBatchWrapper86_copies1951 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62447 := (publicBatchWrapper86_copies1951 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1009_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1009 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1009_13
  simp only [← c62445, ← c62446, ← c62447] at e_1009_13
  have hr := e_1009_13
  linear_combination hr

theorem publicBatchWrapper86_f16441 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1009 59) = a (.wire 87 19) * a (.virt 16887) := by
  have c62448 := (publicBatchWrapper86_copies1951 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62449 := (publicBatchWrapper86_copies1951 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62450 := (publicBatchWrapper86_copies1951 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1009_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1009 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1009_14
  simp only [← c62448, ← c62449, ← c62450] at e_1009_14
  have hr := e_1009_14
  linear_combination hr

theorem publicBatchWrapper86_f16442 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1009 63) = a (.wire 87 19) * a (.virt 16888) := by
  have c62451 := (publicBatchWrapper86_copies1951 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62452 := (publicBatchWrapper86_copies1951 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62453 := (publicBatchWrapper86_copies1951 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1009_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1009 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1009_15
  simp only [← c62451, ← c62452, ← c62453] at e_1009_15
  have hr := e_1009_15
  linear_combination hr

theorem publicBatchWrapper86_f16443 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1009 67) = a (.wire 87 19) * a (.virt 16889) := by
  have c62454 := (publicBatchWrapper86_copies1951 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62455 := (publicBatchWrapper86_copies1951 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62456 := (publicBatchWrapper86_copies1951 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1009_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1009 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1009_16
  simp only [← c62454, ← c62455, ← c62456] at e_1009_16
  have hr := e_1009_16
  linear_combination hr

theorem publicBatchWrapper86_f16444 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1009 71) = a (.wire 87 19) * a (.virt 16890) := by
  have c62457 := (publicBatchWrapper86_copies1951 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62458 := (publicBatchWrapper86_copies1951 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62459 := (publicBatchWrapper86_copies1951 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1009_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1009 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1009_17
  simp only [← c62457, ← c62458, ← c62459] at e_1009_17
  have hr := e_1009_17
  linear_combination hr

theorem publicBatchWrapper86_f16445 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1009 75) = a (.wire 87 19) * a (.virt 16891) := by
  have c62460 := (publicBatchWrapper86_copies1951 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62461 := (publicBatchWrapper86_copies1951 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62462 := (publicBatchWrapper86_copies1951 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1009_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1009 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1009_18
  simp only [← c62460, ← c62461, ← c62462] at e_1009_18
  have hr := e_1009_18
  linear_combination hr

theorem publicBatchWrapper86_f16446 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1009 79) = a (.wire 87 19) * a (.virt 16892) := by
  have c62463 := (publicBatchWrapper86_copies1951 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c62464 := (publicBatchWrapper86_copies1952 a h).1
  have c62465 := (publicBatchWrapper86_copies1952 a h).2.1
  have e_1009_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1009 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1009_19
  simp only [← c62463, ← c62464, ← c62465] at e_1009_19
  have hr := e_1009_19
  linear_combination hr

theorem publicBatchWrapper86_f16447 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1010 3) = a (.wire 87 19) * a (.virt 16893) := by
  have c62466 := (publicBatchWrapper86_copies1952 a h).2.2.1
  have c62467 := (publicBatchWrapper86_copies1952 a h).2.2.2.1
  have c62468 := (publicBatchWrapper86_copies1952 a h).2.2.2.2.1
  have e_1010_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1010 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1010_0
  simp only [← c62466, ← c62467, ← c62468] at e_1010_0
  have hr := e_1010_0
  linear_combination hr

theorem publicBatchWrapper86_f16448 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1010 7) = a (.wire 87 19) * a (.virt 16894) := by
  have c62469 := (publicBatchWrapper86_copies1952 a h).2.2.2.2.2.1
  have c62470 := (publicBatchWrapper86_copies1952 a h).2.2.2.2.2.2.1
  have c62471 := (publicBatchWrapper86_copies1952 a h).2.2.2.2.2.2.2.1
  have e_1010_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1010 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1010_1
  simp only [← c62469, ← c62470, ← c62471] at e_1010_1
  have hr := e_1010_1
  linear_combination hr

theorem publicBatchWrapper86_f16449 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1010 11) = a (.wire 87 19) * a (.virt 16895) := by
  have c62472 := (publicBatchWrapper86_copies1952 a h).2.2.2.2.2.2.2.2.1
  have c62473 := (publicBatchWrapper86_copies1952 a h).2.2.2.2.2.2.2.2.2.1
  have c62474 := (publicBatchWrapper86_copies1952 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1010_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1010 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1010_2
  simp only [← c62472, ← c62473, ← c62474] at e_1010_2
  have hr := e_1010_2
  linear_combination hr

theorem publicBatchWrapper86_f16450 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1010 15) = a (.wire 87 19) * a (.virt 16896) := by
  have c62475 := (publicBatchWrapper86_copies1952 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c62476 := (publicBatchWrapper86_copies1952 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62477 := (publicBatchWrapper86_copies1952 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1010_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1010 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1010_3
  simp only [← c62475, ← c62476, ← c62477] at e_1010_3
  have hr := e_1010_3
  linear_combination hr

theorem publicBatchWrapper86_f16451 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1010 19) = a (.wire 87 19) * a (.virt 16897) := by
  have c62478 := (publicBatchWrapper86_copies1952 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62479 := (publicBatchWrapper86_copies1952 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62480 := (publicBatchWrapper86_copies1952 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1010_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1010 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1010_4
  simp only [← c62478, ← c62479, ← c62480] at e_1010_4
  have hr := e_1010_4
  linear_combination hr

theorem publicBatchWrapper86_f16452 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1010 23) = a (.wire 87 19) * a (.virt 16898) := by
  have c62481 := (publicBatchWrapper86_copies1952 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62482 := (publicBatchWrapper86_copies1952 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62483 := (publicBatchWrapper86_copies1952 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1010_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1010 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1010_5
  simp only [← c62481, ← c62482, ← c62483] at e_1010_5
  have hr := e_1010_5
  linear_combination hr

theorem publicBatchWrapper86_f16453 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1010 27) = a (.wire 87 19) * a (.virt 16899) := by
  have c62484 := (publicBatchWrapper86_copies1952 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62485 := (publicBatchWrapper86_copies1952 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62486 := (publicBatchWrapper86_copies1952 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1010_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1010 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1010_6
  simp only [← c62484, ← c62485, ← c62486] at e_1010_6
  have hr := e_1010_6
  linear_combination hr

theorem publicBatchWrapper86_f16454 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1010 31) = a (.wire 87 19) * a (.virt 16900) := by
  have c62487 := (publicBatchWrapper86_copies1952 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62488 := (publicBatchWrapper86_copies1952 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62489 := (publicBatchWrapper86_copies1952 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1010_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1010 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1010_7
  simp only [← c62487, ← c62488, ← c62489] at e_1010_7
  have hr := e_1010_7
  linear_combination hr

theorem publicBatchWrapper86_f16455 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1010 35) = a (.wire 87 19) * a (.virt 16901) := by
  have c62490 := (publicBatchWrapper86_copies1952 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62491 := (publicBatchWrapper86_copies1952 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62492 := (publicBatchWrapper86_copies1952 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1010_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1010 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1010_8
  simp only [← c62490, ← c62491, ← c62492] at e_1010_8
  have hr := e_1010_8
  linear_combination hr

theorem publicBatchWrapper86_f16456 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1010 39) = a (.wire 87 19) * a (.virt 16902) := by
  have c62493 := (publicBatchWrapper86_copies1952 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62494 := (publicBatchWrapper86_copies1952 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62495 := (publicBatchWrapper86_copies1952 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1010_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1010 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1010_9
  simp only [← c62493, ← c62494, ← c62495] at e_1010_9
  have hr := e_1010_9
  linear_combination hr

theorem publicBatchWrapper86_f16457 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1010 43) = a (.wire 87 19) * a (.virt 16903) := by
  have c62496 := (publicBatchWrapper86_copies1953 a h).1
  have c62497 := (publicBatchWrapper86_copies1953 a h).2.1
  have c62498 := (publicBatchWrapper86_copies1953 a h).2.2.1
  have e_1010_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1010 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1010_10
  simp only [← c62496, ← c62497, ← c62498] at e_1010_10
  have hr := e_1010_10
  linear_combination hr

theorem publicBatchWrapper86_f16458 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1010 47) = a (.wire 87 19) * a (.virt 16904) := by
  have c62499 := (publicBatchWrapper86_copies1953 a h).2.2.2.1
  have c62500 := (publicBatchWrapper86_copies1953 a h).2.2.2.2.1
  have c62501 := (publicBatchWrapper86_copies1953 a h).2.2.2.2.2.1
  have e_1010_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1010 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1010_11
  simp only [← c62499, ← c62500, ← c62501] at e_1010_11
  have hr := e_1010_11
  linear_combination hr

theorem publicBatchWrapper86_f16459 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1010 51) = a (.wire 87 19) * a (.virt 16905) := by
  have c62502 := (publicBatchWrapper86_copies1953 a h).2.2.2.2.2.2.1
  have c62503 := (publicBatchWrapper86_copies1953 a h).2.2.2.2.2.2.2.1
  have c62504 := (publicBatchWrapper86_copies1953 a h).2.2.2.2.2.2.2.2.1
  have e_1010_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1010 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1010_12
  simp only [← c62502, ← c62503, ← c62504] at e_1010_12
  have hr := e_1010_12
  linear_combination hr

theorem publicBatchWrapper86_f16460 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1010 55) = a (.wire 87 19) * a (.virt 16906) := by
  have c62505 := (publicBatchWrapper86_copies1953 a h).2.2.2.2.2.2.2.2.2.1
  have c62506 := (publicBatchWrapper86_copies1953 a h).2.2.2.2.2.2.2.2.2.2.1
  have c62507 := (publicBatchWrapper86_copies1953 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1010_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1010 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1010_13
  simp only [← c62505, ← c62506, ← c62507] at e_1010_13
  have hr := e_1010_13
  linear_combination hr

theorem publicBatchWrapper86_f16461 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1010 59) = a (.wire 87 19) * a (.virt 16907) := by
  have c62508 := (publicBatchWrapper86_copies1953 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62509 := (publicBatchWrapper86_copies1953 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62510 := (publicBatchWrapper86_copies1953 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1010_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1010 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1010_14
  simp only [← c62508, ← c62509, ← c62510] at e_1010_14
  have hr := e_1010_14
  linear_combination hr

theorem publicBatchWrapper86_f16462 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1010 63) = a (.wire 87 19) * a (.virt 16908) := by
  have c62511 := (publicBatchWrapper86_copies1953 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62512 := (publicBatchWrapper86_copies1953 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62513 := (publicBatchWrapper86_copies1953 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1010_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1010 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1010_15
  simp only [← c62511, ← c62512, ← c62513] at e_1010_15
  have hr := e_1010_15
  linear_combination hr

theorem publicBatchWrapper86_f16463 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1010 67) = a (.wire 87 19) * a (.virt 16909) := by
  have c62514 := (publicBatchWrapper86_copies1953 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62515 := (publicBatchWrapper86_copies1953 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62516 := (publicBatchWrapper86_copies1953 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1010_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1010 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1010_16
  simp only [← c62514, ← c62515, ← c62516] at e_1010_16
  have hr := e_1010_16
  linear_combination hr

theorem publicBatchWrapper86_f16464 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1010 71) = a (.wire 87 19) * a (.virt 16910) := by
  have c62517 := (publicBatchWrapper86_copies1953 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62518 := (publicBatchWrapper86_copies1953 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62519 := (publicBatchWrapper86_copies1953 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1010_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1010 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1010_17
  simp only [← c62517, ← c62518, ← c62519] at e_1010_17
  have hr := e_1010_17
  linear_combination hr

theorem publicBatchWrapper86_f16465 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1010 75) = a (.wire 87 19) * a (.virt 16911) := by
  have c62520 := (publicBatchWrapper86_copies1953 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62521 := (publicBatchWrapper86_copies1953 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62522 := (publicBatchWrapper86_copies1953 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1010_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1010 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1010_18
  simp only [← c62520, ← c62521, ← c62522] at e_1010_18
  have hr := e_1010_18
  linear_combination hr

theorem publicBatchWrapper86_f16466 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1010 79) = a (.wire 87 19) * a (.virt 16912) := by
  have c62523 := (publicBatchWrapper86_copies1953 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62524 := (publicBatchWrapper86_copies1953 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62525 := (publicBatchWrapper86_copies1953 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1010_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1010 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1010_19
  simp only [← c62523, ← c62524, ← c62525] at e_1010_19
  have hr := e_1010_19
  linear_combination hr

theorem publicBatchWrapper86_f16467 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1011 3) = a (.wire 87 19) * a (.virt 16913) := by
  have c62526 := (publicBatchWrapper86_copies1953 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62527 := (publicBatchWrapper86_copies1953 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c62528 := (publicBatchWrapper86_copies1954 a h).1
  have e_1011_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1011 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1011_0
  simp only [← c62526, ← c62527, ← c62528] at e_1011_0
  have hr := e_1011_0
  linear_combination hr

theorem publicBatchWrapper86_f16468 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1011 7) = a (.wire 87 19) * a (.virt 16914) := by
  have c62529 := (publicBatchWrapper86_copies1954 a h).2.1
  have c62530 := (publicBatchWrapper86_copies1954 a h).2.2.1
  have c62531 := (publicBatchWrapper86_copies1954 a h).2.2.2.1
  have e_1011_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1011 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1011_1
  simp only [← c62529, ← c62530, ← c62531] at e_1011_1
  have hr := e_1011_1
  linear_combination hr

theorem publicBatchWrapper86_f16469 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1011 11) = a (.wire 87 19) * a (.virt 16915) := by
  have c62532 := (publicBatchWrapper86_copies1954 a h).2.2.2.2.1
  have c62533 := (publicBatchWrapper86_copies1954 a h).2.2.2.2.2.1
  have c62534 := (publicBatchWrapper86_copies1954 a h).2.2.2.2.2.2.1
  have e_1011_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1011 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1011_2
  simp only [← c62532, ← c62533, ← c62534] at e_1011_2
  have hr := e_1011_2
  linear_combination hr

theorem publicBatchWrapper86_f16470 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1011 15) = a (.wire 87 19) * a (.virt 16916) := by
  have c62535 := (publicBatchWrapper86_copies1954 a h).2.2.2.2.2.2.2.1
  have c62536 := (publicBatchWrapper86_copies1954 a h).2.2.2.2.2.2.2.2.1
  have c62537 := (publicBatchWrapper86_copies1954 a h).2.2.2.2.2.2.2.2.2.1
  have e_1011_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1011 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1011_3
  simp only [← c62535, ← c62536, ← c62537] at e_1011_3
  have hr := e_1011_3
  linear_combination hr

theorem publicBatchWrapper86_f16471 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1011 19) = a (.wire 87 19) * a (.virt 16917) := by
  have c62538 := (publicBatchWrapper86_copies1954 a h).2.2.2.2.2.2.2.2.2.2.1
  have c62539 := (publicBatchWrapper86_copies1954 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c62540 := (publicBatchWrapper86_copies1954 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1011_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1011 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1011_4
  simp only [← c62538, ← c62539, ← c62540] at e_1011_4
  have hr := e_1011_4
  linear_combination hr

theorem publicBatchWrapper86_f16472 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1011 23) = a (.wire 87 19) * a (.virt 16918) := by
  have c62541 := (publicBatchWrapper86_copies1954 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62542 := (publicBatchWrapper86_copies1954 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62543 := (publicBatchWrapper86_copies1954 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1011_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1011 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1011_5
  simp only [← c62541, ← c62542, ← c62543] at e_1011_5
  have hr := e_1011_5
  linear_combination hr

theorem publicBatchWrapper86_f16473 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1011 27) = a (.wire 87 19) * a (.virt 16919) := by
  have c62544 := (publicBatchWrapper86_copies1954 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62545 := (publicBatchWrapper86_copies1954 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62546 := (publicBatchWrapper86_copies1954 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1011_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1011 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1011_6
  simp only [← c62544, ← c62545, ← c62546] at e_1011_6
  have hr := e_1011_6
  linear_combination hr

theorem publicBatchWrapper86_f16474 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1011 31) = a (.wire 87 19) * a (.virt 16920) := by
  have c62547 := (publicBatchWrapper86_copies1954 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62548 := (publicBatchWrapper86_copies1954 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62549 := (publicBatchWrapper86_copies1954 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1011_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1011 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1011_7
  simp only [← c62547, ← c62548, ← c62549] at e_1011_7
  have hr := e_1011_7
  linear_combination hr

theorem publicBatchWrapper86_f16475 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1011 35) = a (.wire 87 19) * a (.virt 16921) := by
  have c62550 := (publicBatchWrapper86_copies1954 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62551 := (publicBatchWrapper86_copies1954 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62552 := (publicBatchWrapper86_copies1954 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1011_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1011 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1011_8
  simp only [← c62550, ← c62551, ← c62552] at e_1011_8
  have hr := e_1011_8
  linear_combination hr

theorem publicBatchWrapper86_f16476 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1011 39) = a (.wire 87 19) * a (.virt 16922) := by
  have c62553 := (publicBatchWrapper86_copies1954 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62554 := (publicBatchWrapper86_copies1954 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62555 := (publicBatchWrapper86_copies1954 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1011_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1011 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1011_9
  simp only [← c62553, ← c62554, ← c62555] at e_1011_9
  have hr := e_1011_9
  linear_combination hr

theorem publicBatchWrapper86_f16477 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1011 43) = a (.wire 87 19) * a (.virt 16923) := by
  have c62556 := (publicBatchWrapper86_copies1954 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62557 := (publicBatchWrapper86_copies1954 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62558 := (publicBatchWrapper86_copies1954 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1011_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1011 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1011_10
  simp only [← c62556, ← c62557, ← c62558] at e_1011_10
  have hr := e_1011_10
  linear_combination hr

theorem publicBatchWrapper86_f16478 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1011 47) = a (.wire 87 19) * a (.virt 16924) := by
  have c62559 := (publicBatchWrapper86_copies1954 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c62560 := (publicBatchWrapper86_copies1955 a h).1
  have c62561 := (publicBatchWrapper86_copies1955 a h).2.1
  have e_1011_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1011 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1011_11
  simp only [← c62559, ← c62560, ← c62561] at e_1011_11
  have hr := e_1011_11
  linear_combination hr

theorem publicBatchWrapper86_f16479 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1011 51) = a (.wire 87 19) * a (.virt 16925) := by
  have c62562 := (publicBatchWrapper86_copies1955 a h).2.2.1
  have c62563 := (publicBatchWrapper86_copies1955 a h).2.2.2.1
  have c62564 := (publicBatchWrapper86_copies1955 a h).2.2.2.2.1
  have e_1011_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1011 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1011_12
  simp only [← c62562, ← c62563, ← c62564] at e_1011_12
  have hr := e_1011_12
  linear_combination hr

theorem publicBatchWrapper86_f16480 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1011 55) = a (.wire 87 19) * a (.virt 16926) := by
  have c62565 := (publicBatchWrapper86_copies1955 a h).2.2.2.2.2.1
  have c62566 := (publicBatchWrapper86_copies1955 a h).2.2.2.2.2.2.1
  have c62567 := (publicBatchWrapper86_copies1955 a h).2.2.2.2.2.2.2.1
  have e_1011_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1011 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1011_13
  simp only [← c62565, ← c62566, ← c62567] at e_1011_13
  have hr := e_1011_13
  linear_combination hr

theorem publicBatchWrapper86_f16481 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1011 59) = a (.wire 87 19) * a (.virt 16927) := by
  have c62568 := (publicBatchWrapper86_copies1955 a h).2.2.2.2.2.2.2.2.1
  have c62569 := (publicBatchWrapper86_copies1955 a h).2.2.2.2.2.2.2.2.2.1
  have c62570 := (publicBatchWrapper86_copies1955 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1011_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1011 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1011_14
  simp only [← c62568, ← c62569, ← c62570] at e_1011_14
  have hr := e_1011_14
  linear_combination hr

theorem publicBatchWrapper86_f16482 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1011 63) = a (.wire 87 19) * a (.virt 16928) := by
  have c62571 := (publicBatchWrapper86_copies1955 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c62572 := (publicBatchWrapper86_copies1955 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62573 := (publicBatchWrapper86_copies1955 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1011_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1011 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1011_15
  simp only [← c62571, ← c62572, ← c62573] at e_1011_15
  have hr := e_1011_15
  linear_combination hr

theorem publicBatchWrapper86_f16483 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1011 67) = a (.wire 87 19) * a (.virt 16929) := by
  have c62574 := (publicBatchWrapper86_copies1955 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62575 := (publicBatchWrapper86_copies1955 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62576 := (publicBatchWrapper86_copies1955 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1011_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1011 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1011_16
  simp only [← c62574, ← c62575, ← c62576] at e_1011_16
  have hr := e_1011_16
  linear_combination hr

theorem publicBatchWrapper86_f16484 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1011 71) = a (.wire 87 19) * a (.virt 16930) := by
  have c62577 := (publicBatchWrapper86_copies1955 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62578 := (publicBatchWrapper86_copies1955 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62579 := (publicBatchWrapper86_copies1955 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1011_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1011 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1011_17
  simp only [← c62577, ← c62578, ← c62579] at e_1011_17
  have hr := e_1011_17
  linear_combination hr

theorem publicBatchWrapper86_f16485 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1011 75) = a (.wire 87 19) * a (.virt 16931) := by
  have c62580 := (publicBatchWrapper86_copies1955 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62581 := (publicBatchWrapper86_copies1955 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62582 := (publicBatchWrapper86_copies1955 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1011_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1011 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1011_18
  simp only [← c62580, ← c62581, ← c62582] at e_1011_18
  have hr := e_1011_18
  linear_combination hr

theorem publicBatchWrapper86_f16486 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1011 79) = a (.wire 87 19) * a (.virt 16932) := by
  have c62583 := (publicBatchWrapper86_copies1955 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62584 := (publicBatchWrapper86_copies1955 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62585 := (publicBatchWrapper86_copies1955 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1011_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1011 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1011_19
  simp only [← c62583, ← c62584, ← c62585] at e_1011_19
  have hr := e_1011_19
  linear_combination hr

theorem publicBatchWrapper86_f16487 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1012 3) = a (.wire 87 19) * a (.virt 16933) := by
  have c62586 := (publicBatchWrapper86_copies1955 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62587 := (publicBatchWrapper86_copies1955 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62588 := (publicBatchWrapper86_copies1955 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1012_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1012 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1012_0
  simp only [← c62586, ← c62587, ← c62588] at e_1012_0
  have hr := e_1012_0
  linear_combination hr

theorem publicBatchWrapper86_f16488 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1012 7) = a (.wire 87 19) * a (.virt 16934) := by
  have c62589 := (publicBatchWrapper86_copies1955 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62590 := (publicBatchWrapper86_copies1955 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62591 := (publicBatchWrapper86_copies1955 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1012_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1012 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1012_1
  simp only [← c62589, ← c62590, ← c62591] at e_1012_1
  have hr := e_1012_1
  linear_combination hr

theorem publicBatchWrapper86_f16489 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1012 11) = a (.wire 87 19) * a (.virt 16935) := by
  have c62592 := (publicBatchWrapper86_copies1956 a h).1
  have c62593 := (publicBatchWrapper86_copies1956 a h).2.1
  have c62594 := (publicBatchWrapper86_copies1956 a h).2.2.1
  have e_1012_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1012 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1012_2
  simp only [← c62592, ← c62593, ← c62594] at e_1012_2
  have hr := e_1012_2
  linear_combination hr

theorem publicBatchWrapper86_f16490 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1012 15) = a (.wire 87 19) * a (.virt 16936) := by
  have c62595 := (publicBatchWrapper86_copies1956 a h).2.2.2.1
  have c62596 := (publicBatchWrapper86_copies1956 a h).2.2.2.2.1
  have c62597 := (publicBatchWrapper86_copies1956 a h).2.2.2.2.2.1
  have e_1012_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1012 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1012_3
  simp only [← c62595, ← c62596, ← c62597] at e_1012_3
  have hr := e_1012_3
  linear_combination hr

theorem publicBatchWrapper86_f16491 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1012 19) = a (.wire 87 19) * a (.virt 16937) := by
  have c62598 := (publicBatchWrapper86_copies1956 a h).2.2.2.2.2.2.1
  have c62599 := (publicBatchWrapper86_copies1956 a h).2.2.2.2.2.2.2.1
  have c62600 := (publicBatchWrapper86_copies1956 a h).2.2.2.2.2.2.2.2.1
  have e_1012_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1012 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1012_4
  simp only [← c62598, ← c62599, ← c62600] at e_1012_4
  have hr := e_1012_4
  linear_combination hr

theorem publicBatchWrapper86_f16492 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1012 23) = a (.wire 87 19) * a (.virt 16938) := by
  have c62601 := (publicBatchWrapper86_copies1956 a h).2.2.2.2.2.2.2.2.2.1
  have c62602 := (publicBatchWrapper86_copies1956 a h).2.2.2.2.2.2.2.2.2.2.1
  have c62603 := (publicBatchWrapper86_copies1956 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1012_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1012 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1012_5
  simp only [← c62601, ← c62602, ← c62603] at e_1012_5
  have hr := e_1012_5
  linear_combination hr

theorem publicBatchWrapper86_f16493 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1012 27) = a (.wire 87 19) * a (.virt 16939) := by
  have c62604 := (publicBatchWrapper86_copies1956 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62605 := (publicBatchWrapper86_copies1956 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62606 := (publicBatchWrapper86_copies1956 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1012_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1012 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1012_6
  simp only [← c62604, ← c62605, ← c62606] at e_1012_6
  have hr := e_1012_6
  linear_combination hr

theorem publicBatchWrapper86_f16494 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1012 31) = a (.wire 87 19) * a (.virt 16940) := by
  have c62607 := (publicBatchWrapper86_copies1956 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62608 := (publicBatchWrapper86_copies1956 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62609 := (publicBatchWrapper86_copies1956 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1012_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1012 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1012_7
  simp only [← c62607, ← c62608, ← c62609] at e_1012_7
  have hr := e_1012_7
  linear_combination hr

theorem publicBatchWrapper86_f16495 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1012 35) = a (.wire 87 19) * a (.virt 16941) := by
  have c62610 := (publicBatchWrapper86_copies1956 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62611 := (publicBatchWrapper86_copies1956 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62612 := (publicBatchWrapper86_copies1956 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1012_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1012 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1012_8
  simp only [← c62610, ← c62611, ← c62612] at e_1012_8
  have hr := e_1012_8
  linear_combination hr

theorem publicBatchWrapper86_f16496 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1012 39) = a (.wire 87 19) * a (.virt 16942) := by
  have c62613 := (publicBatchWrapper86_copies1956 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62614 := (publicBatchWrapper86_copies1956 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62615 := (publicBatchWrapper86_copies1956 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1012_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1012 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1012_9
  simp only [← c62613, ← c62614, ← c62615] at e_1012_9
  have hr := e_1012_9
  linear_combination hr

theorem publicBatchWrapper86_f16497 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1012 43) = a (.wire 87 19) * a (.virt 16943) := by
  have c62616 := (publicBatchWrapper86_copies1956 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62617 := (publicBatchWrapper86_copies1956 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62618 := (publicBatchWrapper86_copies1956 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1012_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1012 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1012_10
  simp only [← c62616, ← c62617, ← c62618] at e_1012_10
  have hr := e_1012_10
  linear_combination hr

theorem publicBatchWrapper86_f16498 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1012 47) = a (.wire 87 19) * a (.virt 16944) := by
  have c62619 := (publicBatchWrapper86_copies1956 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62620 := (publicBatchWrapper86_copies1956 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62621 := (publicBatchWrapper86_copies1956 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1012_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1012 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1012_11
  simp only [← c62619, ← c62620, ← c62621] at e_1012_11
  have hr := e_1012_11
  linear_combination hr

theorem publicBatchWrapper86_f16499 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1012 51) = a (.wire 87 19) * a (.virt 16945) := by
  have c62622 := (publicBatchWrapper86_copies1956 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62623 := (publicBatchWrapper86_copies1956 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c62624 := (publicBatchWrapper86_copies1957 a h).1
  have e_1012_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1012 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1012_12
  simp only [← c62622, ← c62623, ← c62624] at e_1012_12
  have hr := e_1012_12
  linear_combination hr

theorem publicBatchWrapper86_f16500 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1012 55) = a (.wire 87 19) * a (.virt 16946) := by
  have c62625 := (publicBatchWrapper86_copies1957 a h).2.1
  have c62626 := (publicBatchWrapper86_copies1957 a h).2.2.1
  have c62627 := (publicBatchWrapper86_copies1957 a h).2.2.2.1
  have e_1012_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1012 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1012_13
  simp only [← c62625, ← c62626, ← c62627] at e_1012_13
  have hr := e_1012_13
  linear_combination hr

theorem publicBatchWrapper86_f16501 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1012 59) = a (.wire 87 19) * a (.virt 16947) := by
  have c62628 := (publicBatchWrapper86_copies1957 a h).2.2.2.2.1
  have c62629 := (publicBatchWrapper86_copies1957 a h).2.2.2.2.2.1
  have c62630 := (publicBatchWrapper86_copies1957 a h).2.2.2.2.2.2.1
  have e_1012_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1012 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1012_14
  simp only [← c62628, ← c62629, ← c62630] at e_1012_14
  have hr := e_1012_14
  linear_combination hr

theorem publicBatchWrapper86_f16502 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1012 63) = a (.wire 87 19) * a (.virt 16948) := by
  have c62631 := (publicBatchWrapper86_copies1957 a h).2.2.2.2.2.2.2.1
  have c62632 := (publicBatchWrapper86_copies1957 a h).2.2.2.2.2.2.2.2.1
  have c62633 := (publicBatchWrapper86_copies1957 a h).2.2.2.2.2.2.2.2.2.1
  have e_1012_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1012 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1012_15
  simp only [← c62631, ← c62632, ← c62633] at e_1012_15
  have hr := e_1012_15
  linear_combination hr

theorem publicBatchWrapper86_f16503 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1012 67) = a (.wire 87 19) * a (.virt 16949) := by
  have c62634 := (publicBatchWrapper86_copies1957 a h).2.2.2.2.2.2.2.2.2.2.1
  have c62635 := (publicBatchWrapper86_copies1957 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c62636 := (publicBatchWrapper86_copies1957 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1012_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1012 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1012_16
  simp only [← c62634, ← c62635, ← c62636] at e_1012_16
  have hr := e_1012_16
  linear_combination hr

theorem publicBatchWrapper86_f16504 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1012 71) = a (.wire 87 19) * a (.virt 16950) := by
  have c62637 := (publicBatchWrapper86_copies1957 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62638 := (publicBatchWrapper86_copies1957 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62639 := (publicBatchWrapper86_copies1957 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1012_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1012 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1012_17
  simp only [← c62637, ← c62638, ← c62639] at e_1012_17
  have hr := e_1012_17
  linear_combination hr

theorem publicBatchWrapper86_f16505 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1012 75) = a (.wire 87 19) * a (.virt 16951) := by
  have c62640 := (publicBatchWrapper86_copies1957 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62641 := (publicBatchWrapper86_copies1957 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62642 := (publicBatchWrapper86_copies1957 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1012_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1012 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1012_18
  simp only [← c62640, ← c62641, ← c62642] at e_1012_18
  have hr := e_1012_18
  linear_combination hr

theorem publicBatchWrapper86_f16506 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1012 79) = a (.wire 87 19) * a (.virt 16952) := by
  have c62643 := (publicBatchWrapper86_copies1957 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62644 := (publicBatchWrapper86_copies1957 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62645 := (publicBatchWrapper86_copies1957 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1012_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1012 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1012_19
  simp only [← c62643, ← c62644, ← c62645] at e_1012_19
  have hr := e_1012_19
  linear_combination hr

theorem publicBatchWrapper86_f16507 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1013 3) = a (.wire 87 19) * a (.virt 16953) := by
  have c62646 := (publicBatchWrapper86_copies1957 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62647 := (publicBatchWrapper86_copies1957 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62648 := (publicBatchWrapper86_copies1957 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1013_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1013 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1013_0
  simp only [← c62646, ← c62647, ← c62648] at e_1013_0
  have hr := e_1013_0
  linear_combination hr

theorem publicBatchWrapper86_f16508 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1013 7) = a (.wire 87 19) * a (.virt 16954) := by
  have c62649 := (publicBatchWrapper86_copies1957 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62650 := (publicBatchWrapper86_copies1957 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62651 := (publicBatchWrapper86_copies1957 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1013_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1013 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1013_1
  simp only [← c62649, ← c62650, ← c62651] at e_1013_1
  have hr := e_1013_1
  linear_combination hr

theorem publicBatchWrapper86_f16509 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1013 11) = a (.wire 87 19) * a (.virt 16955) := by
  have c62652 := (publicBatchWrapper86_copies1957 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62653 := (publicBatchWrapper86_copies1957 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62654 := (publicBatchWrapper86_copies1957 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1013_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1013 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1013_2
  simp only [← c62652, ← c62653, ← c62654] at e_1013_2
  have hr := e_1013_2
  linear_combination hr

theorem publicBatchWrapper86_f16510 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1013 15) = a (.wire 87 19) * a (.virt 16956) := by
  have c62655 := (publicBatchWrapper86_copies1957 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c62656 := (publicBatchWrapper86_copies1958 a h).1
  have c62657 := (publicBatchWrapper86_copies1958 a h).2.1
  have e_1013_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1013 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1013_3
  simp only [← c62655, ← c62656, ← c62657] at e_1013_3
  have hr := e_1013_3
  linear_combination hr

theorem publicBatchWrapper86_f16511 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1013 19) = a (.wire 87 19) * a (.virt 16957) := by
  have c62658 := (publicBatchWrapper86_copies1958 a h).2.2.1
  have c62659 := (publicBatchWrapper86_copies1958 a h).2.2.2.1
  have c62660 := (publicBatchWrapper86_copies1958 a h).2.2.2.2.1
  have e_1013_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1013 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1013_4
  simp only [← c62658, ← c62659, ← c62660] at e_1013_4
  have hr := e_1013_4
  linear_combination hr

theorem publicBatchWrapper86_f16512 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1013 23) = a (.wire 87 19) * a (.virt 16958) := by
  have c62661 := (publicBatchWrapper86_copies1958 a h).2.2.2.2.2.1
  have c62662 := (publicBatchWrapper86_copies1958 a h).2.2.2.2.2.2.1
  have c62663 := (publicBatchWrapper86_copies1958 a h).2.2.2.2.2.2.2.1
  have e_1013_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1013 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1013_5
  simp only [← c62661, ← c62662, ← c62663] at e_1013_5
  have hr := e_1013_5
  linear_combination hr

theorem publicBatchWrapper86_f16513 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1013 27) = a (.wire 87 19) * a (.virt 16959) := by
  have c62664 := (publicBatchWrapper86_copies1958 a h).2.2.2.2.2.2.2.2.1
  have c62665 := (publicBatchWrapper86_copies1958 a h).2.2.2.2.2.2.2.2.2.1
  have c62666 := (publicBatchWrapper86_copies1958 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1013_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1013 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1013_6
  simp only [← c62664, ← c62665, ← c62666] at e_1013_6
  have hr := e_1013_6
  linear_combination hr

theorem publicBatchWrapper86_f16514 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1013 31) = a (.wire 87 19) * a (.virt 16960) := by
  have c62667 := (publicBatchWrapper86_copies1958 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c62668 := (publicBatchWrapper86_copies1958 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62669 := (publicBatchWrapper86_copies1958 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1013_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1013 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1013_7
  simp only [← c62667, ← c62668, ← c62669] at e_1013_7
  have hr := e_1013_7
  linear_combination hr

theorem publicBatchWrapper86_f16515 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1013 35) = a (.wire 87 19) * a (.virt 16961) := by
  have c62670 := (publicBatchWrapper86_copies1958 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62671 := (publicBatchWrapper86_copies1958 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62672 := (publicBatchWrapper86_copies1958 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1013_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1013 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1013_8
  simp only [← c62670, ← c62671, ← c62672] at e_1013_8
  have hr := e_1013_8
  linear_combination hr

theorem publicBatchWrapper86_f16516 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1013 39) = a (.wire 87 19) * a (.virt 16962) := by
  have c62673 := (publicBatchWrapper86_copies1958 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62674 := (publicBatchWrapper86_copies1958 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62675 := (publicBatchWrapper86_copies1958 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1013_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1013 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1013_9
  simp only [← c62673, ← c62674, ← c62675] at e_1013_9
  have hr := e_1013_9
  linear_combination hr

theorem publicBatchWrapper86_f16517 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1013 43) = a (.wire 87 19) * a (.virt 16963) := by
  have c62676 := (publicBatchWrapper86_copies1958 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62677 := (publicBatchWrapper86_copies1958 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62678 := (publicBatchWrapper86_copies1958 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1013_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1013 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1013_10
  simp only [← c62676, ← c62677, ← c62678] at e_1013_10
  have hr := e_1013_10
  linear_combination hr

theorem publicBatchWrapper86_f16518 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1013 47) = a (.wire 87 19) * a (.virt 16964) := by
  have c62679 := (publicBatchWrapper86_copies1958 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62680 := (publicBatchWrapper86_copies1958 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62681 := (publicBatchWrapper86_copies1958 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1013_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1013 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1013_11
  simp only [← c62679, ← c62680, ← c62681] at e_1013_11
  have hr := e_1013_11
  linear_combination hr

theorem publicBatchWrapper86_f16519 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1013 51) = a (.wire 87 19) * a (.virt 16965) := by
  have c62682 := (publicBatchWrapper86_copies1958 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62683 := (publicBatchWrapper86_copies1958 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62684 := (publicBatchWrapper86_copies1958 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1013_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1013 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1013_12
  simp only [← c62682, ← c62683, ← c62684] at e_1013_12
  have hr := e_1013_12
  linear_combination hr

theorem publicBatchWrapper86_f16520 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1013 55) = a (.wire 87 19) * a (.virt 16966) := by
  have c62685 := (publicBatchWrapper86_copies1958 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62686 := (publicBatchWrapper86_copies1958 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62687 := (publicBatchWrapper86_copies1958 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1013_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1013 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1013_13
  simp only [← c62685, ← c62686, ← c62687] at e_1013_13
  have hr := e_1013_13
  linear_combination hr

theorem publicBatchWrapper86_f16521 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1013 59) = a (.wire 87 19) * a (.virt 16967) := by
  have c62688 := (publicBatchWrapper86_copies1959 a h).1
  have c62689 := (publicBatchWrapper86_copies1959 a h).2.1
  have c62690 := (publicBatchWrapper86_copies1959 a h).2.2.1
  have e_1013_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1013 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1013_14
  simp only [← c62688, ← c62689, ← c62690] at e_1013_14
  have hr := e_1013_14
  linear_combination hr

theorem publicBatchWrapper86_f16522 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1013 63) = a (.wire 87 19) * a (.virt 16968) := by
  have c62691 := (publicBatchWrapper86_copies1959 a h).2.2.2.1
  have c62692 := (publicBatchWrapper86_copies1959 a h).2.2.2.2.1
  have c62693 := (publicBatchWrapper86_copies1959 a h).2.2.2.2.2.1
  have e_1013_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1013 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1013_15
  simp only [← c62691, ← c62692, ← c62693] at e_1013_15
  have hr := e_1013_15
  linear_combination hr

theorem publicBatchWrapper86_f16523 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1013 67) = a (.wire 87 19) * a (.virt 16969) := by
  have c62694 := (publicBatchWrapper86_copies1959 a h).2.2.2.2.2.2.1
  have c62695 := (publicBatchWrapper86_copies1959 a h).2.2.2.2.2.2.2.1
  have c62696 := (publicBatchWrapper86_copies1959 a h).2.2.2.2.2.2.2.2.1
  have e_1013_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1013 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1013_16
  simp only [← c62694, ← c62695, ← c62696] at e_1013_16
  have hr := e_1013_16
  linear_combination hr

theorem publicBatchWrapper86_f16524 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1013 71) = a (.wire 87 55) * a (.virt 17010) := by
  have c62697 := (publicBatchWrapper86_copies1959 a h).2.2.2.2.2.2.2.2.2.1
  have c62698 := (publicBatchWrapper86_copies1959 a h).2.2.2.2.2.2.2.2.2.2.1
  have c62699 := (publicBatchWrapper86_copies1959 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1013_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1013 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1013_17
  simp only [← c62697, ← c62698, ← c62699] at e_1013_17
  have hr := e_1013_17
  linear_combination hr

theorem publicBatchWrapper86_f16525 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1013 75) = a (.wire 87 55) * a (.virt 17011) := by
  have c62700 := (publicBatchWrapper86_copies1959 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62701 := (publicBatchWrapper86_copies1959 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62702 := (publicBatchWrapper86_copies1959 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1013_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1013 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1013_18
  simp only [← c62700, ← c62701, ← c62702] at e_1013_18
  have hr := e_1013_18
  linear_combination hr

theorem publicBatchWrapper86_f16526 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1013 79) = a (.wire 87 55) * a (.virt 17012) := by
  have c62703 := (publicBatchWrapper86_copies1959 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62704 := (publicBatchWrapper86_copies1959 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62705 := (publicBatchWrapper86_copies1959 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1013_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1013 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1013_19
  simp only [← c62703, ← c62704, ← c62705] at e_1013_19
  have hr := e_1013_19
  linear_combination hr

theorem publicBatchWrapper86_f16527 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1014 3) = a (.wire 87 55) * a (.virt 17013) := by
  have c62706 := (publicBatchWrapper86_copies1959 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62707 := (publicBatchWrapper86_copies1959 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62708 := (publicBatchWrapper86_copies1959 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1014_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1014 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1014_0
  simp only [← c62706, ← c62707, ← c62708] at e_1014_0
  have hr := e_1014_0
  linear_combination hr

theorem publicBatchWrapper86_f16528 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1014 7) = a (.wire 87 55) * a (.virt 17014) := by
  have c62709 := (publicBatchWrapper86_copies1959 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62710 := (publicBatchWrapper86_copies1959 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62711 := (publicBatchWrapper86_copies1959 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1014_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1014 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1014_1
  simp only [← c62709, ← c62710, ← c62711] at e_1014_1
  have hr := e_1014_1
  linear_combination hr

theorem publicBatchWrapper86_f16529 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1014 11) = a (.wire 87 55) * a (.virt 17015) := by
  have c62712 := (publicBatchWrapper86_copies1959 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62713 := (publicBatchWrapper86_copies1959 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62714 := (publicBatchWrapper86_copies1959 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1014_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1014 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1014_2
  simp only [← c62712, ← c62713, ← c62714] at e_1014_2
  have hr := e_1014_2
  linear_combination hr

theorem publicBatchWrapper86_f16530 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1014 15) = a (.wire 87 55) * a (.virt 17016) := by
  have c62715 := (publicBatchWrapper86_copies1959 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62716 := (publicBatchWrapper86_copies1959 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62717 := (publicBatchWrapper86_copies1959 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1014_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1014 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1014_3
  simp only [← c62715, ← c62716, ← c62717] at e_1014_3
  have hr := e_1014_3
  linear_combination hr

theorem publicBatchWrapper86_f16531 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1014 19) = a (.wire 87 55) * a (.virt 17017) := by
  have c62718 := (publicBatchWrapper86_copies1959 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62719 := (publicBatchWrapper86_copies1959 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c62720 := (publicBatchWrapper86_copies1960 a h).1
  have e_1014_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1014 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1014_4
  simp only [← c62718, ← c62719, ← c62720] at e_1014_4
  have hr := e_1014_4
  linear_combination hr

theorem publicBatchWrapper86_f16532 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1014 23) = a (.wire 87 55) * a (.virt 17018) := by
  have c62721 := (publicBatchWrapper86_copies1960 a h).2.1
  have c62722 := (publicBatchWrapper86_copies1960 a h).2.2.1
  have c62723 := (publicBatchWrapper86_copies1960 a h).2.2.2.1
  have e_1014_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1014 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1014_5
  simp only [← c62721, ← c62722, ← c62723] at e_1014_5
  have hr := e_1014_5
  linear_combination hr

theorem publicBatchWrapper86_f16533 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1014 27) = a (.wire 87 55) * a (.virt 17019) := by
  have c62724 := (publicBatchWrapper86_copies1960 a h).2.2.2.2.1
  have c62725 := (publicBatchWrapper86_copies1960 a h).2.2.2.2.2.1
  have c62726 := (publicBatchWrapper86_copies1960 a h).2.2.2.2.2.2.1
  have e_1014_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1014 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1014_6
  simp only [← c62724, ← c62725, ← c62726] at e_1014_6
  have hr := e_1014_6
  linear_combination hr

theorem publicBatchWrapper86_f16534 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1014 31) = a (.wire 87 55) * a (.virt 17020) := by
  have c62727 := (publicBatchWrapper86_copies1960 a h).2.2.2.2.2.2.2.1
  have c62728 := (publicBatchWrapper86_copies1960 a h).2.2.2.2.2.2.2.2.1
  have c62729 := (publicBatchWrapper86_copies1960 a h).2.2.2.2.2.2.2.2.2.1
  have e_1014_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1014 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1014_7
  simp only [← c62727, ← c62728, ← c62729] at e_1014_7
  have hr := e_1014_7
  linear_combination hr

theorem publicBatchWrapper86_f16535 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1014 35) = a (.wire 87 55) * a (.virt 17021) := by
  have c62730 := (publicBatchWrapper86_copies1960 a h).2.2.2.2.2.2.2.2.2.2.1
  have c62731 := (publicBatchWrapper86_copies1960 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c62732 := (publicBatchWrapper86_copies1960 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1014_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1014 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1014_8
  simp only [← c62730, ← c62731, ← c62732] at e_1014_8
  have hr := e_1014_8
  linear_combination hr

theorem publicBatchWrapper86_f16536 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1014 39) = a (.wire 87 55) * a (.virt 17022) := by
  have c62733 := (publicBatchWrapper86_copies1960 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62734 := (publicBatchWrapper86_copies1960 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62735 := (publicBatchWrapper86_copies1960 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1014_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1014 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1014_9
  simp only [← c62733, ← c62734, ← c62735] at e_1014_9
  have hr := e_1014_9
  linear_combination hr

theorem publicBatchWrapper86_f16537 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1014 43) = a (.wire 87 55) * a (.virt 17023) := by
  have c62736 := (publicBatchWrapper86_copies1960 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62737 := (publicBatchWrapper86_copies1960 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62738 := (publicBatchWrapper86_copies1960 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1014_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1014 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1014_10
  simp only [← c62736, ← c62737, ← c62738] at e_1014_10
  have hr := e_1014_10
  linear_combination hr

theorem publicBatchWrapper86_f16538 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1014 47) = a (.wire 87 55) * a (.virt 17024) := by
  have c62739 := (publicBatchWrapper86_copies1960 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62740 := (publicBatchWrapper86_copies1960 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62741 := (publicBatchWrapper86_copies1960 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1014_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1014 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1014_11
  simp only [← c62739, ← c62740, ← c62741] at e_1014_11
  have hr := e_1014_11
  linear_combination hr

theorem publicBatchWrapper86_f16539 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1014 51) = a (.wire 87 55) * a (.virt 17025) := by
  have c62742 := (publicBatchWrapper86_copies1960 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62743 := (publicBatchWrapper86_copies1960 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62744 := (publicBatchWrapper86_copies1960 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1014_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1014 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1014_12
  simp only [← c62742, ← c62743, ← c62744] at e_1014_12
  have hr := e_1014_12
  linear_combination hr

theorem publicBatchWrapper86_f16540 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1014 55) = a (.wire 87 55) * a (.virt 17026) := by
  have c62745 := (publicBatchWrapper86_copies1960 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62746 := (publicBatchWrapper86_copies1960 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62747 := (publicBatchWrapper86_copies1960 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1014_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1014 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1014_13
  simp only [← c62745, ← c62746, ← c62747] at e_1014_13
  have hr := e_1014_13
  linear_combination hr

theorem publicBatchWrapper86_f16541 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1014 59) = a (.wire 87 55) * a (.virt 17027) := by
  have c62748 := (publicBatchWrapper86_copies1960 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62749 := (publicBatchWrapper86_copies1960 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62750 := (publicBatchWrapper86_copies1960 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1014_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1014 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1014_14
  simp only [← c62748, ← c62749, ← c62750] at e_1014_14
  have hr := e_1014_14
  linear_combination hr

theorem publicBatchWrapper86_f16542 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1014 63) = a (.wire 87 55) * a (.virt 17028) := by
  have c62751 := (publicBatchWrapper86_copies1960 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c62752 := (publicBatchWrapper86_copies1961 a h).1
  have c62753 := (publicBatchWrapper86_copies1961 a h).2.1
  have e_1014_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1014 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1014_15
  simp only [← c62751, ← c62752, ← c62753] at e_1014_15
  have hr := e_1014_15
  linear_combination hr

theorem publicBatchWrapper86_f16543 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1014 67) = a (.wire 87 55) * a (.virt 17029) := by
  have c62754 := (publicBatchWrapper86_copies1961 a h).2.2.1
  have c62755 := (publicBatchWrapper86_copies1961 a h).2.2.2.1
  have c62756 := (publicBatchWrapper86_copies1961 a h).2.2.2.2.1
  have e_1014_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1014 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1014_16
  simp only [← c62754, ← c62755, ← c62756] at e_1014_16
  have hr := e_1014_16
  linear_combination hr

theorem publicBatchWrapper86_f16544 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1014 71) = a (.wire 87 55) * a (.virt 17030) := by
  have c62757 := (publicBatchWrapper86_copies1961 a h).2.2.2.2.2.1
  have c62758 := (publicBatchWrapper86_copies1961 a h).2.2.2.2.2.2.1
  have c62759 := (publicBatchWrapper86_copies1961 a h).2.2.2.2.2.2.2.1
  have e_1014_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1014 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1014_17
  simp only [← c62757, ← c62758, ← c62759] at e_1014_17
  have hr := e_1014_17
  linear_combination hr

theorem publicBatchWrapper86_f16545 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1014 75) = a (.wire 87 55) * a (.virt 17031) := by
  have c62760 := (publicBatchWrapper86_copies1961 a h).2.2.2.2.2.2.2.2.1
  have c62761 := (publicBatchWrapper86_copies1961 a h).2.2.2.2.2.2.2.2.2.1
  have c62762 := (publicBatchWrapper86_copies1961 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1014_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1014 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1014_18
  simp only [← c62760, ← c62761, ← c62762] at e_1014_18
  have hr := e_1014_18
  linear_combination hr

theorem publicBatchWrapper86_f16546 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1014 79) = a (.wire 87 55) * a (.virt 17032) := by
  have c62763 := (publicBatchWrapper86_copies1961 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c62764 := (publicBatchWrapper86_copies1961 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62765 := (publicBatchWrapper86_copies1961 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1014_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1014 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1014_19
  simp only [← c62763, ← c62764, ← c62765] at e_1014_19
  have hr := e_1014_19
  linear_combination hr

theorem publicBatchWrapper86_f16547 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1015 3) = a (.wire 87 55) * a (.virt 17033) := by
  have c62766 := (publicBatchWrapper86_copies1961 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62767 := (publicBatchWrapper86_copies1961 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62768 := (publicBatchWrapper86_copies1961 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1015_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1015 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1015_0
  simp only [← c62766, ← c62767, ← c62768] at e_1015_0
  have hr := e_1015_0
  linear_combination hr

theorem publicBatchWrapper86_f16548 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1015 7) = a (.wire 87 55) * a (.virt 17034) := by
  have c62769 := (publicBatchWrapper86_copies1961 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62770 := (publicBatchWrapper86_copies1961 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62771 := (publicBatchWrapper86_copies1961 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1015_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1015 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1015_1
  simp only [← c62769, ← c62770, ← c62771] at e_1015_1
  have hr := e_1015_1
  linear_combination hr

theorem publicBatchWrapper86_f16549 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1015 11) = a (.wire 87 55) * a (.virt 17035) := by
  have c62772 := (publicBatchWrapper86_copies1961 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62773 := (publicBatchWrapper86_copies1961 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62774 := (publicBatchWrapper86_copies1961 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1015_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1015 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1015_2
  simp only [← c62772, ← c62773, ← c62774] at e_1015_2
  have hr := e_1015_2
  linear_combination hr

theorem publicBatchWrapper86_f16550 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1015 15) = a (.wire 87 55) * a (.virt 17036) := by
  have c62775 := (publicBatchWrapper86_copies1961 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62776 := (publicBatchWrapper86_copies1961 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62777 := (publicBatchWrapper86_copies1961 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1015_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1015 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1015_3
  simp only [← c62775, ← c62776, ← c62777] at e_1015_3
  have hr := e_1015_3
  linear_combination hr

theorem publicBatchWrapper86_f16551 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1015 19) = a (.wire 87 55) * a (.virt 17037) := by
  have c62778 := (publicBatchWrapper86_copies1961 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62779 := (publicBatchWrapper86_copies1961 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62780 := (publicBatchWrapper86_copies1961 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1015_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1015 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1015_4
  simp only [← c62778, ← c62779, ← c62780] at e_1015_4
  have hr := e_1015_4
  linear_combination hr

theorem publicBatchWrapper86_f16552 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1015 23) = a (.wire 87 55) * a (.virt 17038) := by
  have c62781 := (publicBatchWrapper86_copies1961 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62782 := (publicBatchWrapper86_copies1961 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62783 := (publicBatchWrapper86_copies1961 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1015_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1015 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1015_5
  simp only [← c62781, ← c62782, ← c62783] at e_1015_5
  have hr := e_1015_5
  linear_combination hr

theorem publicBatchWrapper86_f16553 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1015 27) = a (.wire 87 55) * a (.virt 17039) := by
  have c62784 := (publicBatchWrapper86_copies1962 a h).1
  have c62785 := (publicBatchWrapper86_copies1962 a h).2.1
  have c62786 := (publicBatchWrapper86_copies1962 a h).2.2.1
  have e_1015_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1015 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1015_6
  simp only [← c62784, ← c62785, ← c62786] at e_1015_6
  have hr := e_1015_6
  linear_combination hr

theorem publicBatchWrapper86_f16554 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1015 31) = a (.wire 87 55) * a (.virt 17040) := by
  have c62787 := (publicBatchWrapper86_copies1962 a h).2.2.2.1
  have c62788 := (publicBatchWrapper86_copies1962 a h).2.2.2.2.1
  have c62789 := (publicBatchWrapper86_copies1962 a h).2.2.2.2.2.1
  have e_1015_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1015 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1015_7
  simp only [← c62787, ← c62788, ← c62789] at e_1015_7
  have hr := e_1015_7
  linear_combination hr

theorem publicBatchWrapper86_f16555 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1015 35) = a (.wire 87 55) * a (.virt 17041) := by
  have c62790 := (publicBatchWrapper86_copies1962 a h).2.2.2.2.2.2.1
  have c62791 := (publicBatchWrapper86_copies1962 a h).2.2.2.2.2.2.2.1
  have c62792 := (publicBatchWrapper86_copies1962 a h).2.2.2.2.2.2.2.2.1
  have e_1015_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1015 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1015_8
  simp only [← c62790, ← c62791, ← c62792] at e_1015_8
  have hr := e_1015_8
  linear_combination hr

theorem publicBatchWrapper86_f16556 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1015 39) = a (.wire 87 55) * a (.virt 17042) := by
  have c62793 := (publicBatchWrapper86_copies1962 a h).2.2.2.2.2.2.2.2.2.1
  have c62794 := (publicBatchWrapper86_copies1962 a h).2.2.2.2.2.2.2.2.2.2.1
  have c62795 := (publicBatchWrapper86_copies1962 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1015_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1015 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1015_9
  simp only [← c62793, ← c62794, ← c62795] at e_1015_9
  have hr := e_1015_9
  linear_combination hr

theorem publicBatchWrapper86_f16557 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1015 43) = a (.wire 87 55) * a (.virt 17043) := by
  have c62796 := (publicBatchWrapper86_copies1962 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62797 := (publicBatchWrapper86_copies1962 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62798 := (publicBatchWrapper86_copies1962 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1015_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1015 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1015_10
  simp only [← c62796, ← c62797, ← c62798] at e_1015_10
  have hr := e_1015_10
  linear_combination hr

theorem publicBatchWrapper86_f16558 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1015 47) = a (.wire 87 55) * a (.virt 17044) := by
  have c62799 := (publicBatchWrapper86_copies1962 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62800 := (publicBatchWrapper86_copies1962 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62801 := (publicBatchWrapper86_copies1962 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1015_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1015 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1015_11
  simp only [← c62799, ← c62800, ← c62801] at e_1015_11
  have hr := e_1015_11
  linear_combination hr

theorem publicBatchWrapper86_f16559 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1015 51) = a (.wire 87 55) * a (.virt 17045) := by
  have c62802 := (publicBatchWrapper86_copies1962 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62803 := (publicBatchWrapper86_copies1962 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62804 := (publicBatchWrapper86_copies1962 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1015_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1015 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1015_12
  simp only [← c62802, ← c62803, ← c62804] at e_1015_12
  have hr := e_1015_12
  linear_combination hr

theorem publicBatchWrapper86_f16560 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1015 55) = a (.wire 87 55) * a (.virt 17046) := by
  have c62805 := (publicBatchWrapper86_copies1962 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62806 := (publicBatchWrapper86_copies1962 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62807 := (publicBatchWrapper86_copies1962 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1015_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1015 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1015_13
  simp only [← c62805, ← c62806, ← c62807] at e_1015_13
  have hr := e_1015_13
  linear_combination hr

theorem publicBatchWrapper86_f16561 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1015 59) = a (.wire 87 55) * a (.virt 17047) := by
  have c62808 := (publicBatchWrapper86_copies1962 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62809 := (publicBatchWrapper86_copies1962 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62810 := (publicBatchWrapper86_copies1962 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1015_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1015 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1015_14
  simp only [← c62808, ← c62809, ← c62810] at e_1015_14
  have hr := e_1015_14
  linear_combination hr

theorem publicBatchWrapper86_f16562 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1015 63) = a (.wire 87 55) * a (.virt 17048) := by
  have c62811 := (publicBatchWrapper86_copies1962 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62812 := (publicBatchWrapper86_copies1962 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62813 := (publicBatchWrapper86_copies1962 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1015_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1015 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1015_15
  simp only [← c62811, ← c62812, ← c62813] at e_1015_15
  have hr := e_1015_15
  linear_combination hr

theorem publicBatchWrapper86_f16563 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1015 67) = a (.wire 87 55) * a (.virt 17049) := by
  have c62814 := (publicBatchWrapper86_copies1962 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62815 := (publicBatchWrapper86_copies1962 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c62816 := (publicBatchWrapper86_copies1963 a h).1
  have e_1015_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1015 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1015_16
  simp only [← c62814, ← c62815, ← c62816] at e_1015_16
  have hr := e_1015_16
  linear_combination hr

theorem publicBatchWrapper86_f16564 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1015 71) = a (.wire 87 55) * a (.virt 17050) := by
  have c62817 := (publicBatchWrapper86_copies1963 a h).2.1
  have c62818 := (publicBatchWrapper86_copies1963 a h).2.2.1
  have c62819 := (publicBatchWrapper86_copies1963 a h).2.2.2.1
  have e_1015_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1015 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1015_17
  simp only [← c62817, ← c62818, ← c62819] at e_1015_17
  have hr := e_1015_17
  linear_combination hr

theorem publicBatchWrapper86_f16565 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1015 75) = a (.wire 87 55) * a (.virt 17051) := by
  have c62820 := (publicBatchWrapper86_copies1963 a h).2.2.2.2.1
  have c62821 := (publicBatchWrapper86_copies1963 a h).2.2.2.2.2.1
  have c62822 := (publicBatchWrapper86_copies1963 a h).2.2.2.2.2.2.1
  have e_1015_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1015 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1015_18
  simp only [← c62820, ← c62821, ← c62822] at e_1015_18
  have hr := e_1015_18
  linear_combination hr

theorem publicBatchWrapper86_f16566 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1015 79) = a (.wire 87 55) * a (.virt 17052) := by
  have c62823 := (publicBatchWrapper86_copies1963 a h).2.2.2.2.2.2.2.1
  have c62824 := (publicBatchWrapper86_copies1963 a h).2.2.2.2.2.2.2.2.1
  have c62825 := (publicBatchWrapper86_copies1963 a h).2.2.2.2.2.2.2.2.2.1
  have e_1015_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1015 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1015_19
  simp only [← c62823, ← c62824, ← c62825] at e_1015_19
  have hr := e_1015_19
  linear_combination hr

theorem publicBatchWrapper86_f16567 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1016 3) = a (.wire 87 55) * a (.virt 17053) := by
  have c62826 := (publicBatchWrapper86_copies1963 a h).2.2.2.2.2.2.2.2.2.2.1
  have c62827 := (publicBatchWrapper86_copies1963 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c62828 := (publicBatchWrapper86_copies1963 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1016_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1016 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1016_0
  simp only [← c62826, ← c62827, ← c62828] at e_1016_0
  have hr := e_1016_0
  linear_combination hr

theorem publicBatchWrapper86_f16568 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1016 7) = a (.wire 87 55) * a (.virt 17054) := by
  have c62829 := (publicBatchWrapper86_copies1963 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62830 := (publicBatchWrapper86_copies1963 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62831 := (publicBatchWrapper86_copies1963 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1016_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1016 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1016_1
  simp only [← c62829, ← c62830, ← c62831] at e_1016_1
  have hr := e_1016_1
  linear_combination hr

theorem publicBatchWrapper86_f16569 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1016 11) = a (.wire 87 55) * a (.virt 17055) := by
  have c62832 := (publicBatchWrapper86_copies1963 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62833 := (publicBatchWrapper86_copies1963 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62834 := (publicBatchWrapper86_copies1963 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1016_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1016 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1016_2
  simp only [← c62832, ← c62833, ← c62834] at e_1016_2
  have hr := e_1016_2
  linear_combination hr

theorem publicBatchWrapper86_f16570 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1016 15) = a (.wire 87 55) * a (.virt 17056) := by
  have c62835 := (publicBatchWrapper86_copies1963 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62836 := (publicBatchWrapper86_copies1963 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62837 := (publicBatchWrapper86_copies1963 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1016_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1016 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1016_3
  simp only [← c62835, ← c62836, ← c62837] at e_1016_3
  have hr := e_1016_3
  linear_combination hr

theorem publicBatchWrapper86_f16571 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1016 19) = a (.wire 87 55) * a (.virt 17057) := by
  have c62838 := (publicBatchWrapper86_copies1963 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62839 := (publicBatchWrapper86_copies1963 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62840 := (publicBatchWrapper86_copies1963 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1016_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1016 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1016_4
  simp only [← c62838, ← c62839, ← c62840] at e_1016_4
  have hr := e_1016_4
  linear_combination hr

theorem publicBatchWrapper86_f16572 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1016 23) = a (.wire 87 55) * a (.virt 17058) := by
  have c62841 := (publicBatchWrapper86_copies1963 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62842 := (publicBatchWrapper86_copies1963 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62843 := (publicBatchWrapper86_copies1963 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1016_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1016 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1016_5
  simp only [← c62841, ← c62842, ← c62843] at e_1016_5
  have hr := e_1016_5
  linear_combination hr

theorem publicBatchWrapper86_f16573 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1016 27) = a (.wire 87 55) * a (.virt 17059) := by
  have c62844 := (publicBatchWrapper86_copies1963 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62845 := (publicBatchWrapper86_copies1963 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62846 := (publicBatchWrapper86_copies1963 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1016_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1016 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1016_6
  simp only [← c62844, ← c62845, ← c62846] at e_1016_6
  have hr := e_1016_6
  linear_combination hr

theorem publicBatchWrapper86_f16574 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1016 31) = a (.wire 87 55) * a (.virt 17060) := by
  have c62847 := (publicBatchWrapper86_copies1963 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c62848 := (publicBatchWrapper86_copies1964 a h).1
  have c62849 := (publicBatchWrapper86_copies1964 a h).2.1
  have e_1016_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1016 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1016_7
  simp only [← c62847, ← c62848, ← c62849] at e_1016_7
  have hr := e_1016_7
  linear_combination hr

theorem publicBatchWrapper86_f16575 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1016 35) = a (.wire 87 55) * a (.virt 17061) := by
  have c62850 := (publicBatchWrapper86_copies1964 a h).2.2.1
  have c62851 := (publicBatchWrapper86_copies1964 a h).2.2.2.1
  have c62852 := (publicBatchWrapper86_copies1964 a h).2.2.2.2.1
  have e_1016_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1016 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1016_8
  simp only [← c62850, ← c62851, ← c62852] at e_1016_8
  have hr := e_1016_8
  linear_combination hr

theorem publicBatchWrapper86_f16576 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1016 39) = a (.wire 87 55) * a (.virt 17062) := by
  have c62853 := (publicBatchWrapper86_copies1964 a h).2.2.2.2.2.1
  have c62854 := (publicBatchWrapper86_copies1964 a h).2.2.2.2.2.2.1
  have c62855 := (publicBatchWrapper86_copies1964 a h).2.2.2.2.2.2.2.1
  have e_1016_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1016 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1016_9
  simp only [← c62853, ← c62854, ← c62855] at e_1016_9
  have hr := e_1016_9
  linear_combination hr

theorem publicBatchWrapper86_f16577 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1016 43) = a (.wire 87 55) * a (.virt 17063) := by
  have c62856 := (publicBatchWrapper86_copies1964 a h).2.2.2.2.2.2.2.2.1
  have c62857 := (publicBatchWrapper86_copies1964 a h).2.2.2.2.2.2.2.2.2.1
  have c62858 := (publicBatchWrapper86_copies1964 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1016_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1016 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1016_10
  simp only [← c62856, ← c62857, ← c62858] at e_1016_10
  have hr := e_1016_10
  linear_combination hr

theorem publicBatchWrapper86_f16578 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1016 47) = a (.wire 87 55) * a (.virt 17064) := by
  have c62859 := (publicBatchWrapper86_copies1964 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c62860 := (publicBatchWrapper86_copies1964 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62861 := (publicBatchWrapper86_copies1964 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1016_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1016 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1016_11
  simp only [← c62859, ← c62860, ← c62861] at e_1016_11
  have hr := e_1016_11
  linear_combination hr

theorem publicBatchWrapper86_f16579 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1016 51) = a (.wire 87 55) * a (.virt 17065) := by
  have c62862 := (publicBatchWrapper86_copies1964 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62863 := (publicBatchWrapper86_copies1964 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62864 := (publicBatchWrapper86_copies1964 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1016_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1016 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1016_12
  simp only [← c62862, ← c62863, ← c62864] at e_1016_12
  have hr := e_1016_12
  linear_combination hr

theorem publicBatchWrapper86_f16580 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1016 55) = a (.wire 87 55) * a (.virt 17066) := by
  have c62865 := (publicBatchWrapper86_copies1964 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62866 := (publicBatchWrapper86_copies1964 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62867 := (publicBatchWrapper86_copies1964 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1016_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1016 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1016_13
  simp only [← c62865, ← c62866, ← c62867] at e_1016_13
  have hr := e_1016_13
  linear_combination hr

theorem publicBatchWrapper86_f16581 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1016 59) = a (.wire 87 55) * a (.virt 17067) := by
  have c62868 := (publicBatchWrapper86_copies1964 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62869 := (publicBatchWrapper86_copies1964 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62870 := (publicBatchWrapper86_copies1964 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1016_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1016 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1016_14
  simp only [← c62868, ← c62869, ← c62870] at e_1016_14
  have hr := e_1016_14
  linear_combination hr

theorem publicBatchWrapper86_f16582 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1016 63) = a (.wire 87 55) * a (.virt 17068) := by
  have c62871 := (publicBatchWrapper86_copies1964 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62872 := (publicBatchWrapper86_copies1964 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62873 := (publicBatchWrapper86_copies1964 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1016_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1016 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1016_15
  simp only [← c62871, ← c62872, ← c62873] at e_1016_15
  have hr := e_1016_15
  linear_combination hr

theorem publicBatchWrapper86_f16583 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1016 67) = a (.wire 87 55) * a (.virt 17069) := by
  have c62874 := (publicBatchWrapper86_copies1964 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62875 := (publicBatchWrapper86_copies1964 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62876 := (publicBatchWrapper86_copies1964 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1016_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1016 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1016_16
  simp only [← c62874, ← c62875, ← c62876] at e_1016_16
  have hr := e_1016_16
  linear_combination hr

theorem publicBatchWrapper86_f16584 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1016 71) = a (.wire 87 55) * a (.virt 17070) := by
  have c62877 := (publicBatchWrapper86_copies1964 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62878 := (publicBatchWrapper86_copies1964 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62879 := (publicBatchWrapper86_copies1964 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1016_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1016 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1016_17
  simp only [← c62877, ← c62878, ← c62879] at e_1016_17
  have hr := e_1016_17
  linear_combination hr

theorem publicBatchWrapper86_f16585 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1016 75) = a (.wire 87 55) * a (.virt 17071) := by
  have c62880 := (publicBatchWrapper86_copies1965 a h).1
  have c62881 := (publicBatchWrapper86_copies1965 a h).2.1
  have c62882 := (publicBatchWrapper86_copies1965 a h).2.2.1
  have e_1016_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1016 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1016_18
  simp only [← c62880, ← c62881, ← c62882] at e_1016_18
  have hr := e_1016_18
  linear_combination hr

theorem publicBatchWrapper86_f16586 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1016 79) = a (.wire 87 55) * a (.virt 17072) := by
  have c62883 := (publicBatchWrapper86_copies1965 a h).2.2.2.1
  have c62884 := (publicBatchWrapper86_copies1965 a h).2.2.2.2.1
  have c62885 := (publicBatchWrapper86_copies1965 a h).2.2.2.2.2.1
  have e_1016_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1016 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1016_19
  simp only [← c62883, ← c62884, ← c62885] at e_1016_19
  have hr := e_1016_19
  linear_combination hr

theorem publicBatchWrapper86_f16587 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1017 3) = a (.wire 87 55) * a (.virt 17073) := by
  have c62886 := (publicBatchWrapper86_copies1965 a h).2.2.2.2.2.2.1
  have c62887 := (publicBatchWrapper86_copies1965 a h).2.2.2.2.2.2.2.1
  have c62888 := (publicBatchWrapper86_copies1965 a h).2.2.2.2.2.2.2.2.1
  have e_1017_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1017 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1017_0
  simp only [← c62886, ← c62887, ← c62888] at e_1017_0
  have hr := e_1017_0
  linear_combination hr

theorem publicBatchWrapper86_f16588 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1017 7) = a (.wire 87 55) * a (.virt 17074) := by
  have c62889 := (publicBatchWrapper86_copies1965 a h).2.2.2.2.2.2.2.2.2.1
  have c62890 := (publicBatchWrapper86_copies1965 a h).2.2.2.2.2.2.2.2.2.2.1
  have c62891 := (publicBatchWrapper86_copies1965 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1017_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1017 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1017_1
  simp only [← c62889, ← c62890, ← c62891] at e_1017_1
  have hr := e_1017_1
  linear_combination hr

theorem publicBatchWrapper86_f16589 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1017 11) = a (.wire 87 55) * a (.virt 17075) := by
  have c62892 := (publicBatchWrapper86_copies1965 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62893 := (publicBatchWrapper86_copies1965 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62894 := (publicBatchWrapper86_copies1965 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1017_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1017 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1017_2
  simp only [← c62892, ← c62893, ← c62894] at e_1017_2
  have hr := e_1017_2
  linear_combination hr

theorem publicBatchWrapper86_f16590 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1017 15) = a (.wire 87 55) * a (.virt 17076) := by
  have c62895 := (publicBatchWrapper86_copies1965 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62896 := (publicBatchWrapper86_copies1965 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62897 := (publicBatchWrapper86_copies1965 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1017_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1017 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1017_3
  simp only [← c62895, ← c62896, ← c62897] at e_1017_3
  have hr := e_1017_3
  linear_combination hr

theorem publicBatchWrapper86_f16591 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1017 19) = a (.wire 87 55) * a (.virt 17077) := by
  have c62898 := (publicBatchWrapper86_copies1965 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62899 := (publicBatchWrapper86_copies1965 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62900 := (publicBatchWrapper86_copies1965 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1017_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1017 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1017_4
  simp only [← c62898, ← c62899, ← c62900] at e_1017_4
  have hr := e_1017_4
  linear_combination hr

theorem publicBatchWrapper86_f16592 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1017 23) = a (.wire 87 55) * a (.virt 17078) := by
  have c62901 := (publicBatchWrapper86_copies1965 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62902 := (publicBatchWrapper86_copies1965 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62903 := (publicBatchWrapper86_copies1965 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1017_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1017 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1017_5
  simp only [← c62901, ← c62902, ← c62903] at e_1017_5
  have hr := e_1017_5
  linear_combination hr

theorem publicBatchWrapper86_f16593 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1017 27) = a (.wire 87 55) * a (.virt 17079) := by
  have c62904 := (publicBatchWrapper86_copies1965 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62905 := (publicBatchWrapper86_copies1965 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62906 := (publicBatchWrapper86_copies1965 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1017_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1017 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1017_6
  simp only [← c62904, ← c62905, ← c62906] at e_1017_6
  have hr := e_1017_6
  linear_combination hr

theorem publicBatchWrapper86_f16594 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1017 31) = a (.wire 87 55) * a (.virt 17080) := by
  have c62907 := (publicBatchWrapper86_copies1965 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62908 := (publicBatchWrapper86_copies1965 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62909 := (publicBatchWrapper86_copies1965 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1017_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1017 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1017_7
  simp only [← c62907, ← c62908, ← c62909] at e_1017_7
  have hr := e_1017_7
  linear_combination hr

theorem publicBatchWrapper86_f16595 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1017 35) = a (.wire 87 55) * a (.virt 17081) := by
  have c62910 := (publicBatchWrapper86_copies1965 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62911 := (publicBatchWrapper86_copies1965 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c62912 := (publicBatchWrapper86_copies1966 a h).1
  have e_1017_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1017 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1017_8
  simp only [← c62910, ← c62911, ← c62912] at e_1017_8
  have hr := e_1017_8
  linear_combination hr

theorem publicBatchWrapper86_f16596 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1017 39) = a (.wire 87 55) * a (.virt 17082) := by
  have c62913 := (publicBatchWrapper86_copies1966 a h).2.1
  have c62914 := (publicBatchWrapper86_copies1966 a h).2.2.1
  have c62915 := (publicBatchWrapper86_copies1966 a h).2.2.2.1
  have e_1017_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1017 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1017_9
  simp only [← c62913, ← c62914, ← c62915] at e_1017_9
  have hr := e_1017_9
  linear_combination hr

theorem publicBatchWrapper86_f16597 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1017 43) = a (.wire 87 55) * a (.virt 17083) := by
  have c62916 := (publicBatchWrapper86_copies1966 a h).2.2.2.2.1
  have c62917 := (publicBatchWrapper86_copies1966 a h).2.2.2.2.2.1
  have c62918 := (publicBatchWrapper86_copies1966 a h).2.2.2.2.2.2.1
  have e_1017_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1017 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1017_10
  simp only [← c62916, ← c62917, ← c62918] at e_1017_10
  have hr := e_1017_10
  linear_combination hr

theorem publicBatchWrapper86_f16598 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1017 47) = a (.wire 87 55) * a (.virt 17084) := by
  have c62919 := (publicBatchWrapper86_copies1966 a h).2.2.2.2.2.2.2.1
  have c62920 := (publicBatchWrapper86_copies1966 a h).2.2.2.2.2.2.2.2.1
  have c62921 := (publicBatchWrapper86_copies1966 a h).2.2.2.2.2.2.2.2.2.1
  have e_1017_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1017 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1017_11
  simp only [← c62919, ← c62920, ← c62921] at e_1017_11
  have hr := e_1017_11
  linear_combination hr

theorem publicBatchWrapper86_f16599 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1017 51) = a (.wire 87 55) * a (.virt 17085) := by
  have c62922 := (publicBatchWrapper86_copies1966 a h).2.2.2.2.2.2.2.2.2.2.1
  have c62923 := (publicBatchWrapper86_copies1966 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c62924 := (publicBatchWrapper86_copies1966 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1017_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1017 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1017_12
  simp only [← c62922, ← c62923, ← c62924] at e_1017_12
  have hr := e_1017_12
  linear_combination hr

theorem publicBatchWrapper86_f16600 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1017 55) = a (.wire 87 55) * a (.virt 17086) := by
  have c62925 := (publicBatchWrapper86_copies1966 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62926 := (publicBatchWrapper86_copies1966 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62927 := (publicBatchWrapper86_copies1966 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1017_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1017 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1017_13
  simp only [← c62925, ← c62926, ← c62927] at e_1017_13
  have hr := e_1017_13
  linear_combination hr

theorem publicBatchWrapper86_f16601 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1017 59) = a (.wire 87 55) * a (.virt 17087) := by
  have c62928 := (publicBatchWrapper86_copies1966 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62929 := (publicBatchWrapper86_copies1966 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62930 := (publicBatchWrapper86_copies1966 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1017_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1017 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1017_14
  simp only [← c62928, ← c62929, ← c62930] at e_1017_14
  have hr := e_1017_14
  linear_combination hr

theorem publicBatchWrapper86_f16602 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1017 63) = a (.wire 87 55) * a (.virt 17088) := by
  have c62931 := (publicBatchWrapper86_copies1966 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62932 := (publicBatchWrapper86_copies1966 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62933 := (publicBatchWrapper86_copies1966 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1017_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1017 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1017_15
  simp only [← c62931, ← c62932, ← c62933] at e_1017_15
  have hr := e_1017_15
  linear_combination hr

theorem publicBatchWrapper86_f16603 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1017 67) = a (.wire 87 55) * a (.virt 17089) := by
  have c62934 := (publicBatchWrapper86_copies1966 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62935 := (publicBatchWrapper86_copies1966 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62936 := (publicBatchWrapper86_copies1966 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1017_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1017 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1017_16
  simp only [← c62934, ← c62935, ← c62936] at e_1017_16
  have hr := e_1017_16
  linear_combination hr

theorem publicBatchWrapper86_f16604 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1017 71) = a (.wire 87 55) * a (.virt 17090) := by
  have c62937 := (publicBatchWrapper86_copies1966 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62938 := (publicBatchWrapper86_copies1966 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62939 := (publicBatchWrapper86_copies1966 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1017_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1017 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1017_17
  simp only [← c62937, ← c62938, ← c62939] at e_1017_17
  have hr := e_1017_17
  linear_combination hr

theorem publicBatchWrapper86_f16605 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1017 75) = a (.wire 87 55) * a (.virt 17091) := by
  have c62940 := (publicBatchWrapper86_copies1966 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62941 := (publicBatchWrapper86_copies1966 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62942 := (publicBatchWrapper86_copies1966 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1017_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1017 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1017_18
  simp only [← c62940, ← c62941, ← c62942] at e_1017_18
  have hr := e_1017_18
  linear_combination hr

theorem publicBatchWrapper86_f16606 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1017 79) = a (.wire 87 55) * a (.virt 17092) := by
  have c62943 := (publicBatchWrapper86_copies1966 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c62944 := (publicBatchWrapper86_copies1967 a h).1
  have c62945 := (publicBatchWrapper86_copies1967 a h).2.1
  have e_1017_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1017 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1017_19
  simp only [← c62943, ← c62944, ← c62945] at e_1017_19
  have hr := e_1017_19
  linear_combination hr

theorem publicBatchWrapper86_f16607 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1018 3) = a (.wire 87 55) * a (.virt 17093) := by
  have c62946 := (publicBatchWrapper86_copies1967 a h).2.2.1
  have c62947 := (publicBatchWrapper86_copies1967 a h).2.2.2.1
  have c62948 := (publicBatchWrapper86_copies1967 a h).2.2.2.2.1
  have e_1018_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1018 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1018_0
  simp only [← c62946, ← c62947, ← c62948] at e_1018_0
  have hr := e_1018_0
  linear_combination hr

theorem publicBatchWrapper86_f16608 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1018 7) = a (.wire 87 55) * a (.virt 17094) := by
  have c62949 := (publicBatchWrapper86_copies1967 a h).2.2.2.2.2.1
  have c62950 := (publicBatchWrapper86_copies1967 a h).2.2.2.2.2.2.1
  have c62951 := (publicBatchWrapper86_copies1967 a h).2.2.2.2.2.2.2.1
  have e_1018_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1018 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1018_1
  simp only [← c62949, ← c62950, ← c62951] at e_1018_1
  have hr := e_1018_1
  linear_combination hr

theorem publicBatchWrapper86_f16609 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1018 11) = a (.wire 87 55) * a (.virt 17095) := by
  have c62952 := (publicBatchWrapper86_copies1967 a h).2.2.2.2.2.2.2.2.1
  have c62953 := (publicBatchWrapper86_copies1967 a h).2.2.2.2.2.2.2.2.2.1
  have c62954 := (publicBatchWrapper86_copies1967 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1018_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1018 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1018_2
  simp only [← c62952, ← c62953, ← c62954] at e_1018_2
  have hr := e_1018_2
  linear_combination hr

theorem publicBatchWrapper86_f16610 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1018 15) = a (.wire 87 55) * a (.virt 17096) := by
  have c62955 := (publicBatchWrapper86_copies1967 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c62956 := (publicBatchWrapper86_copies1967 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62957 := (publicBatchWrapper86_copies1967 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1018_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1018 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1018_3
  simp only [← c62955, ← c62956, ← c62957] at e_1018_3
  have hr := e_1018_3
  linear_combination hr

theorem publicBatchWrapper86_f16611 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1018 19) = a (.wire 87 55) * a (.virt 17097) := by
  have c62958 := (publicBatchWrapper86_copies1967 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62959 := (publicBatchWrapper86_copies1967 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62960 := (publicBatchWrapper86_copies1967 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1018_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1018 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1018_4
  simp only [← c62958, ← c62959, ← c62960] at e_1018_4
  have hr := e_1018_4
  linear_combination hr

theorem publicBatchWrapper86_f16612 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1018 23) = a (.wire 87 55) * a (.virt 17098) := by
  have c62961 := (publicBatchWrapper86_copies1967 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62962 := (publicBatchWrapper86_copies1967 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62963 := (publicBatchWrapper86_copies1967 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1018_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1018 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1018_5
  simp only [← c62961, ← c62962, ← c62963] at e_1018_5
  have hr := e_1018_5
  linear_combination hr

theorem publicBatchWrapper86_f16613 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1018 27) = a (.wire 87 55) * a (.virt 17099) := by
  have c62964 := (publicBatchWrapper86_copies1967 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62965 := (publicBatchWrapper86_copies1967 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62966 := (publicBatchWrapper86_copies1967 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1018_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1018 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1018_6
  simp only [← c62964, ← c62965, ← c62966] at e_1018_6
  have hr := e_1018_6
  linear_combination hr

theorem publicBatchWrapper86_f16614 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1018 31) = a (.wire 87 55) * a (.virt 17100) := by
  have c62967 := (publicBatchWrapper86_copies1967 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62968 := (publicBatchWrapper86_copies1967 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62969 := (publicBatchWrapper86_copies1967 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1018_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1018 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1018_7
  simp only [← c62967, ← c62968, ← c62969] at e_1018_7
  have hr := e_1018_7
  linear_combination hr

theorem publicBatchWrapper86_f16615 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1018 35) = a (.wire 87 55) * a (.virt 17101) := by
  have c62970 := (publicBatchWrapper86_copies1967 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62971 := (publicBatchWrapper86_copies1967 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62972 := (publicBatchWrapper86_copies1967 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1018_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1018 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1018_8
  simp only [← c62970, ← c62971, ← c62972] at e_1018_8
  have hr := e_1018_8
  linear_combination hr

theorem publicBatchWrapper86_f16616 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1018 39) = a (.wire 87 55) * a (.virt 17102) := by
  have c62973 := (publicBatchWrapper86_copies1967 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62974 := (publicBatchWrapper86_copies1967 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62975 := (publicBatchWrapper86_copies1967 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1018_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1018 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1018_9
  simp only [← c62973, ← c62974, ← c62975] at e_1018_9
  have hr := e_1018_9
  linear_combination hr

theorem publicBatchWrapper86_f16617 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1018 43) = a (.wire 87 55) * a (.virt 17103) := by
  have c62976 := (publicBatchWrapper86_copies1968 a h).1
  have c62977 := (publicBatchWrapper86_copies1968 a h).2.1
  have c62978 := (publicBatchWrapper86_copies1968 a h).2.2.1
  have e_1018_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1018 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1018_10
  simp only [← c62976, ← c62977, ← c62978] at e_1018_10
  have hr := e_1018_10
  linear_combination hr

theorem publicBatchWrapper86_f16618 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1018 47) = a (.wire 87 55) * a (.virt 17104) := by
  have c62979 := (publicBatchWrapper86_copies1968 a h).2.2.2.1
  have c62980 := (publicBatchWrapper86_copies1968 a h).2.2.2.2.1
  have c62981 := (publicBatchWrapper86_copies1968 a h).2.2.2.2.2.1
  have e_1018_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1018 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1018_11
  simp only [← c62979, ← c62980, ← c62981] at e_1018_11
  have hr := e_1018_11
  linear_combination hr

theorem publicBatchWrapper86_f16619 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1018 51) = a (.wire 87 55) * a (.virt 17105) := by
  have c62982 := (publicBatchWrapper86_copies1968 a h).2.2.2.2.2.2.1
  have c62983 := (publicBatchWrapper86_copies1968 a h).2.2.2.2.2.2.2.1
  have c62984 := (publicBatchWrapper86_copies1968 a h).2.2.2.2.2.2.2.2.1
  have e_1018_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1018 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1018_12
  simp only [← c62982, ← c62983, ← c62984] at e_1018_12
  have hr := e_1018_12
  linear_combination hr

theorem publicBatchWrapper86_f16620 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1018 55) = a (.wire 87 55) * a (.virt 17106) := by
  have c62985 := (publicBatchWrapper86_copies1968 a h).2.2.2.2.2.2.2.2.2.1
  have c62986 := (publicBatchWrapper86_copies1968 a h).2.2.2.2.2.2.2.2.2.2.1
  have c62987 := (publicBatchWrapper86_copies1968 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1018_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1018 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1018_13
  simp only [← c62985, ← c62986, ← c62987] at e_1018_13
  have hr := e_1018_13
  linear_combination hr

theorem publicBatchWrapper86_f16621 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1018 59) = a (.wire 87 55) * a (.virt 17107) := by
  have c62988 := (publicBatchWrapper86_copies1968 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62989 := (publicBatchWrapper86_copies1968 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62990 := (publicBatchWrapper86_copies1968 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1018_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1018 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1018_14
  simp only [← c62988, ← c62989, ← c62990] at e_1018_14
  have hr := e_1018_14
  linear_combination hr

theorem publicBatchWrapper86_f16622 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1018 63) = a (.wire 87 55) * a (.virt 17108) := by
  have c62991 := (publicBatchWrapper86_copies1968 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62992 := (publicBatchWrapper86_copies1968 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62993 := (publicBatchWrapper86_copies1968 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1018_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1018 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1018_15
  simp only [← c62991, ← c62992, ← c62993] at e_1018_15
  have hr := e_1018_15
  linear_combination hr

theorem publicBatchWrapper86_f16623 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1018 67) = a (.wire 87 55) * a (.virt 17109) := by
  have c62994 := (publicBatchWrapper86_copies1968 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62995 := (publicBatchWrapper86_copies1968 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62996 := (publicBatchWrapper86_copies1968 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1018_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1018 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1018_16
  simp only [← c62994, ← c62995, ← c62996] at e_1018_16
  have hr := e_1018_16
  linear_combination hr

theorem publicBatchWrapper86_f16624 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1018 71) = a (.wire 87 55) * a (.virt 17110) := by
  have c62997 := (publicBatchWrapper86_copies1968 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62998 := (publicBatchWrapper86_copies1968 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c62999 := (publicBatchWrapper86_copies1968 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1018_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1018 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1018_17
  simp only [← c62997, ← c62998, ← c62999] at e_1018_17
  have hr := e_1018_17
  linear_combination hr

theorem publicBatchWrapper86_f16625 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1018 75) = a (.wire 87 55) * a (.virt 17111) := by
  have c63000 := (publicBatchWrapper86_copies1968 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63001 := (publicBatchWrapper86_copies1968 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63002 := (publicBatchWrapper86_copies1968 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1018_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1018 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1018_18
  simp only [← c63000, ← c63001, ← c63002] at e_1018_18
  have hr := e_1018_18
  linear_combination hr

theorem publicBatchWrapper86_f16626 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1018 79) = a (.wire 87 55) * a (.virt 17112) := by
  have c63003 := (publicBatchWrapper86_copies1968 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63004 := (publicBatchWrapper86_copies1968 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63005 := (publicBatchWrapper86_copies1968 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1018_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1018 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1018_19
  simp only [← c63003, ← c63004, ← c63005] at e_1018_19
  have hr := e_1018_19
  linear_combination hr

theorem publicBatchWrapper86_f16627 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1019 3) = a (.wire 87 55) * a (.virt 17113) := by
  have c63006 := (publicBatchWrapper86_copies1968 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63007 := (publicBatchWrapper86_copies1968 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c63008 := (publicBatchWrapper86_copies1969 a h).1
  have e_1019_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1019 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1019_0
  simp only [← c63006, ← c63007, ← c63008] at e_1019_0
  have hr := e_1019_0
  linear_combination hr

theorem publicBatchWrapper86_f16628 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1019 7) = a (.wire 87 55) * a (.virt 17114) := by
  have c63009 := (publicBatchWrapper86_copies1969 a h).2.1
  have c63010 := (publicBatchWrapper86_copies1969 a h).2.2.1
  have c63011 := (publicBatchWrapper86_copies1969 a h).2.2.2.1
  have e_1019_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1019 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1019_1
  simp only [← c63009, ← c63010, ← c63011] at e_1019_1
  have hr := e_1019_1
  linear_combination hr

theorem publicBatchWrapper86_f16629 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1019 11) = a (.wire 87 55) * a (.virt 17115) := by
  have c63012 := (publicBatchWrapper86_copies1969 a h).2.2.2.2.1
  have c63013 := (publicBatchWrapper86_copies1969 a h).2.2.2.2.2.1
  have c63014 := (publicBatchWrapper86_copies1969 a h).2.2.2.2.2.2.1
  have e_1019_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1019 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1019_2
  simp only [← c63012, ← c63013, ← c63014] at e_1019_2
  have hr := e_1019_2
  linear_combination hr

theorem publicBatchWrapper86_f16630 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1019 15) = a (.wire 87 55) * a (.virt 17116) := by
  have c63015 := (publicBatchWrapper86_copies1969 a h).2.2.2.2.2.2.2.1
  have c63016 := (publicBatchWrapper86_copies1969 a h).2.2.2.2.2.2.2.2.1
  have c63017 := (publicBatchWrapper86_copies1969 a h).2.2.2.2.2.2.2.2.2.1
  have e_1019_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1019 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1019_3
  simp only [← c63015, ← c63016, ← c63017] at e_1019_3
  have hr := e_1019_3
  linear_combination hr

theorem publicBatchWrapper86_f16631 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1019 19) = a (.wire 87 55) * a (.virt 17117) := by
  have c63018 := (publicBatchWrapper86_copies1969 a h).2.2.2.2.2.2.2.2.2.2.1
  have c63019 := (publicBatchWrapper86_copies1969 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c63020 := (publicBatchWrapper86_copies1969 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1019_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1019 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1019_4
  simp only [← c63018, ← c63019, ← c63020] at e_1019_4
  have hr := e_1019_4
  linear_combination hr

theorem publicBatchWrapper86_f16632 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1019 23) = a (.wire 87 55) * a (.virt 17118) := by
  have c63021 := (publicBatchWrapper86_copies1969 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63022 := (publicBatchWrapper86_copies1969 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63023 := (publicBatchWrapper86_copies1969 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1019_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1019 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1019_5
  simp only [← c63021, ← c63022, ← c63023] at e_1019_5
  have hr := e_1019_5
  linear_combination hr

theorem publicBatchWrapper86_f16633 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1019 27) = a (.wire 87 55) * a (.virt 17119) := by
  have c63024 := (publicBatchWrapper86_copies1969 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63025 := (publicBatchWrapper86_copies1969 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63026 := (publicBatchWrapper86_copies1969 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1019_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1019 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1019_6
  simp only [← c63024, ← c63025, ← c63026] at e_1019_6
  have hr := e_1019_6
  linear_combination hr

theorem publicBatchWrapper86_f16634 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1019 31) = a (.wire 87 55) * a (.virt 17120) := by
  have c63027 := (publicBatchWrapper86_copies1969 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63028 := (publicBatchWrapper86_copies1969 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63029 := (publicBatchWrapper86_copies1969 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1019_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1019 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1019_7
  simp only [← c63027, ← c63028, ← c63029] at e_1019_7
  have hr := e_1019_7
  linear_combination hr

theorem publicBatchWrapper86_f16635 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1019 35) = a (.wire 87 55) * a (.virt 17121) := by
  have c63030 := (publicBatchWrapper86_copies1969 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63031 := (publicBatchWrapper86_copies1969 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63032 := (publicBatchWrapper86_copies1969 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1019_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1019 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1019_8
  simp only [← c63030, ← c63031, ← c63032] at e_1019_8
  have hr := e_1019_8
  linear_combination hr

theorem publicBatchWrapper86_f16636 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1019 39) = a (.wire 87 55) * a (.virt 17122) := by
  have c63033 := (publicBatchWrapper86_copies1969 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63034 := (publicBatchWrapper86_copies1969 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63035 := (publicBatchWrapper86_copies1969 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1019_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1019 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1019_9
  simp only [← c63033, ← c63034, ← c63035] at e_1019_9
  have hr := e_1019_9
  linear_combination hr

theorem publicBatchWrapper86_f16637 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1019 43) = a (.wire 87 55) * a (.virt 17123) := by
  have c63036 := (publicBatchWrapper86_copies1969 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63037 := (publicBatchWrapper86_copies1969 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63038 := (publicBatchWrapper86_copies1969 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1019_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1019 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1019_10
  simp only [← c63036, ← c63037, ← c63038] at e_1019_10
  have hr := e_1019_10
  linear_combination hr

theorem publicBatchWrapper86_f16638 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1019 47) = a (.wire 87 55) * a (.virt 17124) := by
  have c63039 := (publicBatchWrapper86_copies1969 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c63040 := (publicBatchWrapper86_copies1970 a h).1
  have c63041 := (publicBatchWrapper86_copies1970 a h).2.1
  have e_1019_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1019 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1019_11
  simp only [← c63039, ← c63040, ← c63041] at e_1019_11
  have hr := e_1019_11
  linear_combination hr

theorem publicBatchWrapper86_f16639 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1019 51) = a (.wire 87 55) * a (.virt 17125) := by
  have c63042 := (publicBatchWrapper86_copies1970 a h).2.2.1
  have c63043 := (publicBatchWrapper86_copies1970 a h).2.2.2.1
  have c63044 := (publicBatchWrapper86_copies1970 a h).2.2.2.2.1
  have e_1019_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1019 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1019_12
  simp only [← c63042, ← c63043, ← c63044] at e_1019_12
  have hr := e_1019_12
  linear_combination hr

theorem publicBatchWrapper86_f16640 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1019 55) = a (.wire 87 55) * a (.virt 17126) := by
  have c63045 := (publicBatchWrapper86_copies1970 a h).2.2.2.2.2.1
  have c63046 := (publicBatchWrapper86_copies1970 a h).2.2.2.2.2.2.1
  have c63047 := (publicBatchWrapper86_copies1970 a h).2.2.2.2.2.2.2.1
  have e_1019_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1019 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1019_13
  simp only [← c63045, ← c63046, ← c63047] at e_1019_13
  have hr := e_1019_13
  linear_combination hr

theorem publicBatchWrapper86_f16641 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1019 59) = a (.wire 87 55) * a (.virt 17127) := by
  have c63048 := (publicBatchWrapper86_copies1970 a h).2.2.2.2.2.2.2.2.1
  have c63049 := (publicBatchWrapper86_copies1970 a h).2.2.2.2.2.2.2.2.2.1
  have c63050 := (publicBatchWrapper86_copies1970 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1019_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1019 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1019_14
  simp only [← c63048, ← c63049, ← c63050] at e_1019_14
  have hr := e_1019_14
  linear_combination hr

theorem publicBatchWrapper86_f16642 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1019 63) = a (.wire 87 55) * a (.virt 17128) := by
  have c63051 := (publicBatchWrapper86_copies1970 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c63052 := (publicBatchWrapper86_copies1970 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63053 := (publicBatchWrapper86_copies1970 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1019_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1019 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1019_15
  simp only [← c63051, ← c63052, ← c63053] at e_1019_15
  have hr := e_1019_15
  linear_combination hr

theorem publicBatchWrapper86_f16643 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1019 67) = a (.wire 87 55) * a (.virt 17129) := by
  have c63054 := (publicBatchWrapper86_copies1970 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63055 := (publicBatchWrapper86_copies1970 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63056 := (publicBatchWrapper86_copies1970 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1019_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1019 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1019_16
  simp only [← c63054, ← c63055, ← c63056] at e_1019_16
  have hr := e_1019_16
  linear_combination hr

theorem publicBatchWrapper86_f16644 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1019 71) = a (.wire 87 55) * a (.virt 17130) := by
  have c63057 := (publicBatchWrapper86_copies1970 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63058 := (publicBatchWrapper86_copies1970 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63059 := (publicBatchWrapper86_copies1970 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1019_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1019 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1019_17
  simp only [← c63057, ← c63058, ← c63059] at e_1019_17
  have hr := e_1019_17
  linear_combination hr

theorem publicBatchWrapper86_f16645 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1019 75) = a (.wire 87 55) * a (.virt 17131) := by
  have c63060 := (publicBatchWrapper86_copies1970 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63061 := (publicBatchWrapper86_copies1970 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63062 := (publicBatchWrapper86_copies1970 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1019_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1019 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1019_18
  simp only [← c63060, ← c63061, ← c63062] at e_1019_18
  have hr := e_1019_18
  linear_combination hr

theorem publicBatchWrapper86_f16646 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1019 79) = a (.wire 87 55) * a (.virt 17132) := by
  have c63063 := (publicBatchWrapper86_copies1970 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63064 := (publicBatchWrapper86_copies1970 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63065 := (publicBatchWrapper86_copies1970 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1019_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1019 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1019_19
  simp only [← c63063, ← c63064, ← c63065] at e_1019_19
  have hr := e_1019_19
  linear_combination hr

theorem publicBatchWrapper86_f16647 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1020 3) = a (.wire 87 55) * a (.virt 17133) := by
  have c63066 := (publicBatchWrapper86_copies1970 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63067 := (publicBatchWrapper86_copies1970 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63068 := (publicBatchWrapper86_copies1970 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1020_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1020 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1020_0
  simp only [← c63066, ← c63067, ← c63068] at e_1020_0
  have hr := e_1020_0
  linear_combination hr

theorem publicBatchWrapper86_f16648 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1020 7) = a (.wire 87 55) * a (.virt 17134) := by
  have c63069 := (publicBatchWrapper86_copies1970 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63070 := (publicBatchWrapper86_copies1970 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63071 := (publicBatchWrapper86_copies1970 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1020_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1020 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1020_1
  simp only [← c63069, ← c63070, ← c63071] at e_1020_1
  have hr := e_1020_1
  linear_combination hr

theorem publicBatchWrapper86_f16649 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1020 11) = a (.wire 87 55) * a (.virt 17135) := by
  have c63072 := (publicBatchWrapper86_copies1971 a h).1
  have c63073 := (publicBatchWrapper86_copies1971 a h).2.1
  have c63074 := (publicBatchWrapper86_copies1971 a h).2.2.1
  have e_1020_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1020 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1020_2
  simp only [← c63072, ← c63073, ← c63074] at e_1020_2
  have hr := e_1020_2
  linear_combination hr

theorem publicBatchWrapper86_f16650 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1020 15) = a (.wire 87 55) * a (.virt 17136) := by
  have c63075 := (publicBatchWrapper86_copies1971 a h).2.2.2.1
  have c63076 := (publicBatchWrapper86_copies1971 a h).2.2.2.2.1
  have c63077 := (publicBatchWrapper86_copies1971 a h).2.2.2.2.2.1
  have e_1020_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1020 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1020_3
  simp only [← c63075, ← c63076, ← c63077] at e_1020_3
  have hr := e_1020_3
  linear_combination hr

theorem publicBatchWrapper86_f16651 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1020 19) = a (.wire 87 55) * a (.virt 17137) := by
  have c63078 := (publicBatchWrapper86_copies1971 a h).2.2.2.2.2.2.1
  have c63079 := (publicBatchWrapper86_copies1971 a h).2.2.2.2.2.2.2.1
  have c63080 := (publicBatchWrapper86_copies1971 a h).2.2.2.2.2.2.2.2.1
  have e_1020_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1020 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1020_4
  simp only [← c63078, ← c63079, ← c63080] at e_1020_4
  have hr := e_1020_4
  linear_combination hr

theorem publicBatchWrapper86_f16652 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1020 23) = a (.wire 87 55) * a (.virt 17138) := by
  have c63081 := (publicBatchWrapper86_copies1971 a h).2.2.2.2.2.2.2.2.2.1
  have c63082 := (publicBatchWrapper86_copies1971 a h).2.2.2.2.2.2.2.2.2.2.1
  have c63083 := (publicBatchWrapper86_copies1971 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1020_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1020 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1020_5
  simp only [← c63081, ← c63082, ← c63083] at e_1020_5
  have hr := e_1020_5
  linear_combination hr

theorem publicBatchWrapper86_f16653 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1020 27) = a (.wire 87 55) * a (.virt 17139) := by
  have c63084 := (publicBatchWrapper86_copies1971 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63085 := (publicBatchWrapper86_copies1971 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63086 := (publicBatchWrapper86_copies1971 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1020_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1020 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1020_6
  simp only [← c63084, ← c63085, ← c63086] at e_1020_6
  have hr := e_1020_6
  linear_combination hr

theorem publicBatchWrapper86_f16654 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1020 31) = a (.wire 87 55) * a (.virt 17140) := by
  have c63087 := (publicBatchWrapper86_copies1971 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63088 := (publicBatchWrapper86_copies1971 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63089 := (publicBatchWrapper86_copies1971 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1020_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1020 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1020_7
  simp only [← c63087, ← c63088, ← c63089] at e_1020_7
  have hr := e_1020_7
  linear_combination hr

theorem publicBatchWrapper86_f16655 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1020 35) = a (.wire 87 55) * a (.virt 17141) := by
  have c63090 := (publicBatchWrapper86_copies1971 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63091 := (publicBatchWrapper86_copies1971 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63092 := (publicBatchWrapper86_copies1971 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1020_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1020 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1020_8
  simp only [← c63090, ← c63091, ← c63092] at e_1020_8
  have hr := e_1020_8
  linear_combination hr

theorem publicBatchWrapper86_f16656 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1020 39) = a (.wire 87 55) * a (.virt 17142) := by
  have c63093 := (publicBatchWrapper86_copies1971 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63094 := (publicBatchWrapper86_copies1971 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63095 := (publicBatchWrapper86_copies1971 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1020_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1020 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1020_9
  simp only [← c63093, ← c63094, ← c63095] at e_1020_9
  have hr := e_1020_9
  linear_combination hr

theorem publicBatchWrapper86_f16657 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1020 43) = a (.wire 87 55) * a (.virt 17143) := by
  have c63096 := (publicBatchWrapper86_copies1971 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63097 := (publicBatchWrapper86_copies1971 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63098 := (publicBatchWrapper86_copies1971 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1020_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1020 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1020_10
  simp only [← c63096, ← c63097, ← c63098] at e_1020_10
  have hr := e_1020_10
  linear_combination hr

theorem publicBatchWrapper86_f16658 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1020 47) = a (.wire 87 55) * a (.virt 17144) := by
  have c63099 := (publicBatchWrapper86_copies1971 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63100 := (publicBatchWrapper86_copies1971 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63101 := (publicBatchWrapper86_copies1971 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1020_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1020 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1020_11
  simp only [← c63099, ← c63100, ← c63101] at e_1020_11
  have hr := e_1020_11
  linear_combination hr

theorem publicBatchWrapper86_f16659 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1020 51) = a (.wire 87 55) * a (.virt 17145) := by
  have c63102 := (publicBatchWrapper86_copies1971 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63103 := (publicBatchWrapper86_copies1971 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c63104 := (publicBatchWrapper86_copies1972 a h).1
  have e_1020_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1020 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1020_12
  simp only [← c63102, ← c63103, ← c63104] at e_1020_12
  have hr := e_1020_12
  linear_combination hr

theorem publicBatchWrapper86_f16660 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1020 55) = a (.wire 87 55) * a (.virt 17146) := by
  have c63105 := (publicBatchWrapper86_copies1972 a h).2.1
  have c63106 := (publicBatchWrapper86_copies1972 a h).2.2.1
  have c63107 := (publicBatchWrapper86_copies1972 a h).2.2.2.1
  have e_1020_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1020 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1020_13
  simp only [← c63105, ← c63106, ← c63107] at e_1020_13
  have hr := e_1020_13
  linear_combination hr

theorem publicBatchWrapper86_f16661 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1020 59) = a (.wire 87 55) * a (.virt 17147) := by
  have c63108 := (publicBatchWrapper86_copies1972 a h).2.2.2.2.1
  have c63109 := (publicBatchWrapper86_copies1972 a h).2.2.2.2.2.1
  have c63110 := (publicBatchWrapper86_copies1972 a h).2.2.2.2.2.2.1
  have e_1020_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1020 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1020_14
  simp only [← c63108, ← c63109, ← c63110] at e_1020_14
  have hr := e_1020_14
  linear_combination hr

theorem publicBatchWrapper86_f16662 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1020 63) = a (.wire 87 55) * a (.virt 17148) := by
  have c63111 := (publicBatchWrapper86_copies1972 a h).2.2.2.2.2.2.2.1
  have c63112 := (publicBatchWrapper86_copies1972 a h).2.2.2.2.2.2.2.2.1
  have c63113 := (publicBatchWrapper86_copies1972 a h).2.2.2.2.2.2.2.2.2.1
  have e_1020_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1020 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1020_15
  simp only [← c63111, ← c63112, ← c63113] at e_1020_15
  have hr := e_1020_15
  linear_combination hr

theorem publicBatchWrapper86_f16663 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1020 67) = a (.wire 87 55) * a (.virt 17149) := by
  have c63114 := (publicBatchWrapper86_copies1972 a h).2.2.2.2.2.2.2.2.2.2.1
  have c63115 := (publicBatchWrapper86_copies1972 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c63116 := (publicBatchWrapper86_copies1972 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1020_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1020 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1020_16
  simp only [← c63114, ← c63115, ← c63116] at e_1020_16
  have hr := e_1020_16
  linear_combination hr

theorem publicBatchWrapper86_f16664 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1020 71) = a (.wire 87 55) * a (.virt 17150) := by
  have c63117 := (publicBatchWrapper86_copies1972 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63118 := (publicBatchWrapper86_copies1972 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63119 := (publicBatchWrapper86_copies1972 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1020_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1020 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1020_17
  simp only [← c63117, ← c63118, ← c63119] at e_1020_17
  have hr := e_1020_17
  linear_combination hr

theorem publicBatchWrapper86_f16665 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1020 75) = a (.wire 87 55) * a (.virt 17151) := by
  have c63120 := (publicBatchWrapper86_copies1972 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63121 := (publicBatchWrapper86_copies1972 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63122 := (publicBatchWrapper86_copies1972 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1020_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1020 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1020_18
  simp only [← c63120, ← c63121, ← c63122] at e_1020_18
  have hr := e_1020_18
  linear_combination hr

theorem publicBatchWrapper86_f16666 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1020 79) = a (.wire 87 55) * a (.virt 17152) := by
  have c63123 := (publicBatchWrapper86_copies1972 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63124 := (publicBatchWrapper86_copies1972 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63125 := (publicBatchWrapper86_copies1972 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1020_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1020 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1020_19
  simp only [← c63123, ← c63124, ← c63125] at e_1020_19
  have hr := e_1020_19
  linear_combination hr

theorem publicBatchWrapper86_f16667 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1021 3) = a (.wire 87 55) * a (.virt 17153) := by
  have c63126 := (publicBatchWrapper86_copies1972 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63127 := (publicBatchWrapper86_copies1972 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63128 := (publicBatchWrapper86_copies1972 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1021_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1021 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1021_0
  simp only [← c63126, ← c63127, ← c63128] at e_1021_0
  have hr := e_1021_0
  linear_combination hr

theorem publicBatchWrapper86_f16668 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1021 7) = a (.wire 87 55) * a (.virt 17154) := by
  have c63129 := (publicBatchWrapper86_copies1972 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63130 := (publicBatchWrapper86_copies1972 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63131 := (publicBatchWrapper86_copies1972 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1021_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1021 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1021_1
  simp only [← c63129, ← c63130, ← c63131] at e_1021_1
  have hr := e_1021_1
  linear_combination hr

theorem publicBatchWrapper86_f16669 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1021 11) = a (.wire 87 55) * a (.virt 17155) := by
  have c63132 := (publicBatchWrapper86_copies1972 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63133 := (publicBatchWrapper86_copies1972 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63134 := (publicBatchWrapper86_copies1972 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1021_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1021 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1021_2
  simp only [← c63132, ← c63133, ← c63134] at e_1021_2
  have hr := e_1021_2
  linear_combination hr

theorem publicBatchWrapper86_f16670 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1021 15) = a (.wire 87 55) * a (.virt 17156) := by
  have c63135 := (publicBatchWrapper86_copies1972 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c63136 := (publicBatchWrapper86_copies1973 a h).1
  have c63137 := (publicBatchWrapper86_copies1973 a h).2.1
  have e_1021_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1021 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1021_3
  simp only [← c63135, ← c63136, ← c63137] at e_1021_3
  have hr := e_1021_3
  linear_combination hr

theorem publicBatchWrapper86_f16671 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1021 19) = a (.wire 87 55) * a (.virt 17157) := by
  have c63138 := (publicBatchWrapper86_copies1973 a h).2.2.1
  have c63139 := (publicBatchWrapper86_copies1973 a h).2.2.2.1
  have c63140 := (publicBatchWrapper86_copies1973 a h).2.2.2.2.1
  have e_1021_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1021 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1021_4
  simp only [← c63138, ← c63139, ← c63140] at e_1021_4
  have hr := e_1021_4
  linear_combination hr

theorem publicBatchWrapper86_f16672 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1021 23) = a (.wire 87 55) * a (.virt 17158) := by
  have c63141 := (publicBatchWrapper86_copies1973 a h).2.2.2.2.2.1
  have c63142 := (publicBatchWrapper86_copies1973 a h).2.2.2.2.2.2.1
  have c63143 := (publicBatchWrapper86_copies1973 a h).2.2.2.2.2.2.2.1
  have e_1021_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1021 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1021_5
  simp only [← c63141, ← c63142, ← c63143] at e_1021_5
  have hr := e_1021_5
  linear_combination hr

theorem publicBatchWrapper86_f16673 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1021 27) = a (.wire 87 55) * a (.virt 17159) := by
  have c63144 := (publicBatchWrapper86_copies1973 a h).2.2.2.2.2.2.2.2.1
  have c63145 := (publicBatchWrapper86_copies1973 a h).2.2.2.2.2.2.2.2.2.1
  have c63146 := (publicBatchWrapper86_copies1973 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1021_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1021 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1021_6
  simp only [← c63144, ← c63145, ← c63146] at e_1021_6
  have hr := e_1021_6
  linear_combination hr

theorem publicBatchWrapper86_f16674 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1021 31) = a (.wire 87 55) * a (.virt 17160) := by
  have c63147 := (publicBatchWrapper86_copies1973 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c63148 := (publicBatchWrapper86_copies1973 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63149 := (publicBatchWrapper86_copies1973 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1021_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1021 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1021_7
  simp only [← c63147, ← c63148, ← c63149] at e_1021_7
  have hr := e_1021_7
  linear_combination hr

theorem publicBatchWrapper86_f16675 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1021 35) = a (.wire 87 55) * a (.virt 17161) := by
  have c63150 := (publicBatchWrapper86_copies1973 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63151 := (publicBatchWrapper86_copies1973 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63152 := (publicBatchWrapper86_copies1973 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1021_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1021 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1021_8
  simp only [← c63150, ← c63151, ← c63152] at e_1021_8
  have hr := e_1021_8
  linear_combination hr

theorem publicBatchWrapper86_f16676 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1021 39) = a (.wire 87 55) * a (.virt 17162) := by
  have c63153 := (publicBatchWrapper86_copies1973 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63154 := (publicBatchWrapper86_copies1973 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63155 := (publicBatchWrapper86_copies1973 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1021_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1021 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1021_9
  simp only [← c63153, ← c63154, ← c63155] at e_1021_9
  have hr := e_1021_9
  linear_combination hr

theorem publicBatchWrapper86_f16677 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1021 43) = a (.wire 87 55) * a (.virt 17163) := by
  have c63156 := (publicBatchWrapper86_copies1973 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63157 := (publicBatchWrapper86_copies1973 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63158 := (publicBatchWrapper86_copies1973 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1021_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1021 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1021_10
  simp only [← c63156, ← c63157, ← c63158] at e_1021_10
  have hr := e_1021_10
  linear_combination hr

theorem publicBatchWrapper86_f16678 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1021 47) = a (.wire 87 55) * a (.virt 17164) := by
  have c63159 := (publicBatchWrapper86_copies1973 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63160 := (publicBatchWrapper86_copies1973 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63161 := (publicBatchWrapper86_copies1973 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1021_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1021 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1021_11
  simp only [← c63159, ← c63160, ← c63161] at e_1021_11
  have hr := e_1021_11
  linear_combination hr

theorem publicBatchWrapper86_f16679 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1021 51) = a (.wire 87 55) * a (.virt 17165) := by
  have c63162 := (publicBatchWrapper86_copies1973 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63163 := (publicBatchWrapper86_copies1973 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63164 := (publicBatchWrapper86_copies1973 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1021_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1021 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1021_12
  simp only [← c63162, ← c63163, ← c63164] at e_1021_12
  have hr := e_1021_12
  linear_combination hr

theorem publicBatchWrapper86_f16680 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1021 55) = a (.wire 87 55) * a (.virt 17166) := by
  have c63165 := (publicBatchWrapper86_copies1973 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63166 := (publicBatchWrapper86_copies1973 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63167 := (publicBatchWrapper86_copies1973 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1021_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1021 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1021_13
  simp only [← c63165, ← c63166, ← c63167] at e_1021_13
  have hr := e_1021_13
  linear_combination hr

theorem publicBatchWrapper86_f16681 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1021 59) = a (.wire 87 55) * a (.virt 17167) := by
  have c63168 := (publicBatchWrapper86_copies1974 a h).1
  have c63169 := (publicBatchWrapper86_copies1974 a h).2.1
  have c63170 := (publicBatchWrapper86_copies1974 a h).2.2.1
  have e_1021_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1021 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1021_14
  simp only [← c63168, ← c63169, ← c63170] at e_1021_14
  have hr := e_1021_14
  linear_combination hr

theorem publicBatchWrapper86_f16682 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1021 63) = a (.wire 87 55) * a (.virt 17168) := by
  have c63171 := (publicBatchWrapper86_copies1974 a h).2.2.2.1
  have c63172 := (publicBatchWrapper86_copies1974 a h).2.2.2.2.1
  have c63173 := (publicBatchWrapper86_copies1974 a h).2.2.2.2.2.1
  have e_1021_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1021 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1021_15
  simp only [← c63171, ← c63172, ← c63173] at e_1021_15
  have hr := e_1021_15
  linear_combination hr

theorem publicBatchWrapper86_f16683 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1021 67) = a (.wire 87 55) * a (.virt 17169) := by
  have c63174 := (publicBatchWrapper86_copies1974 a h).2.2.2.2.2.2.1
  have c63175 := (publicBatchWrapper86_copies1974 a h).2.2.2.2.2.2.2.1
  have c63176 := (publicBatchWrapper86_copies1974 a h).2.2.2.2.2.2.2.2.1
  have e_1021_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1021 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1021_16
  simp only [← c63174, ← c63175, ← c63176] at e_1021_16
  have hr := e_1021_16
  linear_combination hr

theorem publicBatchWrapper86_f16684 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1021 71) = a (.wire 2 35) * a (.virt 168) := by
  have c63177 := (publicBatchWrapper86_copies1974 a h).2.2.2.2.2.2.2.2.2.1
  have c63178 := (publicBatchWrapper86_copies1974 a h).2.2.2.2.2.2.2.2.2.2.1
  have c63179 := (publicBatchWrapper86_copies1974 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1021_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1021 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1021_17
  simp only [← c63177, ← c63178, ← c63179] at e_1021_17
  have hr := e_1021_17
  linear_combination hr

theorem publicBatchWrapper86_f16685 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1021 75) = a (.wire 2 35) * a (.virt 169) := by
  have c63180 := (publicBatchWrapper86_copies1974 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63181 := (publicBatchWrapper86_copies1974 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63182 := (publicBatchWrapper86_copies1974 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1021_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1021 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1021_18
  simp only [← c63180, ← c63181, ← c63182] at e_1021_18
  have hr := e_1021_18
  linear_combination hr

theorem publicBatchWrapper86_f16686 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1021 79) = a (.wire 2 35) * a (.virt 170) := by
  have c63183 := (publicBatchWrapper86_copies1974 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63184 := (publicBatchWrapper86_copies1974 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63185 := (publicBatchWrapper86_copies1974 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1021_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1021 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1021_19
  simp only [← c63183, ← c63184, ← c63185] at e_1021_19
  have hr := e_1021_19
  linear_combination hr

theorem publicBatchWrapper86_f16687 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1022 3) = a (.wire 2 35) * a (.virt 171) := by
  have c63186 := (publicBatchWrapper86_copies1974 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63187 := (publicBatchWrapper86_copies1974 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63188 := (publicBatchWrapper86_copies1974 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1022_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1022 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1022_0
  simp only [← c63186, ← c63187, ← c63188] at e_1022_0
  have hr := e_1022_0
  linear_combination hr

theorem publicBatchWrapper86_f16688 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1022 7) = a (.wire 2 35) * a (.virt 172) := by
  have c63189 := (publicBatchWrapper86_copies1974 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63190 := (publicBatchWrapper86_copies1974 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63191 := (publicBatchWrapper86_copies1974 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1022_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1022 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1022_1
  simp only [← c63189, ← c63190, ← c63191] at e_1022_1
  have hr := e_1022_1
  linear_combination hr

theorem publicBatchWrapper86_f16689 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1022 11) = a (.wire 2 35) * a (.virt 173) := by
  have c63192 := (publicBatchWrapper86_copies1974 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63193 := (publicBatchWrapper86_copies1974 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63194 := (publicBatchWrapper86_copies1974 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1022_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1022 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1022_2
  simp only [← c63192, ← c63193, ← c63194] at e_1022_2
  have hr := e_1022_2
  linear_combination hr

theorem publicBatchWrapper86_f16690 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1022 15) = a (.wire 2 35) * a (.virt 174) := by
  have c63195 := (publicBatchWrapper86_copies1974 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63196 := (publicBatchWrapper86_copies1974 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63197 := (publicBatchWrapper86_copies1974 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1022_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1022 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1022_3
  simp only [← c63195, ← c63196, ← c63197] at e_1022_3
  have hr := e_1022_3
  linear_combination hr

theorem publicBatchWrapper86_f16691 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1022 19) = a (.wire 2 35) * a (.virt 175) := by
  have c63198 := (publicBatchWrapper86_copies1974 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63199 := (publicBatchWrapper86_copies1974 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c63200 := (publicBatchWrapper86_copies1975 a h).1
  have e_1022_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1022 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1022_4
  simp only [← c63198, ← c63199, ← c63200] at e_1022_4
  have hr := e_1022_4
  linear_combination hr

theorem publicBatchWrapper86_f16692 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1022 23) = a (.wire 2 35) * a (.virt 176) := by
  have c63201 := (publicBatchWrapper86_copies1975 a h).2.1
  have c63202 := (publicBatchWrapper86_copies1975 a h).2.2.1
  have c63203 := (publicBatchWrapper86_copies1975 a h).2.2.2.1
  have e_1022_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1022 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1022_5
  simp only [← c63201, ← c63202, ← c63203] at e_1022_5
  have hr := e_1022_5
  linear_combination hr

theorem publicBatchWrapper86_f16693 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1022 27) = a (.wire 2 35) * a (.virt 177) := by
  have c63204 := (publicBatchWrapper86_copies1975 a h).2.2.2.2.1
  have c63205 := (publicBatchWrapper86_copies1975 a h).2.2.2.2.2.1
  have c63206 := (publicBatchWrapper86_copies1975 a h).2.2.2.2.2.2.1
  have e_1022_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1022 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1022_6
  simp only [← c63204, ← c63205, ← c63206] at e_1022_6
  have hr := e_1022_6
  linear_combination hr

theorem publicBatchWrapper86_f16694 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1022 31) = a (.wire 2 35) * a (.virt 178) := by
  have c63207 := (publicBatchWrapper86_copies1975 a h).2.2.2.2.2.2.2.1
  have c63208 := (publicBatchWrapper86_copies1975 a h).2.2.2.2.2.2.2.2.1
  have c63209 := (publicBatchWrapper86_copies1975 a h).2.2.2.2.2.2.2.2.2.1
  have e_1022_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1022 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1022_7
  simp only [← c63207, ← c63208, ← c63209] at e_1022_7
  have hr := e_1022_7
  linear_combination hr

theorem publicBatchWrapper86_f16695 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1022 35) = a (.wire 2 35) * a (.virt 179) := by
  have c63210 := (publicBatchWrapper86_copies1975 a h).2.2.2.2.2.2.2.2.2.2.1
  have c63211 := (publicBatchWrapper86_copies1975 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c63212 := (publicBatchWrapper86_copies1975 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1022_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1022 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1022_8
  simp only [← c63210, ← c63211, ← c63212] at e_1022_8
  have hr := e_1022_8
  linear_combination hr

theorem publicBatchWrapper86_f16696 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1022 39) = a (.wire 2 35) * a (.virt 180) := by
  have c63213 := (publicBatchWrapper86_copies1975 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63214 := (publicBatchWrapper86_copies1975 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63215 := (publicBatchWrapper86_copies1975 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1022_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1022 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1022_9
  simp only [← c63213, ← c63214, ← c63215] at e_1022_9
  have hr := e_1022_9
  linear_combination hr

theorem publicBatchWrapper86_f16697 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1022 43) = a (.wire 2 35) * a (.virt 181) := by
  have c63216 := (publicBatchWrapper86_copies1975 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63217 := (publicBatchWrapper86_copies1975 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63218 := (publicBatchWrapper86_copies1975 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1022_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1022 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1022_10
  simp only [← c63216, ← c63217, ← c63218] at e_1022_10
  have hr := e_1022_10
  linear_combination hr

theorem publicBatchWrapper86_f16698 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1022 47) = a (.wire 2 35) * a (.virt 182) := by
  have c63219 := (publicBatchWrapper86_copies1975 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63220 := (publicBatchWrapper86_copies1975 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63221 := (publicBatchWrapper86_copies1975 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1022_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1022 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1022_11
  simp only [← c63219, ← c63220, ← c63221] at e_1022_11
  have hr := e_1022_11
  linear_combination hr

theorem publicBatchWrapper86_f16699 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1022 51) = a (.wire 2 35) * a (.virt 183) := by
  have c63222 := (publicBatchWrapper86_copies1975 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63223 := (publicBatchWrapper86_copies1975 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63224 := (publicBatchWrapper86_copies1975 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1022_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1022 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1022_12
  simp only [← c63222, ← c63223, ← c63224] at e_1022_12
  have hr := e_1022_12
  linear_combination hr

theorem publicBatchWrapper86_f16700 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1022 55) = a (.wire 2 35) * a (.virt 184) := by
  have c63225 := (publicBatchWrapper86_copies1975 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63226 := (publicBatchWrapper86_copies1975 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63227 := (publicBatchWrapper86_copies1975 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1022_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1022 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1022_13
  simp only [← c63225, ← c63226, ← c63227] at e_1022_13
  have hr := e_1022_13
  linear_combination hr

theorem publicBatchWrapper86_f16701 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1022 59) = a (.wire 2 35) * a (.virt 185) := by
  have c63228 := (publicBatchWrapper86_copies1975 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63229 := (publicBatchWrapper86_copies1975 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63230 := (publicBatchWrapper86_copies1975 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1022_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1022 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1022_14
  simp only [← c63228, ← c63229, ← c63230] at e_1022_14
  have hr := e_1022_14
  linear_combination hr

theorem publicBatchWrapper86_f16702 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1022 63) = a (.wire 2 35) * a (.virt 186) := by
  have c63231 := (publicBatchWrapper86_copies1975 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c63232 := (publicBatchWrapper86_copies1976 a h).1
  have c63233 := (publicBatchWrapper86_copies1976 a h).2.1
  have e_1022_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1022 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1022_15
  simp only [← c63231, ← c63232, ← c63233] at e_1022_15
  have hr := e_1022_15
  linear_combination hr

theorem publicBatchWrapper86_f16703 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1022 67) = a (.wire 2 35) * a (.virt 187) := by
  have c63234 := (publicBatchWrapper86_copies1976 a h).2.2.1
  have c63235 := (publicBatchWrapper86_copies1976 a h).2.2.2.1
  have c63236 := (publicBatchWrapper86_copies1976 a h).2.2.2.2.1
  have e_1022_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1022 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1022_16
  simp only [← c63234, ← c63235, ← c63236] at e_1022_16
  have hr := e_1022_16
  linear_combination hr

theorem publicBatchWrapper86_f16704 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1022 71) = a (.wire 2 35) * a (.virt 188) := by
  have c63237 := (publicBatchWrapper86_copies1976 a h).2.2.2.2.2.1
  have c63238 := (publicBatchWrapper86_copies1976 a h).2.2.2.2.2.2.1
  have c63239 := (publicBatchWrapper86_copies1976 a h).2.2.2.2.2.2.2.1
  have e_1022_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1022 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1022_17
  simp only [← c63237, ← c63238, ← c63239] at e_1022_17
  have hr := e_1022_17
  linear_combination hr

theorem publicBatchWrapper86_f16705 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1022 75) = a (.wire 2 35) * a (.virt 189) := by
  have c63240 := (publicBatchWrapper86_copies1976 a h).2.2.2.2.2.2.2.2.1
  have c63241 := (publicBatchWrapper86_copies1976 a h).2.2.2.2.2.2.2.2.2.1
  have c63242 := (publicBatchWrapper86_copies1976 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1022_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1022 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1022_18
  simp only [← c63240, ← c63241, ← c63242] at e_1022_18
  have hr := e_1022_18
  linear_combination hr

theorem publicBatchWrapper86_f16706 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1022 79) = a (.wire 2 35) * a (.virt 190) := by
  have c63243 := (publicBatchWrapper86_copies1976 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c63244 := (publicBatchWrapper86_copies1976 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63245 := (publicBatchWrapper86_copies1976 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1022_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1022 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1022_19
  simp only [← c63243, ← c63244, ← c63245] at e_1022_19
  have hr := e_1022_19
  linear_combination hr

theorem publicBatchWrapper86_f16707 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1023 3) = a (.wire 2 35) * a (.virt 191) := by
  have c63246 := (publicBatchWrapper86_copies1976 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63247 := (publicBatchWrapper86_copies1976 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63248 := (publicBatchWrapper86_copies1976 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1023_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1023 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1023_0
  simp only [← c63246, ← c63247, ← c63248] at e_1023_0
  have hr := e_1023_0
  linear_combination hr

theorem publicBatchWrapper86_f16708 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1023 7) = a (.wire 2 35) * a (.virt 192) := by
  have c63249 := (publicBatchWrapper86_copies1976 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63250 := (publicBatchWrapper86_copies1976 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63251 := (publicBatchWrapper86_copies1976 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1023_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1023 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1023_1
  simp only [← c63249, ← c63250, ← c63251] at e_1023_1
  have hr := e_1023_1
  linear_combination hr

theorem publicBatchWrapper86_f16709 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1023 11) = a (.wire 2 35) * a (.virt 193) := by
  have c63252 := (publicBatchWrapper86_copies1976 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63253 := (publicBatchWrapper86_copies1976 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63254 := (publicBatchWrapper86_copies1976 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1023_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1023 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1023_2
  simp only [← c63252, ← c63253, ← c63254] at e_1023_2
  have hr := e_1023_2
  linear_combination hr

theorem publicBatchWrapper86_f16710 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1023 15) = a (.wire 2 35) * a (.virt 194) := by
  have c63255 := (publicBatchWrapper86_copies1976 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63256 := (publicBatchWrapper86_copies1976 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63257 := (publicBatchWrapper86_copies1976 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1023_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1023 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1023_3
  simp only [← c63255, ← c63256, ← c63257] at e_1023_3
  have hr := e_1023_3
  linear_combination hr

theorem publicBatchWrapper86_f16711 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1023 19) = a (.wire 2 35) * a (.virt 195) := by
  have c63258 := (publicBatchWrapper86_copies1976 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63259 := (publicBatchWrapper86_copies1976 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63260 := (publicBatchWrapper86_copies1976 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1023_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1023 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1023_4
  simp only [← c63258, ← c63259, ← c63260] at e_1023_4
  have hr := e_1023_4
  linear_combination hr

theorem publicBatchWrapper86_f16712 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1023 23) = a (.wire 2 35) * a (.virt 196) := by
  have c63261 := (publicBatchWrapper86_copies1976 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63262 := (publicBatchWrapper86_copies1976 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63263 := (publicBatchWrapper86_copies1976 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1023_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1023 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1023_5
  simp only [← c63261, ← c63262, ← c63263] at e_1023_5
  have hr := e_1023_5
  linear_combination hr

theorem publicBatchWrapper86_f16713 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1023 27) = a (.wire 2 35) * a (.virt 197) := by
  have c63264 := (publicBatchWrapper86_copies1977 a h).1
  have c63265 := (publicBatchWrapper86_copies1977 a h).2.1
  have c63266 := (publicBatchWrapper86_copies1977 a h).2.2.1
  have e_1023_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1023 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1023_6
  simp only [← c63264, ← c63265, ← c63266] at e_1023_6
  have hr := e_1023_6
  linear_combination hr

theorem publicBatchWrapper86_f16714 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1023 31) = a (.wire 2 35) * a (.virt 198) := by
  have c63267 := (publicBatchWrapper86_copies1977 a h).2.2.2.1
  have c63268 := (publicBatchWrapper86_copies1977 a h).2.2.2.2.1
  have c63269 := (publicBatchWrapper86_copies1977 a h).2.2.2.2.2.1
  have e_1023_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1023 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1023_7
  simp only [← c63267, ← c63268, ← c63269] at e_1023_7
  have hr := e_1023_7
  linear_combination hr

theorem publicBatchWrapper86_f16715 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1023 35) = a (.wire 2 35) * a (.virt 199) := by
  have c63270 := (publicBatchWrapper86_copies1977 a h).2.2.2.2.2.2.1
  have c63271 := (publicBatchWrapper86_copies1977 a h).2.2.2.2.2.2.2.1
  have c63272 := (publicBatchWrapper86_copies1977 a h).2.2.2.2.2.2.2.2.1
  have e_1023_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1023 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1023_8
  simp only [← c63270, ← c63271, ← c63272] at e_1023_8
  have hr := e_1023_8
  linear_combination hr

theorem publicBatchWrapper86_f16716 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1023 39) = a (.wire 2 71) * a (.virt 370) := by
  have c63273 := (publicBatchWrapper86_copies1977 a h).2.2.2.2.2.2.2.2.2.1
  have c63274 := (publicBatchWrapper86_copies1977 a h).2.2.2.2.2.2.2.2.2.2.1
  have c63275 := (publicBatchWrapper86_copies1977 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1023_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1023 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1023_9
  simp only [← c63273, ← c63274, ← c63275] at e_1023_9
  have hr := e_1023_9
  linear_combination hr

theorem publicBatchWrapper86_f16717 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1023 43) = a (.wire 2 71) * a (.virt 371) := by
  have c63276 := (publicBatchWrapper86_copies1977 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63277 := (publicBatchWrapper86_copies1977 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63278 := (publicBatchWrapper86_copies1977 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1023_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1023 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1023_10
  simp only [← c63276, ← c63277, ← c63278] at e_1023_10
  have hr := e_1023_10
  linear_combination hr

theorem publicBatchWrapper86_f16718 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1023 47) = a (.wire 2 71) * a (.virt 372) := by
  have c63279 := (publicBatchWrapper86_copies1977 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63280 := (publicBatchWrapper86_copies1977 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63281 := (publicBatchWrapper86_copies1977 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1023_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1023 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1023_11
  simp only [← c63279, ← c63280, ← c63281] at e_1023_11
  have hr := e_1023_11
  linear_combination hr

theorem publicBatchWrapper86_f16719 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1023 51) = a (.wire 2 71) * a (.virt 373) := by
  have c63282 := (publicBatchWrapper86_copies1977 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63283 := (publicBatchWrapper86_copies1977 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63284 := (publicBatchWrapper86_copies1977 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1023_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1023 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1023_12
  simp only [← c63282, ← c63283, ← c63284] at e_1023_12
  have hr := e_1023_12
  linear_combination hr

theorem publicBatchWrapper86_f16720 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1023 55) = a (.wire 2 71) * a (.virt 374) := by
  have c63285 := (publicBatchWrapper86_copies1977 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63286 := (publicBatchWrapper86_copies1977 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63287 := (publicBatchWrapper86_copies1977 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1023_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1023 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1023_13
  simp only [← c63285, ← c63286, ← c63287] at e_1023_13
  have hr := e_1023_13
  linear_combination hr

theorem publicBatchWrapper86_f16721 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1023 59) = a (.wire 2 71) * a (.virt 375) := by
  have c63288 := (publicBatchWrapper86_copies1977 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63289 := (publicBatchWrapper86_copies1977 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63290 := (publicBatchWrapper86_copies1977 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1023_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1023 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1023_14
  simp only [← c63288, ← c63289, ← c63290] at e_1023_14
  have hr := e_1023_14
  linear_combination hr

theorem publicBatchWrapper86_f16722 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1023 63) = a (.wire 2 71) * a (.virt 376) := by
  have c63291 := (publicBatchWrapper86_copies1977 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63292 := (publicBatchWrapper86_copies1977 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63293 := (publicBatchWrapper86_copies1977 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1023_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1023 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1023_15
  simp only [← c63291, ← c63292, ← c63293] at e_1023_15
  have hr := e_1023_15
  linear_combination hr

theorem publicBatchWrapper86_f16723 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1023 67) = a (.wire 2 71) * a (.virt 377) := by
  have c63294 := (publicBatchWrapper86_copies1977 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63295 := (publicBatchWrapper86_copies1977 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c63296 := (publicBatchWrapper86_copies1978 a h).1
  have e_1023_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1023 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1023_16
  simp only [← c63294, ← c63295, ← c63296] at e_1023_16
  have hr := e_1023_16
  linear_combination hr

theorem publicBatchWrapper86_f16724 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1023 71) = a (.wire 2 71) * a (.virt 378) := by
  have c63297 := (publicBatchWrapper86_copies1978 a h).2.1
  have c63298 := (publicBatchWrapper86_copies1978 a h).2.2.1
  have c63299 := (publicBatchWrapper86_copies1978 a h).2.2.2.1
  have e_1023_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1023 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1023_17
  simp only [← c63297, ← c63298, ← c63299] at e_1023_17
  have hr := e_1023_17
  linear_combination hr

theorem publicBatchWrapper86_f16725 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1023 75) = a (.wire 2 71) * a (.virt 379) := by
  have c63300 := (publicBatchWrapper86_copies1978 a h).2.2.2.2.1
  have c63301 := (publicBatchWrapper86_copies1978 a h).2.2.2.2.2.1
  have c63302 := (publicBatchWrapper86_copies1978 a h).2.2.2.2.2.2.1
  have e_1023_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1023 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1023_18
  simp only [← c63300, ← c63301, ← c63302] at e_1023_18
  have hr := e_1023_18
  linear_combination hr

theorem publicBatchWrapper86_f16726 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1023 79) = a (.wire 2 71) * a (.virt 380) := by
  have c63303 := (publicBatchWrapper86_copies1978 a h).2.2.2.2.2.2.2.1
  have c63304 := (publicBatchWrapper86_copies1978 a h).2.2.2.2.2.2.2.2.1
  have c63305 := (publicBatchWrapper86_copies1978 a h).2.2.2.2.2.2.2.2.2.1
  have e_1023_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1023 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1023_19
  simp only [← c63303, ← c63304, ← c63305] at e_1023_19
  have hr := e_1023_19
  linear_combination hr

theorem publicBatchWrapper86_f16727 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1024 3) = a (.wire 2 71) * a (.virt 381) := by
  have c63306 := (publicBatchWrapper86_copies1978 a h).2.2.2.2.2.2.2.2.2.2.1
  have c63307 := (publicBatchWrapper86_copies1978 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c63308 := (publicBatchWrapper86_copies1978 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1024_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1024 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1024_0
  simp only [← c63306, ← c63307, ← c63308] at e_1024_0
  have hr := e_1024_0
  linear_combination hr

theorem publicBatchWrapper86_f16728 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1024 7) = a (.wire 2 71) * a (.virt 382) := by
  have c63309 := (publicBatchWrapper86_copies1978 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63310 := (publicBatchWrapper86_copies1978 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63311 := (publicBatchWrapper86_copies1978 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1024_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1024 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1024_1
  simp only [← c63309, ← c63310, ← c63311] at e_1024_1
  have hr := e_1024_1
  linear_combination hr

theorem publicBatchWrapper86_f16729 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1024 11) = a (.wire 2 71) * a (.virt 383) := by
  have c63312 := (publicBatchWrapper86_copies1978 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63313 := (publicBatchWrapper86_copies1978 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63314 := (publicBatchWrapper86_copies1978 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1024_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1024 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1024_2
  simp only [← c63312, ← c63313, ← c63314] at e_1024_2
  have hr := e_1024_2
  linear_combination hr

theorem publicBatchWrapper86_f16730 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1024 15) = a (.wire 2 71) * a (.virt 384) := by
  have c63315 := (publicBatchWrapper86_copies1978 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63316 := (publicBatchWrapper86_copies1978 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63317 := (publicBatchWrapper86_copies1978 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1024_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1024 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1024_3
  simp only [← c63315, ← c63316, ← c63317] at e_1024_3
  have hr := e_1024_3
  linear_combination hr

theorem publicBatchWrapper86_f16731 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1024 19) = a (.wire 2 71) * a (.virt 385) := by
  have c63318 := (publicBatchWrapper86_copies1978 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63319 := (publicBatchWrapper86_copies1978 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63320 := (publicBatchWrapper86_copies1978 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1024_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1024 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1024_4
  simp only [← c63318, ← c63319, ← c63320] at e_1024_4
  have hr := e_1024_4
  linear_combination hr

theorem publicBatchWrapper86_f16732 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1024 23) = a (.wire 2 71) * a (.virt 386) := by
  have c63321 := (publicBatchWrapper86_copies1978 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63322 := (publicBatchWrapper86_copies1978 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63323 := (publicBatchWrapper86_copies1978 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1024_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1024 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1024_5
  simp only [← c63321, ← c63322, ← c63323] at e_1024_5
  have hr := e_1024_5
  linear_combination hr

theorem publicBatchWrapper86_f16733 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1024 27) = a (.wire 2 71) * a (.virt 387) := by
  have c63324 := (publicBatchWrapper86_copies1978 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63325 := (publicBatchWrapper86_copies1978 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63326 := (publicBatchWrapper86_copies1978 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1024_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1024 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1024_6
  simp only [← c63324, ← c63325, ← c63326] at e_1024_6
  have hr := e_1024_6
  linear_combination hr

theorem publicBatchWrapper86_f16734 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1024 31) = a (.wire 2 71) * a (.virt 388) := by
  have c63327 := (publicBatchWrapper86_copies1978 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c63328 := (publicBatchWrapper86_copies1979 a h).1
  have c63329 := (publicBatchWrapper86_copies1979 a h).2.1
  have e_1024_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1024 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1024_7
  simp only [← c63327, ← c63328, ← c63329] at e_1024_7
  have hr := e_1024_7
  linear_combination hr

theorem publicBatchWrapper86_f16735 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1024 35) = a (.wire 2 71) * a (.virt 389) := by
  have c63330 := (publicBatchWrapper86_copies1979 a h).2.2.1
  have c63331 := (publicBatchWrapper86_copies1979 a h).2.2.2.1
  have c63332 := (publicBatchWrapper86_copies1979 a h).2.2.2.2.1
  have e_1024_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1024 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1024_8
  simp only [← c63330, ← c63331, ← c63332] at e_1024_8
  have hr := e_1024_8
  linear_combination hr

theorem publicBatchWrapper86_f16736 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1024 39) = a (.wire 2 71) * a (.virt 390) := by
  have c63333 := (publicBatchWrapper86_copies1979 a h).2.2.2.2.2.1
  have c63334 := (publicBatchWrapper86_copies1979 a h).2.2.2.2.2.2.1
  have c63335 := (publicBatchWrapper86_copies1979 a h).2.2.2.2.2.2.2.1
  have e_1024_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1024 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1024_9
  simp only [← c63333, ← c63334, ← c63335] at e_1024_9
  have hr := e_1024_9
  linear_combination hr

theorem publicBatchWrapper86_f16737 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1024 43) = a (.wire 2 71) * a (.virt 391) := by
  have c63336 := (publicBatchWrapper86_copies1979 a h).2.2.2.2.2.2.2.2.1
  have c63337 := (publicBatchWrapper86_copies1979 a h).2.2.2.2.2.2.2.2.2.1
  have c63338 := (publicBatchWrapper86_copies1979 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1024_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1024 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1024_10
  simp only [← c63336, ← c63337, ← c63338] at e_1024_10
  have hr := e_1024_10
  linear_combination hr

theorem publicBatchWrapper86_f16738 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1024 47) = a (.wire 2 71) * a (.virt 392) := by
  have c63339 := (publicBatchWrapper86_copies1979 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c63340 := (publicBatchWrapper86_copies1979 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63341 := (publicBatchWrapper86_copies1979 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1024_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1024 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1024_11
  simp only [← c63339, ← c63340, ← c63341] at e_1024_11
  have hr := e_1024_11
  linear_combination hr

theorem publicBatchWrapper86_f16739 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1024 51) = a (.wire 2 71) * a (.virt 393) := by
  have c63342 := (publicBatchWrapper86_copies1979 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63343 := (publicBatchWrapper86_copies1979 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63344 := (publicBatchWrapper86_copies1979 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1024_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1024 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1024_12
  simp only [← c63342, ← c63343, ← c63344] at e_1024_12
  have hr := e_1024_12
  linear_combination hr

theorem publicBatchWrapper86_f16740 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1024 55) = a (.wire 2 71) * a (.virt 394) := by
  have c63345 := (publicBatchWrapper86_copies1979 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63346 := (publicBatchWrapper86_copies1979 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63347 := (publicBatchWrapper86_copies1979 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1024_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1024 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1024_13
  simp only [← c63345, ← c63346, ← c63347] at e_1024_13
  have hr := e_1024_13
  linear_combination hr

theorem publicBatchWrapper86_f16741 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1024 59) = a (.wire 2 71) * a (.virt 395) := by
  have c63348 := (publicBatchWrapper86_copies1979 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63349 := (publicBatchWrapper86_copies1979 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63350 := (publicBatchWrapper86_copies1979 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1024_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1024 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1024_14
  simp only [← c63348, ← c63349, ← c63350] at e_1024_14
  have hr := e_1024_14
  linear_combination hr

theorem publicBatchWrapper86_f16742 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1024 63) = a (.wire 2 71) * a (.virt 396) := by
  have c63351 := (publicBatchWrapper86_copies1979 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63352 := (publicBatchWrapper86_copies1979 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63353 := (publicBatchWrapper86_copies1979 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1024_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1024 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1024_15
  simp only [← c63351, ← c63352, ← c63353] at e_1024_15
  have hr := e_1024_15
  linear_combination hr

theorem publicBatchWrapper86_f16743 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1024 67) = a (.wire 2 71) * a (.virt 397) := by
  have c63354 := (publicBatchWrapper86_copies1979 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63355 := (publicBatchWrapper86_copies1979 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63356 := (publicBatchWrapper86_copies1979 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1024_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1024 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1024_16
  simp only [← c63354, ← c63355, ← c63356] at e_1024_16
  have hr := e_1024_16
  linear_combination hr

theorem publicBatchWrapper86_f16744 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1024 71) = a (.wire 2 71) * a (.virt 398) := by
  have c63357 := (publicBatchWrapper86_copies1979 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63358 := (publicBatchWrapper86_copies1979 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63359 := (publicBatchWrapper86_copies1979 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1024_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1024 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1024_17
  simp only [← c63357, ← c63358, ← c63359] at e_1024_17
  have hr := e_1024_17
  linear_combination hr

theorem publicBatchWrapper86_f16745 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1024 75) = a (.wire 2 71) * a (.virt 399) := by
  have c63360 := (publicBatchWrapper86_copies1980 a h).1
  have c63361 := (publicBatchWrapper86_copies1980 a h).2.1
  have c63362 := (publicBatchWrapper86_copies1980 a h).2.2.1
  have e_1024_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1024 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1024_18
  simp only [← c63360, ← c63361, ← c63362] at e_1024_18
  have hr := e_1024_18
  linear_combination hr

theorem publicBatchWrapper86_f16746 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1024 79) = a (.wire 2 71) * a (.virt 400) := by
  have c63363 := (publicBatchWrapper86_copies1980 a h).2.2.2.1
  have c63364 := (publicBatchWrapper86_copies1980 a h).2.2.2.2.1
  have c63365 := (publicBatchWrapper86_copies1980 a h).2.2.2.2.2.1
  have e_1024_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1024 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1024_19
  simp only [← c63363, ← c63364, ← c63365] at e_1024_19
  have hr := e_1024_19
  linear_combination hr

theorem publicBatchWrapper86_f16747 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1025 3) = a (.wire 2 71) * a (.virt 401) := by
  have c63366 := (publicBatchWrapper86_copies1980 a h).2.2.2.2.2.2.1
  have c63367 := (publicBatchWrapper86_copies1980 a h).2.2.2.2.2.2.2.1
  have c63368 := (publicBatchWrapper86_copies1980 a h).2.2.2.2.2.2.2.2.1
  have e_1025_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1025 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1025_0
  simp only [← c63366, ← c63367, ← c63368] at e_1025_0
  have hr := e_1025_0
  linear_combination hr

theorem publicBatchWrapper86_f16748 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1025 7) = a (.wire 4 27) * a (.virt 570) := by
  have c63369 := (publicBatchWrapper86_copies1980 a h).2.2.2.2.2.2.2.2.2.1
  have c63370 := (publicBatchWrapper86_copies1980 a h).2.2.2.2.2.2.2.2.2.2.1
  have c63371 := (publicBatchWrapper86_copies1980 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1025_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1025 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1025_1
  simp only [← c63369, ← c63370, ← c63371] at e_1025_1
  have hr := e_1025_1
  linear_combination hr

theorem publicBatchWrapper86_f16749 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1025 11) = a (.wire 4 27) * a (.virt 571) := by
  have c63372 := (publicBatchWrapper86_copies1980 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63373 := (publicBatchWrapper86_copies1980 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63374 := (publicBatchWrapper86_copies1980 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1025_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1025 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1025_2
  simp only [← c63372, ← c63373, ← c63374] at e_1025_2
  have hr := e_1025_2
  linear_combination hr

theorem publicBatchWrapper86_f16750 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1025 15) = a (.wire 4 27) * a (.virt 572) := by
  have c63375 := (publicBatchWrapper86_copies1980 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63376 := (publicBatchWrapper86_copies1980 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63377 := (publicBatchWrapper86_copies1980 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1025_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1025 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1025_3
  simp only [← c63375, ← c63376, ← c63377] at e_1025_3
  have hr := e_1025_3
  linear_combination hr

theorem publicBatchWrapper86_f16751 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1025 19) = a (.wire 4 27) * a (.virt 573) := by
  have c63378 := (publicBatchWrapper86_copies1980 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63379 := (publicBatchWrapper86_copies1980 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63380 := (publicBatchWrapper86_copies1980 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1025_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1025 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1025_4
  simp only [← c63378, ← c63379, ← c63380] at e_1025_4
  have hr := e_1025_4
  linear_combination hr

theorem publicBatchWrapper86_f16752 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1025 23) = a (.wire 4 27) * a (.virt 574) := by
  have c63381 := (publicBatchWrapper86_copies1980 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63382 := (publicBatchWrapper86_copies1980 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63383 := (publicBatchWrapper86_copies1980 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1025_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1025 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1025_5
  simp only [← c63381, ← c63382, ← c63383] at e_1025_5
  have hr := e_1025_5
  linear_combination hr

theorem publicBatchWrapper86_f16753 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1025 27) = a (.wire 4 27) * a (.virt 575) := by
  have c63384 := (publicBatchWrapper86_copies1980 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63385 := (publicBatchWrapper86_copies1980 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63386 := (publicBatchWrapper86_copies1980 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1025_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1025 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1025_6
  simp only [← c63384, ← c63385, ← c63386] at e_1025_6
  have hr := e_1025_6
  linear_combination hr

theorem publicBatchWrapper86_f16754 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1025 31) = a (.wire 4 27) * a (.virt 576) := by
  have c63387 := (publicBatchWrapper86_copies1980 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63388 := (publicBatchWrapper86_copies1980 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63389 := (publicBatchWrapper86_copies1980 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1025_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1025 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1025_7
  simp only [← c63387, ← c63388, ← c63389] at e_1025_7
  have hr := e_1025_7
  linear_combination hr

theorem publicBatchWrapper86_f16755 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1025 35) = a (.wire 4 27) * a (.virt 577) := by
  have c63390 := (publicBatchWrapper86_copies1980 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63391 := (publicBatchWrapper86_copies1980 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c63392 := (publicBatchWrapper86_copies1981 a h).1
  have e_1025_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1025 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1025_8
  simp only [← c63390, ← c63391, ← c63392] at e_1025_8
  have hr := e_1025_8
  linear_combination hr

theorem publicBatchWrapper86_f16756 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1025 39) = a (.wire 4 27) * a (.virt 578) := by
  have c63393 := (publicBatchWrapper86_copies1981 a h).2.1
  have c63394 := (publicBatchWrapper86_copies1981 a h).2.2.1
  have c63395 := (publicBatchWrapper86_copies1981 a h).2.2.2.1
  have e_1025_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1025 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1025_9
  simp only [← c63393, ← c63394, ← c63395] at e_1025_9
  have hr := e_1025_9
  linear_combination hr

theorem publicBatchWrapper86_f16757 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1025 43) = a (.wire 4 27) * a (.virt 579) := by
  have c63396 := (publicBatchWrapper86_copies1981 a h).2.2.2.2.1
  have c63397 := (publicBatchWrapper86_copies1981 a h).2.2.2.2.2.1
  have c63398 := (publicBatchWrapper86_copies1981 a h).2.2.2.2.2.2.1
  have e_1025_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1025 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1025_10
  simp only [← c63396, ← c63397, ← c63398] at e_1025_10
  have hr := e_1025_10
  linear_combination hr

theorem publicBatchWrapper86_f16758 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1025 47) = a (.wire 4 27) * a (.virt 580) := by
  have c63399 := (publicBatchWrapper86_copies1981 a h).2.2.2.2.2.2.2.1
  have c63400 := (publicBatchWrapper86_copies1981 a h).2.2.2.2.2.2.2.2.1
  have c63401 := (publicBatchWrapper86_copies1981 a h).2.2.2.2.2.2.2.2.2.1
  have e_1025_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1025 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1025_11
  simp only [← c63399, ← c63400, ← c63401] at e_1025_11
  have hr := e_1025_11
  linear_combination hr

theorem publicBatchWrapper86_f16759 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1025 51) = a (.wire 4 27) * a (.virt 581) := by
  have c63402 := (publicBatchWrapper86_copies1981 a h).2.2.2.2.2.2.2.2.2.2.1
  have c63403 := (publicBatchWrapper86_copies1981 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c63404 := (publicBatchWrapper86_copies1981 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1025_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1025 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1025_12
  simp only [← c63402, ← c63403, ← c63404] at e_1025_12
  have hr := e_1025_12
  linear_combination hr

theorem publicBatchWrapper86_f16760 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1025 55) = a (.wire 4 27) * a (.virt 582) := by
  have c63405 := (publicBatchWrapper86_copies1981 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63406 := (publicBatchWrapper86_copies1981 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63407 := (publicBatchWrapper86_copies1981 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1025_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1025 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1025_13
  simp only [← c63405, ← c63406, ← c63407] at e_1025_13
  have hr := e_1025_13
  linear_combination hr

theorem publicBatchWrapper86_f16761 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1025 59) = a (.wire 4 27) * a (.virt 583) := by
  have c63408 := (publicBatchWrapper86_copies1981 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63409 := (publicBatchWrapper86_copies1981 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63410 := (publicBatchWrapper86_copies1981 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1025_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1025 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1025_14
  simp only [← c63408, ← c63409, ← c63410] at e_1025_14
  have hr := e_1025_14
  linear_combination hr

theorem publicBatchWrapper86_f16762 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1025 63) = a (.wire 4 27) * a (.virt 584) := by
  have c63411 := (publicBatchWrapper86_copies1981 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63412 := (publicBatchWrapper86_copies1981 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63413 := (publicBatchWrapper86_copies1981 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1025_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1025 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1025_15
  simp only [← c63411, ← c63412, ← c63413] at e_1025_15
  have hr := e_1025_15
  linear_combination hr

theorem publicBatchWrapper86_f16763 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1025 67) = a (.wire 4 27) * a (.virt 585) := by
  have c63414 := (publicBatchWrapper86_copies1981 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63415 := (publicBatchWrapper86_copies1981 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63416 := (publicBatchWrapper86_copies1981 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1025_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1025 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1025_16
  simp only [← c63414, ← c63415, ← c63416] at e_1025_16
  have hr := e_1025_16
  linear_combination hr

theorem publicBatchWrapper86_f16764 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1025 71) = a (.wire 4 27) * a (.virt 586) := by
  have c63417 := (publicBatchWrapper86_copies1981 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63418 := (publicBatchWrapper86_copies1981 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63419 := (publicBatchWrapper86_copies1981 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1025_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1025 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1025_17
  simp only [← c63417, ← c63418, ← c63419] at e_1025_17
  have hr := e_1025_17
  linear_combination hr

theorem publicBatchWrapper86_f16765 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1025 75) = a (.wire 4 27) * a (.virt 587) := by
  have c63420 := (publicBatchWrapper86_copies1981 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63421 := (publicBatchWrapper86_copies1981 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63422 := (publicBatchWrapper86_copies1981 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1025_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1025 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1025_18
  simp only [← c63420, ← c63421, ← c63422] at e_1025_18
  have hr := e_1025_18
  linear_combination hr

theorem publicBatchWrapper86_f16766 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1025 79) = a (.wire 4 27) * a (.virt 588) := by
  have c63423 := (publicBatchWrapper86_copies1981 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c63424 := (publicBatchWrapper86_copies1982 a h).1
  have c63425 := (publicBatchWrapper86_copies1982 a h).2.1
  have e_1025_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1025 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1025_19
  simp only [← c63423, ← c63424, ← c63425] at e_1025_19
  have hr := e_1025_19
  linear_combination hr

theorem publicBatchWrapper86_f16767 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1026 3) = a (.wire 4 27) * a (.virt 589) := by
  have c63426 := (publicBatchWrapper86_copies1982 a h).2.2.1
  have c63427 := (publicBatchWrapper86_copies1982 a h).2.2.2.1
  have c63428 := (publicBatchWrapper86_copies1982 a h).2.2.2.2.1
  have e_1026_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1026 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1026_0
  simp only [← c63426, ← c63427, ← c63428] at e_1026_0
  have hr := e_1026_0
  linear_combination hr

theorem publicBatchWrapper86_f16768 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1026 7) = a (.wire 4 27) * a (.virt 590) := by
  have c63429 := (publicBatchWrapper86_copies1982 a h).2.2.2.2.2.1
  have c63430 := (publicBatchWrapper86_copies1982 a h).2.2.2.2.2.2.1
  have c63431 := (publicBatchWrapper86_copies1982 a h).2.2.2.2.2.2.2.1
  have e_1026_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1026 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1026_1
  simp only [← c63429, ← c63430, ← c63431] at e_1026_1
  have hr := e_1026_1
  linear_combination hr

theorem publicBatchWrapper86_f16769 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1026 11) = a (.wire 4 27) * a (.virt 591) := by
  have c63432 := (publicBatchWrapper86_copies1982 a h).2.2.2.2.2.2.2.2.1
  have c63433 := (publicBatchWrapper86_copies1982 a h).2.2.2.2.2.2.2.2.2.1
  have c63434 := (publicBatchWrapper86_copies1982 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1026_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1026 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1026_2
  simp only [← c63432, ← c63433, ← c63434] at e_1026_2
  have hr := e_1026_2
  linear_combination hr

theorem publicBatchWrapper86_f16770 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1026 15) = a (.wire 4 27) * a (.virt 592) := by
  have c63435 := (publicBatchWrapper86_copies1982 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c63436 := (publicBatchWrapper86_copies1982 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63437 := (publicBatchWrapper86_copies1982 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1026_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1026 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1026_3
  simp only [← c63435, ← c63436, ← c63437] at e_1026_3
  have hr := e_1026_3
  linear_combination hr

theorem publicBatchWrapper86_f16771 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1026 19) = a (.wire 4 27) * a (.virt 593) := by
  have c63438 := (publicBatchWrapper86_copies1982 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63439 := (publicBatchWrapper86_copies1982 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63440 := (publicBatchWrapper86_copies1982 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1026_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1026 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1026_4
  simp only [← c63438, ← c63439, ← c63440] at e_1026_4
  have hr := e_1026_4
  linear_combination hr

theorem publicBatchWrapper86_f16772 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1026 23) = a (.wire 4 27) * a (.virt 594) := by
  have c63441 := (publicBatchWrapper86_copies1982 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63442 := (publicBatchWrapper86_copies1982 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63443 := (publicBatchWrapper86_copies1982 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1026_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1026 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1026_5
  simp only [← c63441, ← c63442, ← c63443] at e_1026_5
  have hr := e_1026_5
  linear_combination hr

theorem publicBatchWrapper86_f16773 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1026 27) = a (.wire 4 27) * a (.virt 595) := by
  have c63444 := (publicBatchWrapper86_copies1982 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63445 := (publicBatchWrapper86_copies1982 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63446 := (publicBatchWrapper86_copies1982 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1026_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1026 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1026_6
  simp only [← c63444, ← c63445, ← c63446] at e_1026_6
  have hr := e_1026_6
  linear_combination hr

theorem publicBatchWrapper86_f16774 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1026 31) = a (.wire 4 27) * a (.virt 596) := by
  have c63447 := (publicBatchWrapper86_copies1982 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63448 := (publicBatchWrapper86_copies1982 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63449 := (publicBatchWrapper86_copies1982 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1026_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1026 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1026_7
  simp only [← c63447, ← c63448, ← c63449] at e_1026_7
  have hr := e_1026_7
  linear_combination hr

theorem publicBatchWrapper86_f16775 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1026 35) = a (.wire 4 27) * a (.virt 597) := by
  have c63450 := (publicBatchWrapper86_copies1982 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63451 := (publicBatchWrapper86_copies1982 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63452 := (publicBatchWrapper86_copies1982 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1026_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1026 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1026_8
  simp only [← c63450, ← c63451, ← c63452] at e_1026_8
  have hr := e_1026_8
  linear_combination hr

theorem publicBatchWrapper86_f16776 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1026 39) = a (.wire 4 27) * a (.virt 598) := by
  have c63453 := (publicBatchWrapper86_copies1982 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63454 := (publicBatchWrapper86_copies1982 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63455 := (publicBatchWrapper86_copies1982 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1026_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1026 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1026_9
  simp only [← c63453, ← c63454, ← c63455] at e_1026_9
  have hr := e_1026_9
  linear_combination hr

theorem publicBatchWrapper86_f16777 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1026 43) = a (.wire 4 27) * a (.virt 599) := by
  have c63456 := (publicBatchWrapper86_copies1983 a h).1
  have c63457 := (publicBatchWrapper86_copies1983 a h).2.1
  have c63458 := (publicBatchWrapper86_copies1983 a h).2.2.1
  have e_1026_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1026 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1026_10
  simp only [← c63456, ← c63457, ← c63458] at e_1026_10
  have hr := e_1026_10
  linear_combination hr

theorem publicBatchWrapper86_f16778 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1026 47) = a (.wire 4 27) * a (.virt 600) := by
  have c63459 := (publicBatchWrapper86_copies1983 a h).2.2.2.1
  have c63460 := (publicBatchWrapper86_copies1983 a h).2.2.2.2.1
  have c63461 := (publicBatchWrapper86_copies1983 a h).2.2.2.2.2.1
  have e_1026_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1026 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1026_11
  simp only [← c63459, ← c63460, ← c63461] at e_1026_11
  have hr := e_1026_11
  linear_combination hr

theorem publicBatchWrapper86_f16779 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1026 51) = a (.wire 4 27) * a (.virt 601) := by
  have c63462 := (publicBatchWrapper86_copies1983 a h).2.2.2.2.2.2.1
  have c63463 := (publicBatchWrapper86_copies1983 a h).2.2.2.2.2.2.2.1
  have c63464 := (publicBatchWrapper86_copies1983 a h).2.2.2.2.2.2.2.2.1
  have e_1026_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1026 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1026_12
  simp only [← c63462, ← c63463, ← c63464] at e_1026_12
  have hr := e_1026_12
  linear_combination hr

theorem publicBatchWrapper86_f16780 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1026 55) = a (.wire 4 63) * a (.virt 770) := by
  have c63465 := (publicBatchWrapper86_copies1983 a h).2.2.2.2.2.2.2.2.2.1
  have c63466 := (publicBatchWrapper86_copies1983 a h).2.2.2.2.2.2.2.2.2.2.1
  have c63467 := (publicBatchWrapper86_copies1983 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1026_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1026 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1026_13
  simp only [← c63465, ← c63466, ← c63467] at e_1026_13
  have hr := e_1026_13
  linear_combination hr

theorem publicBatchWrapper86_f16781 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1026 59) = a (.wire 4 63) * a (.virt 771) := by
  have c63468 := (publicBatchWrapper86_copies1983 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63469 := (publicBatchWrapper86_copies1983 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63470 := (publicBatchWrapper86_copies1983 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1026_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1026 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1026_14
  simp only [← c63468, ← c63469, ← c63470] at e_1026_14
  have hr := e_1026_14
  linear_combination hr

theorem publicBatchWrapper86_f16782 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1026 63) = a (.wire 4 63) * a (.virt 772) := by
  have c63471 := (publicBatchWrapper86_copies1983 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63472 := (publicBatchWrapper86_copies1983 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63473 := (publicBatchWrapper86_copies1983 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1026_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1026 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1026_15
  simp only [← c63471, ← c63472, ← c63473] at e_1026_15
  have hr := e_1026_15
  linear_combination hr

theorem publicBatchWrapper86_f16783 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1026 67) = a (.wire 4 63) * a (.virt 773) := by
  have c63474 := (publicBatchWrapper86_copies1983 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63475 := (publicBatchWrapper86_copies1983 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63476 := (publicBatchWrapper86_copies1983 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1026_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1026 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1026_16
  simp only [← c63474, ← c63475, ← c63476] at e_1026_16
  have hr := e_1026_16
  linear_combination hr

theorem publicBatchWrapper86_f16784 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1026 71) = a (.wire 4 63) * a (.virt 774) := by
  have c63477 := (publicBatchWrapper86_copies1983 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63478 := (publicBatchWrapper86_copies1983 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63479 := (publicBatchWrapper86_copies1983 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1026_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1026 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1026_17
  simp only [← c63477, ← c63478, ← c63479] at e_1026_17
  have hr := e_1026_17
  linear_combination hr

theorem publicBatchWrapper86_f16785 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1026 75) = a (.wire 4 63) * a (.virt 775) := by
  have c63480 := (publicBatchWrapper86_copies1983 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63481 := (publicBatchWrapper86_copies1983 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63482 := (publicBatchWrapper86_copies1983 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1026_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1026 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1026_18
  simp only [← c63480, ← c63481, ← c63482] at e_1026_18
  have hr := e_1026_18
  linear_combination hr

theorem publicBatchWrapper86_f16786 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1026 79) = a (.wire 4 63) * a (.virt 776) := by
  have c63483 := (publicBatchWrapper86_copies1983 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63484 := (publicBatchWrapper86_copies1983 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63485 := (publicBatchWrapper86_copies1983 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1026_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1026 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1026_19
  simp only [← c63483, ← c63484, ← c63485] at e_1026_19
  have hr := e_1026_19
  linear_combination hr

theorem publicBatchWrapper86_f16787 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1027 3) = a (.wire 4 63) * a (.virt 777) := by
  have c63486 := (publicBatchWrapper86_copies1983 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63487 := (publicBatchWrapper86_copies1983 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c63488 := (publicBatchWrapper86_copies1984 a h).1
  have e_1027_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1027 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1027_0
  simp only [← c63486, ← c63487, ← c63488] at e_1027_0
  have hr := e_1027_0
  linear_combination hr

theorem publicBatchWrapper86_f16788 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1027 7) = a (.wire 4 63) * a (.virt 778) := by
  have c63489 := (publicBatchWrapper86_copies1984 a h).2.1
  have c63490 := (publicBatchWrapper86_copies1984 a h).2.2.1
  have c63491 := (publicBatchWrapper86_copies1984 a h).2.2.2.1
  have e_1027_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1027 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1027_1
  simp only [← c63489, ← c63490, ← c63491] at e_1027_1
  have hr := e_1027_1
  linear_combination hr

theorem publicBatchWrapper86_f16789 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1027 11) = a (.wire 4 63) * a (.virt 779) := by
  have c63492 := (publicBatchWrapper86_copies1984 a h).2.2.2.2.1
  have c63493 := (publicBatchWrapper86_copies1984 a h).2.2.2.2.2.1
  have c63494 := (publicBatchWrapper86_copies1984 a h).2.2.2.2.2.2.1
  have e_1027_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1027 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1027_2
  simp only [← c63492, ← c63493, ← c63494] at e_1027_2
  have hr := e_1027_2
  linear_combination hr

theorem publicBatchWrapper86_f16790 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1027 15) = a (.wire 4 63) * a (.virt 780) := by
  have c63495 := (publicBatchWrapper86_copies1984 a h).2.2.2.2.2.2.2.1
  have c63496 := (publicBatchWrapper86_copies1984 a h).2.2.2.2.2.2.2.2.1
  have c63497 := (publicBatchWrapper86_copies1984 a h).2.2.2.2.2.2.2.2.2.1
  have e_1027_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1027 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1027_3
  simp only [← c63495, ← c63496, ← c63497] at e_1027_3
  have hr := e_1027_3
  linear_combination hr

theorem publicBatchWrapper86_f16791 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1027 19) = a (.wire 4 63) * a (.virt 781) := by
  have c63498 := (publicBatchWrapper86_copies1984 a h).2.2.2.2.2.2.2.2.2.2.1
  have c63499 := (publicBatchWrapper86_copies1984 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c63500 := (publicBatchWrapper86_copies1984 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1027_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1027 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1027_4
  simp only [← c63498, ← c63499, ← c63500] at e_1027_4
  have hr := e_1027_4
  linear_combination hr

theorem publicBatchWrapper86_f16792 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1027 23) = a (.wire 4 63) * a (.virt 782) := by
  have c63501 := (publicBatchWrapper86_copies1984 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63502 := (publicBatchWrapper86_copies1984 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63503 := (publicBatchWrapper86_copies1984 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1027_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1027 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1027_5
  simp only [← c63501, ← c63502, ← c63503] at e_1027_5
  have hr := e_1027_5
  linear_combination hr

theorem publicBatchWrapper86_f16793 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1027 27) = a (.wire 4 63) * a (.virt 783) := by
  have c63504 := (publicBatchWrapper86_copies1984 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63505 := (publicBatchWrapper86_copies1984 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63506 := (publicBatchWrapper86_copies1984 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1027_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1027 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1027_6
  simp only [← c63504, ← c63505, ← c63506] at e_1027_6
  have hr := e_1027_6
  linear_combination hr

theorem publicBatchWrapper86_f16794 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1027 31) = a (.wire 4 63) * a (.virt 784) := by
  have c63507 := (publicBatchWrapper86_copies1984 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63508 := (publicBatchWrapper86_copies1984 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63509 := (publicBatchWrapper86_copies1984 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1027_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1027 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1027_7
  simp only [← c63507, ← c63508, ← c63509] at e_1027_7
  have hr := e_1027_7
  linear_combination hr

theorem publicBatchWrapper86_f16795 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1027 35) = a (.wire 4 63) * a (.virt 785) := by
  have c63510 := (publicBatchWrapper86_copies1984 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63511 := (publicBatchWrapper86_copies1984 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63512 := (publicBatchWrapper86_copies1984 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1027_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1027 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1027_8
  simp only [← c63510, ← c63511, ← c63512] at e_1027_8
  have hr := e_1027_8
  linear_combination hr

theorem publicBatchWrapper86_f16796 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1027 39) = a (.wire 4 63) * a (.virt 786) := by
  have c63513 := (publicBatchWrapper86_copies1984 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63514 := (publicBatchWrapper86_copies1984 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63515 := (publicBatchWrapper86_copies1984 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1027_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1027 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1027_9
  simp only [← c63513, ← c63514, ← c63515] at e_1027_9
  have hr := e_1027_9
  linear_combination hr

theorem publicBatchWrapper86_f16797 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1027 43) = a (.wire 4 63) * a (.virt 787) := by
  have c63516 := (publicBatchWrapper86_copies1984 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63517 := (publicBatchWrapper86_copies1984 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63518 := (publicBatchWrapper86_copies1984 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1027_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1027 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1027_10
  simp only [← c63516, ← c63517, ← c63518] at e_1027_10
  have hr := e_1027_10
  linear_combination hr

theorem publicBatchWrapper86_f16798 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1027 47) = a (.wire 4 63) * a (.virt 788) := by
  have c63519 := (publicBatchWrapper86_copies1984 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c63520 := (publicBatchWrapper86_copies1985 a h).1
  have c63521 := (publicBatchWrapper86_copies1985 a h).2.1
  have e_1027_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1027 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1027_11
  simp only [← c63519, ← c63520, ← c63521] at e_1027_11
  have hr := e_1027_11
  linear_combination hr

theorem publicBatchWrapper86_f16799 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1027 51) = a (.wire 4 63) * a (.virt 789) := by
  have c63522 := (publicBatchWrapper86_copies1985 a h).2.2.1
  have c63523 := (publicBatchWrapper86_copies1985 a h).2.2.2.1
  have c63524 := (publicBatchWrapper86_copies1985 a h).2.2.2.2.1
  have e_1027_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1027 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1027_12
  simp only [← c63522, ← c63523, ← c63524] at e_1027_12
  have hr := e_1027_12
  linear_combination hr

theorem publicBatchWrapper86_f16800 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1027 55) = a (.wire 4 63) * a (.virt 790) := by
  have c63525 := (publicBatchWrapper86_copies1985 a h).2.2.2.2.2.1
  have c63526 := (publicBatchWrapper86_copies1985 a h).2.2.2.2.2.2.1
  have c63527 := (publicBatchWrapper86_copies1985 a h).2.2.2.2.2.2.2.1
  have e_1027_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1027 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1027_13
  simp only [← c63525, ← c63526, ← c63527] at e_1027_13
  have hr := e_1027_13
  linear_combination hr

theorem publicBatchWrapper86_f16801 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1027 59) = a (.wire 4 63) * a (.virt 791) := by
  have c63528 := (publicBatchWrapper86_copies1985 a h).2.2.2.2.2.2.2.2.1
  have c63529 := (publicBatchWrapper86_copies1985 a h).2.2.2.2.2.2.2.2.2.1
  have c63530 := (publicBatchWrapper86_copies1985 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_1027_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1027 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1027_14
  simp only [← c63528, ← c63529, ← c63530] at e_1027_14
  have hr := e_1027_14
  linear_combination hr

theorem publicBatchWrapper86_f16802 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1027 63) = a (.wire 4 63) * a (.virt 792) := by
  have c63531 := (publicBatchWrapper86_copies1985 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c63532 := (publicBatchWrapper86_copies1985 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63533 := (publicBatchWrapper86_copies1985 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1027_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1027 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1027_15
  simp only [← c63531, ← c63532, ← c63533] at e_1027_15
  have hr := e_1027_15
  linear_combination hr

theorem publicBatchWrapper86_f16803 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1027 67) = a (.wire 4 63) * a (.virt 793) := by
  have c63534 := (publicBatchWrapper86_copies1985 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63535 := (publicBatchWrapper86_copies1985 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63536 := (publicBatchWrapper86_copies1985 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1027_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1027 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1027_16
  simp only [← c63534, ← c63535, ← c63536] at e_1027_16
  have hr := e_1027_16
  linear_combination hr

theorem publicBatchWrapper86_f16804 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1027 71) = a (.wire 4 63) * a (.virt 794) := by
  have c63537 := (publicBatchWrapper86_copies1985 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63538 := (publicBatchWrapper86_copies1985 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63539 := (publicBatchWrapper86_copies1985 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1027_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1027 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1027_17
  simp only [← c63537, ← c63538, ← c63539] at e_1027_17
  have hr := e_1027_17
  linear_combination hr

theorem publicBatchWrapper86_f16805 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1027 75) = a (.wire 4 63) * a (.virt 795) := by
  have c63540 := (publicBatchWrapper86_copies1985 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63541 := (publicBatchWrapper86_copies1985 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63542 := (publicBatchWrapper86_copies1985 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1027_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1027 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1027_18
  simp only [← c63540, ← c63541, ← c63542] at e_1027_18
  have hr := e_1027_18
  linear_combination hr

theorem publicBatchWrapper86_f16806 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1027 79) = a (.wire 4 63) * a (.virt 796) := by
  have c63543 := (publicBatchWrapper86_copies1985 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63544 := (publicBatchWrapper86_copies1985 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63545 := (publicBatchWrapper86_copies1985 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1027_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row1027 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1027_19
  simp only [← c63543, ← c63544, ← c63545] at e_1027_19
  have hr := e_1027_19
  linear_combination hr

theorem publicBatchWrapper86_f16807 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1028 3) = a (.wire 4 63) * a (.virt 797) := by
  have c63546 := (publicBatchWrapper86_copies1985 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63547 := (publicBatchWrapper86_copies1985 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63548 := (publicBatchWrapper86_copies1985 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1028_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row1028 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1028_0
  simp only [← c63546, ← c63547, ← c63548] at e_1028_0
  have hr := e_1028_0
  linear_combination hr

theorem publicBatchWrapper86_f16808 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1028 7) = a (.wire 4 63) * a (.virt 798) := by
  have c63549 := (publicBatchWrapper86_copies1985 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63550 := (publicBatchWrapper86_copies1985 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63551 := (publicBatchWrapper86_copies1985 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_1028_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row1028 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1028_1
  simp only [← c63549, ← c63550, ← c63551] at e_1028_1
  have hr := e_1028_1
  linear_combination hr

theorem publicBatchWrapper86_f16809 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1028 11) = a (.wire 4 63) * a (.virt 799) := by
  have c63552 := (publicBatchWrapper86_copies1986 a h).1
  have c63553 := (publicBatchWrapper86_copies1986 a h).2.1
  have c63554 := (publicBatchWrapper86_copies1986 a h).2.2.1
  have e_1028_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row1028 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1028_2
  simp only [← c63552, ← c63553, ← c63554] at e_1028_2
  have hr := e_1028_2
  linear_combination hr

theorem publicBatchWrapper86_f16810 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1028 15) = a (.wire 4 63) * a (.virt 800) := by
  have c63555 := (publicBatchWrapper86_copies1986 a h).2.2.2.1
  have c63556 := (publicBatchWrapper86_copies1986 a h).2.2.2.2.1
  have c63557 := (publicBatchWrapper86_copies1986 a h).2.2.2.2.2.1
  have e_1028_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row1028 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1028_3
  simp only [← c63555, ← c63556, ← c63557] at e_1028_3
  have hr := e_1028_3
  linear_combination hr

theorem publicBatchWrapper86_f16811 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1028 19) = a (.wire 4 63) * a (.virt 801) := by
  have c63558 := (publicBatchWrapper86_copies1986 a h).2.2.2.2.2.2.1
  have c63559 := (publicBatchWrapper86_copies1986 a h).2.2.2.2.2.2.2.1
  have c63560 := (publicBatchWrapper86_copies1986 a h).2.2.2.2.2.2.2.2.1
  have e_1028_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row1028 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1028_4
  simp only [← c63558, ← c63559, ← c63560] at e_1028_4
  have hr := e_1028_4
  linear_combination hr

theorem publicBatchWrapper86_f16812 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1028 23) = a (.wire 7 19) * a (.virt 970) := by
  have c63561 := (publicBatchWrapper86_copies1986 a h).2.2.2.2.2.2.2.2.2.1
  have c63562 := (publicBatchWrapper86_copies1986 a h).2.2.2.2.2.2.2.2.2.2.1
  have c63563 := (publicBatchWrapper86_copies1986 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_1028_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row1028 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1028_5
  simp only [← c63561, ← c63562, ← c63563] at e_1028_5
  have hr := e_1028_5
  linear_combination hr

theorem publicBatchWrapper86_f16813 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1028 27) = a (.wire 7 19) * a (.virt 971) := by
  have c63564 := (publicBatchWrapper86_copies1986 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63565 := (publicBatchWrapper86_copies1986 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63566 := (publicBatchWrapper86_copies1986 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1028_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row1028 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1028_6
  simp only [← c63564, ← c63565, ← c63566] at e_1028_6
  have hr := e_1028_6
  linear_combination hr

theorem publicBatchWrapper86_f16814 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1028 31) = a (.wire 7 19) * a (.virt 972) := by
  have c63567 := (publicBatchWrapper86_copies1986 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63568 := (publicBatchWrapper86_copies1986 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63569 := (publicBatchWrapper86_copies1986 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1028_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row1028 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1028_7
  simp only [← c63567, ← c63568, ← c63569] at e_1028_7
  have hr := e_1028_7
  linear_combination hr

theorem publicBatchWrapper86_f16815 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1028 35) = a (.wire 7 19) * a (.virt 973) := by
  have c63570 := (publicBatchWrapper86_copies1986 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63571 := (publicBatchWrapper86_copies1986 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63572 := (publicBatchWrapper86_copies1986 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1028_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row1028 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1028_8
  simp only [← c63570, ← c63571, ← c63572] at e_1028_8
  have hr := e_1028_8
  linear_combination hr

theorem publicBatchWrapper86_f16816 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1028 39) = a (.wire 7 19) * a (.virt 974) := by
  have c63573 := (publicBatchWrapper86_copies1986 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63574 := (publicBatchWrapper86_copies1986 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63575 := (publicBatchWrapper86_copies1986 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1028_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row1028 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1028_9
  simp only [← c63573, ← c63574, ← c63575] at e_1028_9
  have hr := e_1028_9
  linear_combination hr

theorem publicBatchWrapper86_f16817 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1028 43) = a (.wire 7 19) * a (.virt 975) := by
  have c63576 := (publicBatchWrapper86_copies1986 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63577 := (publicBatchWrapper86_copies1986 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63578 := (publicBatchWrapper86_copies1986 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1028_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row1028 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1028_10
  simp only [← c63576, ← c63577, ← c63578] at e_1028_10
  have hr := e_1028_10
  linear_combination hr

theorem publicBatchWrapper86_f16818 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1028 47) = a (.wire 7 19) * a (.virt 976) := by
  have c63579 := (publicBatchWrapper86_copies1986 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63580 := (publicBatchWrapper86_copies1986 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63581 := (publicBatchWrapper86_copies1986 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1028_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row1028 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1028_11
  simp only [← c63579, ← c63580, ← c63581] at e_1028_11
  have hr := e_1028_11
  linear_combination hr

theorem publicBatchWrapper86_f16819 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1028 51) = a (.wire 7 19) * a (.virt 977) := by
  have c63582 := (publicBatchWrapper86_copies1986 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63583 := (publicBatchWrapper86_copies1986 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c63584 := (publicBatchWrapper86_copies1987 a h).1
  have e_1028_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row1028 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1028_12
  simp only [← c63582, ← c63583, ← c63584] at e_1028_12
  have hr := e_1028_12
  linear_combination hr

theorem publicBatchWrapper86_f16820 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1028 55) = a (.wire 7 19) * a (.virt 978) := by
  have c63585 := (publicBatchWrapper86_copies1987 a h).2.1
  have c63586 := (publicBatchWrapper86_copies1987 a h).2.2.1
  have c63587 := (publicBatchWrapper86_copies1987 a h).2.2.2.1
  have e_1028_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row1028 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1028_13
  simp only [← c63585, ← c63586, ← c63587] at e_1028_13
  have hr := e_1028_13
  linear_combination hr

theorem publicBatchWrapper86_f16821 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1028 59) = a (.wire 7 19) * a (.virt 979) := by
  have c63588 := (publicBatchWrapper86_copies1987 a h).2.2.2.2.1
  have c63589 := (publicBatchWrapper86_copies1987 a h).2.2.2.2.2.1
  have c63590 := (publicBatchWrapper86_copies1987 a h).2.2.2.2.2.2.1
  have e_1028_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row1028 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1028_14
  simp only [← c63588, ← c63589, ← c63590] at e_1028_14
  have hr := e_1028_14
  linear_combination hr

theorem publicBatchWrapper86_f16822 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1028 63) = a (.wire 7 19) * a (.virt 980) := by
  have c63591 := (publicBatchWrapper86_copies1987 a h).2.2.2.2.2.2.2.1
  have c63592 := (publicBatchWrapper86_copies1987 a h).2.2.2.2.2.2.2.2.1
  have c63593 := (publicBatchWrapper86_copies1987 a h).2.2.2.2.2.2.2.2.2.1
  have e_1028_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row1028 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1028_15
  simp only [← c63591, ← c63592, ← c63593] at e_1028_15
  have hr := e_1028_15
  linear_combination hr

theorem publicBatchWrapper86_f16823 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1028 67) = a (.wire 7 19) * a (.virt 981) := by
  have c63594 := (publicBatchWrapper86_copies1987 a h).2.2.2.2.2.2.2.2.2.2.1
  have c63595 := (publicBatchWrapper86_copies1987 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c63596 := (publicBatchWrapper86_copies1987 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1028_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row1028 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1028_16
  simp only [← c63594, ← c63595, ← c63596] at e_1028_16
  have hr := e_1028_16
  linear_combination hr

theorem publicBatchWrapper86_f16824 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1028 71) = a (.wire 7 19) * a (.virt 982) := by
  have c63597 := (publicBatchWrapper86_copies1987 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63598 := (publicBatchWrapper86_copies1987 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63599 := (publicBatchWrapper86_copies1987 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1028_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row1028 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1028_17
  simp only [← c63597, ← c63598, ← c63599] at e_1028_17
  have hr := e_1028_17
  linear_combination hr

theorem publicBatchWrapper86_f16825 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 1028 75) = a (.wire 7 19) * a (.virt 983) := by
  have c63600 := (publicBatchWrapper86_copies1987 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63601 := (publicBatchWrapper86_copies1987 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c63602 := (publicBatchWrapper86_copies1987 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_1028_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row1028 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_1028_18
  simp only [← c63600, ← c63601, ← c63602] at e_1028_18
  have hr := e_1028_18
  linear_combination hr

end Plonky2Spec.Generated
