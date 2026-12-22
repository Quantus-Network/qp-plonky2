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

theorem publicBatchWrapper86_f8826 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 628 79) = a (.wire 38 51) * a (.virt 7352) := by
  have c39603 := (publicBatchWrapper86_copies1237 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39604 := (publicBatchWrapper86_copies1237 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39605 := (publicBatchWrapper86_copies1237 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_628_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row628 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_628_19
  simp only [← c39603, ← c39604, ← c39605] at e_628_19
  have hr := e_628_19
  linear_combination hr

theorem publicBatchWrapper86_f8827 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 629 3) = a (.wire 38 51) * a (.virt 7353) := by
  have c39606 := (publicBatchWrapper86_copies1237 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39607 := (publicBatchWrapper86_copies1237 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39608 := (publicBatchWrapper86_copies1237 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_629_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row629 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_629_0
  simp only [← c39606, ← c39607, ← c39608] at e_629_0
  have hr := e_629_0
  linear_combination hr

theorem publicBatchWrapper86_f8828 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 629 7) = a (.wire 38 51) * a (.virt 7354) := by
  have c39609 := (publicBatchWrapper86_copies1237 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39610 := (publicBatchWrapper86_copies1237 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39611 := (publicBatchWrapper86_copies1237 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_629_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row629 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_629_1
  simp only [← c39609, ← c39610, ← c39611] at e_629_1
  have hr := e_629_1
  linear_combination hr

theorem publicBatchWrapper86_f8829 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 629 11) = a (.wire 38 51) * a (.virt 7355) := by
  have c39612 := (publicBatchWrapper86_copies1237 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39613 := (publicBatchWrapper86_copies1237 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39614 := (publicBatchWrapper86_copies1237 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_629_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row629 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_629_2
  simp only [← c39612, ← c39613, ← c39614] at e_629_2
  have hr := e_629_2
  linear_combination hr

theorem publicBatchWrapper86_f8830 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 629 15) = a (.wire 38 51) * a (.virt 7356) := by
  have c39615 := (publicBatchWrapper86_copies1237 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c39616 := (publicBatchWrapper86_copies1238 a h).1
  have c39617 := (publicBatchWrapper86_copies1238 a h).2.1
  have e_629_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row629 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_629_3
  simp only [← c39615, ← c39616, ← c39617] at e_629_3
  have hr := e_629_3
  linear_combination hr

theorem publicBatchWrapper86_f8831 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 629 19) = a (.wire 38 51) * a (.virt 7357) := by
  have c39618 := (publicBatchWrapper86_copies1238 a h).2.2.1
  have c39619 := (publicBatchWrapper86_copies1238 a h).2.2.2.1
  have c39620 := (publicBatchWrapper86_copies1238 a h).2.2.2.2.1
  have e_629_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row629 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_629_4
  simp only [← c39618, ← c39619, ← c39620] at e_629_4
  have hr := e_629_4
  linear_combination hr

theorem publicBatchWrapper86_f8832 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 629 23) = a (.wire 38 51) * a (.virt 7358) := by
  have c39621 := (publicBatchWrapper86_copies1238 a h).2.2.2.2.2.1
  have c39622 := (publicBatchWrapper86_copies1238 a h).2.2.2.2.2.2.1
  have c39623 := (publicBatchWrapper86_copies1238 a h).2.2.2.2.2.2.2.1
  have e_629_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row629 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_629_5
  simp only [← c39621, ← c39622, ← c39623] at e_629_5
  have hr := e_629_5
  linear_combination hr

theorem publicBatchWrapper86_f8833 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 629 27) = a (.wire 38 51) * a (.virt 7359) := by
  have c39624 := (publicBatchWrapper86_copies1238 a h).2.2.2.2.2.2.2.2.1
  have c39625 := (publicBatchWrapper86_copies1238 a h).2.2.2.2.2.2.2.2.2.1
  have c39626 := (publicBatchWrapper86_copies1238 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_629_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row629 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_629_6
  simp only [← c39624, ← c39625, ← c39626] at e_629_6
  have hr := e_629_6
  linear_combination hr

theorem publicBatchWrapper86_f8834 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 629 31) = a (.wire 38 51) * a (.virt 7360) := by
  have c39627 := (publicBatchWrapper86_copies1238 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c39628 := (publicBatchWrapper86_copies1238 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39629 := (publicBatchWrapper86_copies1238 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_629_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row629 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_629_7
  simp only [← c39627, ← c39628, ← c39629] at e_629_7
  have hr := e_629_7
  linear_combination hr

theorem publicBatchWrapper86_f8835 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 629 35) = a (.wire 38 51) * a (.virt 7361) := by
  have c39630 := (publicBatchWrapper86_copies1238 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39631 := (publicBatchWrapper86_copies1238 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39632 := (publicBatchWrapper86_copies1238 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_629_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row629 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_629_8
  simp only [← c39630, ← c39631, ← c39632] at e_629_8
  have hr := e_629_8
  linear_combination hr

theorem publicBatchWrapper86_f8836 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 629 39) = a (.wire 38 51) * a (.virt 7362) := by
  have c39633 := (publicBatchWrapper86_copies1238 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39634 := (publicBatchWrapper86_copies1238 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39635 := (publicBatchWrapper86_copies1238 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_629_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row629 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_629_9
  simp only [← c39633, ← c39634, ← c39635] at e_629_9
  have hr := e_629_9
  linear_combination hr

theorem publicBatchWrapper86_f8837 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 629 43) = a (.wire 38 51) * a (.virt 7363) := by
  have c39636 := (publicBatchWrapper86_copies1238 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39637 := (publicBatchWrapper86_copies1238 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39638 := (publicBatchWrapper86_copies1238 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_629_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row629 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_629_10
  simp only [← c39636, ← c39637, ← c39638] at e_629_10
  have hr := e_629_10
  linear_combination hr

theorem publicBatchWrapper86_f8838 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 629 47) = a (.wire 38 51) * a (.virt 7364) := by
  have c39639 := (publicBatchWrapper86_copies1238 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39640 := (publicBatchWrapper86_copies1238 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39641 := (publicBatchWrapper86_copies1238 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_629_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row629 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_629_11
  simp only [← c39639, ← c39640, ← c39641] at e_629_11
  have hr := e_629_11
  linear_combination hr

theorem publicBatchWrapper86_f8839 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 629 51) = a (.wire 38 51) * a (.virt 7365) := by
  have c39642 := (publicBatchWrapper86_copies1238 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39643 := (publicBatchWrapper86_copies1238 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39644 := (publicBatchWrapper86_copies1238 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_629_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row629 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_629_12
  simp only [← c39642, ← c39643, ← c39644] at e_629_12
  have hr := e_629_12
  linear_combination hr

theorem publicBatchWrapper86_f8840 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 629 55) = a (.wire 38 51) * a (.virt 7366) := by
  have c39645 := (publicBatchWrapper86_copies1238 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39646 := (publicBatchWrapper86_copies1238 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39647 := (publicBatchWrapper86_copies1238 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_629_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row629 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_629_13
  simp only [← c39645, ← c39646, ← c39647] at e_629_13
  have hr := e_629_13
  linear_combination hr

theorem publicBatchWrapper86_f8841 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 629 59) = a (.wire 38 51) * a (.virt 7367) := by
  have c39648 := (publicBatchWrapper86_copies1239 a h).1
  have c39649 := (publicBatchWrapper86_copies1239 a h).2.1
  have c39650 := (publicBatchWrapper86_copies1239 a h).2.2.1
  have e_629_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row629 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_629_14
  simp only [← c39648, ← c39649, ← c39650] at e_629_14
  have hr := e_629_14
  linear_combination hr

theorem publicBatchWrapper86_f8842 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 629 63) = a (.wire 38 51) * a (.virt 7368) := by
  have c39651 := (publicBatchWrapper86_copies1239 a h).2.2.2.1
  have c39652 := (publicBatchWrapper86_copies1239 a h).2.2.2.2.1
  have c39653 := (publicBatchWrapper86_copies1239 a h).2.2.2.2.2.1
  have e_629_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row629 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_629_15
  simp only [← c39651, ← c39652, ← c39653] at e_629_15
  have hr := e_629_15
  linear_combination hr

theorem publicBatchWrapper86_f8843 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 629 67) = a (.wire 38 51) * a (.virt 7369) := by
  have c39654 := (publicBatchWrapper86_copies1239 a h).2.2.2.2.2.2.1
  have c39655 := (publicBatchWrapper86_copies1239 a h).2.2.2.2.2.2.2.1
  have c39656 := (publicBatchWrapper86_copies1239 a h).2.2.2.2.2.2.2.2.1
  have e_629_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row629 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_629_16
  simp only [← c39654, ← c39655, ← c39656] at e_629_16
  have hr := e_629_16
  linear_combination hr

theorem publicBatchWrapper86_f8844 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 629 71) = a (.wire 40 7) * a (.virt 7410) := by
  have c39657 := (publicBatchWrapper86_copies1239 a h).2.2.2.2.2.2.2.2.2.1
  have c39658 := (publicBatchWrapper86_copies1239 a h).2.2.2.2.2.2.2.2.2.2.1
  have c39659 := (publicBatchWrapper86_copies1239 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_629_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row629 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_629_17
  simp only [← c39657, ← c39658, ← c39659] at e_629_17
  have hr := e_629_17
  linear_combination hr

theorem publicBatchWrapper86_f8845 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 629 75) = a (.wire 40 7) * a (.virt 7411) := by
  have c39660 := (publicBatchWrapper86_copies1239 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39661 := (publicBatchWrapper86_copies1239 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39662 := (publicBatchWrapper86_copies1239 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_629_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row629 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_629_18
  simp only [← c39660, ← c39661, ← c39662] at e_629_18
  have hr := e_629_18
  linear_combination hr

theorem publicBatchWrapper86_f8846 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 629 79) = a (.wire 40 7) * a (.virt 7412) := by
  have c39663 := (publicBatchWrapper86_copies1239 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39664 := (publicBatchWrapper86_copies1239 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39665 := (publicBatchWrapper86_copies1239 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_629_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row629 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_629_19
  simp only [← c39663, ← c39664, ← c39665] at e_629_19
  have hr := e_629_19
  linear_combination hr

theorem publicBatchWrapper86_f8847 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 630 3) = a (.wire 40 7) * a (.virt 7413) := by
  have c39666 := (publicBatchWrapper86_copies1239 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39667 := (publicBatchWrapper86_copies1239 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39668 := (publicBatchWrapper86_copies1239 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_630_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row630 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_630_0
  simp only [← c39666, ← c39667, ← c39668] at e_630_0
  have hr := e_630_0
  linear_combination hr

theorem publicBatchWrapper86_f8848 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 630 7) = a (.wire 40 7) * a (.virt 7414) := by
  have c39669 := (publicBatchWrapper86_copies1239 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39670 := (publicBatchWrapper86_copies1239 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39671 := (publicBatchWrapper86_copies1239 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_630_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row630 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_630_1
  simp only [← c39669, ← c39670, ← c39671] at e_630_1
  have hr := e_630_1
  linear_combination hr

theorem publicBatchWrapper86_f8849 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 630 11) = a (.wire 40 7) * a (.virt 7415) := by
  have c39672 := (publicBatchWrapper86_copies1239 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39673 := (publicBatchWrapper86_copies1239 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39674 := (publicBatchWrapper86_copies1239 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_630_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row630 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_630_2
  simp only [← c39672, ← c39673, ← c39674] at e_630_2
  have hr := e_630_2
  linear_combination hr

theorem publicBatchWrapper86_f8850 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 630 15) = a (.wire 40 7) * a (.virt 7416) := by
  have c39675 := (publicBatchWrapper86_copies1239 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39676 := (publicBatchWrapper86_copies1239 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39677 := (publicBatchWrapper86_copies1239 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_630_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row630 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_630_3
  simp only [← c39675, ← c39676, ← c39677] at e_630_3
  have hr := e_630_3
  linear_combination hr

theorem publicBatchWrapper86_f8851 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 630 19) = a (.wire 40 7) * a (.virt 7417) := by
  have c39678 := (publicBatchWrapper86_copies1239 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39679 := (publicBatchWrapper86_copies1239 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c39680 := (publicBatchWrapper86_copies1240 a h).1
  have e_630_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row630 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_630_4
  simp only [← c39678, ← c39679, ← c39680] at e_630_4
  have hr := e_630_4
  linear_combination hr

theorem publicBatchWrapper86_f8852 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 630 23) = a (.wire 40 7) * a (.virt 7418) := by
  have c39681 := (publicBatchWrapper86_copies1240 a h).2.1
  have c39682 := (publicBatchWrapper86_copies1240 a h).2.2.1
  have c39683 := (publicBatchWrapper86_copies1240 a h).2.2.2.1
  have e_630_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row630 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_630_5
  simp only [← c39681, ← c39682, ← c39683] at e_630_5
  have hr := e_630_5
  linear_combination hr

theorem publicBatchWrapper86_f8853 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 630 27) = a (.wire 40 7) * a (.virt 7419) := by
  have c39684 := (publicBatchWrapper86_copies1240 a h).2.2.2.2.1
  have c39685 := (publicBatchWrapper86_copies1240 a h).2.2.2.2.2.1
  have c39686 := (publicBatchWrapper86_copies1240 a h).2.2.2.2.2.2.1
  have e_630_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row630 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_630_6
  simp only [← c39684, ← c39685, ← c39686] at e_630_6
  have hr := e_630_6
  linear_combination hr

theorem publicBatchWrapper86_f8854 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 630 31) = a (.wire 40 7) * a (.virt 7420) := by
  have c39687 := (publicBatchWrapper86_copies1240 a h).2.2.2.2.2.2.2.1
  have c39688 := (publicBatchWrapper86_copies1240 a h).2.2.2.2.2.2.2.2.1
  have c39689 := (publicBatchWrapper86_copies1240 a h).2.2.2.2.2.2.2.2.2.1
  have e_630_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row630 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_630_7
  simp only [← c39687, ← c39688, ← c39689] at e_630_7
  have hr := e_630_7
  linear_combination hr

theorem publicBatchWrapper86_f8855 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 630 35) = a (.wire 40 7) * a (.virt 7421) := by
  have c39690 := (publicBatchWrapper86_copies1240 a h).2.2.2.2.2.2.2.2.2.2.1
  have c39691 := (publicBatchWrapper86_copies1240 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c39692 := (publicBatchWrapper86_copies1240 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_630_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row630 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_630_8
  simp only [← c39690, ← c39691, ← c39692] at e_630_8
  have hr := e_630_8
  linear_combination hr

theorem publicBatchWrapper86_f8856 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 630 39) = a (.wire 40 7) * a (.virt 7422) := by
  have c39693 := (publicBatchWrapper86_copies1240 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39694 := (publicBatchWrapper86_copies1240 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39695 := (publicBatchWrapper86_copies1240 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_630_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row630 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_630_9
  simp only [← c39693, ← c39694, ← c39695] at e_630_9
  have hr := e_630_9
  linear_combination hr

theorem publicBatchWrapper86_f8857 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 630 43) = a (.wire 40 7) * a (.virt 7423) := by
  have c39696 := (publicBatchWrapper86_copies1240 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39697 := (publicBatchWrapper86_copies1240 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39698 := (publicBatchWrapper86_copies1240 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_630_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row630 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_630_10
  simp only [← c39696, ← c39697, ← c39698] at e_630_10
  have hr := e_630_10
  linear_combination hr

theorem publicBatchWrapper86_f8858 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 630 47) = a (.wire 40 7) * a (.virt 7424) := by
  have c39699 := (publicBatchWrapper86_copies1240 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39700 := (publicBatchWrapper86_copies1240 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39701 := (publicBatchWrapper86_copies1240 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_630_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row630 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_630_11
  simp only [← c39699, ← c39700, ← c39701] at e_630_11
  have hr := e_630_11
  linear_combination hr

theorem publicBatchWrapper86_f8859 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 630 51) = a (.wire 40 7) * a (.virt 7425) := by
  have c39702 := (publicBatchWrapper86_copies1240 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39703 := (publicBatchWrapper86_copies1240 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39704 := (publicBatchWrapper86_copies1240 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_630_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row630 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_630_12
  simp only [← c39702, ← c39703, ← c39704] at e_630_12
  have hr := e_630_12
  linear_combination hr

theorem publicBatchWrapper86_f8860 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 630 55) = a (.wire 40 7) * a (.virt 7426) := by
  have c39705 := (publicBatchWrapper86_copies1240 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39706 := (publicBatchWrapper86_copies1240 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39707 := (publicBatchWrapper86_copies1240 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_630_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row630 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_630_13
  simp only [← c39705, ← c39706, ← c39707] at e_630_13
  have hr := e_630_13
  linear_combination hr

theorem publicBatchWrapper86_f8861 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 630 59) = a (.wire 40 7) * a (.virt 7427) := by
  have c39708 := (publicBatchWrapper86_copies1240 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39709 := (publicBatchWrapper86_copies1240 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39710 := (publicBatchWrapper86_copies1240 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_630_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row630 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_630_14
  simp only [← c39708, ← c39709, ← c39710] at e_630_14
  have hr := e_630_14
  linear_combination hr

theorem publicBatchWrapper86_f8862 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 630 63) = a (.wire 40 7) * a (.virt 7428) := by
  have c39711 := (publicBatchWrapper86_copies1240 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c39712 := (publicBatchWrapper86_copies1241 a h).1
  have c39713 := (publicBatchWrapper86_copies1241 a h).2.1
  have e_630_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row630 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_630_15
  simp only [← c39711, ← c39712, ← c39713] at e_630_15
  have hr := e_630_15
  linear_combination hr

theorem publicBatchWrapper86_f8863 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 630 67) = a (.wire 40 7) * a (.virt 7429) := by
  have c39714 := (publicBatchWrapper86_copies1241 a h).2.2.1
  have c39715 := (publicBatchWrapper86_copies1241 a h).2.2.2.1
  have c39716 := (publicBatchWrapper86_copies1241 a h).2.2.2.2.1
  have e_630_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row630 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_630_16
  simp only [← c39714, ← c39715, ← c39716] at e_630_16
  have hr := e_630_16
  linear_combination hr

theorem publicBatchWrapper86_f8864 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 630 71) = a (.wire 40 7) * a (.virt 7430) := by
  have c39717 := (publicBatchWrapper86_copies1241 a h).2.2.2.2.2.1
  have c39718 := (publicBatchWrapper86_copies1241 a h).2.2.2.2.2.2.1
  have c39719 := (publicBatchWrapper86_copies1241 a h).2.2.2.2.2.2.2.1
  have e_630_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row630 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_630_17
  simp only [← c39717, ← c39718, ← c39719] at e_630_17
  have hr := e_630_17
  linear_combination hr

theorem publicBatchWrapper86_f8865 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 630 75) = a (.wire 40 7) * a (.virt 7431) := by
  have c39720 := (publicBatchWrapper86_copies1241 a h).2.2.2.2.2.2.2.2.1
  have c39721 := (publicBatchWrapper86_copies1241 a h).2.2.2.2.2.2.2.2.2.1
  have c39722 := (publicBatchWrapper86_copies1241 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_630_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row630 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_630_18
  simp only [← c39720, ← c39721, ← c39722] at e_630_18
  have hr := e_630_18
  linear_combination hr

theorem publicBatchWrapper86_f8866 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 630 79) = a (.wire 40 7) * a (.virt 7432) := by
  have c39723 := (publicBatchWrapper86_copies1241 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c39724 := (publicBatchWrapper86_copies1241 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39725 := (publicBatchWrapper86_copies1241 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_630_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row630 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_630_19
  simp only [← c39723, ← c39724, ← c39725] at e_630_19
  have hr := e_630_19
  linear_combination hr

theorem publicBatchWrapper86_f8867 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 631 3) = a (.wire 40 7) * a (.virt 7433) := by
  have c39726 := (publicBatchWrapper86_copies1241 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39727 := (publicBatchWrapper86_copies1241 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39728 := (publicBatchWrapper86_copies1241 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_631_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row631 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_631_0
  simp only [← c39726, ← c39727, ← c39728] at e_631_0
  have hr := e_631_0
  linear_combination hr

theorem publicBatchWrapper86_f8868 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 631 7) = a (.wire 40 7) * a (.virt 7434) := by
  have c39729 := (publicBatchWrapper86_copies1241 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39730 := (publicBatchWrapper86_copies1241 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39731 := (publicBatchWrapper86_copies1241 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_631_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row631 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_631_1
  simp only [← c39729, ← c39730, ← c39731] at e_631_1
  have hr := e_631_1
  linear_combination hr

theorem publicBatchWrapper86_f8869 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 631 11) = a (.wire 40 7) * a (.virt 7435) := by
  have c39732 := (publicBatchWrapper86_copies1241 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39733 := (publicBatchWrapper86_copies1241 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39734 := (publicBatchWrapper86_copies1241 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_631_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row631 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_631_2
  simp only [← c39732, ← c39733, ← c39734] at e_631_2
  have hr := e_631_2
  linear_combination hr

theorem publicBatchWrapper86_f8870 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 631 15) = a (.wire 40 7) * a (.virt 7436) := by
  have c39735 := (publicBatchWrapper86_copies1241 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39736 := (publicBatchWrapper86_copies1241 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39737 := (publicBatchWrapper86_copies1241 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_631_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row631 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_631_3
  simp only [← c39735, ← c39736, ← c39737] at e_631_3
  have hr := e_631_3
  linear_combination hr

theorem publicBatchWrapper86_f8871 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 631 19) = a (.wire 40 7) * a (.virt 7437) := by
  have c39738 := (publicBatchWrapper86_copies1241 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39739 := (publicBatchWrapper86_copies1241 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39740 := (publicBatchWrapper86_copies1241 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_631_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row631 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_631_4
  simp only [← c39738, ← c39739, ← c39740] at e_631_4
  have hr := e_631_4
  linear_combination hr

theorem publicBatchWrapper86_f8872 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 631 23) = a (.wire 40 7) * a (.virt 7438) := by
  have c39741 := (publicBatchWrapper86_copies1241 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39742 := (publicBatchWrapper86_copies1241 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39743 := (publicBatchWrapper86_copies1241 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_631_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row631 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_631_5
  simp only [← c39741, ← c39742, ← c39743] at e_631_5
  have hr := e_631_5
  linear_combination hr

theorem publicBatchWrapper86_f8873 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 631 27) = a (.wire 40 7) * a (.virt 7439) := by
  have c39744 := (publicBatchWrapper86_copies1242 a h).1
  have c39745 := (publicBatchWrapper86_copies1242 a h).2.1
  have c39746 := (publicBatchWrapper86_copies1242 a h).2.2.1
  have e_631_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row631 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_631_6
  simp only [← c39744, ← c39745, ← c39746] at e_631_6
  have hr := e_631_6
  linear_combination hr

theorem publicBatchWrapper86_f8874 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 631 31) = a (.wire 40 7) * a (.virt 7440) := by
  have c39747 := (publicBatchWrapper86_copies1242 a h).2.2.2.1
  have c39748 := (publicBatchWrapper86_copies1242 a h).2.2.2.2.1
  have c39749 := (publicBatchWrapper86_copies1242 a h).2.2.2.2.2.1
  have e_631_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row631 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_631_7
  simp only [← c39747, ← c39748, ← c39749] at e_631_7
  have hr := e_631_7
  linear_combination hr

theorem publicBatchWrapper86_f8875 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 631 35) = a (.wire 40 7) * a (.virt 7441) := by
  have c39750 := (publicBatchWrapper86_copies1242 a h).2.2.2.2.2.2.1
  have c39751 := (publicBatchWrapper86_copies1242 a h).2.2.2.2.2.2.2.1
  have c39752 := (publicBatchWrapper86_copies1242 a h).2.2.2.2.2.2.2.2.1
  have e_631_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row631 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_631_8
  simp only [← c39750, ← c39751, ← c39752] at e_631_8
  have hr := e_631_8
  linear_combination hr

theorem publicBatchWrapper86_f8876 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 631 39) = a (.wire 40 7) * a (.virt 7442) := by
  have c39753 := (publicBatchWrapper86_copies1242 a h).2.2.2.2.2.2.2.2.2.1
  have c39754 := (publicBatchWrapper86_copies1242 a h).2.2.2.2.2.2.2.2.2.2.1
  have c39755 := (publicBatchWrapper86_copies1242 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_631_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row631 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_631_9
  simp only [← c39753, ← c39754, ← c39755] at e_631_9
  have hr := e_631_9
  linear_combination hr

theorem publicBatchWrapper86_f8877 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 631 43) = a (.wire 40 7) * a (.virt 7443) := by
  have c39756 := (publicBatchWrapper86_copies1242 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39757 := (publicBatchWrapper86_copies1242 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39758 := (publicBatchWrapper86_copies1242 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_631_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row631 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_631_10
  simp only [← c39756, ← c39757, ← c39758] at e_631_10
  have hr := e_631_10
  linear_combination hr

theorem publicBatchWrapper86_f8878 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 631 47) = a (.wire 40 7) * a (.virt 7444) := by
  have c39759 := (publicBatchWrapper86_copies1242 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39760 := (publicBatchWrapper86_copies1242 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39761 := (publicBatchWrapper86_copies1242 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_631_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row631 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_631_11
  simp only [← c39759, ← c39760, ← c39761] at e_631_11
  have hr := e_631_11
  linear_combination hr

theorem publicBatchWrapper86_f8879 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 631 51) = a (.wire 40 7) * a (.virt 7445) := by
  have c39762 := (publicBatchWrapper86_copies1242 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39763 := (publicBatchWrapper86_copies1242 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39764 := (publicBatchWrapper86_copies1242 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_631_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row631 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_631_12
  simp only [← c39762, ← c39763, ← c39764] at e_631_12
  have hr := e_631_12
  linear_combination hr

theorem publicBatchWrapper86_f8880 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 631 55) = a (.wire 40 7) * a (.virt 7446) := by
  have c39765 := (publicBatchWrapper86_copies1242 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39766 := (publicBatchWrapper86_copies1242 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39767 := (publicBatchWrapper86_copies1242 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_631_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row631 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_631_13
  simp only [← c39765, ← c39766, ← c39767] at e_631_13
  have hr := e_631_13
  linear_combination hr

theorem publicBatchWrapper86_f8881 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 631 59) = a (.wire 40 7) * a (.virt 7447) := by
  have c39768 := (publicBatchWrapper86_copies1242 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39769 := (publicBatchWrapper86_copies1242 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39770 := (publicBatchWrapper86_copies1242 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_631_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row631 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_631_14
  simp only [← c39768, ← c39769, ← c39770] at e_631_14
  have hr := e_631_14
  linear_combination hr

theorem publicBatchWrapper86_f8882 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 631 63) = a (.wire 40 7) * a (.virt 7448) := by
  have c39771 := (publicBatchWrapper86_copies1242 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39772 := (publicBatchWrapper86_copies1242 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39773 := (publicBatchWrapper86_copies1242 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_631_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row631 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_631_15
  simp only [← c39771, ← c39772, ← c39773] at e_631_15
  have hr := e_631_15
  linear_combination hr

theorem publicBatchWrapper86_f8883 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 631 67) = a (.wire 40 7) * a (.virt 7449) := by
  have c39774 := (publicBatchWrapper86_copies1242 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39775 := (publicBatchWrapper86_copies1242 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c39776 := (publicBatchWrapper86_copies1243 a h).1
  have e_631_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row631 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_631_16
  simp only [← c39774, ← c39775, ← c39776] at e_631_16
  have hr := e_631_16
  linear_combination hr

theorem publicBatchWrapper86_f8884 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 631 71) = a (.wire 40 7) * a (.virt 7450) := by
  have c39777 := (publicBatchWrapper86_copies1243 a h).2.1
  have c39778 := (publicBatchWrapper86_copies1243 a h).2.2.1
  have c39779 := (publicBatchWrapper86_copies1243 a h).2.2.2.1
  have e_631_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row631 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_631_17
  simp only [← c39777, ← c39778, ← c39779] at e_631_17
  have hr := e_631_17
  linear_combination hr

theorem publicBatchWrapper86_f8885 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 631 75) = a (.wire 40 7) * a (.virt 7451) := by
  have c39780 := (publicBatchWrapper86_copies1243 a h).2.2.2.2.1
  have c39781 := (publicBatchWrapper86_copies1243 a h).2.2.2.2.2.1
  have c39782 := (publicBatchWrapper86_copies1243 a h).2.2.2.2.2.2.1
  have e_631_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row631 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_631_18
  simp only [← c39780, ← c39781, ← c39782] at e_631_18
  have hr := e_631_18
  linear_combination hr

theorem publicBatchWrapper86_f8886 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 631 79) = a (.wire 40 7) * a (.virt 7452) := by
  have c39783 := (publicBatchWrapper86_copies1243 a h).2.2.2.2.2.2.2.1
  have c39784 := (publicBatchWrapper86_copies1243 a h).2.2.2.2.2.2.2.2.1
  have c39785 := (publicBatchWrapper86_copies1243 a h).2.2.2.2.2.2.2.2.2.1
  have e_631_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row631 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_631_19
  simp only [← c39783, ← c39784, ← c39785] at e_631_19
  have hr := e_631_19
  linear_combination hr

theorem publicBatchWrapper86_f8887 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 632 3) = a (.wire 40 7) * a (.virt 7453) := by
  have c39786 := (publicBatchWrapper86_copies1243 a h).2.2.2.2.2.2.2.2.2.2.1
  have c39787 := (publicBatchWrapper86_copies1243 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c39788 := (publicBatchWrapper86_copies1243 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_632_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row632 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_632_0
  simp only [← c39786, ← c39787, ← c39788] at e_632_0
  have hr := e_632_0
  linear_combination hr

theorem publicBatchWrapper86_f8888 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 632 7) = a (.wire 40 7) * a (.virt 7454) := by
  have c39789 := (publicBatchWrapper86_copies1243 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39790 := (publicBatchWrapper86_copies1243 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39791 := (publicBatchWrapper86_copies1243 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_632_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row632 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_632_1
  simp only [← c39789, ← c39790, ← c39791] at e_632_1
  have hr := e_632_1
  linear_combination hr

theorem publicBatchWrapper86_f8889 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 632 11) = a (.wire 40 7) * a (.virt 7455) := by
  have c39792 := (publicBatchWrapper86_copies1243 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39793 := (publicBatchWrapper86_copies1243 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39794 := (publicBatchWrapper86_copies1243 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_632_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row632 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_632_2
  simp only [← c39792, ← c39793, ← c39794] at e_632_2
  have hr := e_632_2
  linear_combination hr

theorem publicBatchWrapper86_f8890 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 632 15) = a (.wire 40 7) * a (.virt 7456) := by
  have c39795 := (publicBatchWrapper86_copies1243 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39796 := (publicBatchWrapper86_copies1243 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39797 := (publicBatchWrapper86_copies1243 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_632_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row632 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_632_3
  simp only [← c39795, ← c39796, ← c39797] at e_632_3
  have hr := e_632_3
  linear_combination hr

theorem publicBatchWrapper86_f8891 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 632 19) = a (.wire 40 7) * a (.virt 7457) := by
  have c39798 := (publicBatchWrapper86_copies1243 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39799 := (publicBatchWrapper86_copies1243 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39800 := (publicBatchWrapper86_copies1243 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_632_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row632 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_632_4
  simp only [← c39798, ← c39799, ← c39800] at e_632_4
  have hr := e_632_4
  linear_combination hr

theorem publicBatchWrapper86_f8892 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 632 23) = a (.wire 40 7) * a (.virt 7458) := by
  have c39801 := (publicBatchWrapper86_copies1243 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39802 := (publicBatchWrapper86_copies1243 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39803 := (publicBatchWrapper86_copies1243 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_632_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row632 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_632_5
  simp only [← c39801, ← c39802, ← c39803] at e_632_5
  have hr := e_632_5
  linear_combination hr

theorem publicBatchWrapper86_f8893 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 632 27) = a (.wire 40 7) * a (.virt 7459) := by
  have c39804 := (publicBatchWrapper86_copies1243 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39805 := (publicBatchWrapper86_copies1243 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39806 := (publicBatchWrapper86_copies1243 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_632_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row632 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_632_6
  simp only [← c39804, ← c39805, ← c39806] at e_632_6
  have hr := e_632_6
  linear_combination hr

theorem publicBatchWrapper86_f8894 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 632 31) = a (.wire 40 7) * a (.virt 7460) := by
  have c39807 := (publicBatchWrapper86_copies1243 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c39808 := (publicBatchWrapper86_copies1244 a h).1
  have c39809 := (publicBatchWrapper86_copies1244 a h).2.1
  have e_632_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row632 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_632_7
  simp only [← c39807, ← c39808, ← c39809] at e_632_7
  have hr := e_632_7
  linear_combination hr

theorem publicBatchWrapper86_f8895 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 632 35) = a (.wire 40 7) * a (.virt 7461) := by
  have c39810 := (publicBatchWrapper86_copies1244 a h).2.2.1
  have c39811 := (publicBatchWrapper86_copies1244 a h).2.2.2.1
  have c39812 := (publicBatchWrapper86_copies1244 a h).2.2.2.2.1
  have e_632_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row632 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_632_8
  simp only [← c39810, ← c39811, ← c39812] at e_632_8
  have hr := e_632_8
  linear_combination hr

theorem publicBatchWrapper86_f8896 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 632 39) = a (.wire 40 7) * a (.virt 7462) := by
  have c39813 := (publicBatchWrapper86_copies1244 a h).2.2.2.2.2.1
  have c39814 := (publicBatchWrapper86_copies1244 a h).2.2.2.2.2.2.1
  have c39815 := (publicBatchWrapper86_copies1244 a h).2.2.2.2.2.2.2.1
  have e_632_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row632 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_632_9
  simp only [← c39813, ← c39814, ← c39815] at e_632_9
  have hr := e_632_9
  linear_combination hr

theorem publicBatchWrapper86_f8897 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 632 43) = a (.wire 40 7) * a (.virt 7463) := by
  have c39816 := (publicBatchWrapper86_copies1244 a h).2.2.2.2.2.2.2.2.1
  have c39817 := (publicBatchWrapper86_copies1244 a h).2.2.2.2.2.2.2.2.2.1
  have c39818 := (publicBatchWrapper86_copies1244 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_632_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row632 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_632_10
  simp only [← c39816, ← c39817, ← c39818] at e_632_10
  have hr := e_632_10
  linear_combination hr

theorem publicBatchWrapper86_f8898 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 632 47) = a (.wire 40 7) * a (.virt 7464) := by
  have c39819 := (publicBatchWrapper86_copies1244 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c39820 := (publicBatchWrapper86_copies1244 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39821 := (publicBatchWrapper86_copies1244 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_632_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row632 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_632_11
  simp only [← c39819, ← c39820, ← c39821] at e_632_11
  have hr := e_632_11
  linear_combination hr

theorem publicBatchWrapper86_f8899 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 632 51) = a (.wire 40 7) * a (.virt 7465) := by
  have c39822 := (publicBatchWrapper86_copies1244 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39823 := (publicBatchWrapper86_copies1244 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39824 := (publicBatchWrapper86_copies1244 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_632_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row632 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_632_12
  simp only [← c39822, ← c39823, ← c39824] at e_632_12
  have hr := e_632_12
  linear_combination hr

theorem publicBatchWrapper86_f8900 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 632 55) = a (.wire 40 7) * a (.virt 7466) := by
  have c39825 := (publicBatchWrapper86_copies1244 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39826 := (publicBatchWrapper86_copies1244 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39827 := (publicBatchWrapper86_copies1244 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_632_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row632 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_632_13
  simp only [← c39825, ← c39826, ← c39827] at e_632_13
  have hr := e_632_13
  linear_combination hr

theorem publicBatchWrapper86_f8901 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 632 59) = a (.wire 40 7) * a (.virt 7467) := by
  have c39828 := (publicBatchWrapper86_copies1244 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39829 := (publicBatchWrapper86_copies1244 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39830 := (publicBatchWrapper86_copies1244 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_632_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row632 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_632_14
  simp only [← c39828, ← c39829, ← c39830] at e_632_14
  have hr := e_632_14
  linear_combination hr

theorem publicBatchWrapper86_f8902 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 632 63) = a (.wire 40 7) * a (.virt 7468) := by
  have c39831 := (publicBatchWrapper86_copies1244 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39832 := (publicBatchWrapper86_copies1244 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39833 := (publicBatchWrapper86_copies1244 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_632_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row632 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_632_15
  simp only [← c39831, ← c39832, ← c39833] at e_632_15
  have hr := e_632_15
  linear_combination hr

theorem publicBatchWrapper86_f8903 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 632 67) = a (.wire 40 7) * a (.virt 7469) := by
  have c39834 := (publicBatchWrapper86_copies1244 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39835 := (publicBatchWrapper86_copies1244 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39836 := (publicBatchWrapper86_copies1244 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_632_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row632 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_632_16
  simp only [← c39834, ← c39835, ← c39836] at e_632_16
  have hr := e_632_16
  linear_combination hr

theorem publicBatchWrapper86_f8904 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 632 71) = a (.wire 40 7) * a (.virt 7470) := by
  have c39837 := (publicBatchWrapper86_copies1244 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39838 := (publicBatchWrapper86_copies1244 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39839 := (publicBatchWrapper86_copies1244 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_632_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row632 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_632_17
  simp only [← c39837, ← c39838, ← c39839] at e_632_17
  have hr := e_632_17
  linear_combination hr

theorem publicBatchWrapper86_f8905 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 632 75) = a (.wire 40 7) * a (.virt 7471) := by
  have c39840 := (publicBatchWrapper86_copies1245 a h).1
  have c39841 := (publicBatchWrapper86_copies1245 a h).2.1
  have c39842 := (publicBatchWrapper86_copies1245 a h).2.2.1
  have e_632_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row632 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_632_18
  simp only [← c39840, ← c39841, ← c39842] at e_632_18
  have hr := e_632_18
  linear_combination hr

theorem publicBatchWrapper86_f8906 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 632 79) = a (.wire 40 7) * a (.virt 7472) := by
  have c39843 := (publicBatchWrapper86_copies1245 a h).2.2.2.1
  have c39844 := (publicBatchWrapper86_copies1245 a h).2.2.2.2.1
  have c39845 := (publicBatchWrapper86_copies1245 a h).2.2.2.2.2.1
  have e_632_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row632 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_632_19
  simp only [← c39843, ← c39844, ← c39845] at e_632_19
  have hr := e_632_19
  linear_combination hr

theorem publicBatchWrapper86_f8907 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 633 3) = a (.wire 40 7) * a (.virt 7473) := by
  have c39846 := (publicBatchWrapper86_copies1245 a h).2.2.2.2.2.2.1
  have c39847 := (publicBatchWrapper86_copies1245 a h).2.2.2.2.2.2.2.1
  have c39848 := (publicBatchWrapper86_copies1245 a h).2.2.2.2.2.2.2.2.1
  have e_633_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row633 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_633_0
  simp only [← c39846, ← c39847, ← c39848] at e_633_0
  have hr := e_633_0
  linear_combination hr

theorem publicBatchWrapper86_f8908 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 633 7) = a (.wire 40 7) * a (.virt 7474) := by
  have c39849 := (publicBatchWrapper86_copies1245 a h).2.2.2.2.2.2.2.2.2.1
  have c39850 := (publicBatchWrapper86_copies1245 a h).2.2.2.2.2.2.2.2.2.2.1
  have c39851 := (publicBatchWrapper86_copies1245 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_633_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row633 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_633_1
  simp only [← c39849, ← c39850, ← c39851] at e_633_1
  have hr := e_633_1
  linear_combination hr

theorem publicBatchWrapper86_f8909 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 633 11) = a (.wire 40 7) * a (.virt 7475) := by
  have c39852 := (publicBatchWrapper86_copies1245 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39853 := (publicBatchWrapper86_copies1245 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39854 := (publicBatchWrapper86_copies1245 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_633_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row633 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_633_2
  simp only [← c39852, ← c39853, ← c39854] at e_633_2
  have hr := e_633_2
  linear_combination hr

theorem publicBatchWrapper86_f8910 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 633 15) = a (.wire 40 7) * a (.virt 7476) := by
  have c39855 := (publicBatchWrapper86_copies1245 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39856 := (publicBatchWrapper86_copies1245 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39857 := (publicBatchWrapper86_copies1245 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_633_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row633 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_633_3
  simp only [← c39855, ← c39856, ← c39857] at e_633_3
  have hr := e_633_3
  linear_combination hr

theorem publicBatchWrapper86_f8911 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 633 19) = a (.wire 40 7) * a (.virt 7477) := by
  have c39858 := (publicBatchWrapper86_copies1245 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39859 := (publicBatchWrapper86_copies1245 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39860 := (publicBatchWrapper86_copies1245 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_633_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row633 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_633_4
  simp only [← c39858, ← c39859, ← c39860] at e_633_4
  have hr := e_633_4
  linear_combination hr

theorem publicBatchWrapper86_f8912 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 633 23) = a (.wire 40 7) * a (.virt 7478) := by
  have c39861 := (publicBatchWrapper86_copies1245 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39862 := (publicBatchWrapper86_copies1245 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39863 := (publicBatchWrapper86_copies1245 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_633_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row633 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_633_5
  simp only [← c39861, ← c39862, ← c39863] at e_633_5
  have hr := e_633_5
  linear_combination hr

theorem publicBatchWrapper86_f8913 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 633 27) = a (.wire 40 7) * a (.virt 7479) := by
  have c39864 := (publicBatchWrapper86_copies1245 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39865 := (publicBatchWrapper86_copies1245 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39866 := (publicBatchWrapper86_copies1245 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_633_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row633 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_633_6
  simp only [← c39864, ← c39865, ← c39866] at e_633_6
  have hr := e_633_6
  linear_combination hr

theorem publicBatchWrapper86_f8914 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 633 31) = a (.wire 40 7) * a (.virt 7480) := by
  have c39867 := (publicBatchWrapper86_copies1245 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39868 := (publicBatchWrapper86_copies1245 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39869 := (publicBatchWrapper86_copies1245 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_633_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row633 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_633_7
  simp only [← c39867, ← c39868, ← c39869] at e_633_7
  have hr := e_633_7
  linear_combination hr

theorem publicBatchWrapper86_f8915 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 633 35) = a (.wire 40 7) * a (.virt 7481) := by
  have c39870 := (publicBatchWrapper86_copies1245 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39871 := (publicBatchWrapper86_copies1245 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c39872 := (publicBatchWrapper86_copies1246 a h).1
  have e_633_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row633 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_633_8
  simp only [← c39870, ← c39871, ← c39872] at e_633_8
  have hr := e_633_8
  linear_combination hr

theorem publicBatchWrapper86_f8916 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 633 39) = a (.wire 40 7) * a (.virt 7482) := by
  have c39873 := (publicBatchWrapper86_copies1246 a h).2.1
  have c39874 := (publicBatchWrapper86_copies1246 a h).2.2.1
  have c39875 := (publicBatchWrapper86_copies1246 a h).2.2.2.1
  have e_633_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row633 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_633_9
  simp only [← c39873, ← c39874, ← c39875] at e_633_9
  have hr := e_633_9
  linear_combination hr

theorem publicBatchWrapper86_f8917 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 633 43) = a (.wire 40 7) * a (.virt 7483) := by
  have c39876 := (publicBatchWrapper86_copies1246 a h).2.2.2.2.1
  have c39877 := (publicBatchWrapper86_copies1246 a h).2.2.2.2.2.1
  have c39878 := (publicBatchWrapper86_copies1246 a h).2.2.2.2.2.2.1
  have e_633_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row633 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_633_10
  simp only [← c39876, ← c39877, ← c39878] at e_633_10
  have hr := e_633_10
  linear_combination hr

theorem publicBatchWrapper86_f8918 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 633 47) = a (.wire 40 7) * a (.virt 7484) := by
  have c39879 := (publicBatchWrapper86_copies1246 a h).2.2.2.2.2.2.2.1
  have c39880 := (publicBatchWrapper86_copies1246 a h).2.2.2.2.2.2.2.2.1
  have c39881 := (publicBatchWrapper86_copies1246 a h).2.2.2.2.2.2.2.2.2.1
  have e_633_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row633 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_633_11
  simp only [← c39879, ← c39880, ← c39881] at e_633_11
  have hr := e_633_11
  linear_combination hr

theorem publicBatchWrapper86_f8919 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 633 51) = a (.wire 40 7) * a (.virt 7485) := by
  have c39882 := (publicBatchWrapper86_copies1246 a h).2.2.2.2.2.2.2.2.2.2.1
  have c39883 := (publicBatchWrapper86_copies1246 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c39884 := (publicBatchWrapper86_copies1246 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_633_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row633 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_633_12
  simp only [← c39882, ← c39883, ← c39884] at e_633_12
  have hr := e_633_12
  linear_combination hr

theorem publicBatchWrapper86_f8920 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 633 55) = a (.wire 40 7) * a (.virt 7486) := by
  have c39885 := (publicBatchWrapper86_copies1246 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39886 := (publicBatchWrapper86_copies1246 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39887 := (publicBatchWrapper86_copies1246 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_633_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row633 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_633_13
  simp only [← c39885, ← c39886, ← c39887] at e_633_13
  have hr := e_633_13
  linear_combination hr

theorem publicBatchWrapper86_f8921 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 633 59) = a (.wire 40 7) * a (.virt 7487) := by
  have c39888 := (publicBatchWrapper86_copies1246 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39889 := (publicBatchWrapper86_copies1246 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39890 := (publicBatchWrapper86_copies1246 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_633_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row633 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_633_14
  simp only [← c39888, ← c39889, ← c39890] at e_633_14
  have hr := e_633_14
  linear_combination hr

theorem publicBatchWrapper86_f8922 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 633 63) = a (.wire 40 7) * a (.virt 7488) := by
  have c39891 := (publicBatchWrapper86_copies1246 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39892 := (publicBatchWrapper86_copies1246 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39893 := (publicBatchWrapper86_copies1246 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_633_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row633 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_633_15
  simp only [← c39891, ← c39892, ← c39893] at e_633_15
  have hr := e_633_15
  linear_combination hr

theorem publicBatchWrapper86_f8923 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 633 67) = a (.wire 40 7) * a (.virt 7489) := by
  have c39894 := (publicBatchWrapper86_copies1246 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39895 := (publicBatchWrapper86_copies1246 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39896 := (publicBatchWrapper86_copies1246 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_633_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row633 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_633_16
  simp only [← c39894, ← c39895, ← c39896] at e_633_16
  have hr := e_633_16
  linear_combination hr

theorem publicBatchWrapper86_f8924 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 633 71) = a (.wire 40 7) * a (.virt 7490) := by
  have c39897 := (publicBatchWrapper86_copies1246 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39898 := (publicBatchWrapper86_copies1246 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39899 := (publicBatchWrapper86_copies1246 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_633_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row633 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_633_17
  simp only [← c39897, ← c39898, ← c39899] at e_633_17
  have hr := e_633_17
  linear_combination hr

theorem publicBatchWrapper86_f8925 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 633 75) = a (.wire 40 7) * a (.virt 7491) := by
  have c39900 := (publicBatchWrapper86_copies1246 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39901 := (publicBatchWrapper86_copies1246 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39902 := (publicBatchWrapper86_copies1246 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_633_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row633 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_633_18
  simp only [← c39900, ← c39901, ← c39902] at e_633_18
  have hr := e_633_18
  linear_combination hr

theorem publicBatchWrapper86_f8926 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 633 79) = a (.wire 40 7) * a (.virt 7492) := by
  have c39903 := (publicBatchWrapper86_copies1246 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c39904 := (publicBatchWrapper86_copies1247 a h).1
  have c39905 := (publicBatchWrapper86_copies1247 a h).2.1
  have e_633_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row633 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_633_19
  simp only [← c39903, ← c39904, ← c39905] at e_633_19
  have hr := e_633_19
  linear_combination hr

theorem publicBatchWrapper86_f8927 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 634 3) = a (.wire 40 7) * a (.virt 7493) := by
  have c39906 := (publicBatchWrapper86_copies1247 a h).2.2.1
  have c39907 := (publicBatchWrapper86_copies1247 a h).2.2.2.1
  have c39908 := (publicBatchWrapper86_copies1247 a h).2.2.2.2.1
  have e_634_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row634 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_634_0
  simp only [← c39906, ← c39907, ← c39908] at e_634_0
  have hr := e_634_0
  linear_combination hr

theorem publicBatchWrapper86_f8928 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 634 7) = a (.wire 40 7) * a (.virt 7494) := by
  have c39909 := (publicBatchWrapper86_copies1247 a h).2.2.2.2.2.1
  have c39910 := (publicBatchWrapper86_copies1247 a h).2.2.2.2.2.2.1
  have c39911 := (publicBatchWrapper86_copies1247 a h).2.2.2.2.2.2.2.1
  have e_634_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row634 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_634_1
  simp only [← c39909, ← c39910, ← c39911] at e_634_1
  have hr := e_634_1
  linear_combination hr

theorem publicBatchWrapper86_f8929 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 634 11) = a (.wire 40 7) * a (.virt 7495) := by
  have c39912 := (publicBatchWrapper86_copies1247 a h).2.2.2.2.2.2.2.2.1
  have c39913 := (publicBatchWrapper86_copies1247 a h).2.2.2.2.2.2.2.2.2.1
  have c39914 := (publicBatchWrapper86_copies1247 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_634_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row634 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_634_2
  simp only [← c39912, ← c39913, ← c39914] at e_634_2
  have hr := e_634_2
  linear_combination hr

theorem publicBatchWrapper86_f8930 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 634 15) = a (.wire 40 7) * a (.virt 7496) := by
  have c39915 := (publicBatchWrapper86_copies1247 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c39916 := (publicBatchWrapper86_copies1247 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39917 := (publicBatchWrapper86_copies1247 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_634_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row634 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_634_3
  simp only [← c39915, ← c39916, ← c39917] at e_634_3
  have hr := e_634_3
  linear_combination hr

theorem publicBatchWrapper86_f8931 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 634 19) = a (.wire 40 7) * a (.virt 7497) := by
  have c39918 := (publicBatchWrapper86_copies1247 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39919 := (publicBatchWrapper86_copies1247 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39920 := (publicBatchWrapper86_copies1247 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_634_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row634 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_634_4
  simp only [← c39918, ← c39919, ← c39920] at e_634_4
  have hr := e_634_4
  linear_combination hr

theorem publicBatchWrapper86_f8932 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 634 23) = a (.wire 40 7) * a (.virt 7498) := by
  have c39921 := (publicBatchWrapper86_copies1247 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39922 := (publicBatchWrapper86_copies1247 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39923 := (publicBatchWrapper86_copies1247 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_634_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row634 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_634_5
  simp only [← c39921, ← c39922, ← c39923] at e_634_5
  have hr := e_634_5
  linear_combination hr

theorem publicBatchWrapper86_f8933 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 634 27) = a (.wire 40 7) * a (.virt 7499) := by
  have c39924 := (publicBatchWrapper86_copies1247 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39925 := (publicBatchWrapper86_copies1247 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39926 := (publicBatchWrapper86_copies1247 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_634_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row634 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_634_6
  simp only [← c39924, ← c39925, ← c39926] at e_634_6
  have hr := e_634_6
  linear_combination hr

theorem publicBatchWrapper86_f8934 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 634 31) = a (.wire 40 7) * a (.virt 7500) := by
  have c39927 := (publicBatchWrapper86_copies1247 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39928 := (publicBatchWrapper86_copies1247 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39929 := (publicBatchWrapper86_copies1247 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_634_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row634 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_634_7
  simp only [← c39927, ← c39928, ← c39929] at e_634_7
  have hr := e_634_7
  linear_combination hr

theorem publicBatchWrapper86_f8935 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 634 35) = a (.wire 40 7) * a (.virt 7501) := by
  have c39930 := (publicBatchWrapper86_copies1247 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39931 := (publicBatchWrapper86_copies1247 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39932 := (publicBatchWrapper86_copies1247 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_634_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row634 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_634_8
  simp only [← c39930, ← c39931, ← c39932] at e_634_8
  have hr := e_634_8
  linear_combination hr

theorem publicBatchWrapper86_f8936 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 634 39) = a (.wire 40 7) * a (.virt 7502) := by
  have c39933 := (publicBatchWrapper86_copies1247 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39934 := (publicBatchWrapper86_copies1247 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39935 := (publicBatchWrapper86_copies1247 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_634_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row634 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_634_9
  simp only [← c39933, ← c39934, ← c39935] at e_634_9
  have hr := e_634_9
  linear_combination hr

theorem publicBatchWrapper86_f8937 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 634 43) = a (.wire 40 7) * a (.virt 7503) := by
  have c39936 := (publicBatchWrapper86_copies1248 a h).1
  have c39937 := (publicBatchWrapper86_copies1248 a h).2.1
  have c39938 := (publicBatchWrapper86_copies1248 a h).2.2.1
  have e_634_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row634 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_634_10
  simp only [← c39936, ← c39937, ← c39938] at e_634_10
  have hr := e_634_10
  linear_combination hr

theorem publicBatchWrapper86_f8938 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 634 47) = a (.wire 40 7) * a (.virt 7504) := by
  have c39939 := (publicBatchWrapper86_copies1248 a h).2.2.2.1
  have c39940 := (publicBatchWrapper86_copies1248 a h).2.2.2.2.1
  have c39941 := (publicBatchWrapper86_copies1248 a h).2.2.2.2.2.1
  have e_634_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row634 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_634_11
  simp only [← c39939, ← c39940, ← c39941] at e_634_11
  have hr := e_634_11
  linear_combination hr

theorem publicBatchWrapper86_f8939 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 634 51) = a (.wire 40 7) * a (.virt 7505) := by
  have c39942 := (publicBatchWrapper86_copies1248 a h).2.2.2.2.2.2.1
  have c39943 := (publicBatchWrapper86_copies1248 a h).2.2.2.2.2.2.2.1
  have c39944 := (publicBatchWrapper86_copies1248 a h).2.2.2.2.2.2.2.2.1
  have e_634_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row634 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_634_12
  simp only [← c39942, ← c39943, ← c39944] at e_634_12
  have hr := e_634_12
  linear_combination hr

theorem publicBatchWrapper86_f8940 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 634 55) = a (.wire 40 7) * a (.virt 7506) := by
  have c39945 := (publicBatchWrapper86_copies1248 a h).2.2.2.2.2.2.2.2.2.1
  have c39946 := (publicBatchWrapper86_copies1248 a h).2.2.2.2.2.2.2.2.2.2.1
  have c39947 := (publicBatchWrapper86_copies1248 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_634_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row634 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_634_13
  simp only [← c39945, ← c39946, ← c39947] at e_634_13
  have hr := e_634_13
  linear_combination hr

theorem publicBatchWrapper86_f8941 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 634 59) = a (.wire 40 7) * a (.virt 7507) := by
  have c39948 := (publicBatchWrapper86_copies1248 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39949 := (publicBatchWrapper86_copies1248 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39950 := (publicBatchWrapper86_copies1248 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_634_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row634 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_634_14
  simp only [← c39948, ← c39949, ← c39950] at e_634_14
  have hr := e_634_14
  linear_combination hr

theorem publicBatchWrapper86_f8942 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 634 63) = a (.wire 40 7) * a (.virt 7508) := by
  have c39951 := (publicBatchWrapper86_copies1248 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39952 := (publicBatchWrapper86_copies1248 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39953 := (publicBatchWrapper86_copies1248 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_634_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row634 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_634_15
  simp only [← c39951, ← c39952, ← c39953] at e_634_15
  have hr := e_634_15
  linear_combination hr

theorem publicBatchWrapper86_f8943 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 634 67) = a (.wire 40 7) * a (.virt 7509) := by
  have c39954 := (publicBatchWrapper86_copies1248 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39955 := (publicBatchWrapper86_copies1248 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39956 := (publicBatchWrapper86_copies1248 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_634_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row634 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_634_16
  simp only [← c39954, ← c39955, ← c39956] at e_634_16
  have hr := e_634_16
  linear_combination hr

theorem publicBatchWrapper86_f8944 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 634 71) = a (.wire 40 7) * a (.virt 7510) := by
  have c39957 := (publicBatchWrapper86_copies1248 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39958 := (publicBatchWrapper86_copies1248 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39959 := (publicBatchWrapper86_copies1248 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_634_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row634 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_634_17
  simp only [← c39957, ← c39958, ← c39959] at e_634_17
  have hr := e_634_17
  linear_combination hr

theorem publicBatchWrapper86_f8945 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 634 75) = a (.wire 40 7) * a (.virt 7511) := by
  have c39960 := (publicBatchWrapper86_copies1248 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39961 := (publicBatchWrapper86_copies1248 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39962 := (publicBatchWrapper86_copies1248 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_634_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row634 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_634_18
  simp only [← c39960, ← c39961, ← c39962] at e_634_18
  have hr := e_634_18
  linear_combination hr

theorem publicBatchWrapper86_f8946 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 634 79) = a (.wire 40 7) * a (.virt 7512) := by
  have c39963 := (publicBatchWrapper86_copies1248 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39964 := (publicBatchWrapper86_copies1248 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39965 := (publicBatchWrapper86_copies1248 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_634_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row634 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_634_19
  simp only [← c39963, ← c39964, ← c39965] at e_634_19
  have hr := e_634_19
  linear_combination hr

theorem publicBatchWrapper86_f8947 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 635 3) = a (.wire 40 7) * a (.virt 7513) := by
  have c39966 := (publicBatchWrapper86_copies1248 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39967 := (publicBatchWrapper86_copies1248 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c39968 := (publicBatchWrapper86_copies1249 a h).1
  have e_635_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row635 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_635_0
  simp only [← c39966, ← c39967, ← c39968] at e_635_0
  have hr := e_635_0
  linear_combination hr

theorem publicBatchWrapper86_f8948 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 635 7) = a (.wire 40 7) * a (.virt 7514) := by
  have c39969 := (publicBatchWrapper86_copies1249 a h).2.1
  have c39970 := (publicBatchWrapper86_copies1249 a h).2.2.1
  have c39971 := (publicBatchWrapper86_copies1249 a h).2.2.2.1
  have e_635_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row635 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_635_1
  simp only [← c39969, ← c39970, ← c39971] at e_635_1
  have hr := e_635_1
  linear_combination hr

theorem publicBatchWrapper86_f8949 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 635 11) = a (.wire 40 7) * a (.virt 7515) := by
  have c39972 := (publicBatchWrapper86_copies1249 a h).2.2.2.2.1
  have c39973 := (publicBatchWrapper86_copies1249 a h).2.2.2.2.2.1
  have c39974 := (publicBatchWrapper86_copies1249 a h).2.2.2.2.2.2.1
  have e_635_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row635 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_635_2
  simp only [← c39972, ← c39973, ← c39974] at e_635_2
  have hr := e_635_2
  linear_combination hr

theorem publicBatchWrapper86_f8950 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 635 15) = a (.wire 40 7) * a (.virt 7516) := by
  have c39975 := (publicBatchWrapper86_copies1249 a h).2.2.2.2.2.2.2.1
  have c39976 := (publicBatchWrapper86_copies1249 a h).2.2.2.2.2.2.2.2.1
  have c39977 := (publicBatchWrapper86_copies1249 a h).2.2.2.2.2.2.2.2.2.1
  have e_635_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row635 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_635_3
  simp only [← c39975, ← c39976, ← c39977] at e_635_3
  have hr := e_635_3
  linear_combination hr

theorem publicBatchWrapper86_f8951 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 635 19) = a (.wire 40 7) * a (.virt 7517) := by
  have c39978 := (publicBatchWrapper86_copies1249 a h).2.2.2.2.2.2.2.2.2.2.1
  have c39979 := (publicBatchWrapper86_copies1249 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c39980 := (publicBatchWrapper86_copies1249 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_635_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row635 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_635_4
  simp only [← c39978, ← c39979, ← c39980] at e_635_4
  have hr := e_635_4
  linear_combination hr

theorem publicBatchWrapper86_f8952 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 635 23) = a (.wire 40 7) * a (.virt 7518) := by
  have c39981 := (publicBatchWrapper86_copies1249 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39982 := (publicBatchWrapper86_copies1249 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39983 := (publicBatchWrapper86_copies1249 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_635_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row635 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_635_5
  simp only [← c39981, ← c39982, ← c39983] at e_635_5
  have hr := e_635_5
  linear_combination hr

theorem publicBatchWrapper86_f8953 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 635 27) = a (.wire 40 7) * a (.virt 7519) := by
  have c39984 := (publicBatchWrapper86_copies1249 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39985 := (publicBatchWrapper86_copies1249 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39986 := (publicBatchWrapper86_copies1249 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_635_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row635 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_635_6
  simp only [← c39984, ← c39985, ← c39986] at e_635_6
  have hr := e_635_6
  linear_combination hr

theorem publicBatchWrapper86_f8954 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 635 31) = a (.wire 40 7) * a (.virt 7520) := by
  have c39987 := (publicBatchWrapper86_copies1249 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39988 := (publicBatchWrapper86_copies1249 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39989 := (publicBatchWrapper86_copies1249 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_635_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row635 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_635_7
  simp only [← c39987, ← c39988, ← c39989] at e_635_7
  have hr := e_635_7
  linear_combination hr

theorem publicBatchWrapper86_f8955 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 635 35) = a (.wire 40 7) * a (.virt 7521) := by
  have c39990 := (publicBatchWrapper86_copies1249 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39991 := (publicBatchWrapper86_copies1249 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39992 := (publicBatchWrapper86_copies1249 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_635_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row635 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_635_8
  simp only [← c39990, ← c39991, ← c39992] at e_635_8
  have hr := e_635_8
  linear_combination hr

theorem publicBatchWrapper86_f8956 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 635 39) = a (.wire 40 7) * a (.virt 7522) := by
  have c39993 := (publicBatchWrapper86_copies1249 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39994 := (publicBatchWrapper86_copies1249 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39995 := (publicBatchWrapper86_copies1249 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_635_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row635 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_635_9
  simp only [← c39993, ← c39994, ← c39995] at e_635_9
  have hr := e_635_9
  linear_combination hr

theorem publicBatchWrapper86_f8957 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 635 43) = a (.wire 40 7) * a (.virt 7523) := by
  have c39996 := (publicBatchWrapper86_copies1249 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39997 := (publicBatchWrapper86_copies1249 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c39998 := (publicBatchWrapper86_copies1249 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_635_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row635 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_635_10
  simp only [← c39996, ← c39997, ← c39998] at e_635_10
  have hr := e_635_10
  linear_combination hr

theorem publicBatchWrapper86_f8958 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 635 47) = a (.wire 40 7) * a (.virt 7524) := by
  have c39999 := (publicBatchWrapper86_copies1249 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c40000 := (publicBatchWrapper86_copies1250 a h).1
  have c40001 := (publicBatchWrapper86_copies1250 a h).2.1
  have e_635_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row635 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_635_11
  simp only [← c39999, ← c40000, ← c40001] at e_635_11
  have hr := e_635_11
  linear_combination hr

theorem publicBatchWrapper86_f8959 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 635 51) = a (.wire 40 7) * a (.virt 7525) := by
  have c40002 := (publicBatchWrapper86_copies1250 a h).2.2.1
  have c40003 := (publicBatchWrapper86_copies1250 a h).2.2.2.1
  have c40004 := (publicBatchWrapper86_copies1250 a h).2.2.2.2.1
  have e_635_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row635 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_635_12
  simp only [← c40002, ← c40003, ← c40004] at e_635_12
  have hr := e_635_12
  linear_combination hr

theorem publicBatchWrapper86_f8960 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 635 55) = a (.wire 40 7) * a (.virt 7526) := by
  have c40005 := (publicBatchWrapper86_copies1250 a h).2.2.2.2.2.1
  have c40006 := (publicBatchWrapper86_copies1250 a h).2.2.2.2.2.2.1
  have c40007 := (publicBatchWrapper86_copies1250 a h).2.2.2.2.2.2.2.1
  have e_635_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row635 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_635_13
  simp only [← c40005, ← c40006, ← c40007] at e_635_13
  have hr := e_635_13
  linear_combination hr

theorem publicBatchWrapper86_f8961 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 635 59) = a (.wire 40 7) * a (.virt 7527) := by
  have c40008 := (publicBatchWrapper86_copies1250 a h).2.2.2.2.2.2.2.2.1
  have c40009 := (publicBatchWrapper86_copies1250 a h).2.2.2.2.2.2.2.2.2.1
  have c40010 := (publicBatchWrapper86_copies1250 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_635_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row635 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_635_14
  simp only [← c40008, ← c40009, ← c40010] at e_635_14
  have hr := e_635_14
  linear_combination hr

theorem publicBatchWrapper86_f8962 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 635 63) = a (.wire 40 7) * a (.virt 7528) := by
  have c40011 := (publicBatchWrapper86_copies1250 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c40012 := (publicBatchWrapper86_copies1250 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40013 := (publicBatchWrapper86_copies1250 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_635_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row635 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_635_15
  simp only [← c40011, ← c40012, ← c40013] at e_635_15
  have hr := e_635_15
  linear_combination hr

theorem publicBatchWrapper86_f8963 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 635 67) = a (.wire 40 7) * a (.virt 7529) := by
  have c40014 := (publicBatchWrapper86_copies1250 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40015 := (publicBatchWrapper86_copies1250 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40016 := (publicBatchWrapper86_copies1250 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_635_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row635 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_635_16
  simp only [← c40014, ← c40015, ← c40016] at e_635_16
  have hr := e_635_16
  linear_combination hr

theorem publicBatchWrapper86_f8964 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 635 71) = a (.wire 40 7) * a (.virt 7530) := by
  have c40017 := (publicBatchWrapper86_copies1250 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40018 := (publicBatchWrapper86_copies1250 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40019 := (publicBatchWrapper86_copies1250 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_635_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row635 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_635_17
  simp only [← c40017, ← c40018, ← c40019] at e_635_17
  have hr := e_635_17
  linear_combination hr

theorem publicBatchWrapper86_f8965 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 635 75) = a (.wire 40 7) * a (.virt 7531) := by
  have c40020 := (publicBatchWrapper86_copies1250 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40021 := (publicBatchWrapper86_copies1250 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40022 := (publicBatchWrapper86_copies1250 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_635_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row635 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_635_18
  simp only [← c40020, ← c40021, ← c40022] at e_635_18
  have hr := e_635_18
  linear_combination hr

theorem publicBatchWrapper86_f8966 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 635 79) = a (.wire 40 7) * a (.virt 7532) := by
  have c40023 := (publicBatchWrapper86_copies1250 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40024 := (publicBatchWrapper86_copies1250 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40025 := (publicBatchWrapper86_copies1250 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_635_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row635 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_635_19
  simp only [← c40023, ← c40024, ← c40025] at e_635_19
  have hr := e_635_19
  linear_combination hr

theorem publicBatchWrapper86_f8967 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 636 3) = a (.wire 40 7) * a (.virt 7533) := by
  have c40026 := (publicBatchWrapper86_copies1250 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40027 := (publicBatchWrapper86_copies1250 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40028 := (publicBatchWrapper86_copies1250 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_636_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row636 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_636_0
  simp only [← c40026, ← c40027, ← c40028] at e_636_0
  have hr := e_636_0
  linear_combination hr

theorem publicBatchWrapper86_f8968 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 636 7) = a (.wire 40 7) * a (.virt 7534) := by
  have c40029 := (publicBatchWrapper86_copies1250 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40030 := (publicBatchWrapper86_copies1250 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40031 := (publicBatchWrapper86_copies1250 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_636_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row636 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_636_1
  simp only [← c40029, ← c40030, ← c40031] at e_636_1
  have hr := e_636_1
  linear_combination hr

theorem publicBatchWrapper86_f8969 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 636 11) = a (.wire 40 7) * a (.virt 7535) := by
  have c40032 := (publicBatchWrapper86_copies1251 a h).1
  have c40033 := (publicBatchWrapper86_copies1251 a h).2.1
  have c40034 := (publicBatchWrapper86_copies1251 a h).2.2.1
  have e_636_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row636 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_636_2
  simp only [← c40032, ← c40033, ← c40034] at e_636_2
  have hr := e_636_2
  linear_combination hr

theorem publicBatchWrapper86_f8970 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 636 15) = a (.wire 40 7) * a (.virt 7536) := by
  have c40035 := (publicBatchWrapper86_copies1251 a h).2.2.2.1
  have c40036 := (publicBatchWrapper86_copies1251 a h).2.2.2.2.1
  have c40037 := (publicBatchWrapper86_copies1251 a h).2.2.2.2.2.1
  have e_636_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row636 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_636_3
  simp only [← c40035, ← c40036, ← c40037] at e_636_3
  have hr := e_636_3
  linear_combination hr

theorem publicBatchWrapper86_f8971 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 636 19) = a (.wire 40 7) * a (.virt 7537) := by
  have c40038 := (publicBatchWrapper86_copies1251 a h).2.2.2.2.2.2.1
  have c40039 := (publicBatchWrapper86_copies1251 a h).2.2.2.2.2.2.2.1
  have c40040 := (publicBatchWrapper86_copies1251 a h).2.2.2.2.2.2.2.2.1
  have e_636_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row636 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_636_4
  simp only [← c40038, ← c40039, ← c40040] at e_636_4
  have hr := e_636_4
  linear_combination hr

theorem publicBatchWrapper86_f8972 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 636 23) = a (.wire 40 7) * a (.virt 7538) := by
  have c40041 := (publicBatchWrapper86_copies1251 a h).2.2.2.2.2.2.2.2.2.1
  have c40042 := (publicBatchWrapper86_copies1251 a h).2.2.2.2.2.2.2.2.2.2.1
  have c40043 := (publicBatchWrapper86_copies1251 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_636_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row636 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_636_5
  simp only [← c40041, ← c40042, ← c40043] at e_636_5
  have hr := e_636_5
  linear_combination hr

theorem publicBatchWrapper86_f8973 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 636 27) = a (.wire 40 7) * a (.virt 7539) := by
  have c40044 := (publicBatchWrapper86_copies1251 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40045 := (publicBatchWrapper86_copies1251 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40046 := (publicBatchWrapper86_copies1251 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_636_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row636 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_636_6
  simp only [← c40044, ← c40045, ← c40046] at e_636_6
  have hr := e_636_6
  linear_combination hr

theorem publicBatchWrapper86_f8974 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 636 31) = a (.wire 40 7) * a (.virt 7540) := by
  have c40047 := (publicBatchWrapper86_copies1251 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40048 := (publicBatchWrapper86_copies1251 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40049 := (publicBatchWrapper86_copies1251 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_636_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row636 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_636_7
  simp only [← c40047, ← c40048, ← c40049] at e_636_7
  have hr := e_636_7
  linear_combination hr

theorem publicBatchWrapper86_f8975 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 636 35) = a (.wire 40 7) * a (.virt 7541) := by
  have c40050 := (publicBatchWrapper86_copies1251 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40051 := (publicBatchWrapper86_copies1251 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40052 := (publicBatchWrapper86_copies1251 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_636_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row636 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_636_8
  simp only [← c40050, ← c40051, ← c40052] at e_636_8
  have hr := e_636_8
  linear_combination hr

theorem publicBatchWrapper86_f8976 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 636 39) = a (.wire 40 7) * a (.virt 7542) := by
  have c40053 := (publicBatchWrapper86_copies1251 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40054 := (publicBatchWrapper86_copies1251 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40055 := (publicBatchWrapper86_copies1251 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_636_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row636 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_636_9
  simp only [← c40053, ← c40054, ← c40055] at e_636_9
  have hr := e_636_9
  linear_combination hr

theorem publicBatchWrapper86_f8977 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 636 43) = a (.wire 40 7) * a (.virt 7543) := by
  have c40056 := (publicBatchWrapper86_copies1251 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40057 := (publicBatchWrapper86_copies1251 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40058 := (publicBatchWrapper86_copies1251 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_636_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row636 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_636_10
  simp only [← c40056, ← c40057, ← c40058] at e_636_10
  have hr := e_636_10
  linear_combination hr

theorem publicBatchWrapper86_f8978 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 636 47) = a (.wire 40 7) * a (.virt 7544) := by
  have c40059 := (publicBatchWrapper86_copies1251 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40060 := (publicBatchWrapper86_copies1251 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40061 := (publicBatchWrapper86_copies1251 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_636_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row636 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_636_11
  simp only [← c40059, ← c40060, ← c40061] at e_636_11
  have hr := e_636_11
  linear_combination hr

theorem publicBatchWrapper86_f8979 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 636 51) = a (.wire 40 7) * a (.virt 7545) := by
  have c40062 := (publicBatchWrapper86_copies1251 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40063 := (publicBatchWrapper86_copies1251 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c40064 := (publicBatchWrapper86_copies1252 a h).1
  have e_636_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row636 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_636_12
  simp only [← c40062, ← c40063, ← c40064] at e_636_12
  have hr := e_636_12
  linear_combination hr

theorem publicBatchWrapper86_f8980 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 636 55) = a (.wire 40 7) * a (.virt 7546) := by
  have c40065 := (publicBatchWrapper86_copies1252 a h).2.1
  have c40066 := (publicBatchWrapper86_copies1252 a h).2.2.1
  have c40067 := (publicBatchWrapper86_copies1252 a h).2.2.2.1
  have e_636_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row636 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_636_13
  simp only [← c40065, ← c40066, ← c40067] at e_636_13
  have hr := e_636_13
  linear_combination hr

theorem publicBatchWrapper86_f8981 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 636 59) = a (.wire 40 7) * a (.virt 7547) := by
  have c40068 := (publicBatchWrapper86_copies1252 a h).2.2.2.2.1
  have c40069 := (publicBatchWrapper86_copies1252 a h).2.2.2.2.2.1
  have c40070 := (publicBatchWrapper86_copies1252 a h).2.2.2.2.2.2.1
  have e_636_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row636 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_636_14
  simp only [← c40068, ← c40069, ← c40070] at e_636_14
  have hr := e_636_14
  linear_combination hr

theorem publicBatchWrapper86_f8982 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 636 63) = a (.wire 40 7) * a (.virt 7548) := by
  have c40071 := (publicBatchWrapper86_copies1252 a h).2.2.2.2.2.2.2.1
  have c40072 := (publicBatchWrapper86_copies1252 a h).2.2.2.2.2.2.2.2.1
  have c40073 := (publicBatchWrapper86_copies1252 a h).2.2.2.2.2.2.2.2.2.1
  have e_636_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row636 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_636_15
  simp only [← c40071, ← c40072, ← c40073] at e_636_15
  have hr := e_636_15
  linear_combination hr

theorem publicBatchWrapper86_f8983 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 636 67) = a (.wire 40 7) * a (.virt 7549) := by
  have c40074 := (publicBatchWrapper86_copies1252 a h).2.2.2.2.2.2.2.2.2.2.1
  have c40075 := (publicBatchWrapper86_copies1252 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c40076 := (publicBatchWrapper86_copies1252 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_636_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row636 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_636_16
  simp only [← c40074, ← c40075, ← c40076] at e_636_16
  have hr := e_636_16
  linear_combination hr

theorem publicBatchWrapper86_f8984 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 636 71) = a (.wire 40 7) * a (.virt 7550) := by
  have c40077 := (publicBatchWrapper86_copies1252 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40078 := (publicBatchWrapper86_copies1252 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40079 := (publicBatchWrapper86_copies1252 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_636_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row636 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_636_17
  simp only [← c40077, ← c40078, ← c40079] at e_636_17
  have hr := e_636_17
  linear_combination hr

theorem publicBatchWrapper86_f8985 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 636 75) = a (.wire 40 7) * a (.virt 7551) := by
  have c40080 := (publicBatchWrapper86_copies1252 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40081 := (publicBatchWrapper86_copies1252 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40082 := (publicBatchWrapper86_copies1252 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_636_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row636 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_636_18
  simp only [← c40080, ← c40081, ← c40082] at e_636_18
  have hr := e_636_18
  linear_combination hr

theorem publicBatchWrapper86_f8986 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 636 79) = a (.wire 40 7) * a (.virt 7552) := by
  have c40083 := (publicBatchWrapper86_copies1252 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40084 := (publicBatchWrapper86_copies1252 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40085 := (publicBatchWrapper86_copies1252 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_636_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row636 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_636_19
  simp only [← c40083, ← c40084, ← c40085] at e_636_19
  have hr := e_636_19
  linear_combination hr

theorem publicBatchWrapper86_f8987 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 637 3) = a (.wire 40 7) * a (.virt 7553) := by
  have c40086 := (publicBatchWrapper86_copies1252 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40087 := (publicBatchWrapper86_copies1252 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40088 := (publicBatchWrapper86_copies1252 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_637_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row637 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_637_0
  simp only [← c40086, ← c40087, ← c40088] at e_637_0
  have hr := e_637_0
  linear_combination hr

theorem publicBatchWrapper86_f8988 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 637 7) = a (.wire 40 7) * a (.virt 7554) := by
  have c40089 := (publicBatchWrapper86_copies1252 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40090 := (publicBatchWrapper86_copies1252 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40091 := (publicBatchWrapper86_copies1252 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_637_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row637 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_637_1
  simp only [← c40089, ← c40090, ← c40091] at e_637_1
  have hr := e_637_1
  linear_combination hr

theorem publicBatchWrapper86_f8989 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 637 11) = a (.wire 40 7) * a (.virt 7555) := by
  have c40092 := (publicBatchWrapper86_copies1252 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40093 := (publicBatchWrapper86_copies1252 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40094 := (publicBatchWrapper86_copies1252 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_637_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row637 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_637_2
  simp only [← c40092, ← c40093, ← c40094] at e_637_2
  have hr := e_637_2
  linear_combination hr

theorem publicBatchWrapper86_f8990 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 637 15) = a (.wire 40 7) * a (.virt 7556) := by
  have c40095 := (publicBatchWrapper86_copies1252 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c40096 := (publicBatchWrapper86_copies1253 a h).1
  have c40097 := (publicBatchWrapper86_copies1253 a h).2.1
  have e_637_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row637 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_637_3
  simp only [← c40095, ← c40096, ← c40097] at e_637_3
  have hr := e_637_3
  linear_combination hr

theorem publicBatchWrapper86_f8991 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 637 19) = a (.wire 40 7) * a (.virt 7557) := by
  have c40098 := (publicBatchWrapper86_copies1253 a h).2.2.1
  have c40099 := (publicBatchWrapper86_copies1253 a h).2.2.2.1
  have c40100 := (publicBatchWrapper86_copies1253 a h).2.2.2.2.1
  have e_637_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row637 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_637_4
  simp only [← c40098, ← c40099, ← c40100] at e_637_4
  have hr := e_637_4
  linear_combination hr

theorem publicBatchWrapper86_f8992 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 637 23) = a (.wire 40 7) * a (.virt 7558) := by
  have c40101 := (publicBatchWrapper86_copies1253 a h).2.2.2.2.2.1
  have c40102 := (publicBatchWrapper86_copies1253 a h).2.2.2.2.2.2.1
  have c40103 := (publicBatchWrapper86_copies1253 a h).2.2.2.2.2.2.2.1
  have e_637_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row637 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_637_5
  simp only [← c40101, ← c40102, ← c40103] at e_637_5
  have hr := e_637_5
  linear_combination hr

theorem publicBatchWrapper86_f8993 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 637 27) = a (.wire 40 7) * a (.virt 7559) := by
  have c40104 := (publicBatchWrapper86_copies1253 a h).2.2.2.2.2.2.2.2.1
  have c40105 := (publicBatchWrapper86_copies1253 a h).2.2.2.2.2.2.2.2.2.1
  have c40106 := (publicBatchWrapper86_copies1253 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_637_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row637 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_637_6
  simp only [← c40104, ← c40105, ← c40106] at e_637_6
  have hr := e_637_6
  linear_combination hr

theorem publicBatchWrapper86_f8994 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 637 31) = a (.wire 40 7) * a (.virt 7560) := by
  have c40107 := (publicBatchWrapper86_copies1253 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c40108 := (publicBatchWrapper86_copies1253 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40109 := (publicBatchWrapper86_copies1253 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_637_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row637 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_637_7
  simp only [← c40107, ← c40108, ← c40109] at e_637_7
  have hr := e_637_7
  linear_combination hr

theorem publicBatchWrapper86_f8995 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 637 35) = a (.wire 40 7) * a (.virt 7561) := by
  have c40110 := (publicBatchWrapper86_copies1253 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40111 := (publicBatchWrapper86_copies1253 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40112 := (publicBatchWrapper86_copies1253 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_637_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row637 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_637_8
  simp only [← c40110, ← c40111, ← c40112] at e_637_8
  have hr := e_637_8
  linear_combination hr

theorem publicBatchWrapper86_f8996 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 637 39) = a (.wire 40 7) * a (.virt 7562) := by
  have c40113 := (publicBatchWrapper86_copies1253 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40114 := (publicBatchWrapper86_copies1253 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40115 := (publicBatchWrapper86_copies1253 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_637_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row637 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_637_9
  simp only [← c40113, ← c40114, ← c40115] at e_637_9
  have hr := e_637_9
  linear_combination hr

theorem publicBatchWrapper86_f8997 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 637 43) = a (.wire 40 7) * a (.virt 7563) := by
  have c40116 := (publicBatchWrapper86_copies1253 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40117 := (publicBatchWrapper86_copies1253 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40118 := (publicBatchWrapper86_copies1253 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_637_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row637 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_637_10
  simp only [← c40116, ← c40117, ← c40118] at e_637_10
  have hr := e_637_10
  linear_combination hr

theorem publicBatchWrapper86_f8998 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 637 47) = a (.wire 40 7) * a (.virt 7564) := by
  have c40119 := (publicBatchWrapper86_copies1253 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40120 := (publicBatchWrapper86_copies1253 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40121 := (publicBatchWrapper86_copies1253 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_637_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row637 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_637_11
  simp only [← c40119, ← c40120, ← c40121] at e_637_11
  have hr := e_637_11
  linear_combination hr

theorem publicBatchWrapper86_f8999 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 637 51) = a (.wire 40 7) * a (.virt 7565) := by
  have c40122 := (publicBatchWrapper86_copies1253 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40123 := (publicBatchWrapper86_copies1253 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40124 := (publicBatchWrapper86_copies1253 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_637_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row637 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_637_12
  simp only [← c40122, ← c40123, ← c40124] at e_637_12
  have hr := e_637_12
  linear_combination hr

theorem publicBatchWrapper86_f9000 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 637 55) = a (.wire 40 7) * a (.virt 7566) := by
  have c40125 := (publicBatchWrapper86_copies1253 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40126 := (publicBatchWrapper86_copies1253 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40127 := (publicBatchWrapper86_copies1253 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_637_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row637 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_637_13
  simp only [← c40125, ← c40126, ← c40127] at e_637_13
  have hr := e_637_13
  linear_combination hr

theorem publicBatchWrapper86_f9001 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 637 59) = a (.wire 40 7) * a (.virt 7567) := by
  have c40128 := (publicBatchWrapper86_copies1254 a h).1
  have c40129 := (publicBatchWrapper86_copies1254 a h).2.1
  have c40130 := (publicBatchWrapper86_copies1254 a h).2.2.1
  have e_637_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row637 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_637_14
  simp only [← c40128, ← c40129, ← c40130] at e_637_14
  have hr := e_637_14
  linear_combination hr

theorem publicBatchWrapper86_f9002 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 637 63) = a (.wire 40 7) * a (.virt 7568) := by
  have c40131 := (publicBatchWrapper86_copies1254 a h).2.2.2.1
  have c40132 := (publicBatchWrapper86_copies1254 a h).2.2.2.2.1
  have c40133 := (publicBatchWrapper86_copies1254 a h).2.2.2.2.2.1
  have e_637_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row637 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_637_15
  simp only [← c40131, ← c40132, ← c40133] at e_637_15
  have hr := e_637_15
  linear_combination hr

theorem publicBatchWrapper86_f9003 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 637 67) = a (.wire 40 7) * a (.virt 7569) := by
  have c40134 := (publicBatchWrapper86_copies1254 a h).2.2.2.2.2.2.1
  have c40135 := (publicBatchWrapper86_copies1254 a h).2.2.2.2.2.2.2.1
  have c40136 := (publicBatchWrapper86_copies1254 a h).2.2.2.2.2.2.2.2.1
  have e_637_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row637 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_637_16
  simp only [← c40134, ← c40135, ← c40136] at e_637_16
  have hr := e_637_16
  linear_combination hr

theorem publicBatchWrapper86_f9004 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 637 71) = a (.wire 40 43) * a (.virt 7610) := by
  have c40137 := (publicBatchWrapper86_copies1254 a h).2.2.2.2.2.2.2.2.2.1
  have c40138 := (publicBatchWrapper86_copies1254 a h).2.2.2.2.2.2.2.2.2.2.1
  have c40139 := (publicBatchWrapper86_copies1254 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_637_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row637 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_637_17
  simp only [← c40137, ← c40138, ← c40139] at e_637_17
  have hr := e_637_17
  linear_combination hr

theorem publicBatchWrapper86_f9005 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 637 75) = a (.wire 40 43) * a (.virt 7611) := by
  have c40140 := (publicBatchWrapper86_copies1254 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40141 := (publicBatchWrapper86_copies1254 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40142 := (publicBatchWrapper86_copies1254 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_637_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row637 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_637_18
  simp only [← c40140, ← c40141, ← c40142] at e_637_18
  have hr := e_637_18
  linear_combination hr

theorem publicBatchWrapper86_f9006 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 637 79) = a (.wire 40 43) * a (.virt 7612) := by
  have c40143 := (publicBatchWrapper86_copies1254 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40144 := (publicBatchWrapper86_copies1254 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40145 := (publicBatchWrapper86_copies1254 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_637_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row637 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_637_19
  simp only [← c40143, ← c40144, ← c40145] at e_637_19
  have hr := e_637_19
  linear_combination hr

theorem publicBatchWrapper86_f9007 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 638 3) = a (.wire 40 43) * a (.virt 7613) := by
  have c40146 := (publicBatchWrapper86_copies1254 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40147 := (publicBatchWrapper86_copies1254 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40148 := (publicBatchWrapper86_copies1254 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_638_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row638 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_638_0
  simp only [← c40146, ← c40147, ← c40148] at e_638_0
  have hr := e_638_0
  linear_combination hr

theorem publicBatchWrapper86_f9008 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 638 7) = a (.wire 40 43) * a (.virt 7614) := by
  have c40149 := (publicBatchWrapper86_copies1254 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40150 := (publicBatchWrapper86_copies1254 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40151 := (publicBatchWrapper86_copies1254 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_638_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row638 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_638_1
  simp only [← c40149, ← c40150, ← c40151] at e_638_1
  have hr := e_638_1
  linear_combination hr

theorem publicBatchWrapper86_f9009 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 638 11) = a (.wire 40 43) * a (.virt 7615) := by
  have c40152 := (publicBatchWrapper86_copies1254 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40153 := (publicBatchWrapper86_copies1254 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40154 := (publicBatchWrapper86_copies1254 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_638_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row638 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_638_2
  simp only [← c40152, ← c40153, ← c40154] at e_638_2
  have hr := e_638_2
  linear_combination hr

theorem publicBatchWrapper86_f9010 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 638 15) = a (.wire 40 43) * a (.virt 7616) := by
  have c40155 := (publicBatchWrapper86_copies1254 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40156 := (publicBatchWrapper86_copies1254 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40157 := (publicBatchWrapper86_copies1254 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_638_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row638 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_638_3
  simp only [← c40155, ← c40156, ← c40157] at e_638_3
  have hr := e_638_3
  linear_combination hr

theorem publicBatchWrapper86_f9011 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 638 19) = a (.wire 40 43) * a (.virt 7617) := by
  have c40158 := (publicBatchWrapper86_copies1254 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40159 := (publicBatchWrapper86_copies1254 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c40160 := (publicBatchWrapper86_copies1255 a h).1
  have e_638_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row638 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_638_4
  simp only [← c40158, ← c40159, ← c40160] at e_638_4
  have hr := e_638_4
  linear_combination hr

theorem publicBatchWrapper86_f9012 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 638 23) = a (.wire 40 43) * a (.virt 7618) := by
  have c40161 := (publicBatchWrapper86_copies1255 a h).2.1
  have c40162 := (publicBatchWrapper86_copies1255 a h).2.2.1
  have c40163 := (publicBatchWrapper86_copies1255 a h).2.2.2.1
  have e_638_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row638 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_638_5
  simp only [← c40161, ← c40162, ← c40163] at e_638_5
  have hr := e_638_5
  linear_combination hr

theorem publicBatchWrapper86_f9013 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 638 27) = a (.wire 40 43) * a (.virt 7619) := by
  have c40164 := (publicBatchWrapper86_copies1255 a h).2.2.2.2.1
  have c40165 := (publicBatchWrapper86_copies1255 a h).2.2.2.2.2.1
  have c40166 := (publicBatchWrapper86_copies1255 a h).2.2.2.2.2.2.1
  have e_638_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row638 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_638_6
  simp only [← c40164, ← c40165, ← c40166] at e_638_6
  have hr := e_638_6
  linear_combination hr

theorem publicBatchWrapper86_f9014 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 638 31) = a (.wire 40 43) * a (.virt 7620) := by
  have c40167 := (publicBatchWrapper86_copies1255 a h).2.2.2.2.2.2.2.1
  have c40168 := (publicBatchWrapper86_copies1255 a h).2.2.2.2.2.2.2.2.1
  have c40169 := (publicBatchWrapper86_copies1255 a h).2.2.2.2.2.2.2.2.2.1
  have e_638_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row638 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_638_7
  simp only [← c40167, ← c40168, ← c40169] at e_638_7
  have hr := e_638_7
  linear_combination hr

theorem publicBatchWrapper86_f9015 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 638 35) = a (.wire 40 43) * a (.virt 7621) := by
  have c40170 := (publicBatchWrapper86_copies1255 a h).2.2.2.2.2.2.2.2.2.2.1
  have c40171 := (publicBatchWrapper86_copies1255 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c40172 := (publicBatchWrapper86_copies1255 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_638_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row638 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_638_8
  simp only [← c40170, ← c40171, ← c40172] at e_638_8
  have hr := e_638_8
  linear_combination hr

theorem publicBatchWrapper86_f9016 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 638 39) = a (.wire 40 43) * a (.virt 7622) := by
  have c40173 := (publicBatchWrapper86_copies1255 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40174 := (publicBatchWrapper86_copies1255 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40175 := (publicBatchWrapper86_copies1255 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_638_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row638 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_638_9
  simp only [← c40173, ← c40174, ← c40175] at e_638_9
  have hr := e_638_9
  linear_combination hr

theorem publicBatchWrapper86_f9017 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 638 43) = a (.wire 40 43) * a (.virt 7623) := by
  have c40176 := (publicBatchWrapper86_copies1255 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40177 := (publicBatchWrapper86_copies1255 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40178 := (publicBatchWrapper86_copies1255 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_638_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row638 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_638_10
  simp only [← c40176, ← c40177, ← c40178] at e_638_10
  have hr := e_638_10
  linear_combination hr

theorem publicBatchWrapper86_f9018 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 638 47) = a (.wire 40 43) * a (.virt 7624) := by
  have c40179 := (publicBatchWrapper86_copies1255 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40180 := (publicBatchWrapper86_copies1255 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40181 := (publicBatchWrapper86_copies1255 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_638_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row638 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_638_11
  simp only [← c40179, ← c40180, ← c40181] at e_638_11
  have hr := e_638_11
  linear_combination hr

theorem publicBatchWrapper86_f9019 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 638 51) = a (.wire 40 43) * a (.virt 7625) := by
  have c40182 := (publicBatchWrapper86_copies1255 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40183 := (publicBatchWrapper86_copies1255 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40184 := (publicBatchWrapper86_copies1255 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_638_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row638 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_638_12
  simp only [← c40182, ← c40183, ← c40184] at e_638_12
  have hr := e_638_12
  linear_combination hr

theorem publicBatchWrapper86_f9020 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 638 55) = a (.wire 40 43) * a (.virt 7626) := by
  have c40185 := (publicBatchWrapper86_copies1255 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40186 := (publicBatchWrapper86_copies1255 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40187 := (publicBatchWrapper86_copies1255 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_638_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row638 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_638_13
  simp only [← c40185, ← c40186, ← c40187] at e_638_13
  have hr := e_638_13
  linear_combination hr

theorem publicBatchWrapper86_f9021 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 638 59) = a (.wire 40 43) * a (.virt 7627) := by
  have c40188 := (publicBatchWrapper86_copies1255 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40189 := (publicBatchWrapper86_copies1255 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40190 := (publicBatchWrapper86_copies1255 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_638_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row638 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_638_14
  simp only [← c40188, ← c40189, ← c40190] at e_638_14
  have hr := e_638_14
  linear_combination hr

theorem publicBatchWrapper86_f9022 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 638 63) = a (.wire 40 43) * a (.virt 7628) := by
  have c40191 := (publicBatchWrapper86_copies1255 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c40192 := (publicBatchWrapper86_copies1256 a h).1
  have c40193 := (publicBatchWrapper86_copies1256 a h).2.1
  have e_638_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row638 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_638_15
  simp only [← c40191, ← c40192, ← c40193] at e_638_15
  have hr := e_638_15
  linear_combination hr

theorem publicBatchWrapper86_f9023 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 638 67) = a (.wire 40 43) * a (.virt 7629) := by
  have c40194 := (publicBatchWrapper86_copies1256 a h).2.2.1
  have c40195 := (publicBatchWrapper86_copies1256 a h).2.2.2.1
  have c40196 := (publicBatchWrapper86_copies1256 a h).2.2.2.2.1
  have e_638_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row638 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_638_16
  simp only [← c40194, ← c40195, ← c40196] at e_638_16
  have hr := e_638_16
  linear_combination hr

theorem publicBatchWrapper86_f9024 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 638 71) = a (.wire 40 43) * a (.virt 7630) := by
  have c40197 := (publicBatchWrapper86_copies1256 a h).2.2.2.2.2.1
  have c40198 := (publicBatchWrapper86_copies1256 a h).2.2.2.2.2.2.1
  have c40199 := (publicBatchWrapper86_copies1256 a h).2.2.2.2.2.2.2.1
  have e_638_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row638 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_638_17
  simp only [← c40197, ← c40198, ← c40199] at e_638_17
  have hr := e_638_17
  linear_combination hr

theorem publicBatchWrapper86_f9025 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 638 75) = a (.wire 40 43) * a (.virt 7631) := by
  have c40200 := (publicBatchWrapper86_copies1256 a h).2.2.2.2.2.2.2.2.1
  have c40201 := (publicBatchWrapper86_copies1256 a h).2.2.2.2.2.2.2.2.2.1
  have c40202 := (publicBatchWrapper86_copies1256 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_638_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row638 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_638_18
  simp only [← c40200, ← c40201, ← c40202] at e_638_18
  have hr := e_638_18
  linear_combination hr

theorem publicBatchWrapper86_f9026 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 638 79) = a (.wire 40 43) * a (.virt 7632) := by
  have c40203 := (publicBatchWrapper86_copies1256 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c40204 := (publicBatchWrapper86_copies1256 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40205 := (publicBatchWrapper86_copies1256 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_638_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row638 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_638_19
  simp only [← c40203, ← c40204, ← c40205] at e_638_19
  have hr := e_638_19
  linear_combination hr

theorem publicBatchWrapper86_f9027 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 639 3) = a (.wire 40 43) * a (.virt 7633) := by
  have c40206 := (publicBatchWrapper86_copies1256 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40207 := (publicBatchWrapper86_copies1256 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40208 := (publicBatchWrapper86_copies1256 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_639_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row639 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_639_0
  simp only [← c40206, ← c40207, ← c40208] at e_639_0
  have hr := e_639_0
  linear_combination hr

theorem publicBatchWrapper86_f9028 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 639 7) = a (.wire 40 43) * a (.virt 7634) := by
  have c40209 := (publicBatchWrapper86_copies1256 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40210 := (publicBatchWrapper86_copies1256 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40211 := (publicBatchWrapper86_copies1256 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_639_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row639 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_639_1
  simp only [← c40209, ← c40210, ← c40211] at e_639_1
  have hr := e_639_1
  linear_combination hr

theorem publicBatchWrapper86_f9029 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 639 11) = a (.wire 40 43) * a (.virt 7635) := by
  have c40212 := (publicBatchWrapper86_copies1256 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40213 := (publicBatchWrapper86_copies1256 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40214 := (publicBatchWrapper86_copies1256 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_639_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row639 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_639_2
  simp only [← c40212, ← c40213, ← c40214] at e_639_2
  have hr := e_639_2
  linear_combination hr

theorem publicBatchWrapper86_f9030 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 639 15) = a (.wire 40 43) * a (.virt 7636) := by
  have c40215 := (publicBatchWrapper86_copies1256 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40216 := (publicBatchWrapper86_copies1256 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40217 := (publicBatchWrapper86_copies1256 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_639_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row639 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_639_3
  simp only [← c40215, ← c40216, ← c40217] at e_639_3
  have hr := e_639_3
  linear_combination hr

theorem publicBatchWrapper86_f9031 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 639 19) = a (.wire 40 43) * a (.virt 7637) := by
  have c40218 := (publicBatchWrapper86_copies1256 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40219 := (publicBatchWrapper86_copies1256 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40220 := (publicBatchWrapper86_copies1256 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_639_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row639 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_639_4
  simp only [← c40218, ← c40219, ← c40220] at e_639_4
  have hr := e_639_4
  linear_combination hr

theorem publicBatchWrapper86_f9032 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 639 23) = a (.wire 40 43) * a (.virt 7638) := by
  have c40221 := (publicBatchWrapper86_copies1256 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40222 := (publicBatchWrapper86_copies1256 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40223 := (publicBatchWrapper86_copies1256 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_639_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row639 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_639_5
  simp only [← c40221, ← c40222, ← c40223] at e_639_5
  have hr := e_639_5
  linear_combination hr

theorem publicBatchWrapper86_f9033 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 639 27) = a (.wire 40 43) * a (.virt 7639) := by
  have c40224 := (publicBatchWrapper86_copies1257 a h).1
  have c40225 := (publicBatchWrapper86_copies1257 a h).2.1
  have c40226 := (publicBatchWrapper86_copies1257 a h).2.2.1
  have e_639_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row639 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_639_6
  simp only [← c40224, ← c40225, ← c40226] at e_639_6
  have hr := e_639_6
  linear_combination hr

theorem publicBatchWrapper86_f9034 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 639 31) = a (.wire 40 43) * a (.virt 7640) := by
  have c40227 := (publicBatchWrapper86_copies1257 a h).2.2.2.1
  have c40228 := (publicBatchWrapper86_copies1257 a h).2.2.2.2.1
  have c40229 := (publicBatchWrapper86_copies1257 a h).2.2.2.2.2.1
  have e_639_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row639 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_639_7
  simp only [← c40227, ← c40228, ← c40229] at e_639_7
  have hr := e_639_7
  linear_combination hr

theorem publicBatchWrapper86_f9035 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 639 35) = a (.wire 40 43) * a (.virt 7641) := by
  have c40230 := (publicBatchWrapper86_copies1257 a h).2.2.2.2.2.2.1
  have c40231 := (publicBatchWrapper86_copies1257 a h).2.2.2.2.2.2.2.1
  have c40232 := (publicBatchWrapper86_copies1257 a h).2.2.2.2.2.2.2.2.1
  have e_639_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row639 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_639_8
  simp only [← c40230, ← c40231, ← c40232] at e_639_8
  have hr := e_639_8
  linear_combination hr

theorem publicBatchWrapper86_f9036 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 639 39) = a (.wire 40 43) * a (.virt 7642) := by
  have c40233 := (publicBatchWrapper86_copies1257 a h).2.2.2.2.2.2.2.2.2.1
  have c40234 := (publicBatchWrapper86_copies1257 a h).2.2.2.2.2.2.2.2.2.2.1
  have c40235 := (publicBatchWrapper86_copies1257 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_639_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row639 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_639_9
  simp only [← c40233, ← c40234, ← c40235] at e_639_9
  have hr := e_639_9
  linear_combination hr

theorem publicBatchWrapper86_f9037 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 639 43) = a (.wire 40 43) * a (.virt 7643) := by
  have c40236 := (publicBatchWrapper86_copies1257 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40237 := (publicBatchWrapper86_copies1257 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40238 := (publicBatchWrapper86_copies1257 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_639_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row639 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_639_10
  simp only [← c40236, ← c40237, ← c40238] at e_639_10
  have hr := e_639_10
  linear_combination hr

theorem publicBatchWrapper86_f9038 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 639 47) = a (.wire 40 43) * a (.virt 7644) := by
  have c40239 := (publicBatchWrapper86_copies1257 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40240 := (publicBatchWrapper86_copies1257 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40241 := (publicBatchWrapper86_copies1257 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_639_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row639 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_639_11
  simp only [← c40239, ← c40240, ← c40241] at e_639_11
  have hr := e_639_11
  linear_combination hr

theorem publicBatchWrapper86_f9039 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 639 51) = a (.wire 40 43) * a (.virt 7645) := by
  have c40242 := (publicBatchWrapper86_copies1257 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40243 := (publicBatchWrapper86_copies1257 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40244 := (publicBatchWrapper86_copies1257 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_639_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row639 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_639_12
  simp only [← c40242, ← c40243, ← c40244] at e_639_12
  have hr := e_639_12
  linear_combination hr

theorem publicBatchWrapper86_f9040 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 639 55) = a (.wire 40 43) * a (.virt 7646) := by
  have c40245 := (publicBatchWrapper86_copies1257 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40246 := (publicBatchWrapper86_copies1257 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40247 := (publicBatchWrapper86_copies1257 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_639_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row639 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_639_13
  simp only [← c40245, ← c40246, ← c40247] at e_639_13
  have hr := e_639_13
  linear_combination hr

theorem publicBatchWrapper86_f9041 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 639 59) = a (.wire 40 43) * a (.virt 7647) := by
  have c40248 := (publicBatchWrapper86_copies1257 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40249 := (publicBatchWrapper86_copies1257 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40250 := (publicBatchWrapper86_copies1257 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_639_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row639 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_639_14
  simp only [← c40248, ← c40249, ← c40250] at e_639_14
  have hr := e_639_14
  linear_combination hr

theorem publicBatchWrapper86_f9042 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 639 63) = a (.wire 40 43) * a (.virt 7648) := by
  have c40251 := (publicBatchWrapper86_copies1257 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40252 := (publicBatchWrapper86_copies1257 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40253 := (publicBatchWrapper86_copies1257 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_639_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row639 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_639_15
  simp only [← c40251, ← c40252, ← c40253] at e_639_15
  have hr := e_639_15
  linear_combination hr

theorem publicBatchWrapper86_f9043 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 639 67) = a (.wire 40 43) * a (.virt 7649) := by
  have c40254 := (publicBatchWrapper86_copies1257 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40255 := (publicBatchWrapper86_copies1257 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c40256 := (publicBatchWrapper86_copies1258 a h).1
  have e_639_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row639 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_639_16
  simp only [← c40254, ← c40255, ← c40256] at e_639_16
  have hr := e_639_16
  linear_combination hr

theorem publicBatchWrapper86_f9044 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 639 71) = a (.wire 40 43) * a (.virt 7650) := by
  have c40257 := (publicBatchWrapper86_copies1258 a h).2.1
  have c40258 := (publicBatchWrapper86_copies1258 a h).2.2.1
  have c40259 := (publicBatchWrapper86_copies1258 a h).2.2.2.1
  have e_639_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row639 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_639_17
  simp only [← c40257, ← c40258, ← c40259] at e_639_17
  have hr := e_639_17
  linear_combination hr

theorem publicBatchWrapper86_f9045 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 639 75) = a (.wire 40 43) * a (.virt 7651) := by
  have c40260 := (publicBatchWrapper86_copies1258 a h).2.2.2.2.1
  have c40261 := (publicBatchWrapper86_copies1258 a h).2.2.2.2.2.1
  have c40262 := (publicBatchWrapper86_copies1258 a h).2.2.2.2.2.2.1
  have e_639_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row639 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_639_18
  simp only [← c40260, ← c40261, ← c40262] at e_639_18
  have hr := e_639_18
  linear_combination hr

theorem publicBatchWrapper86_f9046 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 639 79) = a (.wire 40 43) * a (.virt 7652) := by
  have c40263 := (publicBatchWrapper86_copies1258 a h).2.2.2.2.2.2.2.1
  have c40264 := (publicBatchWrapper86_copies1258 a h).2.2.2.2.2.2.2.2.1
  have c40265 := (publicBatchWrapper86_copies1258 a h).2.2.2.2.2.2.2.2.2.1
  have e_639_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row639 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_639_19
  simp only [← c40263, ← c40264, ← c40265] at e_639_19
  have hr := e_639_19
  linear_combination hr

theorem publicBatchWrapper86_f9047 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 640 3) = a (.wire 40 43) * a (.virt 7653) := by
  have c40266 := (publicBatchWrapper86_copies1258 a h).2.2.2.2.2.2.2.2.2.2.1
  have c40267 := (publicBatchWrapper86_copies1258 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c40268 := (publicBatchWrapper86_copies1258 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_640_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row640 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_640_0
  simp only [← c40266, ← c40267, ← c40268] at e_640_0
  have hr := e_640_0
  linear_combination hr

theorem publicBatchWrapper86_f9048 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 640 7) = a (.wire 40 43) * a (.virt 7654) := by
  have c40269 := (publicBatchWrapper86_copies1258 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40270 := (publicBatchWrapper86_copies1258 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40271 := (publicBatchWrapper86_copies1258 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_640_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row640 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_640_1
  simp only [← c40269, ← c40270, ← c40271] at e_640_1
  have hr := e_640_1
  linear_combination hr

theorem publicBatchWrapper86_f9049 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 640 11) = a (.wire 40 43) * a (.virt 7655) := by
  have c40272 := (publicBatchWrapper86_copies1258 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40273 := (publicBatchWrapper86_copies1258 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40274 := (publicBatchWrapper86_copies1258 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_640_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row640 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_640_2
  simp only [← c40272, ← c40273, ← c40274] at e_640_2
  have hr := e_640_2
  linear_combination hr

theorem publicBatchWrapper86_f9050 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 640 15) = a (.wire 40 43) * a (.virt 7656) := by
  have c40275 := (publicBatchWrapper86_copies1258 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40276 := (publicBatchWrapper86_copies1258 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40277 := (publicBatchWrapper86_copies1258 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_640_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row640 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_640_3
  simp only [← c40275, ← c40276, ← c40277] at e_640_3
  have hr := e_640_3
  linear_combination hr

theorem publicBatchWrapper86_f9051 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 640 19) = a (.wire 40 43) * a (.virt 7657) := by
  have c40278 := (publicBatchWrapper86_copies1258 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40279 := (publicBatchWrapper86_copies1258 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40280 := (publicBatchWrapper86_copies1258 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_640_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row640 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_640_4
  simp only [← c40278, ← c40279, ← c40280] at e_640_4
  have hr := e_640_4
  linear_combination hr

theorem publicBatchWrapper86_f9052 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 640 23) = a (.wire 40 43) * a (.virt 7658) := by
  have c40281 := (publicBatchWrapper86_copies1258 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40282 := (publicBatchWrapper86_copies1258 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40283 := (publicBatchWrapper86_copies1258 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_640_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row640 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_640_5
  simp only [← c40281, ← c40282, ← c40283] at e_640_5
  have hr := e_640_5
  linear_combination hr

theorem publicBatchWrapper86_f9053 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 640 27) = a (.wire 40 43) * a (.virt 7659) := by
  have c40284 := (publicBatchWrapper86_copies1258 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40285 := (publicBatchWrapper86_copies1258 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40286 := (publicBatchWrapper86_copies1258 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_640_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row640 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_640_6
  simp only [← c40284, ← c40285, ← c40286] at e_640_6
  have hr := e_640_6
  linear_combination hr

theorem publicBatchWrapper86_f9054 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 640 31) = a (.wire 40 43) * a (.virt 7660) := by
  have c40287 := (publicBatchWrapper86_copies1258 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c40288 := (publicBatchWrapper86_copies1259 a h).1
  have c40289 := (publicBatchWrapper86_copies1259 a h).2.1
  have e_640_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row640 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_640_7
  simp only [← c40287, ← c40288, ← c40289] at e_640_7
  have hr := e_640_7
  linear_combination hr

theorem publicBatchWrapper86_f9055 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 640 35) = a (.wire 40 43) * a (.virt 7661) := by
  have c40290 := (publicBatchWrapper86_copies1259 a h).2.2.1
  have c40291 := (publicBatchWrapper86_copies1259 a h).2.2.2.1
  have c40292 := (publicBatchWrapper86_copies1259 a h).2.2.2.2.1
  have e_640_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row640 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_640_8
  simp only [← c40290, ← c40291, ← c40292] at e_640_8
  have hr := e_640_8
  linear_combination hr

theorem publicBatchWrapper86_f9056 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 640 39) = a (.wire 40 43) * a (.virt 7662) := by
  have c40293 := (publicBatchWrapper86_copies1259 a h).2.2.2.2.2.1
  have c40294 := (publicBatchWrapper86_copies1259 a h).2.2.2.2.2.2.1
  have c40295 := (publicBatchWrapper86_copies1259 a h).2.2.2.2.2.2.2.1
  have e_640_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row640 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_640_9
  simp only [← c40293, ← c40294, ← c40295] at e_640_9
  have hr := e_640_9
  linear_combination hr

theorem publicBatchWrapper86_f9057 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 640 43) = a (.wire 40 43) * a (.virt 7663) := by
  have c40296 := (publicBatchWrapper86_copies1259 a h).2.2.2.2.2.2.2.2.1
  have c40297 := (publicBatchWrapper86_copies1259 a h).2.2.2.2.2.2.2.2.2.1
  have c40298 := (publicBatchWrapper86_copies1259 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_640_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row640 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_640_10
  simp only [← c40296, ← c40297, ← c40298] at e_640_10
  have hr := e_640_10
  linear_combination hr

theorem publicBatchWrapper86_f9058 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 640 47) = a (.wire 40 43) * a (.virt 7664) := by
  have c40299 := (publicBatchWrapper86_copies1259 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c40300 := (publicBatchWrapper86_copies1259 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40301 := (publicBatchWrapper86_copies1259 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_640_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row640 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_640_11
  simp only [← c40299, ← c40300, ← c40301] at e_640_11
  have hr := e_640_11
  linear_combination hr

theorem publicBatchWrapper86_f9059 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 640 51) = a (.wire 40 43) * a (.virt 7665) := by
  have c40302 := (publicBatchWrapper86_copies1259 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40303 := (publicBatchWrapper86_copies1259 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40304 := (publicBatchWrapper86_copies1259 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_640_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row640 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_640_12
  simp only [← c40302, ← c40303, ← c40304] at e_640_12
  have hr := e_640_12
  linear_combination hr

theorem publicBatchWrapper86_f9060 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 640 55) = a (.wire 40 43) * a (.virt 7666) := by
  have c40305 := (publicBatchWrapper86_copies1259 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40306 := (publicBatchWrapper86_copies1259 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40307 := (publicBatchWrapper86_copies1259 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_640_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row640 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_640_13
  simp only [← c40305, ← c40306, ← c40307] at e_640_13
  have hr := e_640_13
  linear_combination hr

theorem publicBatchWrapper86_f9061 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 640 59) = a (.wire 40 43) * a (.virt 7667) := by
  have c40308 := (publicBatchWrapper86_copies1259 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40309 := (publicBatchWrapper86_copies1259 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40310 := (publicBatchWrapper86_copies1259 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_640_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row640 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_640_14
  simp only [← c40308, ← c40309, ← c40310] at e_640_14
  have hr := e_640_14
  linear_combination hr

theorem publicBatchWrapper86_f9062 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 640 63) = a (.wire 40 43) * a (.virt 7668) := by
  have c40311 := (publicBatchWrapper86_copies1259 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40312 := (publicBatchWrapper86_copies1259 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40313 := (publicBatchWrapper86_copies1259 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_640_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row640 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_640_15
  simp only [← c40311, ← c40312, ← c40313] at e_640_15
  have hr := e_640_15
  linear_combination hr

theorem publicBatchWrapper86_f9063 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 640 67) = a (.wire 40 43) * a (.virt 7669) := by
  have c40314 := (publicBatchWrapper86_copies1259 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40315 := (publicBatchWrapper86_copies1259 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40316 := (publicBatchWrapper86_copies1259 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_640_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row640 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_640_16
  simp only [← c40314, ← c40315, ← c40316] at e_640_16
  have hr := e_640_16
  linear_combination hr

theorem publicBatchWrapper86_f9064 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 640 71) = a (.wire 40 43) * a (.virt 7670) := by
  have c40317 := (publicBatchWrapper86_copies1259 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40318 := (publicBatchWrapper86_copies1259 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40319 := (publicBatchWrapper86_copies1259 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_640_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row640 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_640_17
  simp only [← c40317, ← c40318, ← c40319] at e_640_17
  have hr := e_640_17
  linear_combination hr

theorem publicBatchWrapper86_f9065 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 640 75) = a (.wire 40 43) * a (.virt 7671) := by
  have c40320 := (publicBatchWrapper86_copies1260 a h).1
  have c40321 := (publicBatchWrapper86_copies1260 a h).2.1
  have c40322 := (publicBatchWrapper86_copies1260 a h).2.2.1
  have e_640_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row640 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_640_18
  simp only [← c40320, ← c40321, ← c40322] at e_640_18
  have hr := e_640_18
  linear_combination hr

theorem publicBatchWrapper86_f9066 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 640 79) = a (.wire 40 43) * a (.virt 7672) := by
  have c40323 := (publicBatchWrapper86_copies1260 a h).2.2.2.1
  have c40324 := (publicBatchWrapper86_copies1260 a h).2.2.2.2.1
  have c40325 := (publicBatchWrapper86_copies1260 a h).2.2.2.2.2.1
  have e_640_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row640 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_640_19
  simp only [← c40323, ← c40324, ← c40325] at e_640_19
  have hr := e_640_19
  linear_combination hr

theorem publicBatchWrapper86_f9067 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 641 3) = a (.wire 40 43) * a (.virt 7673) := by
  have c40326 := (publicBatchWrapper86_copies1260 a h).2.2.2.2.2.2.1
  have c40327 := (publicBatchWrapper86_copies1260 a h).2.2.2.2.2.2.2.1
  have c40328 := (publicBatchWrapper86_copies1260 a h).2.2.2.2.2.2.2.2.1
  have e_641_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row641 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_641_0
  simp only [← c40326, ← c40327, ← c40328] at e_641_0
  have hr := e_641_0
  linear_combination hr

theorem publicBatchWrapper86_f9068 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 641 7) = a (.wire 40 43) * a (.virt 7674) := by
  have c40329 := (publicBatchWrapper86_copies1260 a h).2.2.2.2.2.2.2.2.2.1
  have c40330 := (publicBatchWrapper86_copies1260 a h).2.2.2.2.2.2.2.2.2.2.1
  have c40331 := (publicBatchWrapper86_copies1260 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_641_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row641 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_641_1
  simp only [← c40329, ← c40330, ← c40331] at e_641_1
  have hr := e_641_1
  linear_combination hr

theorem publicBatchWrapper86_f9069 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 641 11) = a (.wire 40 43) * a (.virt 7675) := by
  have c40332 := (publicBatchWrapper86_copies1260 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40333 := (publicBatchWrapper86_copies1260 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40334 := (publicBatchWrapper86_copies1260 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_641_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row641 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_641_2
  simp only [← c40332, ← c40333, ← c40334] at e_641_2
  have hr := e_641_2
  linear_combination hr

theorem publicBatchWrapper86_f9070 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 641 15) = a (.wire 40 43) * a (.virt 7676) := by
  have c40335 := (publicBatchWrapper86_copies1260 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40336 := (publicBatchWrapper86_copies1260 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40337 := (publicBatchWrapper86_copies1260 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_641_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row641 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_641_3
  simp only [← c40335, ← c40336, ← c40337] at e_641_3
  have hr := e_641_3
  linear_combination hr

theorem publicBatchWrapper86_f9071 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 641 19) = a (.wire 40 43) * a (.virt 7677) := by
  have c40338 := (publicBatchWrapper86_copies1260 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40339 := (publicBatchWrapper86_copies1260 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40340 := (publicBatchWrapper86_copies1260 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_641_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row641 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_641_4
  simp only [← c40338, ← c40339, ← c40340] at e_641_4
  have hr := e_641_4
  linear_combination hr

theorem publicBatchWrapper86_f9072 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 641 23) = a (.wire 40 43) * a (.virt 7678) := by
  have c40341 := (publicBatchWrapper86_copies1260 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40342 := (publicBatchWrapper86_copies1260 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40343 := (publicBatchWrapper86_copies1260 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_641_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row641 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_641_5
  simp only [← c40341, ← c40342, ← c40343] at e_641_5
  have hr := e_641_5
  linear_combination hr

theorem publicBatchWrapper86_f9073 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 641 27) = a (.wire 40 43) * a (.virt 7679) := by
  have c40344 := (publicBatchWrapper86_copies1260 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40345 := (publicBatchWrapper86_copies1260 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40346 := (publicBatchWrapper86_copies1260 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_641_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row641 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_641_6
  simp only [← c40344, ← c40345, ← c40346] at e_641_6
  have hr := e_641_6
  linear_combination hr

theorem publicBatchWrapper86_f9074 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 641 31) = a (.wire 40 43) * a (.virt 7680) := by
  have c40347 := (publicBatchWrapper86_copies1260 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40348 := (publicBatchWrapper86_copies1260 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40349 := (publicBatchWrapper86_copies1260 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_641_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row641 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_641_7
  simp only [← c40347, ← c40348, ← c40349] at e_641_7
  have hr := e_641_7
  linear_combination hr

theorem publicBatchWrapper86_f9075 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 641 35) = a (.wire 40 43) * a (.virt 7681) := by
  have c40350 := (publicBatchWrapper86_copies1260 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40351 := (publicBatchWrapper86_copies1260 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c40352 := (publicBatchWrapper86_copies1261 a h).1
  have e_641_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row641 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_641_8
  simp only [← c40350, ← c40351, ← c40352] at e_641_8
  have hr := e_641_8
  linear_combination hr

theorem publicBatchWrapper86_f9076 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 641 39) = a (.wire 40 43) * a (.virt 7682) := by
  have c40353 := (publicBatchWrapper86_copies1261 a h).2.1
  have c40354 := (publicBatchWrapper86_copies1261 a h).2.2.1
  have c40355 := (publicBatchWrapper86_copies1261 a h).2.2.2.1
  have e_641_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row641 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_641_9
  simp only [← c40353, ← c40354, ← c40355] at e_641_9
  have hr := e_641_9
  linear_combination hr

theorem publicBatchWrapper86_f9077 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 641 43) = a (.wire 40 43) * a (.virt 7683) := by
  have c40356 := (publicBatchWrapper86_copies1261 a h).2.2.2.2.1
  have c40357 := (publicBatchWrapper86_copies1261 a h).2.2.2.2.2.1
  have c40358 := (publicBatchWrapper86_copies1261 a h).2.2.2.2.2.2.1
  have e_641_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row641 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_641_10
  simp only [← c40356, ← c40357, ← c40358] at e_641_10
  have hr := e_641_10
  linear_combination hr

theorem publicBatchWrapper86_f9078 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 641 47) = a (.wire 40 43) * a (.virt 7684) := by
  have c40359 := (publicBatchWrapper86_copies1261 a h).2.2.2.2.2.2.2.1
  have c40360 := (publicBatchWrapper86_copies1261 a h).2.2.2.2.2.2.2.2.1
  have c40361 := (publicBatchWrapper86_copies1261 a h).2.2.2.2.2.2.2.2.2.1
  have e_641_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row641 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_641_11
  simp only [← c40359, ← c40360, ← c40361] at e_641_11
  have hr := e_641_11
  linear_combination hr

theorem publicBatchWrapper86_f9079 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 641 51) = a (.wire 40 43) * a (.virt 7685) := by
  have c40362 := (publicBatchWrapper86_copies1261 a h).2.2.2.2.2.2.2.2.2.2.1
  have c40363 := (publicBatchWrapper86_copies1261 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c40364 := (publicBatchWrapper86_copies1261 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_641_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row641 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_641_12
  simp only [← c40362, ← c40363, ← c40364] at e_641_12
  have hr := e_641_12
  linear_combination hr

theorem publicBatchWrapper86_f9080 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 641 55) = a (.wire 40 43) * a (.virt 7686) := by
  have c40365 := (publicBatchWrapper86_copies1261 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40366 := (publicBatchWrapper86_copies1261 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40367 := (publicBatchWrapper86_copies1261 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_641_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row641 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_641_13
  simp only [← c40365, ← c40366, ← c40367] at e_641_13
  have hr := e_641_13
  linear_combination hr

theorem publicBatchWrapper86_f9081 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 641 59) = a (.wire 40 43) * a (.virt 7687) := by
  have c40368 := (publicBatchWrapper86_copies1261 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40369 := (publicBatchWrapper86_copies1261 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40370 := (publicBatchWrapper86_copies1261 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_641_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row641 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_641_14
  simp only [← c40368, ← c40369, ← c40370] at e_641_14
  have hr := e_641_14
  linear_combination hr

theorem publicBatchWrapper86_f9082 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 641 63) = a (.wire 40 43) * a (.virt 7688) := by
  have c40371 := (publicBatchWrapper86_copies1261 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40372 := (publicBatchWrapper86_copies1261 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40373 := (publicBatchWrapper86_copies1261 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_641_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row641 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_641_15
  simp only [← c40371, ← c40372, ← c40373] at e_641_15
  have hr := e_641_15
  linear_combination hr

theorem publicBatchWrapper86_f9083 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 641 67) = a (.wire 40 43) * a (.virt 7689) := by
  have c40374 := (publicBatchWrapper86_copies1261 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40375 := (publicBatchWrapper86_copies1261 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40376 := (publicBatchWrapper86_copies1261 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_641_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row641 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_641_16
  simp only [← c40374, ← c40375, ← c40376] at e_641_16
  have hr := e_641_16
  linear_combination hr

theorem publicBatchWrapper86_f9084 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 641 71) = a (.wire 40 43) * a (.virt 7690) := by
  have c40377 := (publicBatchWrapper86_copies1261 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40378 := (publicBatchWrapper86_copies1261 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40379 := (publicBatchWrapper86_copies1261 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_641_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row641 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_641_17
  simp only [← c40377, ← c40378, ← c40379] at e_641_17
  have hr := e_641_17
  linear_combination hr

theorem publicBatchWrapper86_f9085 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 641 75) = a (.wire 40 43) * a (.virt 7691) := by
  have c40380 := (publicBatchWrapper86_copies1261 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40381 := (publicBatchWrapper86_copies1261 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40382 := (publicBatchWrapper86_copies1261 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_641_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row641 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_641_18
  simp only [← c40380, ← c40381, ← c40382] at e_641_18
  have hr := e_641_18
  linear_combination hr

theorem publicBatchWrapper86_f9086 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 641 79) = a (.wire 40 43) * a (.virt 7692) := by
  have c40383 := (publicBatchWrapper86_copies1261 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c40384 := (publicBatchWrapper86_copies1262 a h).1
  have c40385 := (publicBatchWrapper86_copies1262 a h).2.1
  have e_641_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row641 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_641_19
  simp only [← c40383, ← c40384, ← c40385] at e_641_19
  have hr := e_641_19
  linear_combination hr

theorem publicBatchWrapper86_f9087 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 642 3) = a (.wire 40 43) * a (.virt 7693) := by
  have c40386 := (publicBatchWrapper86_copies1262 a h).2.2.1
  have c40387 := (publicBatchWrapper86_copies1262 a h).2.2.2.1
  have c40388 := (publicBatchWrapper86_copies1262 a h).2.2.2.2.1
  have e_642_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row642 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_642_0
  simp only [← c40386, ← c40387, ← c40388] at e_642_0
  have hr := e_642_0
  linear_combination hr

theorem publicBatchWrapper86_f9088 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 642 7) = a (.wire 40 43) * a (.virt 7694) := by
  have c40389 := (publicBatchWrapper86_copies1262 a h).2.2.2.2.2.1
  have c40390 := (publicBatchWrapper86_copies1262 a h).2.2.2.2.2.2.1
  have c40391 := (publicBatchWrapper86_copies1262 a h).2.2.2.2.2.2.2.1
  have e_642_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row642 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_642_1
  simp only [← c40389, ← c40390, ← c40391] at e_642_1
  have hr := e_642_1
  linear_combination hr

theorem publicBatchWrapper86_f9089 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 642 11) = a (.wire 40 43) * a (.virt 7695) := by
  have c40392 := (publicBatchWrapper86_copies1262 a h).2.2.2.2.2.2.2.2.1
  have c40393 := (publicBatchWrapper86_copies1262 a h).2.2.2.2.2.2.2.2.2.1
  have c40394 := (publicBatchWrapper86_copies1262 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_642_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row642 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_642_2
  simp only [← c40392, ← c40393, ← c40394] at e_642_2
  have hr := e_642_2
  linear_combination hr

theorem publicBatchWrapper86_f9090 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 642 15) = a (.wire 40 43) * a (.virt 7696) := by
  have c40395 := (publicBatchWrapper86_copies1262 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c40396 := (publicBatchWrapper86_copies1262 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40397 := (publicBatchWrapper86_copies1262 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_642_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row642 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_642_3
  simp only [← c40395, ← c40396, ← c40397] at e_642_3
  have hr := e_642_3
  linear_combination hr

theorem publicBatchWrapper86_f9091 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 642 19) = a (.wire 40 43) * a (.virt 7697) := by
  have c40398 := (publicBatchWrapper86_copies1262 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40399 := (publicBatchWrapper86_copies1262 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40400 := (publicBatchWrapper86_copies1262 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_642_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row642 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_642_4
  simp only [← c40398, ← c40399, ← c40400] at e_642_4
  have hr := e_642_4
  linear_combination hr

theorem publicBatchWrapper86_f9092 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 642 23) = a (.wire 40 43) * a (.virt 7698) := by
  have c40401 := (publicBatchWrapper86_copies1262 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40402 := (publicBatchWrapper86_copies1262 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40403 := (publicBatchWrapper86_copies1262 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_642_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row642 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_642_5
  simp only [← c40401, ← c40402, ← c40403] at e_642_5
  have hr := e_642_5
  linear_combination hr

theorem publicBatchWrapper86_f9093 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 642 27) = a (.wire 40 43) * a (.virt 7699) := by
  have c40404 := (publicBatchWrapper86_copies1262 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40405 := (publicBatchWrapper86_copies1262 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40406 := (publicBatchWrapper86_copies1262 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_642_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row642 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_642_6
  simp only [← c40404, ← c40405, ← c40406] at e_642_6
  have hr := e_642_6
  linear_combination hr

theorem publicBatchWrapper86_f9094 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 642 31) = a (.wire 40 43) * a (.virt 7700) := by
  have c40407 := (publicBatchWrapper86_copies1262 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40408 := (publicBatchWrapper86_copies1262 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40409 := (publicBatchWrapper86_copies1262 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_642_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row642 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_642_7
  simp only [← c40407, ← c40408, ← c40409] at e_642_7
  have hr := e_642_7
  linear_combination hr

theorem publicBatchWrapper86_f9095 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 642 35) = a (.wire 40 43) * a (.virt 7701) := by
  have c40410 := (publicBatchWrapper86_copies1262 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40411 := (publicBatchWrapper86_copies1262 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40412 := (publicBatchWrapper86_copies1262 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_642_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row642 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_642_8
  simp only [← c40410, ← c40411, ← c40412] at e_642_8
  have hr := e_642_8
  linear_combination hr

theorem publicBatchWrapper86_f9096 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 642 39) = a (.wire 40 43) * a (.virt 7702) := by
  have c40413 := (publicBatchWrapper86_copies1262 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40414 := (publicBatchWrapper86_copies1262 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40415 := (publicBatchWrapper86_copies1262 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_642_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row642 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_642_9
  simp only [← c40413, ← c40414, ← c40415] at e_642_9
  have hr := e_642_9
  linear_combination hr

theorem publicBatchWrapper86_f9097 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 642 43) = a (.wire 40 43) * a (.virt 7703) := by
  have c40416 := (publicBatchWrapper86_copies1263 a h).1
  have c40417 := (publicBatchWrapper86_copies1263 a h).2.1
  have c40418 := (publicBatchWrapper86_copies1263 a h).2.2.1
  have e_642_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row642 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_642_10
  simp only [← c40416, ← c40417, ← c40418] at e_642_10
  have hr := e_642_10
  linear_combination hr

theorem publicBatchWrapper86_f9098 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 642 47) = a (.wire 40 43) * a (.virt 7704) := by
  have c40419 := (publicBatchWrapper86_copies1263 a h).2.2.2.1
  have c40420 := (publicBatchWrapper86_copies1263 a h).2.2.2.2.1
  have c40421 := (publicBatchWrapper86_copies1263 a h).2.2.2.2.2.1
  have e_642_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row642 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_642_11
  simp only [← c40419, ← c40420, ← c40421] at e_642_11
  have hr := e_642_11
  linear_combination hr

theorem publicBatchWrapper86_f9099 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 642 51) = a (.wire 40 43) * a (.virt 7705) := by
  have c40422 := (publicBatchWrapper86_copies1263 a h).2.2.2.2.2.2.1
  have c40423 := (publicBatchWrapper86_copies1263 a h).2.2.2.2.2.2.2.1
  have c40424 := (publicBatchWrapper86_copies1263 a h).2.2.2.2.2.2.2.2.1
  have e_642_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row642 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_642_12
  simp only [← c40422, ← c40423, ← c40424] at e_642_12
  have hr := e_642_12
  linear_combination hr

theorem publicBatchWrapper86_f9100 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 642 55) = a (.wire 40 43) * a (.virt 7706) := by
  have c40425 := (publicBatchWrapper86_copies1263 a h).2.2.2.2.2.2.2.2.2.1
  have c40426 := (publicBatchWrapper86_copies1263 a h).2.2.2.2.2.2.2.2.2.2.1
  have c40427 := (publicBatchWrapper86_copies1263 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_642_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row642 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_642_13
  simp only [← c40425, ← c40426, ← c40427] at e_642_13
  have hr := e_642_13
  linear_combination hr

theorem publicBatchWrapper86_f9101 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 642 59) = a (.wire 40 43) * a (.virt 7707) := by
  have c40428 := (publicBatchWrapper86_copies1263 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40429 := (publicBatchWrapper86_copies1263 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40430 := (publicBatchWrapper86_copies1263 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_642_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row642 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_642_14
  simp only [← c40428, ← c40429, ← c40430] at e_642_14
  have hr := e_642_14
  linear_combination hr

theorem publicBatchWrapper86_f9102 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 642 63) = a (.wire 40 43) * a (.virt 7708) := by
  have c40431 := (publicBatchWrapper86_copies1263 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40432 := (publicBatchWrapper86_copies1263 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40433 := (publicBatchWrapper86_copies1263 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_642_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row642 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_642_15
  simp only [← c40431, ← c40432, ← c40433] at e_642_15
  have hr := e_642_15
  linear_combination hr

theorem publicBatchWrapper86_f9103 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 642 67) = a (.wire 40 43) * a (.virt 7709) := by
  have c40434 := (publicBatchWrapper86_copies1263 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40435 := (publicBatchWrapper86_copies1263 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40436 := (publicBatchWrapper86_copies1263 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_642_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row642 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_642_16
  simp only [← c40434, ← c40435, ← c40436] at e_642_16
  have hr := e_642_16
  linear_combination hr

theorem publicBatchWrapper86_f9104 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 642 71) = a (.wire 40 43) * a (.virt 7710) := by
  have c40437 := (publicBatchWrapper86_copies1263 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40438 := (publicBatchWrapper86_copies1263 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40439 := (publicBatchWrapper86_copies1263 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_642_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row642 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_642_17
  simp only [← c40437, ← c40438, ← c40439] at e_642_17
  have hr := e_642_17
  linear_combination hr

theorem publicBatchWrapper86_f9105 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 642 75) = a (.wire 40 43) * a (.virt 7711) := by
  have c40440 := (publicBatchWrapper86_copies1263 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40441 := (publicBatchWrapper86_copies1263 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40442 := (publicBatchWrapper86_copies1263 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_642_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row642 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_642_18
  simp only [← c40440, ← c40441, ← c40442] at e_642_18
  have hr := e_642_18
  linear_combination hr

theorem publicBatchWrapper86_f9106 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 642 79) = a (.wire 40 43) * a (.virt 7712) := by
  have c40443 := (publicBatchWrapper86_copies1263 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40444 := (publicBatchWrapper86_copies1263 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40445 := (publicBatchWrapper86_copies1263 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_642_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row642 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_642_19
  simp only [← c40443, ← c40444, ← c40445] at e_642_19
  have hr := e_642_19
  linear_combination hr

theorem publicBatchWrapper86_f9107 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 643 3) = a (.wire 40 43) * a (.virt 7713) := by
  have c40446 := (publicBatchWrapper86_copies1263 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40447 := (publicBatchWrapper86_copies1263 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c40448 := (publicBatchWrapper86_copies1264 a h).1
  have e_643_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row643 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_643_0
  simp only [← c40446, ← c40447, ← c40448] at e_643_0
  have hr := e_643_0
  linear_combination hr

theorem publicBatchWrapper86_f9108 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 643 7) = a (.wire 40 43) * a (.virt 7714) := by
  have c40449 := (publicBatchWrapper86_copies1264 a h).2.1
  have c40450 := (publicBatchWrapper86_copies1264 a h).2.2.1
  have c40451 := (publicBatchWrapper86_copies1264 a h).2.2.2.1
  have e_643_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row643 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_643_1
  simp only [← c40449, ← c40450, ← c40451] at e_643_1
  have hr := e_643_1
  linear_combination hr

theorem publicBatchWrapper86_f9109 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 643 11) = a (.wire 40 43) * a (.virt 7715) := by
  have c40452 := (publicBatchWrapper86_copies1264 a h).2.2.2.2.1
  have c40453 := (publicBatchWrapper86_copies1264 a h).2.2.2.2.2.1
  have c40454 := (publicBatchWrapper86_copies1264 a h).2.2.2.2.2.2.1
  have e_643_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row643 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_643_2
  simp only [← c40452, ← c40453, ← c40454] at e_643_2
  have hr := e_643_2
  linear_combination hr

theorem publicBatchWrapper86_f9110 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 643 15) = a (.wire 40 43) * a (.virt 7716) := by
  have c40455 := (publicBatchWrapper86_copies1264 a h).2.2.2.2.2.2.2.1
  have c40456 := (publicBatchWrapper86_copies1264 a h).2.2.2.2.2.2.2.2.1
  have c40457 := (publicBatchWrapper86_copies1264 a h).2.2.2.2.2.2.2.2.2.1
  have e_643_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row643 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_643_3
  simp only [← c40455, ← c40456, ← c40457] at e_643_3
  have hr := e_643_3
  linear_combination hr

theorem publicBatchWrapper86_f9111 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 643 19) = a (.wire 40 43) * a (.virt 7717) := by
  have c40458 := (publicBatchWrapper86_copies1264 a h).2.2.2.2.2.2.2.2.2.2.1
  have c40459 := (publicBatchWrapper86_copies1264 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c40460 := (publicBatchWrapper86_copies1264 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_643_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row643 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_643_4
  simp only [← c40458, ← c40459, ← c40460] at e_643_4
  have hr := e_643_4
  linear_combination hr

theorem publicBatchWrapper86_f9112 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 643 23) = a (.wire 40 43) * a (.virt 7718) := by
  have c40461 := (publicBatchWrapper86_copies1264 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40462 := (publicBatchWrapper86_copies1264 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40463 := (publicBatchWrapper86_copies1264 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_643_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row643 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_643_5
  simp only [← c40461, ← c40462, ← c40463] at e_643_5
  have hr := e_643_5
  linear_combination hr

theorem publicBatchWrapper86_f9113 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 643 27) = a (.wire 40 43) * a (.virt 7719) := by
  have c40464 := (publicBatchWrapper86_copies1264 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40465 := (publicBatchWrapper86_copies1264 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40466 := (publicBatchWrapper86_copies1264 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_643_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row643 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_643_6
  simp only [← c40464, ← c40465, ← c40466] at e_643_6
  have hr := e_643_6
  linear_combination hr

theorem publicBatchWrapper86_f9114 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 643 31) = a (.wire 40 43) * a (.virt 7720) := by
  have c40467 := (publicBatchWrapper86_copies1264 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40468 := (publicBatchWrapper86_copies1264 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40469 := (publicBatchWrapper86_copies1264 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_643_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row643 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_643_7
  simp only [← c40467, ← c40468, ← c40469] at e_643_7
  have hr := e_643_7
  linear_combination hr

theorem publicBatchWrapper86_f9115 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 643 35) = a (.wire 40 43) * a (.virt 7721) := by
  have c40470 := (publicBatchWrapper86_copies1264 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40471 := (publicBatchWrapper86_copies1264 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40472 := (publicBatchWrapper86_copies1264 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_643_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row643 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_643_8
  simp only [← c40470, ← c40471, ← c40472] at e_643_8
  have hr := e_643_8
  linear_combination hr

theorem publicBatchWrapper86_f9116 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 643 39) = a (.wire 40 43) * a (.virt 7722) := by
  have c40473 := (publicBatchWrapper86_copies1264 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40474 := (publicBatchWrapper86_copies1264 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40475 := (publicBatchWrapper86_copies1264 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_643_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row643 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_643_9
  simp only [← c40473, ← c40474, ← c40475] at e_643_9
  have hr := e_643_9
  linear_combination hr

theorem publicBatchWrapper86_f9117 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 643 43) = a (.wire 40 43) * a (.virt 7723) := by
  have c40476 := (publicBatchWrapper86_copies1264 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40477 := (publicBatchWrapper86_copies1264 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40478 := (publicBatchWrapper86_copies1264 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_643_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row643 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_643_10
  simp only [← c40476, ← c40477, ← c40478] at e_643_10
  have hr := e_643_10
  linear_combination hr

theorem publicBatchWrapper86_f9118 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 643 47) = a (.wire 40 43) * a (.virt 7724) := by
  have c40479 := (publicBatchWrapper86_copies1264 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c40480 := (publicBatchWrapper86_copies1265 a h).1
  have c40481 := (publicBatchWrapper86_copies1265 a h).2.1
  have e_643_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row643 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_643_11
  simp only [← c40479, ← c40480, ← c40481] at e_643_11
  have hr := e_643_11
  linear_combination hr

theorem publicBatchWrapper86_f9119 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 643 51) = a (.wire 40 43) * a (.virt 7725) := by
  have c40482 := (publicBatchWrapper86_copies1265 a h).2.2.1
  have c40483 := (publicBatchWrapper86_copies1265 a h).2.2.2.1
  have c40484 := (publicBatchWrapper86_copies1265 a h).2.2.2.2.1
  have e_643_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row643 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_643_12
  simp only [← c40482, ← c40483, ← c40484] at e_643_12
  have hr := e_643_12
  linear_combination hr

theorem publicBatchWrapper86_f9120 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 643 55) = a (.wire 40 43) * a (.virt 7726) := by
  have c40485 := (publicBatchWrapper86_copies1265 a h).2.2.2.2.2.1
  have c40486 := (publicBatchWrapper86_copies1265 a h).2.2.2.2.2.2.1
  have c40487 := (publicBatchWrapper86_copies1265 a h).2.2.2.2.2.2.2.1
  have e_643_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row643 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_643_13
  simp only [← c40485, ← c40486, ← c40487] at e_643_13
  have hr := e_643_13
  linear_combination hr

theorem publicBatchWrapper86_f9121 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 643 59) = a (.wire 40 43) * a (.virt 7727) := by
  have c40488 := (publicBatchWrapper86_copies1265 a h).2.2.2.2.2.2.2.2.1
  have c40489 := (publicBatchWrapper86_copies1265 a h).2.2.2.2.2.2.2.2.2.1
  have c40490 := (publicBatchWrapper86_copies1265 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_643_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row643 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_643_14
  simp only [← c40488, ← c40489, ← c40490] at e_643_14
  have hr := e_643_14
  linear_combination hr

theorem publicBatchWrapper86_f9122 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 643 63) = a (.wire 40 43) * a (.virt 7728) := by
  have c40491 := (publicBatchWrapper86_copies1265 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c40492 := (publicBatchWrapper86_copies1265 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40493 := (publicBatchWrapper86_copies1265 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_643_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row643 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_643_15
  simp only [← c40491, ← c40492, ← c40493] at e_643_15
  have hr := e_643_15
  linear_combination hr

theorem publicBatchWrapper86_f9123 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 643 67) = a (.wire 40 43) * a (.virt 7729) := by
  have c40494 := (publicBatchWrapper86_copies1265 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40495 := (publicBatchWrapper86_copies1265 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40496 := (publicBatchWrapper86_copies1265 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_643_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row643 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_643_16
  simp only [← c40494, ← c40495, ← c40496] at e_643_16
  have hr := e_643_16
  linear_combination hr

theorem publicBatchWrapper86_f9124 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 643 71) = a (.wire 40 43) * a (.virt 7730) := by
  have c40497 := (publicBatchWrapper86_copies1265 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40498 := (publicBatchWrapper86_copies1265 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40499 := (publicBatchWrapper86_copies1265 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_643_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row643 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_643_17
  simp only [← c40497, ← c40498, ← c40499] at e_643_17
  have hr := e_643_17
  linear_combination hr

theorem publicBatchWrapper86_f9125 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 643 75) = a (.wire 40 43) * a (.virt 7731) := by
  have c40500 := (publicBatchWrapper86_copies1265 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40501 := (publicBatchWrapper86_copies1265 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40502 := (publicBatchWrapper86_copies1265 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_643_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row643 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_643_18
  simp only [← c40500, ← c40501, ← c40502] at e_643_18
  have hr := e_643_18
  linear_combination hr

theorem publicBatchWrapper86_f9126 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 643 79) = a (.wire 40 43) * a (.virt 7732) := by
  have c40503 := (publicBatchWrapper86_copies1265 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40504 := (publicBatchWrapper86_copies1265 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40505 := (publicBatchWrapper86_copies1265 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_643_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row643 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_643_19
  simp only [← c40503, ← c40504, ← c40505] at e_643_19
  have hr := e_643_19
  linear_combination hr

theorem publicBatchWrapper86_f9127 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 644 3) = a (.wire 40 43) * a (.virt 7733) := by
  have c40506 := (publicBatchWrapper86_copies1265 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40507 := (publicBatchWrapper86_copies1265 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40508 := (publicBatchWrapper86_copies1265 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_644_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row644 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_644_0
  simp only [← c40506, ← c40507, ← c40508] at e_644_0
  have hr := e_644_0
  linear_combination hr

theorem publicBatchWrapper86_f9128 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 644 7) = a (.wire 40 43) * a (.virt 7734) := by
  have c40509 := (publicBatchWrapper86_copies1265 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40510 := (publicBatchWrapper86_copies1265 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40511 := (publicBatchWrapper86_copies1265 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_644_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row644 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_644_1
  simp only [← c40509, ← c40510, ← c40511] at e_644_1
  have hr := e_644_1
  linear_combination hr

theorem publicBatchWrapper86_f9129 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 644 11) = a (.wire 40 43) * a (.virt 7735) := by
  have c40512 := (publicBatchWrapper86_copies1266 a h).1
  have c40513 := (publicBatchWrapper86_copies1266 a h).2.1
  have c40514 := (publicBatchWrapper86_copies1266 a h).2.2.1
  have e_644_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row644 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_644_2
  simp only [← c40512, ← c40513, ← c40514] at e_644_2
  have hr := e_644_2
  linear_combination hr

theorem publicBatchWrapper86_f9130 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 644 15) = a (.wire 40 43) * a (.virt 7736) := by
  have c40515 := (publicBatchWrapper86_copies1266 a h).2.2.2.1
  have c40516 := (publicBatchWrapper86_copies1266 a h).2.2.2.2.1
  have c40517 := (publicBatchWrapper86_copies1266 a h).2.2.2.2.2.1
  have e_644_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row644 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_644_3
  simp only [← c40515, ← c40516, ← c40517] at e_644_3
  have hr := e_644_3
  linear_combination hr

theorem publicBatchWrapper86_f9131 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 644 19) = a (.wire 40 43) * a (.virt 7737) := by
  have c40518 := (publicBatchWrapper86_copies1266 a h).2.2.2.2.2.2.1
  have c40519 := (publicBatchWrapper86_copies1266 a h).2.2.2.2.2.2.2.1
  have c40520 := (publicBatchWrapper86_copies1266 a h).2.2.2.2.2.2.2.2.1
  have e_644_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row644 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_644_4
  simp only [← c40518, ← c40519, ← c40520] at e_644_4
  have hr := e_644_4
  linear_combination hr

theorem publicBatchWrapper86_f9132 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 644 23) = a (.wire 40 43) * a (.virt 7738) := by
  have c40521 := (publicBatchWrapper86_copies1266 a h).2.2.2.2.2.2.2.2.2.1
  have c40522 := (publicBatchWrapper86_copies1266 a h).2.2.2.2.2.2.2.2.2.2.1
  have c40523 := (publicBatchWrapper86_copies1266 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_644_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row644 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_644_5
  simp only [← c40521, ← c40522, ← c40523] at e_644_5
  have hr := e_644_5
  linear_combination hr

theorem publicBatchWrapper86_f9133 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 644 27) = a (.wire 40 43) * a (.virt 7739) := by
  have c40524 := (publicBatchWrapper86_copies1266 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40525 := (publicBatchWrapper86_copies1266 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40526 := (publicBatchWrapper86_copies1266 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_644_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row644 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_644_6
  simp only [← c40524, ← c40525, ← c40526] at e_644_6
  have hr := e_644_6
  linear_combination hr

theorem publicBatchWrapper86_f9134 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 644 31) = a (.wire 40 43) * a (.virt 7740) := by
  have c40527 := (publicBatchWrapper86_copies1266 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40528 := (publicBatchWrapper86_copies1266 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40529 := (publicBatchWrapper86_copies1266 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_644_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row644 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_644_7
  simp only [← c40527, ← c40528, ← c40529] at e_644_7
  have hr := e_644_7
  linear_combination hr

theorem publicBatchWrapper86_f9135 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 644 35) = a (.wire 40 43) * a (.virt 7741) := by
  have c40530 := (publicBatchWrapper86_copies1266 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40531 := (publicBatchWrapper86_copies1266 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40532 := (publicBatchWrapper86_copies1266 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_644_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row644 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_644_8
  simp only [← c40530, ← c40531, ← c40532] at e_644_8
  have hr := e_644_8
  linear_combination hr

theorem publicBatchWrapper86_f9136 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 644 39) = a (.wire 40 43) * a (.virt 7742) := by
  have c40533 := (publicBatchWrapper86_copies1266 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40534 := (publicBatchWrapper86_copies1266 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40535 := (publicBatchWrapper86_copies1266 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_644_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row644 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_644_9
  simp only [← c40533, ← c40534, ← c40535] at e_644_9
  have hr := e_644_9
  linear_combination hr

theorem publicBatchWrapper86_f9137 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 644 43) = a (.wire 40 43) * a (.virt 7743) := by
  have c40536 := (publicBatchWrapper86_copies1266 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40537 := (publicBatchWrapper86_copies1266 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40538 := (publicBatchWrapper86_copies1266 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_644_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row644 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_644_10
  simp only [← c40536, ← c40537, ← c40538] at e_644_10
  have hr := e_644_10
  linear_combination hr

theorem publicBatchWrapper86_f9138 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 644 47) = a (.wire 40 43) * a (.virt 7744) := by
  have c40539 := (publicBatchWrapper86_copies1266 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40540 := (publicBatchWrapper86_copies1266 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40541 := (publicBatchWrapper86_copies1266 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_644_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row644 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_644_11
  simp only [← c40539, ← c40540, ← c40541] at e_644_11
  have hr := e_644_11
  linear_combination hr

theorem publicBatchWrapper86_f9139 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 644 51) = a (.wire 40 43) * a (.virt 7745) := by
  have c40542 := (publicBatchWrapper86_copies1266 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40543 := (publicBatchWrapper86_copies1266 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c40544 := (publicBatchWrapper86_copies1267 a h).1
  have e_644_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row644 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_644_12
  simp only [← c40542, ← c40543, ← c40544] at e_644_12
  have hr := e_644_12
  linear_combination hr

theorem publicBatchWrapper86_f9140 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 644 55) = a (.wire 40 43) * a (.virt 7746) := by
  have c40545 := (publicBatchWrapper86_copies1267 a h).2.1
  have c40546 := (publicBatchWrapper86_copies1267 a h).2.2.1
  have c40547 := (publicBatchWrapper86_copies1267 a h).2.2.2.1
  have e_644_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row644 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_644_13
  simp only [← c40545, ← c40546, ← c40547] at e_644_13
  have hr := e_644_13
  linear_combination hr

theorem publicBatchWrapper86_f9141 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 644 59) = a (.wire 40 43) * a (.virt 7747) := by
  have c40548 := (publicBatchWrapper86_copies1267 a h).2.2.2.2.1
  have c40549 := (publicBatchWrapper86_copies1267 a h).2.2.2.2.2.1
  have c40550 := (publicBatchWrapper86_copies1267 a h).2.2.2.2.2.2.1
  have e_644_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row644 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_644_14
  simp only [← c40548, ← c40549, ← c40550] at e_644_14
  have hr := e_644_14
  linear_combination hr

theorem publicBatchWrapper86_f9142 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 644 63) = a (.wire 40 43) * a (.virt 7748) := by
  have c40551 := (publicBatchWrapper86_copies1267 a h).2.2.2.2.2.2.2.1
  have c40552 := (publicBatchWrapper86_copies1267 a h).2.2.2.2.2.2.2.2.1
  have c40553 := (publicBatchWrapper86_copies1267 a h).2.2.2.2.2.2.2.2.2.1
  have e_644_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row644 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_644_15
  simp only [← c40551, ← c40552, ← c40553] at e_644_15
  have hr := e_644_15
  linear_combination hr

theorem publicBatchWrapper86_f9143 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 644 67) = a (.wire 40 43) * a (.virt 7749) := by
  have c40554 := (publicBatchWrapper86_copies1267 a h).2.2.2.2.2.2.2.2.2.2.1
  have c40555 := (publicBatchWrapper86_copies1267 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c40556 := (publicBatchWrapper86_copies1267 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_644_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row644 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_644_16
  simp only [← c40554, ← c40555, ← c40556] at e_644_16
  have hr := e_644_16
  linear_combination hr

theorem publicBatchWrapper86_f9144 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 644 71) = a (.wire 40 43) * a (.virt 7750) := by
  have c40557 := (publicBatchWrapper86_copies1267 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40558 := (publicBatchWrapper86_copies1267 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40559 := (publicBatchWrapper86_copies1267 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_644_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row644 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_644_17
  simp only [← c40557, ← c40558, ← c40559] at e_644_17
  have hr := e_644_17
  linear_combination hr

theorem publicBatchWrapper86_f9145 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 644 75) = a (.wire 40 43) * a (.virt 7751) := by
  have c40560 := (publicBatchWrapper86_copies1267 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40561 := (publicBatchWrapper86_copies1267 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40562 := (publicBatchWrapper86_copies1267 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_644_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row644 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_644_18
  simp only [← c40560, ← c40561, ← c40562] at e_644_18
  have hr := e_644_18
  linear_combination hr

theorem publicBatchWrapper86_f9146 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 644 79) = a (.wire 40 43) * a (.virt 7752) := by
  have c40563 := (publicBatchWrapper86_copies1267 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40564 := (publicBatchWrapper86_copies1267 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40565 := (publicBatchWrapper86_copies1267 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_644_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row644 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_644_19
  simp only [← c40563, ← c40564, ← c40565] at e_644_19
  have hr := e_644_19
  linear_combination hr

theorem publicBatchWrapper86_f9147 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 645 3) = a (.wire 40 43) * a (.virt 7753) := by
  have c40566 := (publicBatchWrapper86_copies1267 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40567 := (publicBatchWrapper86_copies1267 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40568 := (publicBatchWrapper86_copies1267 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_645_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row645 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_645_0
  simp only [← c40566, ← c40567, ← c40568] at e_645_0
  have hr := e_645_0
  linear_combination hr

theorem publicBatchWrapper86_f9148 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 645 7) = a (.wire 40 43) * a (.virt 7754) := by
  have c40569 := (publicBatchWrapper86_copies1267 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40570 := (publicBatchWrapper86_copies1267 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40571 := (publicBatchWrapper86_copies1267 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_645_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row645 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_645_1
  simp only [← c40569, ← c40570, ← c40571] at e_645_1
  have hr := e_645_1
  linear_combination hr

theorem publicBatchWrapper86_f9149 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 645 11) = a (.wire 40 43) * a (.virt 7755) := by
  have c40572 := (publicBatchWrapper86_copies1267 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40573 := (publicBatchWrapper86_copies1267 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40574 := (publicBatchWrapper86_copies1267 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_645_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row645 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_645_2
  simp only [← c40572, ← c40573, ← c40574] at e_645_2
  have hr := e_645_2
  linear_combination hr

theorem publicBatchWrapper86_f9150 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 645 15) = a (.wire 40 43) * a (.virt 7756) := by
  have c40575 := (publicBatchWrapper86_copies1267 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c40576 := (publicBatchWrapper86_copies1268 a h).1
  have c40577 := (publicBatchWrapper86_copies1268 a h).2.1
  have e_645_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row645 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_645_3
  simp only [← c40575, ← c40576, ← c40577] at e_645_3
  have hr := e_645_3
  linear_combination hr

theorem publicBatchWrapper86_f9151 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 645 19) = a (.wire 40 43) * a (.virt 7757) := by
  have c40578 := (publicBatchWrapper86_copies1268 a h).2.2.1
  have c40579 := (publicBatchWrapper86_copies1268 a h).2.2.2.1
  have c40580 := (publicBatchWrapper86_copies1268 a h).2.2.2.2.1
  have e_645_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row645 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_645_4
  simp only [← c40578, ← c40579, ← c40580] at e_645_4
  have hr := e_645_4
  linear_combination hr

theorem publicBatchWrapper86_f9152 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 645 23) = a (.wire 40 43) * a (.virt 7758) := by
  have c40581 := (publicBatchWrapper86_copies1268 a h).2.2.2.2.2.1
  have c40582 := (publicBatchWrapper86_copies1268 a h).2.2.2.2.2.2.1
  have c40583 := (publicBatchWrapper86_copies1268 a h).2.2.2.2.2.2.2.1
  have e_645_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row645 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_645_5
  simp only [← c40581, ← c40582, ← c40583] at e_645_5
  have hr := e_645_5
  linear_combination hr

theorem publicBatchWrapper86_f9153 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 645 27) = a (.wire 40 43) * a (.virt 7759) := by
  have c40584 := (publicBatchWrapper86_copies1268 a h).2.2.2.2.2.2.2.2.1
  have c40585 := (publicBatchWrapper86_copies1268 a h).2.2.2.2.2.2.2.2.2.1
  have c40586 := (publicBatchWrapper86_copies1268 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_645_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row645 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_645_6
  simp only [← c40584, ← c40585, ← c40586] at e_645_6
  have hr := e_645_6
  linear_combination hr

theorem publicBatchWrapper86_f9154 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 645 31) = a (.wire 40 43) * a (.virt 7760) := by
  have c40587 := (publicBatchWrapper86_copies1268 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c40588 := (publicBatchWrapper86_copies1268 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40589 := (publicBatchWrapper86_copies1268 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_645_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row645 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_645_7
  simp only [← c40587, ← c40588, ← c40589] at e_645_7
  have hr := e_645_7
  linear_combination hr

theorem publicBatchWrapper86_f9155 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 645 35) = a (.wire 40 43) * a (.virt 7761) := by
  have c40590 := (publicBatchWrapper86_copies1268 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40591 := (publicBatchWrapper86_copies1268 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40592 := (publicBatchWrapper86_copies1268 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_645_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row645 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_645_8
  simp only [← c40590, ← c40591, ← c40592] at e_645_8
  have hr := e_645_8
  linear_combination hr

theorem publicBatchWrapper86_f9156 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 645 39) = a (.wire 40 43) * a (.virt 7762) := by
  have c40593 := (publicBatchWrapper86_copies1268 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40594 := (publicBatchWrapper86_copies1268 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40595 := (publicBatchWrapper86_copies1268 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_645_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row645 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_645_9
  simp only [← c40593, ← c40594, ← c40595] at e_645_9
  have hr := e_645_9
  linear_combination hr

theorem publicBatchWrapper86_f9157 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 645 43) = a (.wire 40 43) * a (.virt 7763) := by
  have c40596 := (publicBatchWrapper86_copies1268 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40597 := (publicBatchWrapper86_copies1268 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40598 := (publicBatchWrapper86_copies1268 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_645_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row645 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_645_10
  simp only [← c40596, ← c40597, ← c40598] at e_645_10
  have hr := e_645_10
  linear_combination hr

theorem publicBatchWrapper86_f9158 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 645 47) = a (.wire 40 43) * a (.virt 7764) := by
  have c40599 := (publicBatchWrapper86_copies1268 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40600 := (publicBatchWrapper86_copies1268 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40601 := (publicBatchWrapper86_copies1268 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_645_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row645 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_645_11
  simp only [← c40599, ← c40600, ← c40601] at e_645_11
  have hr := e_645_11
  linear_combination hr

theorem publicBatchWrapper86_f9159 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 645 51) = a (.wire 40 43) * a (.virt 7765) := by
  have c40602 := (publicBatchWrapper86_copies1268 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40603 := (publicBatchWrapper86_copies1268 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40604 := (publicBatchWrapper86_copies1268 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_645_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row645 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_645_12
  simp only [← c40602, ← c40603, ← c40604] at e_645_12
  have hr := e_645_12
  linear_combination hr

theorem publicBatchWrapper86_f9160 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 645 55) = a (.wire 40 43) * a (.virt 7766) := by
  have c40605 := (publicBatchWrapper86_copies1268 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40606 := (publicBatchWrapper86_copies1268 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40607 := (publicBatchWrapper86_copies1268 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_645_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row645 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_645_13
  simp only [← c40605, ← c40606, ← c40607] at e_645_13
  have hr := e_645_13
  linear_combination hr

theorem publicBatchWrapper86_f9161 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 645 59) = a (.wire 40 43) * a (.virt 7767) := by
  have c40608 := (publicBatchWrapper86_copies1269 a h).1
  have c40609 := (publicBatchWrapper86_copies1269 a h).2.1
  have c40610 := (publicBatchWrapper86_copies1269 a h).2.2.1
  have e_645_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row645 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_645_14
  simp only [← c40608, ← c40609, ← c40610] at e_645_14
  have hr := e_645_14
  linear_combination hr

theorem publicBatchWrapper86_f9162 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 645 63) = a (.wire 40 43) * a (.virt 7768) := by
  have c40611 := (publicBatchWrapper86_copies1269 a h).2.2.2.1
  have c40612 := (publicBatchWrapper86_copies1269 a h).2.2.2.2.1
  have c40613 := (publicBatchWrapper86_copies1269 a h).2.2.2.2.2.1
  have e_645_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row645 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_645_15
  simp only [← c40611, ← c40612, ← c40613] at e_645_15
  have hr := e_645_15
  linear_combination hr

theorem publicBatchWrapper86_f9163 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 645 67) = a (.wire 40 43) * a (.virt 7769) := by
  have c40614 := (publicBatchWrapper86_copies1269 a h).2.2.2.2.2.2.1
  have c40615 := (publicBatchWrapper86_copies1269 a h).2.2.2.2.2.2.2.1
  have c40616 := (publicBatchWrapper86_copies1269 a h).2.2.2.2.2.2.2.2.1
  have e_645_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row645 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_645_16
  simp only [← c40614, ← c40615, ← c40616] at e_645_16
  have hr := e_645_16
  linear_combination hr

theorem publicBatchWrapper86_f9164 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 645 71) = a (.wire 40 79) * a (.virt 7810) := by
  have c40617 := (publicBatchWrapper86_copies1269 a h).2.2.2.2.2.2.2.2.2.1
  have c40618 := (publicBatchWrapper86_copies1269 a h).2.2.2.2.2.2.2.2.2.2.1
  have c40619 := (publicBatchWrapper86_copies1269 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_645_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row645 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_645_17
  simp only [← c40617, ← c40618, ← c40619] at e_645_17
  have hr := e_645_17
  linear_combination hr

theorem publicBatchWrapper86_f9165 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 645 75) = a (.wire 40 79) * a (.virt 7811) := by
  have c40620 := (publicBatchWrapper86_copies1269 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40621 := (publicBatchWrapper86_copies1269 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40622 := (publicBatchWrapper86_copies1269 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_645_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row645 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_645_18
  simp only [← c40620, ← c40621, ← c40622] at e_645_18
  have hr := e_645_18
  linear_combination hr

theorem publicBatchWrapper86_f9166 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 645 79) = a (.wire 40 79) * a (.virt 7812) := by
  have c40623 := (publicBatchWrapper86_copies1269 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40624 := (publicBatchWrapper86_copies1269 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40625 := (publicBatchWrapper86_copies1269 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_645_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row645 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_645_19
  simp only [← c40623, ← c40624, ← c40625] at e_645_19
  have hr := e_645_19
  linear_combination hr

theorem publicBatchWrapper86_f9167 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 646 3) = a (.wire 40 79) * a (.virt 7813) := by
  have c40626 := (publicBatchWrapper86_copies1269 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40627 := (publicBatchWrapper86_copies1269 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40628 := (publicBatchWrapper86_copies1269 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_646_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row646 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_646_0
  simp only [← c40626, ← c40627, ← c40628] at e_646_0
  have hr := e_646_0
  linear_combination hr

theorem publicBatchWrapper86_f9168 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 646 7) = a (.wire 40 79) * a (.virt 7814) := by
  have c40629 := (publicBatchWrapper86_copies1269 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40630 := (publicBatchWrapper86_copies1269 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40631 := (publicBatchWrapper86_copies1269 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_646_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row646 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_646_1
  simp only [← c40629, ← c40630, ← c40631] at e_646_1
  have hr := e_646_1
  linear_combination hr

theorem publicBatchWrapper86_f9169 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 646 11) = a (.wire 40 79) * a (.virt 7815) := by
  have c40632 := (publicBatchWrapper86_copies1269 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40633 := (publicBatchWrapper86_copies1269 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40634 := (publicBatchWrapper86_copies1269 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_646_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row646 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_646_2
  simp only [← c40632, ← c40633, ← c40634] at e_646_2
  have hr := e_646_2
  linear_combination hr

theorem publicBatchWrapper86_f9170 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 646 15) = a (.wire 40 79) * a (.virt 7816) := by
  have c40635 := (publicBatchWrapper86_copies1269 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40636 := (publicBatchWrapper86_copies1269 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40637 := (publicBatchWrapper86_copies1269 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_646_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row646 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_646_3
  simp only [← c40635, ← c40636, ← c40637] at e_646_3
  have hr := e_646_3
  linear_combination hr

theorem publicBatchWrapper86_f9171 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 646 19) = a (.wire 40 79) * a (.virt 7817) := by
  have c40638 := (publicBatchWrapper86_copies1269 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40639 := (publicBatchWrapper86_copies1269 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c40640 := (publicBatchWrapper86_copies1270 a h).1
  have e_646_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row646 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_646_4
  simp only [← c40638, ← c40639, ← c40640] at e_646_4
  have hr := e_646_4
  linear_combination hr

theorem publicBatchWrapper86_f9172 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 646 23) = a (.wire 40 79) * a (.virt 7818) := by
  have c40641 := (publicBatchWrapper86_copies1270 a h).2.1
  have c40642 := (publicBatchWrapper86_copies1270 a h).2.2.1
  have c40643 := (publicBatchWrapper86_copies1270 a h).2.2.2.1
  have e_646_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row646 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_646_5
  simp only [← c40641, ← c40642, ← c40643] at e_646_5
  have hr := e_646_5
  linear_combination hr

theorem publicBatchWrapper86_f9173 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 646 27) = a (.wire 40 79) * a (.virt 7819) := by
  have c40644 := (publicBatchWrapper86_copies1270 a h).2.2.2.2.1
  have c40645 := (publicBatchWrapper86_copies1270 a h).2.2.2.2.2.1
  have c40646 := (publicBatchWrapper86_copies1270 a h).2.2.2.2.2.2.1
  have e_646_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row646 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_646_6
  simp only [← c40644, ← c40645, ← c40646] at e_646_6
  have hr := e_646_6
  linear_combination hr

theorem publicBatchWrapper86_f9174 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 646 31) = a (.wire 40 79) * a (.virt 7820) := by
  have c40647 := (publicBatchWrapper86_copies1270 a h).2.2.2.2.2.2.2.1
  have c40648 := (publicBatchWrapper86_copies1270 a h).2.2.2.2.2.2.2.2.1
  have c40649 := (publicBatchWrapper86_copies1270 a h).2.2.2.2.2.2.2.2.2.1
  have e_646_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row646 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_646_7
  simp only [← c40647, ← c40648, ← c40649] at e_646_7
  have hr := e_646_7
  linear_combination hr

theorem publicBatchWrapper86_f9175 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 646 35) = a (.wire 40 79) * a (.virt 7821) := by
  have c40650 := (publicBatchWrapper86_copies1270 a h).2.2.2.2.2.2.2.2.2.2.1
  have c40651 := (publicBatchWrapper86_copies1270 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c40652 := (publicBatchWrapper86_copies1270 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_646_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row646 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_646_8
  simp only [← c40650, ← c40651, ← c40652] at e_646_8
  have hr := e_646_8
  linear_combination hr

theorem publicBatchWrapper86_f9176 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 646 39) = a (.wire 40 79) * a (.virt 7822) := by
  have c40653 := (publicBatchWrapper86_copies1270 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40654 := (publicBatchWrapper86_copies1270 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40655 := (publicBatchWrapper86_copies1270 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_646_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row646 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_646_9
  simp only [← c40653, ← c40654, ← c40655] at e_646_9
  have hr := e_646_9
  linear_combination hr

theorem publicBatchWrapper86_f9177 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 646 43) = a (.wire 40 79) * a (.virt 7823) := by
  have c40656 := (publicBatchWrapper86_copies1270 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40657 := (publicBatchWrapper86_copies1270 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40658 := (publicBatchWrapper86_copies1270 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_646_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row646 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_646_10
  simp only [← c40656, ← c40657, ← c40658] at e_646_10
  have hr := e_646_10
  linear_combination hr

theorem publicBatchWrapper86_f9178 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 646 47) = a (.wire 40 79) * a (.virt 7824) := by
  have c40659 := (publicBatchWrapper86_copies1270 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40660 := (publicBatchWrapper86_copies1270 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40661 := (publicBatchWrapper86_copies1270 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_646_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row646 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_646_11
  simp only [← c40659, ← c40660, ← c40661] at e_646_11
  have hr := e_646_11
  linear_combination hr

theorem publicBatchWrapper86_f9179 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 646 51) = a (.wire 40 79) * a (.virt 7825) := by
  have c40662 := (publicBatchWrapper86_copies1270 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40663 := (publicBatchWrapper86_copies1270 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40664 := (publicBatchWrapper86_copies1270 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_646_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row646 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_646_12
  simp only [← c40662, ← c40663, ← c40664] at e_646_12
  have hr := e_646_12
  linear_combination hr

theorem publicBatchWrapper86_f9180 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 646 55) = a (.wire 40 79) * a (.virt 7826) := by
  have c40665 := (publicBatchWrapper86_copies1270 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40666 := (publicBatchWrapper86_copies1270 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40667 := (publicBatchWrapper86_copies1270 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_646_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row646 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_646_13
  simp only [← c40665, ← c40666, ← c40667] at e_646_13
  have hr := e_646_13
  linear_combination hr

theorem publicBatchWrapper86_f9181 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 646 59) = a (.wire 40 79) * a (.virt 7827) := by
  have c40668 := (publicBatchWrapper86_copies1270 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40669 := (publicBatchWrapper86_copies1270 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40670 := (publicBatchWrapper86_copies1270 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_646_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row646 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_646_14
  simp only [← c40668, ← c40669, ← c40670] at e_646_14
  have hr := e_646_14
  linear_combination hr

theorem publicBatchWrapper86_f9182 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 646 63) = a (.wire 40 79) * a (.virt 7828) := by
  have c40671 := (publicBatchWrapper86_copies1270 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c40672 := (publicBatchWrapper86_copies1271 a h).1
  have c40673 := (publicBatchWrapper86_copies1271 a h).2.1
  have e_646_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row646 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_646_15
  simp only [← c40671, ← c40672, ← c40673] at e_646_15
  have hr := e_646_15
  linear_combination hr

theorem publicBatchWrapper86_f9183 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 646 67) = a (.wire 40 79) * a (.virt 7829) := by
  have c40674 := (publicBatchWrapper86_copies1271 a h).2.2.1
  have c40675 := (publicBatchWrapper86_copies1271 a h).2.2.2.1
  have c40676 := (publicBatchWrapper86_copies1271 a h).2.2.2.2.1
  have e_646_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row646 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_646_16
  simp only [← c40674, ← c40675, ← c40676] at e_646_16
  have hr := e_646_16
  linear_combination hr

theorem publicBatchWrapper86_f9184 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 646 71) = a (.wire 40 79) * a (.virt 7830) := by
  have c40677 := (publicBatchWrapper86_copies1271 a h).2.2.2.2.2.1
  have c40678 := (publicBatchWrapper86_copies1271 a h).2.2.2.2.2.2.1
  have c40679 := (publicBatchWrapper86_copies1271 a h).2.2.2.2.2.2.2.1
  have e_646_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row646 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_646_17
  simp only [← c40677, ← c40678, ← c40679] at e_646_17
  have hr := e_646_17
  linear_combination hr

theorem publicBatchWrapper86_f9185 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 646 75) = a (.wire 40 79) * a (.virt 7831) := by
  have c40680 := (publicBatchWrapper86_copies1271 a h).2.2.2.2.2.2.2.2.1
  have c40681 := (publicBatchWrapper86_copies1271 a h).2.2.2.2.2.2.2.2.2.1
  have c40682 := (publicBatchWrapper86_copies1271 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_646_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row646 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_646_18
  simp only [← c40680, ← c40681, ← c40682] at e_646_18
  have hr := e_646_18
  linear_combination hr

theorem publicBatchWrapper86_f9186 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 646 79) = a (.wire 40 79) * a (.virt 7832) := by
  have c40683 := (publicBatchWrapper86_copies1271 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c40684 := (publicBatchWrapper86_copies1271 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40685 := (publicBatchWrapper86_copies1271 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_646_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row646 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_646_19
  simp only [← c40683, ← c40684, ← c40685] at e_646_19
  have hr := e_646_19
  linear_combination hr

theorem publicBatchWrapper86_f9187 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 647 3) = a (.wire 40 79) * a (.virt 7833) := by
  have c40686 := (publicBatchWrapper86_copies1271 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40687 := (publicBatchWrapper86_copies1271 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40688 := (publicBatchWrapper86_copies1271 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_647_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row647 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_647_0
  simp only [← c40686, ← c40687, ← c40688] at e_647_0
  have hr := e_647_0
  linear_combination hr

theorem publicBatchWrapper86_f9188 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 647 7) = a (.wire 40 79) * a (.virt 7834) := by
  have c40689 := (publicBatchWrapper86_copies1271 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40690 := (publicBatchWrapper86_copies1271 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40691 := (publicBatchWrapper86_copies1271 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_647_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row647 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_647_1
  simp only [← c40689, ← c40690, ← c40691] at e_647_1
  have hr := e_647_1
  linear_combination hr

theorem publicBatchWrapper86_f9189 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 647 11) = a (.wire 40 79) * a (.virt 7835) := by
  have c40692 := (publicBatchWrapper86_copies1271 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40693 := (publicBatchWrapper86_copies1271 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40694 := (publicBatchWrapper86_copies1271 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_647_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row647 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_647_2
  simp only [← c40692, ← c40693, ← c40694] at e_647_2
  have hr := e_647_2
  linear_combination hr

theorem publicBatchWrapper86_f9190 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 647 15) = a (.wire 40 79) * a (.virt 7836) := by
  have c40695 := (publicBatchWrapper86_copies1271 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40696 := (publicBatchWrapper86_copies1271 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40697 := (publicBatchWrapper86_copies1271 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_647_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row647 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_647_3
  simp only [← c40695, ← c40696, ← c40697] at e_647_3
  have hr := e_647_3
  linear_combination hr

theorem publicBatchWrapper86_f9191 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 647 19) = a (.wire 40 79) * a (.virt 7837) := by
  have c40698 := (publicBatchWrapper86_copies1271 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40699 := (publicBatchWrapper86_copies1271 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40700 := (publicBatchWrapper86_copies1271 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_647_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row647 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_647_4
  simp only [← c40698, ← c40699, ← c40700] at e_647_4
  have hr := e_647_4
  linear_combination hr

theorem publicBatchWrapper86_f9192 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 647 23) = a (.wire 40 79) * a (.virt 7838) := by
  have c40701 := (publicBatchWrapper86_copies1271 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40702 := (publicBatchWrapper86_copies1271 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40703 := (publicBatchWrapper86_copies1271 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_647_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row647 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_647_5
  simp only [← c40701, ← c40702, ← c40703] at e_647_5
  have hr := e_647_5
  linear_combination hr

theorem publicBatchWrapper86_f9193 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 647 27) = a (.wire 40 79) * a (.virt 7839) := by
  have c40704 := (publicBatchWrapper86_copies1272 a h).1
  have c40705 := (publicBatchWrapper86_copies1272 a h).2.1
  have c40706 := (publicBatchWrapper86_copies1272 a h).2.2.1
  have e_647_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row647 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_647_6
  simp only [← c40704, ← c40705, ← c40706] at e_647_6
  have hr := e_647_6
  linear_combination hr

theorem publicBatchWrapper86_f9194 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 647 31) = a (.wire 40 79) * a (.virt 7840) := by
  have c40707 := (publicBatchWrapper86_copies1272 a h).2.2.2.1
  have c40708 := (publicBatchWrapper86_copies1272 a h).2.2.2.2.1
  have c40709 := (publicBatchWrapper86_copies1272 a h).2.2.2.2.2.1
  have e_647_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row647 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_647_7
  simp only [← c40707, ← c40708, ← c40709] at e_647_7
  have hr := e_647_7
  linear_combination hr

theorem publicBatchWrapper86_f9195 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 647 35) = a (.wire 40 79) * a (.virt 7841) := by
  have c40710 := (publicBatchWrapper86_copies1272 a h).2.2.2.2.2.2.1
  have c40711 := (publicBatchWrapper86_copies1272 a h).2.2.2.2.2.2.2.1
  have c40712 := (publicBatchWrapper86_copies1272 a h).2.2.2.2.2.2.2.2.1
  have e_647_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row647 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_647_8
  simp only [← c40710, ← c40711, ← c40712] at e_647_8
  have hr := e_647_8
  linear_combination hr

theorem publicBatchWrapper86_f9196 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 647 39) = a (.wire 40 79) * a (.virt 7842) := by
  have c40713 := (publicBatchWrapper86_copies1272 a h).2.2.2.2.2.2.2.2.2.1
  have c40714 := (publicBatchWrapper86_copies1272 a h).2.2.2.2.2.2.2.2.2.2.1
  have c40715 := (publicBatchWrapper86_copies1272 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_647_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row647 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_647_9
  simp only [← c40713, ← c40714, ← c40715] at e_647_9
  have hr := e_647_9
  linear_combination hr

theorem publicBatchWrapper86_f9197 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 647 43) = a (.wire 40 79) * a (.virt 7843) := by
  have c40716 := (publicBatchWrapper86_copies1272 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40717 := (publicBatchWrapper86_copies1272 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40718 := (publicBatchWrapper86_copies1272 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_647_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row647 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_647_10
  simp only [← c40716, ← c40717, ← c40718] at e_647_10
  have hr := e_647_10
  linear_combination hr

theorem publicBatchWrapper86_f9198 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 647 47) = a (.wire 40 79) * a (.virt 7844) := by
  have c40719 := (publicBatchWrapper86_copies1272 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40720 := (publicBatchWrapper86_copies1272 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40721 := (publicBatchWrapper86_copies1272 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_647_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row647 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_647_11
  simp only [← c40719, ← c40720, ← c40721] at e_647_11
  have hr := e_647_11
  linear_combination hr

theorem publicBatchWrapper86_f9199 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 647 51) = a (.wire 40 79) * a (.virt 7845) := by
  have c40722 := (publicBatchWrapper86_copies1272 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40723 := (publicBatchWrapper86_copies1272 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40724 := (publicBatchWrapper86_copies1272 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_647_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row647 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_647_12
  simp only [← c40722, ← c40723, ← c40724] at e_647_12
  have hr := e_647_12
  linear_combination hr

theorem publicBatchWrapper86_f9200 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 647 55) = a (.wire 40 79) * a (.virt 7846) := by
  have c40725 := (publicBatchWrapper86_copies1272 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40726 := (publicBatchWrapper86_copies1272 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40727 := (publicBatchWrapper86_copies1272 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_647_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row647 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_647_13
  simp only [← c40725, ← c40726, ← c40727] at e_647_13
  have hr := e_647_13
  linear_combination hr

theorem publicBatchWrapper86_f9201 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 647 59) = a (.wire 40 79) * a (.virt 7847) := by
  have c40728 := (publicBatchWrapper86_copies1272 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40729 := (publicBatchWrapper86_copies1272 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40730 := (publicBatchWrapper86_copies1272 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_647_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row647 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_647_14
  simp only [← c40728, ← c40729, ← c40730] at e_647_14
  have hr := e_647_14
  linear_combination hr

theorem publicBatchWrapper86_f9202 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 647 63) = a (.wire 40 79) * a (.virt 7848) := by
  have c40731 := (publicBatchWrapper86_copies1272 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40732 := (publicBatchWrapper86_copies1272 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40733 := (publicBatchWrapper86_copies1272 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_647_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row647 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_647_15
  simp only [← c40731, ← c40732, ← c40733] at e_647_15
  have hr := e_647_15
  linear_combination hr

theorem publicBatchWrapper86_f9203 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 647 67) = a (.wire 40 79) * a (.virt 7849) := by
  have c40734 := (publicBatchWrapper86_copies1272 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40735 := (publicBatchWrapper86_copies1272 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c40736 := (publicBatchWrapper86_copies1273 a h).1
  have e_647_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row647 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_647_16
  simp only [← c40734, ← c40735, ← c40736] at e_647_16
  have hr := e_647_16
  linear_combination hr

theorem publicBatchWrapper86_f9204 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 647 71) = a (.wire 40 79) * a (.virt 7850) := by
  have c40737 := (publicBatchWrapper86_copies1273 a h).2.1
  have c40738 := (publicBatchWrapper86_copies1273 a h).2.2.1
  have c40739 := (publicBatchWrapper86_copies1273 a h).2.2.2.1
  have e_647_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row647 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_647_17
  simp only [← c40737, ← c40738, ← c40739] at e_647_17
  have hr := e_647_17
  linear_combination hr

theorem publicBatchWrapper86_f9205 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 647 75) = a (.wire 40 79) * a (.virt 7851) := by
  have c40740 := (publicBatchWrapper86_copies1273 a h).2.2.2.2.1
  have c40741 := (publicBatchWrapper86_copies1273 a h).2.2.2.2.2.1
  have c40742 := (publicBatchWrapper86_copies1273 a h).2.2.2.2.2.2.1
  have e_647_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row647 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_647_18
  simp only [← c40740, ← c40741, ← c40742] at e_647_18
  have hr := e_647_18
  linear_combination hr

theorem publicBatchWrapper86_f9206 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 647 79) = a (.wire 40 79) * a (.virt 7852) := by
  have c40743 := (publicBatchWrapper86_copies1273 a h).2.2.2.2.2.2.2.1
  have c40744 := (publicBatchWrapper86_copies1273 a h).2.2.2.2.2.2.2.2.1
  have c40745 := (publicBatchWrapper86_copies1273 a h).2.2.2.2.2.2.2.2.2.1
  have e_647_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row647 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_647_19
  simp only [← c40743, ← c40744, ← c40745] at e_647_19
  have hr := e_647_19
  linear_combination hr

theorem publicBatchWrapper86_f9207 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 648 3) = a (.wire 40 79) * a (.virt 7853) := by
  have c40746 := (publicBatchWrapper86_copies1273 a h).2.2.2.2.2.2.2.2.2.2.1
  have c40747 := (publicBatchWrapper86_copies1273 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c40748 := (publicBatchWrapper86_copies1273 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_648_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row648 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_648_0
  simp only [← c40746, ← c40747, ← c40748] at e_648_0
  have hr := e_648_0
  linear_combination hr

theorem publicBatchWrapper86_f9208 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 648 7) = a (.wire 40 79) * a (.virt 7854) := by
  have c40749 := (publicBatchWrapper86_copies1273 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40750 := (publicBatchWrapper86_copies1273 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40751 := (publicBatchWrapper86_copies1273 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_648_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row648 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_648_1
  simp only [← c40749, ← c40750, ← c40751] at e_648_1
  have hr := e_648_1
  linear_combination hr

theorem publicBatchWrapper86_f9209 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 648 11) = a (.wire 40 79) * a (.virt 7855) := by
  have c40752 := (publicBatchWrapper86_copies1273 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40753 := (publicBatchWrapper86_copies1273 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40754 := (publicBatchWrapper86_copies1273 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_648_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row648 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_648_2
  simp only [← c40752, ← c40753, ← c40754] at e_648_2
  have hr := e_648_2
  linear_combination hr

theorem publicBatchWrapper86_f9210 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 648 15) = a (.wire 40 79) * a (.virt 7856) := by
  have c40755 := (publicBatchWrapper86_copies1273 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40756 := (publicBatchWrapper86_copies1273 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40757 := (publicBatchWrapper86_copies1273 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_648_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row648 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_648_3
  simp only [← c40755, ← c40756, ← c40757] at e_648_3
  have hr := e_648_3
  linear_combination hr

theorem publicBatchWrapper86_f9211 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 648 19) = a (.wire 40 79) * a (.virt 7857) := by
  have c40758 := (publicBatchWrapper86_copies1273 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40759 := (publicBatchWrapper86_copies1273 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40760 := (publicBatchWrapper86_copies1273 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_648_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row648 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_648_4
  simp only [← c40758, ← c40759, ← c40760] at e_648_4
  have hr := e_648_4
  linear_combination hr

theorem publicBatchWrapper86_f9212 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 648 23) = a (.wire 40 79) * a (.virt 7858) := by
  have c40761 := (publicBatchWrapper86_copies1273 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40762 := (publicBatchWrapper86_copies1273 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40763 := (publicBatchWrapper86_copies1273 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_648_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row648 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_648_5
  simp only [← c40761, ← c40762, ← c40763] at e_648_5
  have hr := e_648_5
  linear_combination hr

theorem publicBatchWrapper86_f9213 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 648 27) = a (.wire 40 79) * a (.virt 7859) := by
  have c40764 := (publicBatchWrapper86_copies1273 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40765 := (publicBatchWrapper86_copies1273 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40766 := (publicBatchWrapper86_copies1273 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_648_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row648 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_648_6
  simp only [← c40764, ← c40765, ← c40766] at e_648_6
  have hr := e_648_6
  linear_combination hr

theorem publicBatchWrapper86_f9214 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 648 31) = a (.wire 40 79) * a (.virt 7860) := by
  have c40767 := (publicBatchWrapper86_copies1273 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c40768 := (publicBatchWrapper86_copies1274 a h).1
  have c40769 := (publicBatchWrapper86_copies1274 a h).2.1
  have e_648_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row648 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_648_7
  simp only [← c40767, ← c40768, ← c40769] at e_648_7
  have hr := e_648_7
  linear_combination hr

theorem publicBatchWrapper86_f9215 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 648 35) = a (.wire 40 79) * a (.virt 7861) := by
  have c40770 := (publicBatchWrapper86_copies1274 a h).2.2.1
  have c40771 := (publicBatchWrapper86_copies1274 a h).2.2.2.1
  have c40772 := (publicBatchWrapper86_copies1274 a h).2.2.2.2.1
  have e_648_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row648 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_648_8
  simp only [← c40770, ← c40771, ← c40772] at e_648_8
  have hr := e_648_8
  linear_combination hr

theorem publicBatchWrapper86_f9216 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 648 39) = a (.wire 40 79) * a (.virt 7862) := by
  have c40773 := (publicBatchWrapper86_copies1274 a h).2.2.2.2.2.1
  have c40774 := (publicBatchWrapper86_copies1274 a h).2.2.2.2.2.2.1
  have c40775 := (publicBatchWrapper86_copies1274 a h).2.2.2.2.2.2.2.1
  have e_648_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row648 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_648_9
  simp only [← c40773, ← c40774, ← c40775] at e_648_9
  have hr := e_648_9
  linear_combination hr

theorem publicBatchWrapper86_f9217 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 648 43) = a (.wire 40 79) * a (.virt 7863) := by
  have c40776 := (publicBatchWrapper86_copies1274 a h).2.2.2.2.2.2.2.2.1
  have c40777 := (publicBatchWrapper86_copies1274 a h).2.2.2.2.2.2.2.2.2.1
  have c40778 := (publicBatchWrapper86_copies1274 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_648_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row648 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_648_10
  simp only [← c40776, ← c40777, ← c40778] at e_648_10
  have hr := e_648_10
  linear_combination hr

theorem publicBatchWrapper86_f9218 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 648 47) = a (.wire 40 79) * a (.virt 7864) := by
  have c40779 := (publicBatchWrapper86_copies1274 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c40780 := (publicBatchWrapper86_copies1274 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40781 := (publicBatchWrapper86_copies1274 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_648_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row648 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_648_11
  simp only [← c40779, ← c40780, ← c40781] at e_648_11
  have hr := e_648_11
  linear_combination hr

theorem publicBatchWrapper86_f9219 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 648 51) = a (.wire 40 79) * a (.virt 7865) := by
  have c40782 := (publicBatchWrapper86_copies1274 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40783 := (publicBatchWrapper86_copies1274 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40784 := (publicBatchWrapper86_copies1274 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_648_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row648 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_648_12
  simp only [← c40782, ← c40783, ← c40784] at e_648_12
  have hr := e_648_12
  linear_combination hr

theorem publicBatchWrapper86_f9220 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 648 55) = a (.wire 40 79) * a (.virt 7866) := by
  have c40785 := (publicBatchWrapper86_copies1274 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40786 := (publicBatchWrapper86_copies1274 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40787 := (publicBatchWrapper86_copies1274 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_648_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row648 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_648_13
  simp only [← c40785, ← c40786, ← c40787] at e_648_13
  have hr := e_648_13
  linear_combination hr

theorem publicBatchWrapper86_f9221 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 648 59) = a (.wire 40 79) * a (.virt 7867) := by
  have c40788 := (publicBatchWrapper86_copies1274 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40789 := (publicBatchWrapper86_copies1274 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40790 := (publicBatchWrapper86_copies1274 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_648_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row648 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_648_14
  simp only [← c40788, ← c40789, ← c40790] at e_648_14
  have hr := e_648_14
  linear_combination hr

theorem publicBatchWrapper86_f9222 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 648 63) = a (.wire 40 79) * a (.virt 7868) := by
  have c40791 := (publicBatchWrapper86_copies1274 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40792 := (publicBatchWrapper86_copies1274 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40793 := (publicBatchWrapper86_copies1274 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_648_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row648 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_648_15
  simp only [← c40791, ← c40792, ← c40793] at e_648_15
  have hr := e_648_15
  linear_combination hr

theorem publicBatchWrapper86_f9223 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 648 67) = a (.wire 40 79) * a (.virt 7869) := by
  have c40794 := (publicBatchWrapper86_copies1274 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40795 := (publicBatchWrapper86_copies1274 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40796 := (publicBatchWrapper86_copies1274 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_648_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row648 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_648_16
  simp only [← c40794, ← c40795, ← c40796] at e_648_16
  have hr := e_648_16
  linear_combination hr

theorem publicBatchWrapper86_f9224 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 648 71) = a (.wire 40 79) * a (.virt 7870) := by
  have c40797 := (publicBatchWrapper86_copies1274 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40798 := (publicBatchWrapper86_copies1274 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40799 := (publicBatchWrapper86_copies1274 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_648_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row648 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_648_17
  simp only [← c40797, ← c40798, ← c40799] at e_648_17
  have hr := e_648_17
  linear_combination hr

theorem publicBatchWrapper86_f9225 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 648 75) = a (.wire 40 79) * a (.virt 7871) := by
  have c40800 := (publicBatchWrapper86_copies1275 a h).1
  have c40801 := (publicBatchWrapper86_copies1275 a h).2.1
  have c40802 := (publicBatchWrapper86_copies1275 a h).2.2.1
  have e_648_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row648 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_648_18
  simp only [← c40800, ← c40801, ← c40802] at e_648_18
  have hr := e_648_18
  linear_combination hr

theorem publicBatchWrapper86_f9226 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 648 79) = a (.wire 40 79) * a (.virt 7872) := by
  have c40803 := (publicBatchWrapper86_copies1275 a h).2.2.2.1
  have c40804 := (publicBatchWrapper86_copies1275 a h).2.2.2.2.1
  have c40805 := (publicBatchWrapper86_copies1275 a h).2.2.2.2.2.1
  have e_648_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row648 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_648_19
  simp only [← c40803, ← c40804, ← c40805] at e_648_19
  have hr := e_648_19
  linear_combination hr

theorem publicBatchWrapper86_f9227 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 649 3) = a (.wire 40 79) * a (.virt 7873) := by
  have c40806 := (publicBatchWrapper86_copies1275 a h).2.2.2.2.2.2.1
  have c40807 := (publicBatchWrapper86_copies1275 a h).2.2.2.2.2.2.2.1
  have c40808 := (publicBatchWrapper86_copies1275 a h).2.2.2.2.2.2.2.2.1
  have e_649_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row649 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_649_0
  simp only [← c40806, ← c40807, ← c40808] at e_649_0
  have hr := e_649_0
  linear_combination hr

theorem publicBatchWrapper86_f9228 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 649 7) = a (.wire 40 79) * a (.virt 7874) := by
  have c40809 := (publicBatchWrapper86_copies1275 a h).2.2.2.2.2.2.2.2.2.1
  have c40810 := (publicBatchWrapper86_copies1275 a h).2.2.2.2.2.2.2.2.2.2.1
  have c40811 := (publicBatchWrapper86_copies1275 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_649_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row649 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_649_1
  simp only [← c40809, ← c40810, ← c40811] at e_649_1
  have hr := e_649_1
  linear_combination hr

theorem publicBatchWrapper86_f9229 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 649 11) = a (.wire 40 79) * a (.virt 7875) := by
  have c40812 := (publicBatchWrapper86_copies1275 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40813 := (publicBatchWrapper86_copies1275 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40814 := (publicBatchWrapper86_copies1275 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_649_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row649 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_649_2
  simp only [← c40812, ← c40813, ← c40814] at e_649_2
  have hr := e_649_2
  linear_combination hr

theorem publicBatchWrapper86_f9230 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 649 15) = a (.wire 40 79) * a (.virt 7876) := by
  have c40815 := (publicBatchWrapper86_copies1275 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40816 := (publicBatchWrapper86_copies1275 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40817 := (publicBatchWrapper86_copies1275 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_649_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row649 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_649_3
  simp only [← c40815, ← c40816, ← c40817] at e_649_3
  have hr := e_649_3
  linear_combination hr

theorem publicBatchWrapper86_f9231 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 649 19) = a (.wire 40 79) * a (.virt 7877) := by
  have c40818 := (publicBatchWrapper86_copies1275 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40819 := (publicBatchWrapper86_copies1275 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40820 := (publicBatchWrapper86_copies1275 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_649_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row649 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_649_4
  simp only [← c40818, ← c40819, ← c40820] at e_649_4
  have hr := e_649_4
  linear_combination hr

theorem publicBatchWrapper86_f9232 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 649 23) = a (.wire 40 79) * a (.virt 7878) := by
  have c40821 := (publicBatchWrapper86_copies1275 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40822 := (publicBatchWrapper86_copies1275 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40823 := (publicBatchWrapper86_copies1275 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_649_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row649 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_649_5
  simp only [← c40821, ← c40822, ← c40823] at e_649_5
  have hr := e_649_5
  linear_combination hr

theorem publicBatchWrapper86_f9233 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 649 27) = a (.wire 40 79) * a (.virt 7879) := by
  have c40824 := (publicBatchWrapper86_copies1275 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40825 := (publicBatchWrapper86_copies1275 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40826 := (publicBatchWrapper86_copies1275 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_649_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row649 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_649_6
  simp only [← c40824, ← c40825, ← c40826] at e_649_6
  have hr := e_649_6
  linear_combination hr

theorem publicBatchWrapper86_f9234 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 649 31) = a (.wire 40 79) * a (.virt 7880) := by
  have c40827 := (publicBatchWrapper86_copies1275 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40828 := (publicBatchWrapper86_copies1275 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40829 := (publicBatchWrapper86_copies1275 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_649_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row649 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_649_7
  simp only [← c40827, ← c40828, ← c40829] at e_649_7
  have hr := e_649_7
  linear_combination hr

theorem publicBatchWrapper86_f9235 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 649 35) = a (.wire 40 79) * a (.virt 7881) := by
  have c40830 := (publicBatchWrapper86_copies1275 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40831 := (publicBatchWrapper86_copies1275 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c40832 := (publicBatchWrapper86_copies1276 a h).1
  have e_649_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row649 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_649_8
  simp only [← c40830, ← c40831, ← c40832] at e_649_8
  have hr := e_649_8
  linear_combination hr

theorem publicBatchWrapper86_f9236 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 649 39) = a (.wire 40 79) * a (.virt 7882) := by
  have c40833 := (publicBatchWrapper86_copies1276 a h).2.1
  have c40834 := (publicBatchWrapper86_copies1276 a h).2.2.1
  have c40835 := (publicBatchWrapper86_copies1276 a h).2.2.2.1
  have e_649_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row649 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_649_9
  simp only [← c40833, ← c40834, ← c40835] at e_649_9
  have hr := e_649_9
  linear_combination hr

theorem publicBatchWrapper86_f9237 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 649 43) = a (.wire 40 79) * a (.virt 7883) := by
  have c40836 := (publicBatchWrapper86_copies1276 a h).2.2.2.2.1
  have c40837 := (publicBatchWrapper86_copies1276 a h).2.2.2.2.2.1
  have c40838 := (publicBatchWrapper86_copies1276 a h).2.2.2.2.2.2.1
  have e_649_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row649 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_649_10
  simp only [← c40836, ← c40837, ← c40838] at e_649_10
  have hr := e_649_10
  linear_combination hr

theorem publicBatchWrapper86_f9238 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 649 47) = a (.wire 40 79) * a (.virt 7884) := by
  have c40839 := (publicBatchWrapper86_copies1276 a h).2.2.2.2.2.2.2.1
  have c40840 := (publicBatchWrapper86_copies1276 a h).2.2.2.2.2.2.2.2.1
  have c40841 := (publicBatchWrapper86_copies1276 a h).2.2.2.2.2.2.2.2.2.1
  have e_649_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row649 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_649_11
  simp only [← c40839, ← c40840, ← c40841] at e_649_11
  have hr := e_649_11
  linear_combination hr

theorem publicBatchWrapper86_f9239 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 649 51) = a (.wire 40 79) * a (.virt 7885) := by
  have c40842 := (publicBatchWrapper86_copies1276 a h).2.2.2.2.2.2.2.2.2.2.1
  have c40843 := (publicBatchWrapper86_copies1276 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c40844 := (publicBatchWrapper86_copies1276 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_649_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row649 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_649_12
  simp only [← c40842, ← c40843, ← c40844] at e_649_12
  have hr := e_649_12
  linear_combination hr

theorem publicBatchWrapper86_f9240 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 649 55) = a (.wire 40 79) * a (.virt 7886) := by
  have c40845 := (publicBatchWrapper86_copies1276 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40846 := (publicBatchWrapper86_copies1276 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40847 := (publicBatchWrapper86_copies1276 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_649_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row649 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_649_13
  simp only [← c40845, ← c40846, ← c40847] at e_649_13
  have hr := e_649_13
  linear_combination hr

theorem publicBatchWrapper86_f9241 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 649 59) = a (.wire 40 79) * a (.virt 7887) := by
  have c40848 := (publicBatchWrapper86_copies1276 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40849 := (publicBatchWrapper86_copies1276 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40850 := (publicBatchWrapper86_copies1276 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_649_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row649 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_649_14
  simp only [← c40848, ← c40849, ← c40850] at e_649_14
  have hr := e_649_14
  linear_combination hr

theorem publicBatchWrapper86_f9242 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 649 63) = a (.wire 40 79) * a (.virt 7888) := by
  have c40851 := (publicBatchWrapper86_copies1276 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40852 := (publicBatchWrapper86_copies1276 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40853 := (publicBatchWrapper86_copies1276 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_649_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row649 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_649_15
  simp only [← c40851, ← c40852, ← c40853] at e_649_15
  have hr := e_649_15
  linear_combination hr

theorem publicBatchWrapper86_f9243 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 649 67) = a (.wire 40 79) * a (.virt 7889) := by
  have c40854 := (publicBatchWrapper86_copies1276 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40855 := (publicBatchWrapper86_copies1276 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40856 := (publicBatchWrapper86_copies1276 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_649_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row649 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_649_16
  simp only [← c40854, ← c40855, ← c40856] at e_649_16
  have hr := e_649_16
  linear_combination hr

theorem publicBatchWrapper86_f9244 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 649 71) = a (.wire 40 79) * a (.virt 7890) := by
  have c40857 := (publicBatchWrapper86_copies1276 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40858 := (publicBatchWrapper86_copies1276 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40859 := (publicBatchWrapper86_copies1276 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_649_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row649 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_649_17
  simp only [← c40857, ← c40858, ← c40859] at e_649_17
  have hr := e_649_17
  linear_combination hr

theorem publicBatchWrapper86_f9245 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 649 75) = a (.wire 40 79) * a (.virt 7891) := by
  have c40860 := (publicBatchWrapper86_copies1276 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40861 := (publicBatchWrapper86_copies1276 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40862 := (publicBatchWrapper86_copies1276 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_649_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row649 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_649_18
  simp only [← c40860, ← c40861, ← c40862] at e_649_18
  have hr := e_649_18
  linear_combination hr

theorem publicBatchWrapper86_f9246 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 649 79) = a (.wire 40 79) * a (.virt 7892) := by
  have c40863 := (publicBatchWrapper86_copies1276 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c40864 := (publicBatchWrapper86_copies1277 a h).1
  have c40865 := (publicBatchWrapper86_copies1277 a h).2.1
  have e_649_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row649 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_649_19
  simp only [← c40863, ← c40864, ← c40865] at e_649_19
  have hr := e_649_19
  linear_combination hr

theorem publicBatchWrapper86_f9247 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 650 3) = a (.wire 40 79) * a (.virt 7893) := by
  have c40866 := (publicBatchWrapper86_copies1277 a h).2.2.1
  have c40867 := (publicBatchWrapper86_copies1277 a h).2.2.2.1
  have c40868 := (publicBatchWrapper86_copies1277 a h).2.2.2.2.1
  have e_650_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row650 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_650_0
  simp only [← c40866, ← c40867, ← c40868] at e_650_0
  have hr := e_650_0
  linear_combination hr

theorem publicBatchWrapper86_f9248 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 650 7) = a (.wire 40 79) * a (.virt 7894) := by
  have c40869 := (publicBatchWrapper86_copies1277 a h).2.2.2.2.2.1
  have c40870 := (publicBatchWrapper86_copies1277 a h).2.2.2.2.2.2.1
  have c40871 := (publicBatchWrapper86_copies1277 a h).2.2.2.2.2.2.2.1
  have e_650_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row650 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_650_1
  simp only [← c40869, ← c40870, ← c40871] at e_650_1
  have hr := e_650_1
  linear_combination hr

theorem publicBatchWrapper86_f9249 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 650 11) = a (.wire 40 79) * a (.virt 7895) := by
  have c40872 := (publicBatchWrapper86_copies1277 a h).2.2.2.2.2.2.2.2.1
  have c40873 := (publicBatchWrapper86_copies1277 a h).2.2.2.2.2.2.2.2.2.1
  have c40874 := (publicBatchWrapper86_copies1277 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_650_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row650 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_650_2
  simp only [← c40872, ← c40873, ← c40874] at e_650_2
  have hr := e_650_2
  linear_combination hr

theorem publicBatchWrapper86_f9250 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 650 15) = a (.wire 40 79) * a (.virt 7896) := by
  have c40875 := (publicBatchWrapper86_copies1277 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c40876 := (publicBatchWrapper86_copies1277 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40877 := (publicBatchWrapper86_copies1277 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_650_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row650 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_650_3
  simp only [← c40875, ← c40876, ← c40877] at e_650_3
  have hr := e_650_3
  linear_combination hr

theorem publicBatchWrapper86_f9251 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 650 19) = a (.wire 40 79) * a (.virt 7897) := by
  have c40878 := (publicBatchWrapper86_copies1277 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40879 := (publicBatchWrapper86_copies1277 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40880 := (publicBatchWrapper86_copies1277 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_650_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row650 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_650_4
  simp only [← c40878, ← c40879, ← c40880] at e_650_4
  have hr := e_650_4
  linear_combination hr

theorem publicBatchWrapper86_f9252 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 650 23) = a (.wire 40 79) * a (.virt 7898) := by
  have c40881 := (publicBatchWrapper86_copies1277 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40882 := (publicBatchWrapper86_copies1277 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40883 := (publicBatchWrapper86_copies1277 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_650_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row650 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_650_5
  simp only [← c40881, ← c40882, ← c40883] at e_650_5
  have hr := e_650_5
  linear_combination hr

theorem publicBatchWrapper86_f9253 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 650 27) = a (.wire 40 79) * a (.virt 7899) := by
  have c40884 := (publicBatchWrapper86_copies1277 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40885 := (publicBatchWrapper86_copies1277 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40886 := (publicBatchWrapper86_copies1277 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_650_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row650 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_650_6
  simp only [← c40884, ← c40885, ← c40886] at e_650_6
  have hr := e_650_6
  linear_combination hr

theorem publicBatchWrapper86_f9254 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 650 31) = a (.wire 40 79) * a (.virt 7900) := by
  have c40887 := (publicBatchWrapper86_copies1277 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40888 := (publicBatchWrapper86_copies1277 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40889 := (publicBatchWrapper86_copies1277 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_650_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row650 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_650_7
  simp only [← c40887, ← c40888, ← c40889] at e_650_7
  have hr := e_650_7
  linear_combination hr

theorem publicBatchWrapper86_f9255 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 650 35) = a (.wire 40 79) * a (.virt 7901) := by
  have c40890 := (publicBatchWrapper86_copies1277 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40891 := (publicBatchWrapper86_copies1277 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40892 := (publicBatchWrapper86_copies1277 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_650_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row650 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_650_8
  simp only [← c40890, ← c40891, ← c40892] at e_650_8
  have hr := e_650_8
  linear_combination hr

theorem publicBatchWrapper86_f9256 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 650 39) = a (.wire 40 79) * a (.virt 7902) := by
  have c40893 := (publicBatchWrapper86_copies1277 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40894 := (publicBatchWrapper86_copies1277 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40895 := (publicBatchWrapper86_copies1277 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_650_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row650 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_650_9
  simp only [← c40893, ← c40894, ← c40895] at e_650_9
  have hr := e_650_9
  linear_combination hr

theorem publicBatchWrapper86_f9257 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 650 43) = a (.wire 40 79) * a (.virt 7903) := by
  have c40896 := (publicBatchWrapper86_copies1278 a h).1
  have c40897 := (publicBatchWrapper86_copies1278 a h).2.1
  have c40898 := (publicBatchWrapper86_copies1278 a h).2.2.1
  have e_650_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row650 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_650_10
  simp only [← c40896, ← c40897, ← c40898] at e_650_10
  have hr := e_650_10
  linear_combination hr

theorem publicBatchWrapper86_f9258 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 650 47) = a (.wire 40 79) * a (.virt 7904) := by
  have c40899 := (publicBatchWrapper86_copies1278 a h).2.2.2.1
  have c40900 := (publicBatchWrapper86_copies1278 a h).2.2.2.2.1
  have c40901 := (publicBatchWrapper86_copies1278 a h).2.2.2.2.2.1
  have e_650_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row650 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_650_11
  simp only [← c40899, ← c40900, ← c40901] at e_650_11
  have hr := e_650_11
  linear_combination hr

theorem publicBatchWrapper86_f9259 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 650 51) = a (.wire 40 79) * a (.virt 7905) := by
  have c40902 := (publicBatchWrapper86_copies1278 a h).2.2.2.2.2.2.1
  have c40903 := (publicBatchWrapper86_copies1278 a h).2.2.2.2.2.2.2.1
  have c40904 := (publicBatchWrapper86_copies1278 a h).2.2.2.2.2.2.2.2.1
  have e_650_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row650 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_650_12
  simp only [← c40902, ← c40903, ← c40904] at e_650_12
  have hr := e_650_12
  linear_combination hr

theorem publicBatchWrapper86_f9260 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 650 55) = a (.wire 40 79) * a (.virt 7906) := by
  have c40905 := (publicBatchWrapper86_copies1278 a h).2.2.2.2.2.2.2.2.2.1
  have c40906 := (publicBatchWrapper86_copies1278 a h).2.2.2.2.2.2.2.2.2.2.1
  have c40907 := (publicBatchWrapper86_copies1278 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_650_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row650 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_650_13
  simp only [← c40905, ← c40906, ← c40907] at e_650_13
  have hr := e_650_13
  linear_combination hr

theorem publicBatchWrapper86_f9261 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 650 59) = a (.wire 40 79) * a (.virt 7907) := by
  have c40908 := (publicBatchWrapper86_copies1278 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40909 := (publicBatchWrapper86_copies1278 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40910 := (publicBatchWrapper86_copies1278 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_650_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row650 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_650_14
  simp only [← c40908, ← c40909, ← c40910] at e_650_14
  have hr := e_650_14
  linear_combination hr

theorem publicBatchWrapper86_f9262 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 650 63) = a (.wire 40 79) * a (.virt 7908) := by
  have c40911 := (publicBatchWrapper86_copies1278 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40912 := (publicBatchWrapper86_copies1278 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40913 := (publicBatchWrapper86_copies1278 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_650_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row650 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_650_15
  simp only [← c40911, ← c40912, ← c40913] at e_650_15
  have hr := e_650_15
  linear_combination hr

theorem publicBatchWrapper86_f9263 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 650 67) = a (.wire 40 79) * a (.virt 7909) := by
  have c40914 := (publicBatchWrapper86_copies1278 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40915 := (publicBatchWrapper86_copies1278 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40916 := (publicBatchWrapper86_copies1278 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_650_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row650 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_650_16
  simp only [← c40914, ← c40915, ← c40916] at e_650_16
  have hr := e_650_16
  linear_combination hr

theorem publicBatchWrapper86_f9264 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 650 71) = a (.wire 40 79) * a (.virt 7910) := by
  have c40917 := (publicBatchWrapper86_copies1278 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40918 := (publicBatchWrapper86_copies1278 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40919 := (publicBatchWrapper86_copies1278 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_650_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row650 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_650_17
  simp only [← c40917, ← c40918, ← c40919] at e_650_17
  have hr := e_650_17
  linear_combination hr

theorem publicBatchWrapper86_f9265 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 650 75) = a (.wire 40 79) * a (.virt 7911) := by
  have c40920 := (publicBatchWrapper86_copies1278 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40921 := (publicBatchWrapper86_copies1278 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40922 := (publicBatchWrapper86_copies1278 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_650_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row650 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_650_18
  simp only [← c40920, ← c40921, ← c40922] at e_650_18
  have hr := e_650_18
  linear_combination hr

theorem publicBatchWrapper86_f9266 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 650 79) = a (.wire 40 79) * a (.virt 7912) := by
  have c40923 := (publicBatchWrapper86_copies1278 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40924 := (publicBatchWrapper86_copies1278 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40925 := (publicBatchWrapper86_copies1278 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_650_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row650 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_650_19
  simp only [← c40923, ← c40924, ← c40925] at e_650_19
  have hr := e_650_19
  linear_combination hr

theorem publicBatchWrapper86_f9267 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 651 3) = a (.wire 40 79) * a (.virt 7913) := by
  have c40926 := (publicBatchWrapper86_copies1278 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40927 := (publicBatchWrapper86_copies1278 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c40928 := (publicBatchWrapper86_copies1279 a h).1
  have e_651_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row651 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_651_0
  simp only [← c40926, ← c40927, ← c40928] at e_651_0
  have hr := e_651_0
  linear_combination hr

theorem publicBatchWrapper86_f9268 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 651 7) = a (.wire 40 79) * a (.virt 7914) := by
  have c40929 := (publicBatchWrapper86_copies1279 a h).2.1
  have c40930 := (publicBatchWrapper86_copies1279 a h).2.2.1
  have c40931 := (publicBatchWrapper86_copies1279 a h).2.2.2.1
  have e_651_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row651 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_651_1
  simp only [← c40929, ← c40930, ← c40931] at e_651_1
  have hr := e_651_1
  linear_combination hr

theorem publicBatchWrapper86_f9269 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 651 11) = a (.wire 40 79) * a (.virt 7915) := by
  have c40932 := (publicBatchWrapper86_copies1279 a h).2.2.2.2.1
  have c40933 := (publicBatchWrapper86_copies1279 a h).2.2.2.2.2.1
  have c40934 := (publicBatchWrapper86_copies1279 a h).2.2.2.2.2.2.1
  have e_651_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row651 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_651_2
  simp only [← c40932, ← c40933, ← c40934] at e_651_2
  have hr := e_651_2
  linear_combination hr

theorem publicBatchWrapper86_f9270 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 651 15) = a (.wire 40 79) * a (.virt 7916) := by
  have c40935 := (publicBatchWrapper86_copies1279 a h).2.2.2.2.2.2.2.1
  have c40936 := (publicBatchWrapper86_copies1279 a h).2.2.2.2.2.2.2.2.1
  have c40937 := (publicBatchWrapper86_copies1279 a h).2.2.2.2.2.2.2.2.2.1
  have e_651_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row651 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_651_3
  simp only [← c40935, ← c40936, ← c40937] at e_651_3
  have hr := e_651_3
  linear_combination hr

theorem publicBatchWrapper86_f9271 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 651 19) = a (.wire 40 79) * a (.virt 7917) := by
  have c40938 := (publicBatchWrapper86_copies1279 a h).2.2.2.2.2.2.2.2.2.2.1
  have c40939 := (publicBatchWrapper86_copies1279 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c40940 := (publicBatchWrapper86_copies1279 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_651_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row651 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_651_4
  simp only [← c40938, ← c40939, ← c40940] at e_651_4
  have hr := e_651_4
  linear_combination hr

theorem publicBatchWrapper86_f9272 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 651 23) = a (.wire 40 79) * a (.virt 7918) := by
  have c40941 := (publicBatchWrapper86_copies1279 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40942 := (publicBatchWrapper86_copies1279 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40943 := (publicBatchWrapper86_copies1279 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_651_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row651 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_651_5
  simp only [← c40941, ← c40942, ← c40943] at e_651_5
  have hr := e_651_5
  linear_combination hr

theorem publicBatchWrapper86_f9273 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 651 27) = a (.wire 40 79) * a (.virt 7919) := by
  have c40944 := (publicBatchWrapper86_copies1279 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40945 := (publicBatchWrapper86_copies1279 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40946 := (publicBatchWrapper86_copies1279 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_651_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row651 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_651_6
  simp only [← c40944, ← c40945, ← c40946] at e_651_6
  have hr := e_651_6
  linear_combination hr

theorem publicBatchWrapper86_f9274 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 651 31) = a (.wire 40 79) * a (.virt 7920) := by
  have c40947 := (publicBatchWrapper86_copies1279 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40948 := (publicBatchWrapper86_copies1279 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40949 := (publicBatchWrapper86_copies1279 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_651_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row651 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_651_7
  simp only [← c40947, ← c40948, ← c40949] at e_651_7
  have hr := e_651_7
  linear_combination hr

theorem publicBatchWrapper86_f9275 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 651 35) = a (.wire 40 79) * a (.virt 7921) := by
  have c40950 := (publicBatchWrapper86_copies1279 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40951 := (publicBatchWrapper86_copies1279 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40952 := (publicBatchWrapper86_copies1279 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_651_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row651 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_651_8
  simp only [← c40950, ← c40951, ← c40952] at e_651_8
  have hr := e_651_8
  linear_combination hr

theorem publicBatchWrapper86_f9276 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 651 39) = a (.wire 40 79) * a (.virt 7922) := by
  have c40953 := (publicBatchWrapper86_copies1279 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40954 := (publicBatchWrapper86_copies1279 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40955 := (publicBatchWrapper86_copies1279 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_651_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row651 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_651_9
  simp only [← c40953, ← c40954, ← c40955] at e_651_9
  have hr := e_651_9
  linear_combination hr

theorem publicBatchWrapper86_f9277 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 651 43) = a (.wire 40 79) * a (.virt 7923) := by
  have c40956 := (publicBatchWrapper86_copies1279 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40957 := (publicBatchWrapper86_copies1279 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40958 := (publicBatchWrapper86_copies1279 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_651_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row651 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_651_10
  simp only [← c40956, ← c40957, ← c40958] at e_651_10
  have hr := e_651_10
  linear_combination hr

theorem publicBatchWrapper86_f9278 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 651 47) = a (.wire 40 79) * a (.virt 7924) := by
  have c40959 := (publicBatchWrapper86_copies1279 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c40960 := (publicBatchWrapper86_copies1280 a h).1
  have c40961 := (publicBatchWrapper86_copies1280 a h).2.1
  have e_651_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row651 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_651_11
  simp only [← c40959, ← c40960, ← c40961] at e_651_11
  have hr := e_651_11
  linear_combination hr

theorem publicBatchWrapper86_f9279 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 651 51) = a (.wire 40 79) * a (.virt 7925) := by
  have c40962 := (publicBatchWrapper86_copies1280 a h).2.2.1
  have c40963 := (publicBatchWrapper86_copies1280 a h).2.2.2.1
  have c40964 := (publicBatchWrapper86_copies1280 a h).2.2.2.2.1
  have e_651_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row651 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_651_12
  simp only [← c40962, ← c40963, ← c40964] at e_651_12
  have hr := e_651_12
  linear_combination hr

theorem publicBatchWrapper86_f9280 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 651 55) = a (.wire 40 79) * a (.virt 7926) := by
  have c40965 := (publicBatchWrapper86_copies1280 a h).2.2.2.2.2.1
  have c40966 := (publicBatchWrapper86_copies1280 a h).2.2.2.2.2.2.1
  have c40967 := (publicBatchWrapper86_copies1280 a h).2.2.2.2.2.2.2.1
  have e_651_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row651 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_651_13
  simp only [← c40965, ← c40966, ← c40967] at e_651_13
  have hr := e_651_13
  linear_combination hr

theorem publicBatchWrapper86_f9281 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 651 59) = a (.wire 40 79) * a (.virt 7927) := by
  have c40968 := (publicBatchWrapper86_copies1280 a h).2.2.2.2.2.2.2.2.1
  have c40969 := (publicBatchWrapper86_copies1280 a h).2.2.2.2.2.2.2.2.2.1
  have c40970 := (publicBatchWrapper86_copies1280 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_651_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row651 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_651_14
  simp only [← c40968, ← c40969, ← c40970] at e_651_14
  have hr := e_651_14
  linear_combination hr

theorem publicBatchWrapper86_f9282 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 651 63) = a (.wire 40 79) * a (.virt 7928) := by
  have c40971 := (publicBatchWrapper86_copies1280 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c40972 := (publicBatchWrapper86_copies1280 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40973 := (publicBatchWrapper86_copies1280 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_651_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row651 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_651_15
  simp only [← c40971, ← c40972, ← c40973] at e_651_15
  have hr := e_651_15
  linear_combination hr

theorem publicBatchWrapper86_f9283 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 651 67) = a (.wire 40 79) * a (.virt 7929) := by
  have c40974 := (publicBatchWrapper86_copies1280 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40975 := (publicBatchWrapper86_copies1280 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40976 := (publicBatchWrapper86_copies1280 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_651_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row651 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_651_16
  simp only [← c40974, ← c40975, ← c40976] at e_651_16
  have hr := e_651_16
  linear_combination hr

theorem publicBatchWrapper86_f9284 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 651 71) = a (.wire 40 79) * a (.virt 7930) := by
  have c40977 := (publicBatchWrapper86_copies1280 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40978 := (publicBatchWrapper86_copies1280 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40979 := (publicBatchWrapper86_copies1280 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_651_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row651 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_651_17
  simp only [← c40977, ← c40978, ← c40979] at e_651_17
  have hr := e_651_17
  linear_combination hr

theorem publicBatchWrapper86_f9285 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 651 75) = a (.wire 40 79) * a (.virt 7931) := by
  have c40980 := (publicBatchWrapper86_copies1280 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40981 := (publicBatchWrapper86_copies1280 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40982 := (publicBatchWrapper86_copies1280 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_651_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row651 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_651_18
  simp only [← c40980, ← c40981, ← c40982] at e_651_18
  have hr := e_651_18
  linear_combination hr

theorem publicBatchWrapper86_f9286 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 651 79) = a (.wire 40 79) * a (.virt 7932) := by
  have c40983 := (publicBatchWrapper86_copies1280 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40984 := (publicBatchWrapper86_copies1280 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40985 := (publicBatchWrapper86_copies1280 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_651_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row651 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_651_19
  simp only [← c40983, ← c40984, ← c40985] at e_651_19
  have hr := e_651_19
  linear_combination hr

theorem publicBatchWrapper86_f9287 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 652 3) = a (.wire 40 79) * a (.virt 7933) := by
  have c40986 := (publicBatchWrapper86_copies1280 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40987 := (publicBatchWrapper86_copies1280 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40988 := (publicBatchWrapper86_copies1280 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_652_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row652 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_652_0
  simp only [← c40986, ← c40987, ← c40988] at e_652_0
  have hr := e_652_0
  linear_combination hr

theorem publicBatchWrapper86_f9288 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 652 7) = a (.wire 40 79) * a (.virt 7934) := by
  have c40989 := (publicBatchWrapper86_copies1280 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40990 := (publicBatchWrapper86_copies1280 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c40991 := (publicBatchWrapper86_copies1280 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_652_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row652 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_652_1
  simp only [← c40989, ← c40990, ← c40991] at e_652_1
  have hr := e_652_1
  linear_combination hr

theorem publicBatchWrapper86_f9289 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 652 11) = a (.wire 40 79) * a (.virt 7935) := by
  have c40992 := (publicBatchWrapper86_copies1281 a h).1
  have c40993 := (publicBatchWrapper86_copies1281 a h).2.1
  have c40994 := (publicBatchWrapper86_copies1281 a h).2.2.1
  have e_652_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row652 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_652_2
  simp only [← c40992, ← c40993, ← c40994] at e_652_2
  have hr := e_652_2
  linear_combination hr

theorem publicBatchWrapper86_f9290 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 652 15) = a (.wire 40 79) * a (.virt 7936) := by
  have c40995 := (publicBatchWrapper86_copies1281 a h).2.2.2.1
  have c40996 := (publicBatchWrapper86_copies1281 a h).2.2.2.2.1
  have c40997 := (publicBatchWrapper86_copies1281 a h).2.2.2.2.2.1
  have e_652_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row652 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_652_3
  simp only [← c40995, ← c40996, ← c40997] at e_652_3
  have hr := e_652_3
  linear_combination hr

theorem publicBatchWrapper86_f9291 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 652 19) = a (.wire 40 79) * a (.virt 7937) := by
  have c40998 := (publicBatchWrapper86_copies1281 a h).2.2.2.2.2.2.1
  have c40999 := (publicBatchWrapper86_copies1281 a h).2.2.2.2.2.2.2.1
  have c41000 := (publicBatchWrapper86_copies1281 a h).2.2.2.2.2.2.2.2.1
  have e_652_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row652 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_652_4
  simp only [← c40998, ← c40999, ← c41000] at e_652_4
  have hr := e_652_4
  linear_combination hr

theorem publicBatchWrapper86_f9292 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 652 23) = a (.wire 40 79) * a (.virt 7938) := by
  have c41001 := (publicBatchWrapper86_copies1281 a h).2.2.2.2.2.2.2.2.2.1
  have c41002 := (publicBatchWrapper86_copies1281 a h).2.2.2.2.2.2.2.2.2.2.1
  have c41003 := (publicBatchWrapper86_copies1281 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_652_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row652 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_652_5
  simp only [← c41001, ← c41002, ← c41003] at e_652_5
  have hr := e_652_5
  linear_combination hr

theorem publicBatchWrapper86_f9293 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 652 27) = a (.wire 40 79) * a (.virt 7939) := by
  have c41004 := (publicBatchWrapper86_copies1281 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41005 := (publicBatchWrapper86_copies1281 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41006 := (publicBatchWrapper86_copies1281 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_652_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row652 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_652_6
  simp only [← c41004, ← c41005, ← c41006] at e_652_6
  have hr := e_652_6
  linear_combination hr

theorem publicBatchWrapper86_f9294 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 652 31) = a (.wire 40 79) * a (.virt 7940) := by
  have c41007 := (publicBatchWrapper86_copies1281 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41008 := (publicBatchWrapper86_copies1281 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41009 := (publicBatchWrapper86_copies1281 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_652_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row652 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_652_7
  simp only [← c41007, ← c41008, ← c41009] at e_652_7
  have hr := e_652_7
  linear_combination hr

theorem publicBatchWrapper86_f9295 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 652 35) = a (.wire 40 79) * a (.virt 7941) := by
  have c41010 := (publicBatchWrapper86_copies1281 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41011 := (publicBatchWrapper86_copies1281 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41012 := (publicBatchWrapper86_copies1281 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_652_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row652 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_652_8
  simp only [← c41010, ← c41011, ← c41012] at e_652_8
  have hr := e_652_8
  linear_combination hr

theorem publicBatchWrapper86_f9296 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 652 39) = a (.wire 40 79) * a (.virt 7942) := by
  have c41013 := (publicBatchWrapper86_copies1281 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41014 := (publicBatchWrapper86_copies1281 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41015 := (publicBatchWrapper86_copies1281 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_652_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row652 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_652_9
  simp only [← c41013, ← c41014, ← c41015] at e_652_9
  have hr := e_652_9
  linear_combination hr

theorem publicBatchWrapper86_f9297 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 652 43) = a (.wire 40 79) * a (.virt 7943) := by
  have c41016 := (publicBatchWrapper86_copies1281 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41017 := (publicBatchWrapper86_copies1281 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41018 := (publicBatchWrapper86_copies1281 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_652_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row652 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_652_10
  simp only [← c41016, ← c41017, ← c41018] at e_652_10
  have hr := e_652_10
  linear_combination hr

theorem publicBatchWrapper86_f9298 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 652 47) = a (.wire 40 79) * a (.virt 7944) := by
  have c41019 := (publicBatchWrapper86_copies1281 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41020 := (publicBatchWrapper86_copies1281 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41021 := (publicBatchWrapper86_copies1281 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_652_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row652 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_652_11
  simp only [← c41019, ← c41020, ← c41021] at e_652_11
  have hr := e_652_11
  linear_combination hr

theorem publicBatchWrapper86_f9299 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 652 51) = a (.wire 40 79) * a (.virt 7945) := by
  have c41022 := (publicBatchWrapper86_copies1281 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41023 := (publicBatchWrapper86_copies1281 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c41024 := (publicBatchWrapper86_copies1282 a h).1
  have e_652_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row652 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_652_12
  simp only [← c41022, ← c41023, ← c41024] at e_652_12
  have hr := e_652_12
  linear_combination hr

theorem publicBatchWrapper86_f9300 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 652 55) = a (.wire 40 79) * a (.virt 7946) := by
  have c41025 := (publicBatchWrapper86_copies1282 a h).2.1
  have c41026 := (publicBatchWrapper86_copies1282 a h).2.2.1
  have c41027 := (publicBatchWrapper86_copies1282 a h).2.2.2.1
  have e_652_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row652 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_652_13
  simp only [← c41025, ← c41026, ← c41027] at e_652_13
  have hr := e_652_13
  linear_combination hr

theorem publicBatchWrapper86_f9301 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 652 59) = a (.wire 40 79) * a (.virt 7947) := by
  have c41028 := (publicBatchWrapper86_copies1282 a h).2.2.2.2.1
  have c41029 := (publicBatchWrapper86_copies1282 a h).2.2.2.2.2.1
  have c41030 := (publicBatchWrapper86_copies1282 a h).2.2.2.2.2.2.1
  have e_652_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row652 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_652_14
  simp only [← c41028, ← c41029, ← c41030] at e_652_14
  have hr := e_652_14
  linear_combination hr

theorem publicBatchWrapper86_f9302 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 652 63) = a (.wire 40 79) * a (.virt 7948) := by
  have c41031 := (publicBatchWrapper86_copies1282 a h).2.2.2.2.2.2.2.1
  have c41032 := (publicBatchWrapper86_copies1282 a h).2.2.2.2.2.2.2.2.1
  have c41033 := (publicBatchWrapper86_copies1282 a h).2.2.2.2.2.2.2.2.2.1
  have e_652_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row652 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_652_15
  simp only [← c41031, ← c41032, ← c41033] at e_652_15
  have hr := e_652_15
  linear_combination hr

theorem publicBatchWrapper86_f9303 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 652 67) = a (.wire 40 79) * a (.virt 7949) := by
  have c41034 := (publicBatchWrapper86_copies1282 a h).2.2.2.2.2.2.2.2.2.2.1
  have c41035 := (publicBatchWrapper86_copies1282 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c41036 := (publicBatchWrapper86_copies1282 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_652_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row652 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_652_16
  simp only [← c41034, ← c41035, ← c41036] at e_652_16
  have hr := e_652_16
  linear_combination hr

theorem publicBatchWrapper86_f9304 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 652 71) = a (.wire 40 79) * a (.virt 7950) := by
  have c41037 := (publicBatchWrapper86_copies1282 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41038 := (publicBatchWrapper86_copies1282 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41039 := (publicBatchWrapper86_copies1282 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_652_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row652 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_652_17
  simp only [← c41037, ← c41038, ← c41039] at e_652_17
  have hr := e_652_17
  linear_combination hr

theorem publicBatchWrapper86_f9305 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 652 75) = a (.wire 40 79) * a (.virt 7951) := by
  have c41040 := (publicBatchWrapper86_copies1282 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41041 := (publicBatchWrapper86_copies1282 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41042 := (publicBatchWrapper86_copies1282 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_652_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row652 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_652_18
  simp only [← c41040, ← c41041, ← c41042] at e_652_18
  have hr := e_652_18
  linear_combination hr

theorem publicBatchWrapper86_f9306 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 652 79) = a (.wire 40 79) * a (.virt 7952) := by
  have c41043 := (publicBatchWrapper86_copies1282 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41044 := (publicBatchWrapper86_copies1282 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41045 := (publicBatchWrapper86_copies1282 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_652_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row652 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_652_19
  simp only [← c41043, ← c41044, ← c41045] at e_652_19
  have hr := e_652_19
  linear_combination hr

theorem publicBatchWrapper86_f9307 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 653 3) = a (.wire 40 79) * a (.virt 7953) := by
  have c41046 := (publicBatchWrapper86_copies1282 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41047 := (publicBatchWrapper86_copies1282 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41048 := (publicBatchWrapper86_copies1282 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_653_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row653 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_653_0
  simp only [← c41046, ← c41047, ← c41048] at e_653_0
  have hr := e_653_0
  linear_combination hr

theorem publicBatchWrapper86_f9308 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 653 7) = a (.wire 40 79) * a (.virt 7954) := by
  have c41049 := (publicBatchWrapper86_copies1282 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41050 := (publicBatchWrapper86_copies1282 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41051 := (publicBatchWrapper86_copies1282 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_653_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row653 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_653_1
  simp only [← c41049, ← c41050, ← c41051] at e_653_1
  have hr := e_653_1
  linear_combination hr

theorem publicBatchWrapper86_f9309 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 653 11) = a (.wire 40 79) * a (.virt 7955) := by
  have c41052 := (publicBatchWrapper86_copies1282 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41053 := (publicBatchWrapper86_copies1282 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41054 := (publicBatchWrapper86_copies1282 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_653_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row653 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_653_2
  simp only [← c41052, ← c41053, ← c41054] at e_653_2
  have hr := e_653_2
  linear_combination hr

theorem publicBatchWrapper86_f9310 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 653 15) = a (.wire 40 79) * a (.virt 7956) := by
  have c41055 := (publicBatchWrapper86_copies1282 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c41056 := (publicBatchWrapper86_copies1283 a h).1
  have c41057 := (publicBatchWrapper86_copies1283 a h).2.1
  have e_653_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row653 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_653_3
  simp only [← c41055, ← c41056, ← c41057] at e_653_3
  have hr := e_653_3
  linear_combination hr

theorem publicBatchWrapper86_f9311 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 653 19) = a (.wire 40 79) * a (.virt 7957) := by
  have c41058 := (publicBatchWrapper86_copies1283 a h).2.2.1
  have c41059 := (publicBatchWrapper86_copies1283 a h).2.2.2.1
  have c41060 := (publicBatchWrapper86_copies1283 a h).2.2.2.2.1
  have e_653_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row653 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_653_4
  simp only [← c41058, ← c41059, ← c41060] at e_653_4
  have hr := e_653_4
  linear_combination hr

theorem publicBatchWrapper86_f9312 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 653 23) = a (.wire 40 79) * a (.virt 7958) := by
  have c41061 := (publicBatchWrapper86_copies1283 a h).2.2.2.2.2.1
  have c41062 := (publicBatchWrapper86_copies1283 a h).2.2.2.2.2.2.1
  have c41063 := (publicBatchWrapper86_copies1283 a h).2.2.2.2.2.2.2.1
  have e_653_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row653 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_653_5
  simp only [← c41061, ← c41062, ← c41063] at e_653_5
  have hr := e_653_5
  linear_combination hr

theorem publicBatchWrapper86_f9313 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 653 27) = a (.wire 40 79) * a (.virt 7959) := by
  have c41064 := (publicBatchWrapper86_copies1283 a h).2.2.2.2.2.2.2.2.1
  have c41065 := (publicBatchWrapper86_copies1283 a h).2.2.2.2.2.2.2.2.2.1
  have c41066 := (publicBatchWrapper86_copies1283 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_653_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row653 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_653_6
  simp only [← c41064, ← c41065, ← c41066] at e_653_6
  have hr := e_653_6
  linear_combination hr

theorem publicBatchWrapper86_f9314 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 653 31) = a (.wire 40 79) * a (.virt 7960) := by
  have c41067 := (publicBatchWrapper86_copies1283 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c41068 := (publicBatchWrapper86_copies1283 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41069 := (publicBatchWrapper86_copies1283 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_653_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row653 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_653_7
  simp only [← c41067, ← c41068, ← c41069] at e_653_7
  have hr := e_653_7
  linear_combination hr

theorem publicBatchWrapper86_f9315 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 653 35) = a (.wire 40 79) * a (.virt 7961) := by
  have c41070 := (publicBatchWrapper86_copies1283 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41071 := (publicBatchWrapper86_copies1283 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41072 := (publicBatchWrapper86_copies1283 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_653_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row653 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_653_8
  simp only [← c41070, ← c41071, ← c41072] at e_653_8
  have hr := e_653_8
  linear_combination hr

theorem publicBatchWrapper86_f9316 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 653 39) = a (.wire 40 79) * a (.virt 7962) := by
  have c41073 := (publicBatchWrapper86_copies1283 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41074 := (publicBatchWrapper86_copies1283 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41075 := (publicBatchWrapper86_copies1283 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_653_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row653 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_653_9
  simp only [← c41073, ← c41074, ← c41075] at e_653_9
  have hr := e_653_9
  linear_combination hr

theorem publicBatchWrapper86_f9317 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 653 43) = a (.wire 40 79) * a (.virt 7963) := by
  have c41076 := (publicBatchWrapper86_copies1283 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41077 := (publicBatchWrapper86_copies1283 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41078 := (publicBatchWrapper86_copies1283 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_653_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row653 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_653_10
  simp only [← c41076, ← c41077, ← c41078] at e_653_10
  have hr := e_653_10
  linear_combination hr

theorem publicBatchWrapper86_f9318 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 653 47) = a (.wire 40 79) * a (.virt 7964) := by
  have c41079 := (publicBatchWrapper86_copies1283 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41080 := (publicBatchWrapper86_copies1283 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41081 := (publicBatchWrapper86_copies1283 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_653_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row653 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_653_11
  simp only [← c41079, ← c41080, ← c41081] at e_653_11
  have hr := e_653_11
  linear_combination hr

theorem publicBatchWrapper86_f9319 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 653 51) = a (.wire 40 79) * a (.virt 7965) := by
  have c41082 := (publicBatchWrapper86_copies1283 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41083 := (publicBatchWrapper86_copies1283 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41084 := (publicBatchWrapper86_copies1283 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_653_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row653 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_653_12
  simp only [← c41082, ← c41083, ← c41084] at e_653_12
  have hr := e_653_12
  linear_combination hr

theorem publicBatchWrapper86_f9320 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 653 55) = a (.wire 40 79) * a (.virt 7966) := by
  have c41085 := (publicBatchWrapper86_copies1283 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41086 := (publicBatchWrapper86_copies1283 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41087 := (publicBatchWrapper86_copies1283 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_653_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row653 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_653_13
  simp only [← c41085, ← c41086, ← c41087] at e_653_13
  have hr := e_653_13
  linear_combination hr

theorem publicBatchWrapper86_f9321 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 653 59) = a (.wire 40 79) * a (.virt 7967) := by
  have c41088 := (publicBatchWrapper86_copies1284 a h).1
  have c41089 := (publicBatchWrapper86_copies1284 a h).2.1
  have c41090 := (publicBatchWrapper86_copies1284 a h).2.2.1
  have e_653_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row653 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_653_14
  simp only [← c41088, ← c41089, ← c41090] at e_653_14
  have hr := e_653_14
  linear_combination hr

theorem publicBatchWrapper86_f9322 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 653 63) = a (.wire 40 79) * a (.virt 7968) := by
  have c41091 := (publicBatchWrapper86_copies1284 a h).2.2.2.1
  have c41092 := (publicBatchWrapper86_copies1284 a h).2.2.2.2.1
  have c41093 := (publicBatchWrapper86_copies1284 a h).2.2.2.2.2.1
  have e_653_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row653 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_653_15
  simp only [← c41091, ← c41092, ← c41093] at e_653_15
  have hr := e_653_15
  linear_combination hr

theorem publicBatchWrapper86_f9323 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 653 67) = a (.wire 40 79) * a (.virt 7969) := by
  have c41094 := (publicBatchWrapper86_copies1284 a h).2.2.2.2.2.2.1
  have c41095 := (publicBatchWrapper86_copies1284 a h).2.2.2.2.2.2.2.1
  have c41096 := (publicBatchWrapper86_copies1284 a h).2.2.2.2.2.2.2.2.1
  have e_653_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row653 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_653_16
  simp only [← c41094, ← c41095, ← c41096] at e_653_16
  have hr := e_653_16
  linear_combination hr

theorem publicBatchWrapper86_f9324 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 653 71) = a (.wire 42 35) * a (.virt 8010) := by
  have c41097 := (publicBatchWrapper86_copies1284 a h).2.2.2.2.2.2.2.2.2.1
  have c41098 := (publicBatchWrapper86_copies1284 a h).2.2.2.2.2.2.2.2.2.2.1
  have c41099 := (publicBatchWrapper86_copies1284 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_653_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row653 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_653_17
  simp only [← c41097, ← c41098, ← c41099] at e_653_17
  have hr := e_653_17
  linear_combination hr

theorem publicBatchWrapper86_f9325 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 653 75) = a (.wire 42 35) * a (.virt 8011) := by
  have c41100 := (publicBatchWrapper86_copies1284 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41101 := (publicBatchWrapper86_copies1284 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41102 := (publicBatchWrapper86_copies1284 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_653_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row653 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_653_18
  simp only [← c41100, ← c41101, ← c41102] at e_653_18
  have hr := e_653_18
  linear_combination hr

theorem publicBatchWrapper86_f9326 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 653 79) = a (.wire 42 35) * a (.virt 8012) := by
  have c41103 := (publicBatchWrapper86_copies1284 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41104 := (publicBatchWrapper86_copies1284 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41105 := (publicBatchWrapper86_copies1284 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_653_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row653 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_653_19
  simp only [← c41103, ← c41104, ← c41105] at e_653_19
  have hr := e_653_19
  linear_combination hr

theorem publicBatchWrapper86_f9327 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 654 3) = a (.wire 42 35) * a (.virt 8013) := by
  have c41106 := (publicBatchWrapper86_copies1284 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41107 := (publicBatchWrapper86_copies1284 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41108 := (publicBatchWrapper86_copies1284 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_654_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row654 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_654_0
  simp only [← c41106, ← c41107, ← c41108] at e_654_0
  have hr := e_654_0
  linear_combination hr

theorem publicBatchWrapper86_f9328 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 654 7) = a (.wire 42 35) * a (.virt 8014) := by
  have c41109 := (publicBatchWrapper86_copies1284 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41110 := (publicBatchWrapper86_copies1284 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41111 := (publicBatchWrapper86_copies1284 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_654_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row654 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_654_1
  simp only [← c41109, ← c41110, ← c41111] at e_654_1
  have hr := e_654_1
  linear_combination hr

theorem publicBatchWrapper86_f9329 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 654 11) = a (.wire 42 35) * a (.virt 8015) := by
  have c41112 := (publicBatchWrapper86_copies1284 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41113 := (publicBatchWrapper86_copies1284 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41114 := (publicBatchWrapper86_copies1284 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_654_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row654 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_654_2
  simp only [← c41112, ← c41113, ← c41114] at e_654_2
  have hr := e_654_2
  linear_combination hr

theorem publicBatchWrapper86_f9330 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 654 15) = a (.wire 42 35) * a (.virt 8016) := by
  have c41115 := (publicBatchWrapper86_copies1284 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41116 := (publicBatchWrapper86_copies1284 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41117 := (publicBatchWrapper86_copies1284 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_654_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row654 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_654_3
  simp only [← c41115, ← c41116, ← c41117] at e_654_3
  have hr := e_654_3
  linear_combination hr

theorem publicBatchWrapper86_f9331 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 654 19) = a (.wire 42 35) * a (.virt 8017) := by
  have c41118 := (publicBatchWrapper86_copies1284 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41119 := (publicBatchWrapper86_copies1284 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c41120 := (publicBatchWrapper86_copies1285 a h).1
  have e_654_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row654 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_654_4
  simp only [← c41118, ← c41119, ← c41120] at e_654_4
  have hr := e_654_4
  linear_combination hr

theorem publicBatchWrapper86_f9332 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 654 23) = a (.wire 42 35) * a (.virt 8018) := by
  have c41121 := (publicBatchWrapper86_copies1285 a h).2.1
  have c41122 := (publicBatchWrapper86_copies1285 a h).2.2.1
  have c41123 := (publicBatchWrapper86_copies1285 a h).2.2.2.1
  have e_654_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row654 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_654_5
  simp only [← c41121, ← c41122, ← c41123] at e_654_5
  have hr := e_654_5
  linear_combination hr

theorem publicBatchWrapper86_f9333 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 654 27) = a (.wire 42 35) * a (.virt 8019) := by
  have c41124 := (publicBatchWrapper86_copies1285 a h).2.2.2.2.1
  have c41125 := (publicBatchWrapper86_copies1285 a h).2.2.2.2.2.1
  have c41126 := (publicBatchWrapper86_copies1285 a h).2.2.2.2.2.2.1
  have e_654_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row654 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_654_6
  simp only [← c41124, ← c41125, ← c41126] at e_654_6
  have hr := e_654_6
  linear_combination hr

theorem publicBatchWrapper86_f9334 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 654 31) = a (.wire 42 35) * a (.virt 8020) := by
  have c41127 := (publicBatchWrapper86_copies1285 a h).2.2.2.2.2.2.2.1
  have c41128 := (publicBatchWrapper86_copies1285 a h).2.2.2.2.2.2.2.2.1
  have c41129 := (publicBatchWrapper86_copies1285 a h).2.2.2.2.2.2.2.2.2.1
  have e_654_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row654 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_654_7
  simp only [← c41127, ← c41128, ← c41129] at e_654_7
  have hr := e_654_7
  linear_combination hr

theorem publicBatchWrapper86_f9335 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 654 35) = a (.wire 42 35) * a (.virt 8021) := by
  have c41130 := (publicBatchWrapper86_copies1285 a h).2.2.2.2.2.2.2.2.2.2.1
  have c41131 := (publicBatchWrapper86_copies1285 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c41132 := (publicBatchWrapper86_copies1285 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_654_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row654 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_654_8
  simp only [← c41130, ← c41131, ← c41132] at e_654_8
  have hr := e_654_8
  linear_combination hr

theorem publicBatchWrapper86_f9336 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 654 39) = a (.wire 42 35) * a (.virt 8022) := by
  have c41133 := (publicBatchWrapper86_copies1285 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41134 := (publicBatchWrapper86_copies1285 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41135 := (publicBatchWrapper86_copies1285 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_654_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row654 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_654_9
  simp only [← c41133, ← c41134, ← c41135] at e_654_9
  have hr := e_654_9
  linear_combination hr

theorem publicBatchWrapper86_f9337 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 654 43) = a (.wire 42 35) * a (.virt 8023) := by
  have c41136 := (publicBatchWrapper86_copies1285 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41137 := (publicBatchWrapper86_copies1285 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41138 := (publicBatchWrapper86_copies1285 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_654_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row654 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_654_10
  simp only [← c41136, ← c41137, ← c41138] at e_654_10
  have hr := e_654_10
  linear_combination hr

theorem publicBatchWrapper86_f9338 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 654 47) = a (.wire 42 35) * a (.virt 8024) := by
  have c41139 := (publicBatchWrapper86_copies1285 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41140 := (publicBatchWrapper86_copies1285 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41141 := (publicBatchWrapper86_copies1285 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_654_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row654 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_654_11
  simp only [← c41139, ← c41140, ← c41141] at e_654_11
  have hr := e_654_11
  linear_combination hr

theorem publicBatchWrapper86_f9339 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 654 51) = a (.wire 42 35) * a (.virt 8025) := by
  have c41142 := (publicBatchWrapper86_copies1285 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41143 := (publicBatchWrapper86_copies1285 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41144 := (publicBatchWrapper86_copies1285 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_654_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row654 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_654_12
  simp only [← c41142, ← c41143, ← c41144] at e_654_12
  have hr := e_654_12
  linear_combination hr

theorem publicBatchWrapper86_f9340 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 654 55) = a (.wire 42 35) * a (.virt 8026) := by
  have c41145 := (publicBatchWrapper86_copies1285 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41146 := (publicBatchWrapper86_copies1285 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41147 := (publicBatchWrapper86_copies1285 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_654_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row654 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_654_13
  simp only [← c41145, ← c41146, ← c41147] at e_654_13
  have hr := e_654_13
  linear_combination hr

theorem publicBatchWrapper86_f9341 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 654 59) = a (.wire 42 35) * a (.virt 8027) := by
  have c41148 := (publicBatchWrapper86_copies1285 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41149 := (publicBatchWrapper86_copies1285 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41150 := (publicBatchWrapper86_copies1285 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_654_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row654 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_654_14
  simp only [← c41148, ← c41149, ← c41150] at e_654_14
  have hr := e_654_14
  linear_combination hr

theorem publicBatchWrapper86_f9342 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 654 63) = a (.wire 42 35) * a (.virt 8028) := by
  have c41151 := (publicBatchWrapper86_copies1285 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c41152 := (publicBatchWrapper86_copies1286 a h).1
  have c41153 := (publicBatchWrapper86_copies1286 a h).2.1
  have e_654_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row654 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_654_15
  simp only [← c41151, ← c41152, ← c41153] at e_654_15
  have hr := e_654_15
  linear_combination hr

theorem publicBatchWrapper86_f9343 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 654 67) = a (.wire 42 35) * a (.virt 8029) := by
  have c41154 := (publicBatchWrapper86_copies1286 a h).2.2.1
  have c41155 := (publicBatchWrapper86_copies1286 a h).2.2.2.1
  have c41156 := (publicBatchWrapper86_copies1286 a h).2.2.2.2.1
  have e_654_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row654 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_654_16
  simp only [← c41154, ← c41155, ← c41156] at e_654_16
  have hr := e_654_16
  linear_combination hr

theorem publicBatchWrapper86_f9344 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 654 71) = a (.wire 42 35) * a (.virt 8030) := by
  have c41157 := (publicBatchWrapper86_copies1286 a h).2.2.2.2.2.1
  have c41158 := (publicBatchWrapper86_copies1286 a h).2.2.2.2.2.2.1
  have c41159 := (publicBatchWrapper86_copies1286 a h).2.2.2.2.2.2.2.1
  have e_654_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row654 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_654_17
  simp only [← c41157, ← c41158, ← c41159] at e_654_17
  have hr := e_654_17
  linear_combination hr

theorem publicBatchWrapper86_f9345 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 654 75) = a (.wire 42 35) * a (.virt 8031) := by
  have c41160 := (publicBatchWrapper86_copies1286 a h).2.2.2.2.2.2.2.2.1
  have c41161 := (publicBatchWrapper86_copies1286 a h).2.2.2.2.2.2.2.2.2.1
  have c41162 := (publicBatchWrapper86_copies1286 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_654_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row654 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_654_18
  simp only [← c41160, ← c41161, ← c41162] at e_654_18
  have hr := e_654_18
  linear_combination hr

theorem publicBatchWrapper86_f9346 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 654 79) = a (.wire 42 35) * a (.virt 8032) := by
  have c41163 := (publicBatchWrapper86_copies1286 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c41164 := (publicBatchWrapper86_copies1286 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41165 := (publicBatchWrapper86_copies1286 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_654_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row654 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_654_19
  simp only [← c41163, ← c41164, ← c41165] at e_654_19
  have hr := e_654_19
  linear_combination hr

theorem publicBatchWrapper86_f9347 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 655 3) = a (.wire 42 35) * a (.virt 8033) := by
  have c41166 := (publicBatchWrapper86_copies1286 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41167 := (publicBatchWrapper86_copies1286 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41168 := (publicBatchWrapper86_copies1286 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_655_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row655 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_655_0
  simp only [← c41166, ← c41167, ← c41168] at e_655_0
  have hr := e_655_0
  linear_combination hr

theorem publicBatchWrapper86_f9348 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 655 7) = a (.wire 42 35) * a (.virt 8034) := by
  have c41169 := (publicBatchWrapper86_copies1286 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41170 := (publicBatchWrapper86_copies1286 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41171 := (publicBatchWrapper86_copies1286 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_655_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row655 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_655_1
  simp only [← c41169, ← c41170, ← c41171] at e_655_1
  have hr := e_655_1
  linear_combination hr

theorem publicBatchWrapper86_f9349 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 655 11) = a (.wire 42 35) * a (.virt 8035) := by
  have c41172 := (publicBatchWrapper86_copies1286 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41173 := (publicBatchWrapper86_copies1286 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41174 := (publicBatchWrapper86_copies1286 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_655_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row655 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_655_2
  simp only [← c41172, ← c41173, ← c41174] at e_655_2
  have hr := e_655_2
  linear_combination hr

theorem publicBatchWrapper86_f9350 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 655 15) = a (.wire 42 35) * a (.virt 8036) := by
  have c41175 := (publicBatchWrapper86_copies1286 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41176 := (publicBatchWrapper86_copies1286 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41177 := (publicBatchWrapper86_copies1286 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_655_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row655 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_655_3
  simp only [← c41175, ← c41176, ← c41177] at e_655_3
  have hr := e_655_3
  linear_combination hr

theorem publicBatchWrapper86_f9351 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 655 19) = a (.wire 42 35) * a (.virt 8037) := by
  have c41178 := (publicBatchWrapper86_copies1286 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41179 := (publicBatchWrapper86_copies1286 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41180 := (publicBatchWrapper86_copies1286 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_655_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row655 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_655_4
  simp only [← c41178, ← c41179, ← c41180] at e_655_4
  have hr := e_655_4
  linear_combination hr

theorem publicBatchWrapper86_f9352 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 655 23) = a (.wire 42 35) * a (.virt 8038) := by
  have c41181 := (publicBatchWrapper86_copies1286 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41182 := (publicBatchWrapper86_copies1286 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41183 := (publicBatchWrapper86_copies1286 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_655_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row655 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_655_5
  simp only [← c41181, ← c41182, ← c41183] at e_655_5
  have hr := e_655_5
  linear_combination hr

theorem publicBatchWrapper86_f9353 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 655 27) = a (.wire 42 35) * a (.virt 8039) := by
  have c41184 := (publicBatchWrapper86_copies1287 a h).1
  have c41185 := (publicBatchWrapper86_copies1287 a h).2.1
  have c41186 := (publicBatchWrapper86_copies1287 a h).2.2.1
  have e_655_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row655 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_655_6
  simp only [← c41184, ← c41185, ← c41186] at e_655_6
  have hr := e_655_6
  linear_combination hr

theorem publicBatchWrapper86_f9354 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 655 31) = a (.wire 42 35) * a (.virt 8040) := by
  have c41187 := (publicBatchWrapper86_copies1287 a h).2.2.2.1
  have c41188 := (publicBatchWrapper86_copies1287 a h).2.2.2.2.1
  have c41189 := (publicBatchWrapper86_copies1287 a h).2.2.2.2.2.1
  have e_655_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row655 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_655_7
  simp only [← c41187, ← c41188, ← c41189] at e_655_7
  have hr := e_655_7
  linear_combination hr

theorem publicBatchWrapper86_f9355 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 655 35) = a (.wire 42 35) * a (.virt 8041) := by
  have c41190 := (publicBatchWrapper86_copies1287 a h).2.2.2.2.2.2.1
  have c41191 := (publicBatchWrapper86_copies1287 a h).2.2.2.2.2.2.2.1
  have c41192 := (publicBatchWrapper86_copies1287 a h).2.2.2.2.2.2.2.2.1
  have e_655_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row655 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_655_8
  simp only [← c41190, ← c41191, ← c41192] at e_655_8
  have hr := e_655_8
  linear_combination hr

theorem publicBatchWrapper86_f9356 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 655 39) = a (.wire 42 35) * a (.virt 8042) := by
  have c41193 := (publicBatchWrapper86_copies1287 a h).2.2.2.2.2.2.2.2.2.1
  have c41194 := (publicBatchWrapper86_copies1287 a h).2.2.2.2.2.2.2.2.2.2.1
  have c41195 := (publicBatchWrapper86_copies1287 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_655_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row655 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_655_9
  simp only [← c41193, ← c41194, ← c41195] at e_655_9
  have hr := e_655_9
  linear_combination hr

theorem publicBatchWrapper86_f9357 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 655 43) = a (.wire 42 35) * a (.virt 8043) := by
  have c41196 := (publicBatchWrapper86_copies1287 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41197 := (publicBatchWrapper86_copies1287 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41198 := (publicBatchWrapper86_copies1287 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_655_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row655 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_655_10
  simp only [← c41196, ← c41197, ← c41198] at e_655_10
  have hr := e_655_10
  linear_combination hr

theorem publicBatchWrapper86_f9358 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 655 47) = a (.wire 42 35) * a (.virt 8044) := by
  have c41199 := (publicBatchWrapper86_copies1287 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41200 := (publicBatchWrapper86_copies1287 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41201 := (publicBatchWrapper86_copies1287 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_655_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row655 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_655_11
  simp only [← c41199, ← c41200, ← c41201] at e_655_11
  have hr := e_655_11
  linear_combination hr

theorem publicBatchWrapper86_f9359 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 655 51) = a (.wire 42 35) * a (.virt 8045) := by
  have c41202 := (publicBatchWrapper86_copies1287 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41203 := (publicBatchWrapper86_copies1287 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41204 := (publicBatchWrapper86_copies1287 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_655_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row655 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_655_12
  simp only [← c41202, ← c41203, ← c41204] at e_655_12
  have hr := e_655_12
  linear_combination hr

theorem publicBatchWrapper86_f9360 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 655 55) = a (.wire 42 35) * a (.virt 8046) := by
  have c41205 := (publicBatchWrapper86_copies1287 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41206 := (publicBatchWrapper86_copies1287 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41207 := (publicBatchWrapper86_copies1287 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_655_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row655 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_655_13
  simp only [← c41205, ← c41206, ← c41207] at e_655_13
  have hr := e_655_13
  linear_combination hr

theorem publicBatchWrapper86_f9361 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 655 59) = a (.wire 42 35) * a (.virt 8047) := by
  have c41208 := (publicBatchWrapper86_copies1287 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41209 := (publicBatchWrapper86_copies1287 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41210 := (publicBatchWrapper86_copies1287 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_655_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row655 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_655_14
  simp only [← c41208, ← c41209, ← c41210] at e_655_14
  have hr := e_655_14
  linear_combination hr

theorem publicBatchWrapper86_f9362 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 655 63) = a (.wire 42 35) * a (.virt 8048) := by
  have c41211 := (publicBatchWrapper86_copies1287 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41212 := (publicBatchWrapper86_copies1287 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41213 := (publicBatchWrapper86_copies1287 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_655_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row655 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_655_15
  simp only [← c41211, ← c41212, ← c41213] at e_655_15
  have hr := e_655_15
  linear_combination hr

theorem publicBatchWrapper86_f9363 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 655 67) = a (.wire 42 35) * a (.virt 8049) := by
  have c41214 := (publicBatchWrapper86_copies1287 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41215 := (publicBatchWrapper86_copies1287 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c41216 := (publicBatchWrapper86_copies1288 a h).1
  have e_655_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row655 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_655_16
  simp only [← c41214, ← c41215, ← c41216] at e_655_16
  have hr := e_655_16
  linear_combination hr

theorem publicBatchWrapper86_f9364 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 655 71) = a (.wire 42 35) * a (.virt 8050) := by
  have c41217 := (publicBatchWrapper86_copies1288 a h).2.1
  have c41218 := (publicBatchWrapper86_copies1288 a h).2.2.1
  have c41219 := (publicBatchWrapper86_copies1288 a h).2.2.2.1
  have e_655_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row655 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_655_17
  simp only [← c41217, ← c41218, ← c41219] at e_655_17
  have hr := e_655_17
  linear_combination hr

theorem publicBatchWrapper86_f9365 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 655 75) = a (.wire 42 35) * a (.virt 8051) := by
  have c41220 := (publicBatchWrapper86_copies1288 a h).2.2.2.2.1
  have c41221 := (publicBatchWrapper86_copies1288 a h).2.2.2.2.2.1
  have c41222 := (publicBatchWrapper86_copies1288 a h).2.2.2.2.2.2.1
  have e_655_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row655 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_655_18
  simp only [← c41220, ← c41221, ← c41222] at e_655_18
  have hr := e_655_18
  linear_combination hr

theorem publicBatchWrapper86_f9366 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 655 79) = a (.wire 42 35) * a (.virt 8052) := by
  have c41223 := (publicBatchWrapper86_copies1288 a h).2.2.2.2.2.2.2.1
  have c41224 := (publicBatchWrapper86_copies1288 a h).2.2.2.2.2.2.2.2.1
  have c41225 := (publicBatchWrapper86_copies1288 a h).2.2.2.2.2.2.2.2.2.1
  have e_655_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row655 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_655_19
  simp only [← c41223, ← c41224, ← c41225] at e_655_19
  have hr := e_655_19
  linear_combination hr

theorem publicBatchWrapper86_f9367 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 656 3) = a (.wire 42 35) * a (.virt 8053) := by
  have c41226 := (publicBatchWrapper86_copies1288 a h).2.2.2.2.2.2.2.2.2.2.1
  have c41227 := (publicBatchWrapper86_copies1288 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c41228 := (publicBatchWrapper86_copies1288 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_656_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row656 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_656_0
  simp only [← c41226, ← c41227, ← c41228] at e_656_0
  have hr := e_656_0
  linear_combination hr

theorem publicBatchWrapper86_f9368 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 656 7) = a (.wire 42 35) * a (.virt 8054) := by
  have c41229 := (publicBatchWrapper86_copies1288 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41230 := (publicBatchWrapper86_copies1288 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41231 := (publicBatchWrapper86_copies1288 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_656_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row656 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_656_1
  simp only [← c41229, ← c41230, ← c41231] at e_656_1
  have hr := e_656_1
  linear_combination hr

theorem publicBatchWrapper86_f9369 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 656 11) = a (.wire 42 35) * a (.virt 8055) := by
  have c41232 := (publicBatchWrapper86_copies1288 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41233 := (publicBatchWrapper86_copies1288 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41234 := (publicBatchWrapper86_copies1288 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_656_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row656 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_656_2
  simp only [← c41232, ← c41233, ← c41234] at e_656_2
  have hr := e_656_2
  linear_combination hr

theorem publicBatchWrapper86_f9370 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 656 15) = a (.wire 42 35) * a (.virt 8056) := by
  have c41235 := (publicBatchWrapper86_copies1288 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41236 := (publicBatchWrapper86_copies1288 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41237 := (publicBatchWrapper86_copies1288 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_656_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row656 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_656_3
  simp only [← c41235, ← c41236, ← c41237] at e_656_3
  have hr := e_656_3
  linear_combination hr

theorem publicBatchWrapper86_f9371 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 656 19) = a (.wire 42 35) * a (.virt 8057) := by
  have c41238 := (publicBatchWrapper86_copies1288 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41239 := (publicBatchWrapper86_copies1288 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41240 := (publicBatchWrapper86_copies1288 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_656_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row656 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_656_4
  simp only [← c41238, ← c41239, ← c41240] at e_656_4
  have hr := e_656_4
  linear_combination hr

theorem publicBatchWrapper86_f9372 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 656 23) = a (.wire 42 35) * a (.virt 8058) := by
  have c41241 := (publicBatchWrapper86_copies1288 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41242 := (publicBatchWrapper86_copies1288 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41243 := (publicBatchWrapper86_copies1288 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_656_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row656 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_656_5
  simp only [← c41241, ← c41242, ← c41243] at e_656_5
  have hr := e_656_5
  linear_combination hr

theorem publicBatchWrapper86_f9373 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 656 27) = a (.wire 42 35) * a (.virt 8059) := by
  have c41244 := (publicBatchWrapper86_copies1288 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41245 := (publicBatchWrapper86_copies1288 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41246 := (publicBatchWrapper86_copies1288 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_656_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row656 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_656_6
  simp only [← c41244, ← c41245, ← c41246] at e_656_6
  have hr := e_656_6
  linear_combination hr

theorem publicBatchWrapper86_f9374 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 656 31) = a (.wire 42 35) * a (.virt 8060) := by
  have c41247 := (publicBatchWrapper86_copies1288 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c41248 := (publicBatchWrapper86_copies1289 a h).1
  have c41249 := (publicBatchWrapper86_copies1289 a h).2.1
  have e_656_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row656 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_656_7
  simp only [← c41247, ← c41248, ← c41249] at e_656_7
  have hr := e_656_7
  linear_combination hr

theorem publicBatchWrapper86_f9375 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 656 35) = a (.wire 42 35) * a (.virt 8061) := by
  have c41250 := (publicBatchWrapper86_copies1289 a h).2.2.1
  have c41251 := (publicBatchWrapper86_copies1289 a h).2.2.2.1
  have c41252 := (publicBatchWrapper86_copies1289 a h).2.2.2.2.1
  have e_656_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row656 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_656_8
  simp only [← c41250, ← c41251, ← c41252] at e_656_8
  have hr := e_656_8
  linear_combination hr

theorem publicBatchWrapper86_f9376 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 656 39) = a (.wire 42 35) * a (.virt 8062) := by
  have c41253 := (publicBatchWrapper86_copies1289 a h).2.2.2.2.2.1
  have c41254 := (publicBatchWrapper86_copies1289 a h).2.2.2.2.2.2.1
  have c41255 := (publicBatchWrapper86_copies1289 a h).2.2.2.2.2.2.2.1
  have e_656_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row656 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_656_9
  simp only [← c41253, ← c41254, ← c41255] at e_656_9
  have hr := e_656_9
  linear_combination hr

theorem publicBatchWrapper86_f9377 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 656 43) = a (.wire 42 35) * a (.virt 8063) := by
  have c41256 := (publicBatchWrapper86_copies1289 a h).2.2.2.2.2.2.2.2.1
  have c41257 := (publicBatchWrapper86_copies1289 a h).2.2.2.2.2.2.2.2.2.1
  have c41258 := (publicBatchWrapper86_copies1289 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_656_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row656 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_656_10
  simp only [← c41256, ← c41257, ← c41258] at e_656_10
  have hr := e_656_10
  linear_combination hr

theorem publicBatchWrapper86_f9378 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 656 47) = a (.wire 42 35) * a (.virt 8064) := by
  have c41259 := (publicBatchWrapper86_copies1289 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c41260 := (publicBatchWrapper86_copies1289 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41261 := (publicBatchWrapper86_copies1289 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_656_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row656 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_656_11
  simp only [← c41259, ← c41260, ← c41261] at e_656_11
  have hr := e_656_11
  linear_combination hr

theorem publicBatchWrapper86_f9379 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 656 51) = a (.wire 42 35) * a (.virt 8065) := by
  have c41262 := (publicBatchWrapper86_copies1289 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41263 := (publicBatchWrapper86_copies1289 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41264 := (publicBatchWrapper86_copies1289 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_656_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row656 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_656_12
  simp only [← c41262, ← c41263, ← c41264] at e_656_12
  have hr := e_656_12
  linear_combination hr

theorem publicBatchWrapper86_f9380 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 656 55) = a (.wire 42 35) * a (.virt 8066) := by
  have c41265 := (publicBatchWrapper86_copies1289 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41266 := (publicBatchWrapper86_copies1289 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41267 := (publicBatchWrapper86_copies1289 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_656_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row656 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_656_13
  simp only [← c41265, ← c41266, ← c41267] at e_656_13
  have hr := e_656_13
  linear_combination hr

theorem publicBatchWrapper86_f9381 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 656 59) = a (.wire 42 35) * a (.virt 8067) := by
  have c41268 := (publicBatchWrapper86_copies1289 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41269 := (publicBatchWrapper86_copies1289 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41270 := (publicBatchWrapper86_copies1289 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_656_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row656 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_656_14
  simp only [← c41268, ← c41269, ← c41270] at e_656_14
  have hr := e_656_14
  linear_combination hr

theorem publicBatchWrapper86_f9382 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 656 63) = a (.wire 42 35) * a (.virt 8068) := by
  have c41271 := (publicBatchWrapper86_copies1289 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41272 := (publicBatchWrapper86_copies1289 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41273 := (publicBatchWrapper86_copies1289 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_656_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row656 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_656_15
  simp only [← c41271, ← c41272, ← c41273] at e_656_15
  have hr := e_656_15
  linear_combination hr

theorem publicBatchWrapper86_f9383 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 656 67) = a (.wire 42 35) * a (.virt 8069) := by
  have c41274 := (publicBatchWrapper86_copies1289 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41275 := (publicBatchWrapper86_copies1289 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41276 := (publicBatchWrapper86_copies1289 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_656_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row656 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_656_16
  simp only [← c41274, ← c41275, ← c41276] at e_656_16
  have hr := e_656_16
  linear_combination hr

theorem publicBatchWrapper86_f9384 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 656 71) = a (.wire 42 35) * a (.virt 8070) := by
  have c41277 := (publicBatchWrapper86_copies1289 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41278 := (publicBatchWrapper86_copies1289 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41279 := (publicBatchWrapper86_copies1289 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_656_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row656 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_656_17
  simp only [← c41277, ← c41278, ← c41279] at e_656_17
  have hr := e_656_17
  linear_combination hr

theorem publicBatchWrapper86_f9385 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 656 75) = a (.wire 42 35) * a (.virt 8071) := by
  have c41280 := (publicBatchWrapper86_copies1290 a h).1
  have c41281 := (publicBatchWrapper86_copies1290 a h).2.1
  have c41282 := (publicBatchWrapper86_copies1290 a h).2.2.1
  have e_656_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row656 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_656_18
  simp only [← c41280, ← c41281, ← c41282] at e_656_18
  have hr := e_656_18
  linear_combination hr

theorem publicBatchWrapper86_f9386 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 656 79) = a (.wire 42 35) * a (.virt 8072) := by
  have c41283 := (publicBatchWrapper86_copies1290 a h).2.2.2.1
  have c41284 := (publicBatchWrapper86_copies1290 a h).2.2.2.2.1
  have c41285 := (publicBatchWrapper86_copies1290 a h).2.2.2.2.2.1
  have e_656_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row656 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_656_19
  simp only [← c41283, ← c41284, ← c41285] at e_656_19
  have hr := e_656_19
  linear_combination hr

theorem publicBatchWrapper86_f9387 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 657 3) = a (.wire 42 35) * a (.virt 8073) := by
  have c41286 := (publicBatchWrapper86_copies1290 a h).2.2.2.2.2.2.1
  have c41287 := (publicBatchWrapper86_copies1290 a h).2.2.2.2.2.2.2.1
  have c41288 := (publicBatchWrapper86_copies1290 a h).2.2.2.2.2.2.2.2.1
  have e_657_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row657 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_657_0
  simp only [← c41286, ← c41287, ← c41288] at e_657_0
  have hr := e_657_0
  linear_combination hr

theorem publicBatchWrapper86_f9388 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 657 7) = a (.wire 42 35) * a (.virt 8074) := by
  have c41289 := (publicBatchWrapper86_copies1290 a h).2.2.2.2.2.2.2.2.2.1
  have c41290 := (publicBatchWrapper86_copies1290 a h).2.2.2.2.2.2.2.2.2.2.1
  have c41291 := (publicBatchWrapper86_copies1290 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_657_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row657 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_657_1
  simp only [← c41289, ← c41290, ← c41291] at e_657_1
  have hr := e_657_1
  linear_combination hr

theorem publicBatchWrapper86_f9389 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 657 11) = a (.wire 42 35) * a (.virt 8075) := by
  have c41292 := (publicBatchWrapper86_copies1290 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41293 := (publicBatchWrapper86_copies1290 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41294 := (publicBatchWrapper86_copies1290 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_657_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row657 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_657_2
  simp only [← c41292, ← c41293, ← c41294] at e_657_2
  have hr := e_657_2
  linear_combination hr

theorem publicBatchWrapper86_f9390 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 657 15) = a (.wire 42 35) * a (.virt 8076) := by
  have c41295 := (publicBatchWrapper86_copies1290 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41296 := (publicBatchWrapper86_copies1290 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41297 := (publicBatchWrapper86_copies1290 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_657_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row657 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_657_3
  simp only [← c41295, ← c41296, ← c41297] at e_657_3
  have hr := e_657_3
  linear_combination hr

theorem publicBatchWrapper86_f9391 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 657 19) = a (.wire 42 35) * a (.virt 8077) := by
  have c41298 := (publicBatchWrapper86_copies1290 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41299 := (publicBatchWrapper86_copies1290 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41300 := (publicBatchWrapper86_copies1290 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_657_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row657 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_657_4
  simp only [← c41298, ← c41299, ← c41300] at e_657_4
  have hr := e_657_4
  linear_combination hr

theorem publicBatchWrapper86_f9392 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 657 23) = a (.wire 42 35) * a (.virt 8078) := by
  have c41301 := (publicBatchWrapper86_copies1290 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41302 := (publicBatchWrapper86_copies1290 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41303 := (publicBatchWrapper86_copies1290 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_657_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row657 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_657_5
  simp only [← c41301, ← c41302, ← c41303] at e_657_5
  have hr := e_657_5
  linear_combination hr

theorem publicBatchWrapper86_f9393 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 657 27) = a (.wire 42 35) * a (.virt 8079) := by
  have c41304 := (publicBatchWrapper86_copies1290 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41305 := (publicBatchWrapper86_copies1290 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41306 := (publicBatchWrapper86_copies1290 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_657_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row657 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_657_6
  simp only [← c41304, ← c41305, ← c41306] at e_657_6
  have hr := e_657_6
  linear_combination hr

theorem publicBatchWrapper86_f9394 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 657 31) = a (.wire 42 35) * a (.virt 8080) := by
  have c41307 := (publicBatchWrapper86_copies1290 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41308 := (publicBatchWrapper86_copies1290 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41309 := (publicBatchWrapper86_copies1290 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_657_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row657 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_657_7
  simp only [← c41307, ← c41308, ← c41309] at e_657_7
  have hr := e_657_7
  linear_combination hr

theorem publicBatchWrapper86_f9395 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 657 35) = a (.wire 42 35) * a (.virt 8081) := by
  have c41310 := (publicBatchWrapper86_copies1290 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41311 := (publicBatchWrapper86_copies1290 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c41312 := (publicBatchWrapper86_copies1291 a h).1
  have e_657_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row657 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_657_8
  simp only [← c41310, ← c41311, ← c41312] at e_657_8
  have hr := e_657_8
  linear_combination hr

theorem publicBatchWrapper86_f9396 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 657 39) = a (.wire 42 35) * a (.virt 8082) := by
  have c41313 := (publicBatchWrapper86_copies1291 a h).2.1
  have c41314 := (publicBatchWrapper86_copies1291 a h).2.2.1
  have c41315 := (publicBatchWrapper86_copies1291 a h).2.2.2.1
  have e_657_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row657 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_657_9
  simp only [← c41313, ← c41314, ← c41315] at e_657_9
  have hr := e_657_9
  linear_combination hr

theorem publicBatchWrapper86_f9397 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 657 43) = a (.wire 42 35) * a (.virt 8083) := by
  have c41316 := (publicBatchWrapper86_copies1291 a h).2.2.2.2.1
  have c41317 := (publicBatchWrapper86_copies1291 a h).2.2.2.2.2.1
  have c41318 := (publicBatchWrapper86_copies1291 a h).2.2.2.2.2.2.1
  have e_657_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row657 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_657_10
  simp only [← c41316, ← c41317, ← c41318] at e_657_10
  have hr := e_657_10
  linear_combination hr

theorem publicBatchWrapper86_f9398 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 657 47) = a (.wire 42 35) * a (.virt 8084) := by
  have c41319 := (publicBatchWrapper86_copies1291 a h).2.2.2.2.2.2.2.1
  have c41320 := (publicBatchWrapper86_copies1291 a h).2.2.2.2.2.2.2.2.1
  have c41321 := (publicBatchWrapper86_copies1291 a h).2.2.2.2.2.2.2.2.2.1
  have e_657_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row657 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_657_11
  simp only [← c41319, ← c41320, ← c41321] at e_657_11
  have hr := e_657_11
  linear_combination hr

theorem publicBatchWrapper86_f9399 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 657 51) = a (.wire 42 35) * a (.virt 8085) := by
  have c41322 := (publicBatchWrapper86_copies1291 a h).2.2.2.2.2.2.2.2.2.2.1
  have c41323 := (publicBatchWrapper86_copies1291 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c41324 := (publicBatchWrapper86_copies1291 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_657_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row657 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_657_12
  simp only [← c41322, ← c41323, ← c41324] at e_657_12
  have hr := e_657_12
  linear_combination hr

theorem publicBatchWrapper86_f9400 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 657 55) = a (.wire 42 35) * a (.virt 8086) := by
  have c41325 := (publicBatchWrapper86_copies1291 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41326 := (publicBatchWrapper86_copies1291 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41327 := (publicBatchWrapper86_copies1291 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_657_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row657 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_657_13
  simp only [← c41325, ← c41326, ← c41327] at e_657_13
  have hr := e_657_13
  linear_combination hr

theorem publicBatchWrapper86_f9401 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 657 59) = a (.wire 42 35) * a (.virt 8087) := by
  have c41328 := (publicBatchWrapper86_copies1291 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41329 := (publicBatchWrapper86_copies1291 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41330 := (publicBatchWrapper86_copies1291 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_657_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row657 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_657_14
  simp only [← c41328, ← c41329, ← c41330] at e_657_14
  have hr := e_657_14
  linear_combination hr

theorem publicBatchWrapper86_f9402 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 657 63) = a (.wire 42 35) * a (.virt 8088) := by
  have c41331 := (publicBatchWrapper86_copies1291 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41332 := (publicBatchWrapper86_copies1291 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41333 := (publicBatchWrapper86_copies1291 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_657_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row657 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_657_15
  simp only [← c41331, ← c41332, ← c41333] at e_657_15
  have hr := e_657_15
  linear_combination hr

theorem publicBatchWrapper86_f9403 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 657 67) = a (.wire 42 35) * a (.virt 8089) := by
  have c41334 := (publicBatchWrapper86_copies1291 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41335 := (publicBatchWrapper86_copies1291 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41336 := (publicBatchWrapper86_copies1291 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_657_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row657 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_657_16
  simp only [← c41334, ← c41335, ← c41336] at e_657_16
  have hr := e_657_16
  linear_combination hr

theorem publicBatchWrapper86_f9404 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 657 71) = a (.wire 42 35) * a (.virt 8090) := by
  have c41337 := (publicBatchWrapper86_copies1291 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41338 := (publicBatchWrapper86_copies1291 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41339 := (publicBatchWrapper86_copies1291 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_657_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row657 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_657_17
  simp only [← c41337, ← c41338, ← c41339] at e_657_17
  have hr := e_657_17
  linear_combination hr

theorem publicBatchWrapper86_f9405 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 657 75) = a (.wire 42 35) * a (.virt 8091) := by
  have c41340 := (publicBatchWrapper86_copies1291 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41341 := (publicBatchWrapper86_copies1291 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41342 := (publicBatchWrapper86_copies1291 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_657_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row657 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_657_18
  simp only [← c41340, ← c41341, ← c41342] at e_657_18
  have hr := e_657_18
  linear_combination hr

theorem publicBatchWrapper86_f9406 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 657 79) = a (.wire 42 35) * a (.virt 8092) := by
  have c41343 := (publicBatchWrapper86_copies1291 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c41344 := (publicBatchWrapper86_copies1292 a h).1
  have c41345 := (publicBatchWrapper86_copies1292 a h).2.1
  have e_657_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row657 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_657_19
  simp only [← c41343, ← c41344, ← c41345] at e_657_19
  have hr := e_657_19
  linear_combination hr

theorem publicBatchWrapper86_f9407 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 658 3) = a (.wire 42 35) * a (.virt 8093) := by
  have c41346 := (publicBatchWrapper86_copies1292 a h).2.2.1
  have c41347 := (publicBatchWrapper86_copies1292 a h).2.2.2.1
  have c41348 := (publicBatchWrapper86_copies1292 a h).2.2.2.2.1
  have e_658_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row658 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_658_0
  simp only [← c41346, ← c41347, ← c41348] at e_658_0
  have hr := e_658_0
  linear_combination hr

theorem publicBatchWrapper86_f9408 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 658 7) = a (.wire 42 35) * a (.virt 8094) := by
  have c41349 := (publicBatchWrapper86_copies1292 a h).2.2.2.2.2.1
  have c41350 := (publicBatchWrapper86_copies1292 a h).2.2.2.2.2.2.1
  have c41351 := (publicBatchWrapper86_copies1292 a h).2.2.2.2.2.2.2.1
  have e_658_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row658 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_658_1
  simp only [← c41349, ← c41350, ← c41351] at e_658_1
  have hr := e_658_1
  linear_combination hr

theorem publicBatchWrapper86_f9409 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 658 11) = a (.wire 42 35) * a (.virt 8095) := by
  have c41352 := (publicBatchWrapper86_copies1292 a h).2.2.2.2.2.2.2.2.1
  have c41353 := (publicBatchWrapper86_copies1292 a h).2.2.2.2.2.2.2.2.2.1
  have c41354 := (publicBatchWrapper86_copies1292 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_658_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row658 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_658_2
  simp only [← c41352, ← c41353, ← c41354] at e_658_2
  have hr := e_658_2
  linear_combination hr

theorem publicBatchWrapper86_f9410 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 658 15) = a (.wire 42 35) * a (.virt 8096) := by
  have c41355 := (publicBatchWrapper86_copies1292 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c41356 := (publicBatchWrapper86_copies1292 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41357 := (publicBatchWrapper86_copies1292 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_658_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row658 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_658_3
  simp only [← c41355, ← c41356, ← c41357] at e_658_3
  have hr := e_658_3
  linear_combination hr

theorem publicBatchWrapper86_f9411 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 658 19) = a (.wire 42 35) * a (.virt 8097) := by
  have c41358 := (publicBatchWrapper86_copies1292 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41359 := (publicBatchWrapper86_copies1292 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41360 := (publicBatchWrapper86_copies1292 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_658_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row658 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_658_4
  simp only [← c41358, ← c41359, ← c41360] at e_658_4
  have hr := e_658_4
  linear_combination hr

theorem publicBatchWrapper86_f9412 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 658 23) = a (.wire 42 35) * a (.virt 8098) := by
  have c41361 := (publicBatchWrapper86_copies1292 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41362 := (publicBatchWrapper86_copies1292 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41363 := (publicBatchWrapper86_copies1292 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_658_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row658 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_658_5
  simp only [← c41361, ← c41362, ← c41363] at e_658_5
  have hr := e_658_5
  linear_combination hr

theorem publicBatchWrapper86_f9413 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 658 27) = a (.wire 42 35) * a (.virt 8099) := by
  have c41364 := (publicBatchWrapper86_copies1292 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41365 := (publicBatchWrapper86_copies1292 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41366 := (publicBatchWrapper86_copies1292 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_658_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row658 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_658_6
  simp only [← c41364, ← c41365, ← c41366] at e_658_6
  have hr := e_658_6
  linear_combination hr

theorem publicBatchWrapper86_f9414 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 658 31) = a (.wire 42 35) * a (.virt 8100) := by
  have c41367 := (publicBatchWrapper86_copies1292 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41368 := (publicBatchWrapper86_copies1292 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41369 := (publicBatchWrapper86_copies1292 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_658_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row658 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_658_7
  simp only [← c41367, ← c41368, ← c41369] at e_658_7
  have hr := e_658_7
  linear_combination hr

theorem publicBatchWrapper86_f9415 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 658 35) = a (.wire 42 35) * a (.virt 8101) := by
  have c41370 := (publicBatchWrapper86_copies1292 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41371 := (publicBatchWrapper86_copies1292 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41372 := (publicBatchWrapper86_copies1292 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_658_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row658 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_658_8
  simp only [← c41370, ← c41371, ← c41372] at e_658_8
  have hr := e_658_8
  linear_combination hr

theorem publicBatchWrapper86_f9416 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 658 39) = a (.wire 42 35) * a (.virt 8102) := by
  have c41373 := (publicBatchWrapper86_copies1292 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41374 := (publicBatchWrapper86_copies1292 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41375 := (publicBatchWrapper86_copies1292 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_658_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row658 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_658_9
  simp only [← c41373, ← c41374, ← c41375] at e_658_9
  have hr := e_658_9
  linear_combination hr

theorem publicBatchWrapper86_f9417 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 658 43) = a (.wire 42 35) * a (.virt 8103) := by
  have c41376 := (publicBatchWrapper86_copies1293 a h).1
  have c41377 := (publicBatchWrapper86_copies1293 a h).2.1
  have c41378 := (publicBatchWrapper86_copies1293 a h).2.2.1
  have e_658_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row658 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_658_10
  simp only [← c41376, ← c41377, ← c41378] at e_658_10
  have hr := e_658_10
  linear_combination hr

theorem publicBatchWrapper86_f9418 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 658 47) = a (.wire 42 35) * a (.virt 8104) := by
  have c41379 := (publicBatchWrapper86_copies1293 a h).2.2.2.1
  have c41380 := (publicBatchWrapper86_copies1293 a h).2.2.2.2.1
  have c41381 := (publicBatchWrapper86_copies1293 a h).2.2.2.2.2.1
  have e_658_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row658 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_658_11
  simp only [← c41379, ← c41380, ← c41381] at e_658_11
  have hr := e_658_11
  linear_combination hr

theorem publicBatchWrapper86_f9419 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 658 51) = a (.wire 42 35) * a (.virt 8105) := by
  have c41382 := (publicBatchWrapper86_copies1293 a h).2.2.2.2.2.2.1
  have c41383 := (publicBatchWrapper86_copies1293 a h).2.2.2.2.2.2.2.1
  have c41384 := (publicBatchWrapper86_copies1293 a h).2.2.2.2.2.2.2.2.1
  have e_658_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row658 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_658_12
  simp only [← c41382, ← c41383, ← c41384] at e_658_12
  have hr := e_658_12
  linear_combination hr

theorem publicBatchWrapper86_f9420 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 658 55) = a (.wire 42 35) * a (.virt 8106) := by
  have c41385 := (publicBatchWrapper86_copies1293 a h).2.2.2.2.2.2.2.2.2.1
  have c41386 := (publicBatchWrapper86_copies1293 a h).2.2.2.2.2.2.2.2.2.2.1
  have c41387 := (publicBatchWrapper86_copies1293 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_658_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row658 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_658_13
  simp only [← c41385, ← c41386, ← c41387] at e_658_13
  have hr := e_658_13
  linear_combination hr

theorem publicBatchWrapper86_f9421 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 658 59) = a (.wire 42 35) * a (.virt 8107) := by
  have c41388 := (publicBatchWrapper86_copies1293 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41389 := (publicBatchWrapper86_copies1293 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41390 := (publicBatchWrapper86_copies1293 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_658_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row658 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_658_14
  simp only [← c41388, ← c41389, ← c41390] at e_658_14
  have hr := e_658_14
  linear_combination hr

theorem publicBatchWrapper86_f9422 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 658 63) = a (.wire 42 35) * a (.virt 8108) := by
  have c41391 := (publicBatchWrapper86_copies1293 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41392 := (publicBatchWrapper86_copies1293 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41393 := (publicBatchWrapper86_copies1293 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_658_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row658 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_658_15
  simp only [← c41391, ← c41392, ← c41393] at e_658_15
  have hr := e_658_15
  linear_combination hr

theorem publicBatchWrapper86_f9423 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 658 67) = a (.wire 42 35) * a (.virt 8109) := by
  have c41394 := (publicBatchWrapper86_copies1293 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41395 := (publicBatchWrapper86_copies1293 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41396 := (publicBatchWrapper86_copies1293 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_658_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row658 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_658_16
  simp only [← c41394, ← c41395, ← c41396] at e_658_16
  have hr := e_658_16
  linear_combination hr

theorem publicBatchWrapper86_f9424 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 658 71) = a (.wire 42 35) * a (.virt 8110) := by
  have c41397 := (publicBatchWrapper86_copies1293 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41398 := (publicBatchWrapper86_copies1293 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41399 := (publicBatchWrapper86_copies1293 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_658_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row658 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_658_17
  simp only [← c41397, ← c41398, ← c41399] at e_658_17
  have hr := e_658_17
  linear_combination hr

theorem publicBatchWrapper86_f9425 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 658 75) = a (.wire 42 35) * a (.virt 8111) := by
  have c41400 := (publicBatchWrapper86_copies1293 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41401 := (publicBatchWrapper86_copies1293 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41402 := (publicBatchWrapper86_copies1293 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_658_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row658 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_658_18
  simp only [← c41400, ← c41401, ← c41402] at e_658_18
  have hr := e_658_18
  linear_combination hr

theorem publicBatchWrapper86_f9426 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 658 79) = a (.wire 42 35) * a (.virt 8112) := by
  have c41403 := (publicBatchWrapper86_copies1293 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41404 := (publicBatchWrapper86_copies1293 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41405 := (publicBatchWrapper86_copies1293 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_658_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row658 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_658_19
  simp only [← c41403, ← c41404, ← c41405] at e_658_19
  have hr := e_658_19
  linear_combination hr

theorem publicBatchWrapper86_f9427 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 659 3) = a (.wire 42 35) * a (.virt 8113) := by
  have c41406 := (publicBatchWrapper86_copies1293 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41407 := (publicBatchWrapper86_copies1293 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c41408 := (publicBatchWrapper86_copies1294 a h).1
  have e_659_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row659 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_659_0
  simp only [← c41406, ← c41407, ← c41408] at e_659_0
  have hr := e_659_0
  linear_combination hr

theorem publicBatchWrapper86_f9428 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 659 7) = a (.wire 42 35) * a (.virt 8114) := by
  have c41409 := (publicBatchWrapper86_copies1294 a h).2.1
  have c41410 := (publicBatchWrapper86_copies1294 a h).2.2.1
  have c41411 := (publicBatchWrapper86_copies1294 a h).2.2.2.1
  have e_659_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row659 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_659_1
  simp only [← c41409, ← c41410, ← c41411] at e_659_1
  have hr := e_659_1
  linear_combination hr

theorem publicBatchWrapper86_f9429 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 659 11) = a (.wire 42 35) * a (.virt 8115) := by
  have c41412 := (publicBatchWrapper86_copies1294 a h).2.2.2.2.1
  have c41413 := (publicBatchWrapper86_copies1294 a h).2.2.2.2.2.1
  have c41414 := (publicBatchWrapper86_copies1294 a h).2.2.2.2.2.2.1
  have e_659_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row659 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_659_2
  simp only [← c41412, ← c41413, ← c41414] at e_659_2
  have hr := e_659_2
  linear_combination hr

theorem publicBatchWrapper86_f9430 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 659 15) = a (.wire 42 35) * a (.virt 8116) := by
  have c41415 := (publicBatchWrapper86_copies1294 a h).2.2.2.2.2.2.2.1
  have c41416 := (publicBatchWrapper86_copies1294 a h).2.2.2.2.2.2.2.2.1
  have c41417 := (publicBatchWrapper86_copies1294 a h).2.2.2.2.2.2.2.2.2.1
  have e_659_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row659 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_659_3
  simp only [← c41415, ← c41416, ← c41417] at e_659_3
  have hr := e_659_3
  linear_combination hr

theorem publicBatchWrapper86_f9431 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 659 19) = a (.wire 42 35) * a (.virt 8117) := by
  have c41418 := (publicBatchWrapper86_copies1294 a h).2.2.2.2.2.2.2.2.2.2.1
  have c41419 := (publicBatchWrapper86_copies1294 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c41420 := (publicBatchWrapper86_copies1294 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_659_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row659 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_659_4
  simp only [← c41418, ← c41419, ← c41420] at e_659_4
  have hr := e_659_4
  linear_combination hr

theorem publicBatchWrapper86_f9432 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 659 23) = a (.wire 42 35) * a (.virt 8118) := by
  have c41421 := (publicBatchWrapper86_copies1294 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41422 := (publicBatchWrapper86_copies1294 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41423 := (publicBatchWrapper86_copies1294 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_659_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row659 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_659_5
  simp only [← c41421, ← c41422, ← c41423] at e_659_5
  have hr := e_659_5
  linear_combination hr

theorem publicBatchWrapper86_f9433 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 659 27) = a (.wire 42 35) * a (.virt 8119) := by
  have c41424 := (publicBatchWrapper86_copies1294 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41425 := (publicBatchWrapper86_copies1294 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41426 := (publicBatchWrapper86_copies1294 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_659_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row659 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_659_6
  simp only [← c41424, ← c41425, ← c41426] at e_659_6
  have hr := e_659_6
  linear_combination hr

theorem publicBatchWrapper86_f9434 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 659 31) = a (.wire 42 35) * a (.virt 8120) := by
  have c41427 := (publicBatchWrapper86_copies1294 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41428 := (publicBatchWrapper86_copies1294 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41429 := (publicBatchWrapper86_copies1294 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_659_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row659 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_659_7
  simp only [← c41427, ← c41428, ← c41429] at e_659_7
  have hr := e_659_7
  linear_combination hr

theorem publicBatchWrapper86_f9435 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 659 35) = a (.wire 42 35) * a (.virt 8121) := by
  have c41430 := (publicBatchWrapper86_copies1294 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41431 := (publicBatchWrapper86_copies1294 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41432 := (publicBatchWrapper86_copies1294 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_659_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row659 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_659_8
  simp only [← c41430, ← c41431, ← c41432] at e_659_8
  have hr := e_659_8
  linear_combination hr

theorem publicBatchWrapper86_f9436 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 659 39) = a (.wire 42 35) * a (.virt 8122) := by
  have c41433 := (publicBatchWrapper86_copies1294 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41434 := (publicBatchWrapper86_copies1294 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41435 := (publicBatchWrapper86_copies1294 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_659_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row659 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_659_9
  simp only [← c41433, ← c41434, ← c41435] at e_659_9
  have hr := e_659_9
  linear_combination hr

theorem publicBatchWrapper86_f9437 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 659 43) = a (.wire 42 35) * a (.virt 8123) := by
  have c41436 := (publicBatchWrapper86_copies1294 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41437 := (publicBatchWrapper86_copies1294 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41438 := (publicBatchWrapper86_copies1294 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_659_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row659 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_659_10
  simp only [← c41436, ← c41437, ← c41438] at e_659_10
  have hr := e_659_10
  linear_combination hr

theorem publicBatchWrapper86_f9438 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 659 47) = a (.wire 42 35) * a (.virt 8124) := by
  have c41439 := (publicBatchWrapper86_copies1294 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c41440 := (publicBatchWrapper86_copies1295 a h).1
  have c41441 := (publicBatchWrapper86_copies1295 a h).2.1
  have e_659_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row659 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_659_11
  simp only [← c41439, ← c41440, ← c41441] at e_659_11
  have hr := e_659_11
  linear_combination hr

theorem publicBatchWrapper86_f9439 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 659 51) = a (.wire 42 35) * a (.virt 8125) := by
  have c41442 := (publicBatchWrapper86_copies1295 a h).2.2.1
  have c41443 := (publicBatchWrapper86_copies1295 a h).2.2.2.1
  have c41444 := (publicBatchWrapper86_copies1295 a h).2.2.2.2.1
  have e_659_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row659 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_659_12
  simp only [← c41442, ← c41443, ← c41444] at e_659_12
  have hr := e_659_12
  linear_combination hr

theorem publicBatchWrapper86_f9440 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 659 55) = a (.wire 42 35) * a (.virt 8126) := by
  have c41445 := (publicBatchWrapper86_copies1295 a h).2.2.2.2.2.1
  have c41446 := (publicBatchWrapper86_copies1295 a h).2.2.2.2.2.2.1
  have c41447 := (publicBatchWrapper86_copies1295 a h).2.2.2.2.2.2.2.1
  have e_659_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row659 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_659_13
  simp only [← c41445, ← c41446, ← c41447] at e_659_13
  have hr := e_659_13
  linear_combination hr

theorem publicBatchWrapper86_f9441 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 659 59) = a (.wire 42 35) * a (.virt 8127) := by
  have c41448 := (publicBatchWrapper86_copies1295 a h).2.2.2.2.2.2.2.2.1
  have c41449 := (publicBatchWrapper86_copies1295 a h).2.2.2.2.2.2.2.2.2.1
  have c41450 := (publicBatchWrapper86_copies1295 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_659_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row659 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_659_14
  simp only [← c41448, ← c41449, ← c41450] at e_659_14
  have hr := e_659_14
  linear_combination hr

theorem publicBatchWrapper86_f9442 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 659 63) = a (.wire 42 35) * a (.virt 8128) := by
  have c41451 := (publicBatchWrapper86_copies1295 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c41452 := (publicBatchWrapper86_copies1295 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41453 := (publicBatchWrapper86_copies1295 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_659_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row659 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_659_15
  simp only [← c41451, ← c41452, ← c41453] at e_659_15
  have hr := e_659_15
  linear_combination hr

theorem publicBatchWrapper86_f9443 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 659 67) = a (.wire 42 35) * a (.virt 8129) := by
  have c41454 := (publicBatchWrapper86_copies1295 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41455 := (publicBatchWrapper86_copies1295 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41456 := (publicBatchWrapper86_copies1295 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_659_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row659 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_659_16
  simp only [← c41454, ← c41455, ← c41456] at e_659_16
  have hr := e_659_16
  linear_combination hr

theorem publicBatchWrapper86_f9444 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 659 71) = a (.wire 42 35) * a (.virt 8130) := by
  have c41457 := (publicBatchWrapper86_copies1295 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41458 := (publicBatchWrapper86_copies1295 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41459 := (publicBatchWrapper86_copies1295 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_659_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row659 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_659_17
  simp only [← c41457, ← c41458, ← c41459] at e_659_17
  have hr := e_659_17
  linear_combination hr

theorem publicBatchWrapper86_f9445 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 659 75) = a (.wire 42 35) * a (.virt 8131) := by
  have c41460 := (publicBatchWrapper86_copies1295 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41461 := (publicBatchWrapper86_copies1295 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41462 := (publicBatchWrapper86_copies1295 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_659_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row659 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_659_18
  simp only [← c41460, ← c41461, ← c41462] at e_659_18
  have hr := e_659_18
  linear_combination hr

theorem publicBatchWrapper86_f9446 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 659 79) = a (.wire 42 35) * a (.virt 8132) := by
  have c41463 := (publicBatchWrapper86_copies1295 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41464 := (publicBatchWrapper86_copies1295 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41465 := (publicBatchWrapper86_copies1295 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_659_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row659 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_659_19
  simp only [← c41463, ← c41464, ← c41465] at e_659_19
  have hr := e_659_19
  linear_combination hr

theorem publicBatchWrapper86_f9447 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 660 3) = a (.wire 42 35) * a (.virt 8133) := by
  have c41466 := (publicBatchWrapper86_copies1295 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41467 := (publicBatchWrapper86_copies1295 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41468 := (publicBatchWrapper86_copies1295 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_660_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row660 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_660_0
  simp only [← c41466, ← c41467, ← c41468] at e_660_0
  have hr := e_660_0
  linear_combination hr

theorem publicBatchWrapper86_f9448 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 660 7) = a (.wire 42 35) * a (.virt 8134) := by
  have c41469 := (publicBatchWrapper86_copies1295 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41470 := (publicBatchWrapper86_copies1295 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41471 := (publicBatchWrapper86_copies1295 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_660_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row660 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_660_1
  simp only [← c41469, ← c41470, ← c41471] at e_660_1
  have hr := e_660_1
  linear_combination hr

theorem publicBatchWrapper86_f9449 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 660 11) = a (.wire 42 35) * a (.virt 8135) := by
  have c41472 := (publicBatchWrapper86_copies1296 a h).1
  have c41473 := (publicBatchWrapper86_copies1296 a h).2.1
  have c41474 := (publicBatchWrapper86_copies1296 a h).2.2.1
  have e_660_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row660 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_660_2
  simp only [← c41472, ← c41473, ← c41474] at e_660_2
  have hr := e_660_2
  linear_combination hr

theorem publicBatchWrapper86_f9450 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 660 15) = a (.wire 42 35) * a (.virt 8136) := by
  have c41475 := (publicBatchWrapper86_copies1296 a h).2.2.2.1
  have c41476 := (publicBatchWrapper86_copies1296 a h).2.2.2.2.1
  have c41477 := (publicBatchWrapper86_copies1296 a h).2.2.2.2.2.1
  have e_660_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row660 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_660_3
  simp only [← c41475, ← c41476, ← c41477] at e_660_3
  have hr := e_660_3
  linear_combination hr

theorem publicBatchWrapper86_f9451 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 660 19) = a (.wire 42 35) * a (.virt 8137) := by
  have c41478 := (publicBatchWrapper86_copies1296 a h).2.2.2.2.2.2.1
  have c41479 := (publicBatchWrapper86_copies1296 a h).2.2.2.2.2.2.2.1
  have c41480 := (publicBatchWrapper86_copies1296 a h).2.2.2.2.2.2.2.2.1
  have e_660_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row660 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_660_4
  simp only [← c41478, ← c41479, ← c41480] at e_660_4
  have hr := e_660_4
  linear_combination hr

theorem publicBatchWrapper86_f9452 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 660 23) = a (.wire 42 35) * a (.virt 8138) := by
  have c41481 := (publicBatchWrapper86_copies1296 a h).2.2.2.2.2.2.2.2.2.1
  have c41482 := (publicBatchWrapper86_copies1296 a h).2.2.2.2.2.2.2.2.2.2.1
  have c41483 := (publicBatchWrapper86_copies1296 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_660_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row660 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_660_5
  simp only [← c41481, ← c41482, ← c41483] at e_660_5
  have hr := e_660_5
  linear_combination hr

theorem publicBatchWrapper86_f9453 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 660 27) = a (.wire 42 35) * a (.virt 8139) := by
  have c41484 := (publicBatchWrapper86_copies1296 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41485 := (publicBatchWrapper86_copies1296 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41486 := (publicBatchWrapper86_copies1296 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_660_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row660 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_660_6
  simp only [← c41484, ← c41485, ← c41486] at e_660_6
  have hr := e_660_6
  linear_combination hr

theorem publicBatchWrapper86_f9454 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 660 31) = a (.wire 42 35) * a (.virt 8140) := by
  have c41487 := (publicBatchWrapper86_copies1296 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41488 := (publicBatchWrapper86_copies1296 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41489 := (publicBatchWrapper86_copies1296 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_660_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row660 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_660_7
  simp only [← c41487, ← c41488, ← c41489] at e_660_7
  have hr := e_660_7
  linear_combination hr

theorem publicBatchWrapper86_f9455 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 660 35) = a (.wire 42 35) * a (.virt 8141) := by
  have c41490 := (publicBatchWrapper86_copies1296 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41491 := (publicBatchWrapper86_copies1296 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41492 := (publicBatchWrapper86_copies1296 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_660_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row660 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_660_8
  simp only [← c41490, ← c41491, ← c41492] at e_660_8
  have hr := e_660_8
  linear_combination hr

theorem publicBatchWrapper86_f9456 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 660 39) = a (.wire 42 35) * a (.virt 8142) := by
  have c41493 := (publicBatchWrapper86_copies1296 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41494 := (publicBatchWrapper86_copies1296 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41495 := (publicBatchWrapper86_copies1296 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_660_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row660 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_660_9
  simp only [← c41493, ← c41494, ← c41495] at e_660_9
  have hr := e_660_9
  linear_combination hr

theorem publicBatchWrapper86_f9457 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 660 43) = a (.wire 42 35) * a (.virt 8143) := by
  have c41496 := (publicBatchWrapper86_copies1296 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41497 := (publicBatchWrapper86_copies1296 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41498 := (publicBatchWrapper86_copies1296 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_660_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row660 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_660_10
  simp only [← c41496, ← c41497, ← c41498] at e_660_10
  have hr := e_660_10
  linear_combination hr

theorem publicBatchWrapper86_f9458 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 660 47) = a (.wire 42 35) * a (.virt 8144) := by
  have c41499 := (publicBatchWrapper86_copies1296 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41500 := (publicBatchWrapper86_copies1296 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41501 := (publicBatchWrapper86_copies1296 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_660_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row660 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_660_11
  simp only [← c41499, ← c41500, ← c41501] at e_660_11
  have hr := e_660_11
  linear_combination hr

theorem publicBatchWrapper86_f9459 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 660 51) = a (.wire 42 35) * a (.virt 8145) := by
  have c41502 := (publicBatchWrapper86_copies1296 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41503 := (publicBatchWrapper86_copies1296 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c41504 := (publicBatchWrapper86_copies1297 a h).1
  have e_660_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row660 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_660_12
  simp only [← c41502, ← c41503, ← c41504] at e_660_12
  have hr := e_660_12
  linear_combination hr

theorem publicBatchWrapper86_f9460 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 660 55) = a (.wire 42 35) * a (.virt 8146) := by
  have c41505 := (publicBatchWrapper86_copies1297 a h).2.1
  have c41506 := (publicBatchWrapper86_copies1297 a h).2.2.1
  have c41507 := (publicBatchWrapper86_copies1297 a h).2.2.2.1
  have e_660_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row660 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_660_13
  simp only [← c41505, ← c41506, ← c41507] at e_660_13
  have hr := e_660_13
  linear_combination hr

theorem publicBatchWrapper86_f9461 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 660 59) = a (.wire 42 35) * a (.virt 8147) := by
  have c41508 := (publicBatchWrapper86_copies1297 a h).2.2.2.2.1
  have c41509 := (publicBatchWrapper86_copies1297 a h).2.2.2.2.2.1
  have c41510 := (publicBatchWrapper86_copies1297 a h).2.2.2.2.2.2.1
  have e_660_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row660 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_660_14
  simp only [← c41508, ← c41509, ← c41510] at e_660_14
  have hr := e_660_14
  linear_combination hr

theorem publicBatchWrapper86_f9462 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 660 63) = a (.wire 42 35) * a (.virt 8148) := by
  have c41511 := (publicBatchWrapper86_copies1297 a h).2.2.2.2.2.2.2.1
  have c41512 := (publicBatchWrapper86_copies1297 a h).2.2.2.2.2.2.2.2.1
  have c41513 := (publicBatchWrapper86_copies1297 a h).2.2.2.2.2.2.2.2.2.1
  have e_660_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row660 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_660_15
  simp only [← c41511, ← c41512, ← c41513] at e_660_15
  have hr := e_660_15
  linear_combination hr

theorem publicBatchWrapper86_f9463 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 660 67) = a (.wire 42 35) * a (.virt 8149) := by
  have c41514 := (publicBatchWrapper86_copies1297 a h).2.2.2.2.2.2.2.2.2.2.1
  have c41515 := (publicBatchWrapper86_copies1297 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c41516 := (publicBatchWrapper86_copies1297 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_660_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row660 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_660_16
  simp only [← c41514, ← c41515, ← c41516] at e_660_16
  have hr := e_660_16
  linear_combination hr

theorem publicBatchWrapper86_f9464 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 660 71) = a (.wire 42 35) * a (.virt 8150) := by
  have c41517 := (publicBatchWrapper86_copies1297 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41518 := (publicBatchWrapper86_copies1297 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41519 := (publicBatchWrapper86_copies1297 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_660_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row660 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_660_17
  simp only [← c41517, ← c41518, ← c41519] at e_660_17
  have hr := e_660_17
  linear_combination hr

theorem publicBatchWrapper86_f9465 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 660 75) = a (.wire 42 35) * a (.virt 8151) := by
  have c41520 := (publicBatchWrapper86_copies1297 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41521 := (publicBatchWrapper86_copies1297 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41522 := (publicBatchWrapper86_copies1297 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_660_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row660 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_660_18
  simp only [← c41520, ← c41521, ← c41522] at e_660_18
  have hr := e_660_18
  linear_combination hr

theorem publicBatchWrapper86_f9466 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 660 79) = a (.wire 42 35) * a (.virt 8152) := by
  have c41523 := (publicBatchWrapper86_copies1297 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41524 := (publicBatchWrapper86_copies1297 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41525 := (publicBatchWrapper86_copies1297 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_660_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row660 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_660_19
  simp only [← c41523, ← c41524, ← c41525] at e_660_19
  have hr := e_660_19
  linear_combination hr

theorem publicBatchWrapper86_f9467 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 661 3) = a (.wire 42 35) * a (.virt 8153) := by
  have c41526 := (publicBatchWrapper86_copies1297 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41527 := (publicBatchWrapper86_copies1297 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41528 := (publicBatchWrapper86_copies1297 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_661_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row661 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_661_0
  simp only [← c41526, ← c41527, ← c41528] at e_661_0
  have hr := e_661_0
  linear_combination hr

theorem publicBatchWrapper86_f9468 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 661 7) = a (.wire 42 35) * a (.virt 8154) := by
  have c41529 := (publicBatchWrapper86_copies1297 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41530 := (publicBatchWrapper86_copies1297 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41531 := (publicBatchWrapper86_copies1297 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_661_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row661 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_661_1
  simp only [← c41529, ← c41530, ← c41531] at e_661_1
  have hr := e_661_1
  linear_combination hr

theorem publicBatchWrapper86_f9469 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 661 11) = a (.wire 42 35) * a (.virt 8155) := by
  have c41532 := (publicBatchWrapper86_copies1297 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41533 := (publicBatchWrapper86_copies1297 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41534 := (publicBatchWrapper86_copies1297 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_661_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row661 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_661_2
  simp only [← c41532, ← c41533, ← c41534] at e_661_2
  have hr := e_661_2
  linear_combination hr

theorem publicBatchWrapper86_f9470 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 661 15) = a (.wire 42 35) * a (.virt 8156) := by
  have c41535 := (publicBatchWrapper86_copies1297 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c41536 := (publicBatchWrapper86_copies1298 a h).1
  have c41537 := (publicBatchWrapper86_copies1298 a h).2.1
  have e_661_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row661 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_661_3
  simp only [← c41535, ← c41536, ← c41537] at e_661_3
  have hr := e_661_3
  linear_combination hr

theorem publicBatchWrapper86_f9471 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 661 19) = a (.wire 42 35) * a (.virt 8157) := by
  have c41538 := (publicBatchWrapper86_copies1298 a h).2.2.1
  have c41539 := (publicBatchWrapper86_copies1298 a h).2.2.2.1
  have c41540 := (publicBatchWrapper86_copies1298 a h).2.2.2.2.1
  have e_661_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row661 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_661_4
  simp only [← c41538, ← c41539, ← c41540] at e_661_4
  have hr := e_661_4
  linear_combination hr

theorem publicBatchWrapper86_f9472 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 661 23) = a (.wire 42 35) * a (.virt 8158) := by
  have c41541 := (publicBatchWrapper86_copies1298 a h).2.2.2.2.2.1
  have c41542 := (publicBatchWrapper86_copies1298 a h).2.2.2.2.2.2.1
  have c41543 := (publicBatchWrapper86_copies1298 a h).2.2.2.2.2.2.2.1
  have e_661_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row661 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_661_5
  simp only [← c41541, ← c41542, ← c41543] at e_661_5
  have hr := e_661_5
  linear_combination hr

theorem publicBatchWrapper86_f9473 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 661 27) = a (.wire 42 35) * a (.virt 8159) := by
  have c41544 := (publicBatchWrapper86_copies1298 a h).2.2.2.2.2.2.2.2.1
  have c41545 := (publicBatchWrapper86_copies1298 a h).2.2.2.2.2.2.2.2.2.1
  have c41546 := (publicBatchWrapper86_copies1298 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_661_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row661 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_661_6
  simp only [← c41544, ← c41545, ← c41546] at e_661_6
  have hr := e_661_6
  linear_combination hr

theorem publicBatchWrapper86_f9474 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 661 31) = a (.wire 42 35) * a (.virt 8160) := by
  have c41547 := (publicBatchWrapper86_copies1298 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c41548 := (publicBatchWrapper86_copies1298 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41549 := (publicBatchWrapper86_copies1298 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_661_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row661 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_661_7
  simp only [← c41547, ← c41548, ← c41549] at e_661_7
  have hr := e_661_7
  linear_combination hr

theorem publicBatchWrapper86_f9475 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 661 35) = a (.wire 42 35) * a (.virt 8161) := by
  have c41550 := (publicBatchWrapper86_copies1298 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41551 := (publicBatchWrapper86_copies1298 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41552 := (publicBatchWrapper86_copies1298 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_661_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row661 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_661_8
  simp only [← c41550, ← c41551, ← c41552] at e_661_8
  have hr := e_661_8
  linear_combination hr

theorem publicBatchWrapper86_f9476 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 661 39) = a (.wire 42 35) * a (.virt 8162) := by
  have c41553 := (publicBatchWrapper86_copies1298 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41554 := (publicBatchWrapper86_copies1298 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41555 := (publicBatchWrapper86_copies1298 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_661_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row661 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_661_9
  simp only [← c41553, ← c41554, ← c41555] at e_661_9
  have hr := e_661_9
  linear_combination hr

theorem publicBatchWrapper86_f9477 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 661 43) = a (.wire 42 35) * a (.virt 8163) := by
  have c41556 := (publicBatchWrapper86_copies1298 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41557 := (publicBatchWrapper86_copies1298 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41558 := (publicBatchWrapper86_copies1298 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_661_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row661 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_661_10
  simp only [← c41556, ← c41557, ← c41558] at e_661_10
  have hr := e_661_10
  linear_combination hr

theorem publicBatchWrapper86_f9478 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 661 47) = a (.wire 42 35) * a (.virt 8164) := by
  have c41559 := (publicBatchWrapper86_copies1298 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41560 := (publicBatchWrapper86_copies1298 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41561 := (publicBatchWrapper86_copies1298 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_661_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row661 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_661_11
  simp only [← c41559, ← c41560, ← c41561] at e_661_11
  have hr := e_661_11
  linear_combination hr

theorem publicBatchWrapper86_f9479 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 661 51) = a (.wire 42 35) * a (.virt 8165) := by
  have c41562 := (publicBatchWrapper86_copies1298 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41563 := (publicBatchWrapper86_copies1298 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41564 := (publicBatchWrapper86_copies1298 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_661_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row661 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_661_12
  simp only [← c41562, ← c41563, ← c41564] at e_661_12
  have hr := e_661_12
  linear_combination hr

theorem publicBatchWrapper86_f9480 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 661 55) = a (.wire 42 35) * a (.virt 8166) := by
  have c41565 := (publicBatchWrapper86_copies1298 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41566 := (publicBatchWrapper86_copies1298 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41567 := (publicBatchWrapper86_copies1298 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_661_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row661 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_661_13
  simp only [← c41565, ← c41566, ← c41567] at e_661_13
  have hr := e_661_13
  linear_combination hr

theorem publicBatchWrapper86_f9481 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 661 59) = a (.wire 42 35) * a (.virt 8167) := by
  have c41568 := (publicBatchWrapper86_copies1299 a h).1
  have c41569 := (publicBatchWrapper86_copies1299 a h).2.1
  have c41570 := (publicBatchWrapper86_copies1299 a h).2.2.1
  have e_661_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row661 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_661_14
  simp only [← c41568, ← c41569, ← c41570] at e_661_14
  have hr := e_661_14
  linear_combination hr

theorem publicBatchWrapper86_f9482 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 661 63) = a (.wire 42 35) * a (.virt 8168) := by
  have c41571 := (publicBatchWrapper86_copies1299 a h).2.2.2.1
  have c41572 := (publicBatchWrapper86_copies1299 a h).2.2.2.2.1
  have c41573 := (publicBatchWrapper86_copies1299 a h).2.2.2.2.2.1
  have e_661_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row661 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_661_15
  simp only [← c41571, ← c41572, ← c41573] at e_661_15
  have hr := e_661_15
  linear_combination hr

theorem publicBatchWrapper86_f9483 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 661 67) = a (.wire 42 35) * a (.virt 8169) := by
  have c41574 := (publicBatchWrapper86_copies1299 a h).2.2.2.2.2.2.1
  have c41575 := (publicBatchWrapper86_copies1299 a h).2.2.2.2.2.2.2.1
  have c41576 := (publicBatchWrapper86_copies1299 a h).2.2.2.2.2.2.2.2.1
  have e_661_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row661 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_661_16
  simp only [← c41574, ← c41575, ← c41576] at e_661_16
  have hr := e_661_16
  linear_combination hr

theorem publicBatchWrapper86_f9484 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 661 71) = a (.wire 42 71) * a (.virt 8210) := by
  have c41577 := (publicBatchWrapper86_copies1299 a h).2.2.2.2.2.2.2.2.2.1
  have c41578 := (publicBatchWrapper86_copies1299 a h).2.2.2.2.2.2.2.2.2.2.1
  have c41579 := (publicBatchWrapper86_copies1299 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_661_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row661 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_661_17
  simp only [← c41577, ← c41578, ← c41579] at e_661_17
  have hr := e_661_17
  linear_combination hr

theorem publicBatchWrapper86_f9485 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 661 75) = a (.wire 42 71) * a (.virt 8211) := by
  have c41580 := (publicBatchWrapper86_copies1299 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41581 := (publicBatchWrapper86_copies1299 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41582 := (publicBatchWrapper86_copies1299 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_661_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row661 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_661_18
  simp only [← c41580, ← c41581, ← c41582] at e_661_18
  have hr := e_661_18
  linear_combination hr

theorem publicBatchWrapper86_f9486 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 661 79) = a (.wire 42 71) * a (.virt 8212) := by
  have c41583 := (publicBatchWrapper86_copies1299 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41584 := (publicBatchWrapper86_copies1299 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41585 := (publicBatchWrapper86_copies1299 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_661_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row661 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_661_19
  simp only [← c41583, ← c41584, ← c41585] at e_661_19
  have hr := e_661_19
  linear_combination hr

theorem publicBatchWrapper86_f9487 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 662 3) = a (.wire 42 71) * a (.virt 8213) := by
  have c41586 := (publicBatchWrapper86_copies1299 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41587 := (publicBatchWrapper86_copies1299 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41588 := (publicBatchWrapper86_copies1299 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_662_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row662 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_662_0
  simp only [← c41586, ← c41587, ← c41588] at e_662_0
  have hr := e_662_0
  linear_combination hr

theorem publicBatchWrapper86_f9488 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 662 7) = a (.wire 42 71) * a (.virt 8214) := by
  have c41589 := (publicBatchWrapper86_copies1299 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41590 := (publicBatchWrapper86_copies1299 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41591 := (publicBatchWrapper86_copies1299 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_662_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row662 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_662_1
  simp only [← c41589, ← c41590, ← c41591] at e_662_1
  have hr := e_662_1
  linear_combination hr

theorem publicBatchWrapper86_f9489 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 662 11) = a (.wire 42 71) * a (.virt 8215) := by
  have c41592 := (publicBatchWrapper86_copies1299 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41593 := (publicBatchWrapper86_copies1299 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41594 := (publicBatchWrapper86_copies1299 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_662_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row662 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_662_2
  simp only [← c41592, ← c41593, ← c41594] at e_662_2
  have hr := e_662_2
  linear_combination hr

theorem publicBatchWrapper86_f9490 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 662 15) = a (.wire 42 71) * a (.virt 8216) := by
  have c41595 := (publicBatchWrapper86_copies1299 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41596 := (publicBatchWrapper86_copies1299 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41597 := (publicBatchWrapper86_copies1299 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_662_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row662 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_662_3
  simp only [← c41595, ← c41596, ← c41597] at e_662_3
  have hr := e_662_3
  linear_combination hr

theorem publicBatchWrapper86_f9491 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 662 19) = a (.wire 42 71) * a (.virt 8217) := by
  have c41598 := (publicBatchWrapper86_copies1299 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41599 := (publicBatchWrapper86_copies1299 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c41600 := (publicBatchWrapper86_copies1300 a h).1
  have e_662_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row662 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_662_4
  simp only [← c41598, ← c41599, ← c41600] at e_662_4
  have hr := e_662_4
  linear_combination hr

theorem publicBatchWrapper86_f9492 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 662 23) = a (.wire 42 71) * a (.virt 8218) := by
  have c41601 := (publicBatchWrapper86_copies1300 a h).2.1
  have c41602 := (publicBatchWrapper86_copies1300 a h).2.2.1
  have c41603 := (publicBatchWrapper86_copies1300 a h).2.2.2.1
  have e_662_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row662 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_662_5
  simp only [← c41601, ← c41602, ← c41603] at e_662_5
  have hr := e_662_5
  linear_combination hr

theorem publicBatchWrapper86_f9493 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 662 27) = a (.wire 42 71) * a (.virt 8219) := by
  have c41604 := (publicBatchWrapper86_copies1300 a h).2.2.2.2.1
  have c41605 := (publicBatchWrapper86_copies1300 a h).2.2.2.2.2.1
  have c41606 := (publicBatchWrapper86_copies1300 a h).2.2.2.2.2.2.1
  have e_662_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row662 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_662_6
  simp only [← c41604, ← c41605, ← c41606] at e_662_6
  have hr := e_662_6
  linear_combination hr

theorem publicBatchWrapper86_f9494 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 662 31) = a (.wire 42 71) * a (.virt 8220) := by
  have c41607 := (publicBatchWrapper86_copies1300 a h).2.2.2.2.2.2.2.1
  have c41608 := (publicBatchWrapper86_copies1300 a h).2.2.2.2.2.2.2.2.1
  have c41609 := (publicBatchWrapper86_copies1300 a h).2.2.2.2.2.2.2.2.2.1
  have e_662_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row662 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_662_7
  simp only [← c41607, ← c41608, ← c41609] at e_662_7
  have hr := e_662_7
  linear_combination hr

theorem publicBatchWrapper86_f9495 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 662 35) = a (.wire 42 71) * a (.virt 8221) := by
  have c41610 := (publicBatchWrapper86_copies1300 a h).2.2.2.2.2.2.2.2.2.2.1
  have c41611 := (publicBatchWrapper86_copies1300 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c41612 := (publicBatchWrapper86_copies1300 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_662_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row662 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_662_8
  simp only [← c41610, ← c41611, ← c41612] at e_662_8
  have hr := e_662_8
  linear_combination hr

theorem publicBatchWrapper86_f9496 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 662 39) = a (.wire 42 71) * a (.virt 8222) := by
  have c41613 := (publicBatchWrapper86_copies1300 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41614 := (publicBatchWrapper86_copies1300 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41615 := (publicBatchWrapper86_copies1300 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_662_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row662 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_662_9
  simp only [← c41613, ← c41614, ← c41615] at e_662_9
  have hr := e_662_9
  linear_combination hr

theorem publicBatchWrapper86_f9497 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 662 43) = a (.wire 42 71) * a (.virt 8223) := by
  have c41616 := (publicBatchWrapper86_copies1300 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41617 := (publicBatchWrapper86_copies1300 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41618 := (publicBatchWrapper86_copies1300 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_662_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row662 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_662_10
  simp only [← c41616, ← c41617, ← c41618] at e_662_10
  have hr := e_662_10
  linear_combination hr

theorem publicBatchWrapper86_f9498 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 662 47) = a (.wire 42 71) * a (.virt 8224) := by
  have c41619 := (publicBatchWrapper86_copies1300 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41620 := (publicBatchWrapper86_copies1300 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41621 := (publicBatchWrapper86_copies1300 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_662_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row662 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_662_11
  simp only [← c41619, ← c41620, ← c41621] at e_662_11
  have hr := e_662_11
  linear_combination hr

theorem publicBatchWrapper86_f9499 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 662 51) = a (.wire 42 71) * a (.virt 8225) := by
  have c41622 := (publicBatchWrapper86_copies1300 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41623 := (publicBatchWrapper86_copies1300 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41624 := (publicBatchWrapper86_copies1300 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_662_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row662 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_662_12
  simp only [← c41622, ← c41623, ← c41624] at e_662_12
  have hr := e_662_12
  linear_combination hr

theorem publicBatchWrapper86_f9500 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 662 55) = a (.wire 42 71) * a (.virt 8226) := by
  have c41625 := (publicBatchWrapper86_copies1300 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41626 := (publicBatchWrapper86_copies1300 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41627 := (publicBatchWrapper86_copies1300 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_662_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row662 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_662_13
  simp only [← c41625, ← c41626, ← c41627] at e_662_13
  have hr := e_662_13
  linear_combination hr

theorem publicBatchWrapper86_f9501 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 662 59) = a (.wire 42 71) * a (.virt 8227) := by
  have c41628 := (publicBatchWrapper86_copies1300 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41629 := (publicBatchWrapper86_copies1300 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41630 := (publicBatchWrapper86_copies1300 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_662_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row662 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_662_14
  simp only [← c41628, ← c41629, ← c41630] at e_662_14
  have hr := e_662_14
  linear_combination hr

theorem publicBatchWrapper86_f9502 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 662 63) = a (.wire 42 71) * a (.virt 8228) := by
  have c41631 := (publicBatchWrapper86_copies1300 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c41632 := (publicBatchWrapper86_copies1301 a h).1
  have c41633 := (publicBatchWrapper86_copies1301 a h).2.1
  have e_662_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row662 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_662_15
  simp only [← c41631, ← c41632, ← c41633] at e_662_15
  have hr := e_662_15
  linear_combination hr

theorem publicBatchWrapper86_f9503 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 662 67) = a (.wire 42 71) * a (.virt 8229) := by
  have c41634 := (publicBatchWrapper86_copies1301 a h).2.2.1
  have c41635 := (publicBatchWrapper86_copies1301 a h).2.2.2.1
  have c41636 := (publicBatchWrapper86_copies1301 a h).2.2.2.2.1
  have e_662_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row662 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_662_16
  simp only [← c41634, ← c41635, ← c41636] at e_662_16
  have hr := e_662_16
  linear_combination hr

theorem publicBatchWrapper86_f9504 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 662 71) = a (.wire 42 71) * a (.virt 8230) := by
  have c41637 := (publicBatchWrapper86_copies1301 a h).2.2.2.2.2.1
  have c41638 := (publicBatchWrapper86_copies1301 a h).2.2.2.2.2.2.1
  have c41639 := (publicBatchWrapper86_copies1301 a h).2.2.2.2.2.2.2.1
  have e_662_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row662 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_662_17
  simp only [← c41637, ← c41638, ← c41639] at e_662_17
  have hr := e_662_17
  linear_combination hr

theorem publicBatchWrapper86_f9505 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 662 75) = a (.wire 42 71) * a (.virt 8231) := by
  have c41640 := (publicBatchWrapper86_copies1301 a h).2.2.2.2.2.2.2.2.1
  have c41641 := (publicBatchWrapper86_copies1301 a h).2.2.2.2.2.2.2.2.2.1
  have c41642 := (publicBatchWrapper86_copies1301 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_662_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row662 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_662_18
  simp only [← c41640, ← c41641, ← c41642] at e_662_18
  have hr := e_662_18
  linear_combination hr

theorem publicBatchWrapper86_f9506 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 662 79) = a (.wire 42 71) * a (.virt 8232) := by
  have c41643 := (publicBatchWrapper86_copies1301 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c41644 := (publicBatchWrapper86_copies1301 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41645 := (publicBatchWrapper86_copies1301 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_662_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row662 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_662_19
  simp only [← c41643, ← c41644, ← c41645] at e_662_19
  have hr := e_662_19
  linear_combination hr

theorem publicBatchWrapper86_f9507 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 663 3) = a (.wire 42 71) * a (.virt 8233) := by
  have c41646 := (publicBatchWrapper86_copies1301 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41647 := (publicBatchWrapper86_copies1301 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41648 := (publicBatchWrapper86_copies1301 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_663_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row663 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_663_0
  simp only [← c41646, ← c41647, ← c41648] at e_663_0
  have hr := e_663_0
  linear_combination hr

theorem publicBatchWrapper86_f9508 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 663 7) = a (.wire 42 71) * a (.virt 8234) := by
  have c41649 := (publicBatchWrapper86_copies1301 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41650 := (publicBatchWrapper86_copies1301 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41651 := (publicBatchWrapper86_copies1301 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_663_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row663 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_663_1
  simp only [← c41649, ← c41650, ← c41651] at e_663_1
  have hr := e_663_1
  linear_combination hr

theorem publicBatchWrapper86_f9509 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 663 11) = a (.wire 42 71) * a (.virt 8235) := by
  have c41652 := (publicBatchWrapper86_copies1301 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41653 := (publicBatchWrapper86_copies1301 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41654 := (publicBatchWrapper86_copies1301 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_663_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row663 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_663_2
  simp only [← c41652, ← c41653, ← c41654] at e_663_2
  have hr := e_663_2
  linear_combination hr

theorem publicBatchWrapper86_f9510 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 663 15) = a (.wire 42 71) * a (.virt 8236) := by
  have c41655 := (publicBatchWrapper86_copies1301 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41656 := (publicBatchWrapper86_copies1301 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41657 := (publicBatchWrapper86_copies1301 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_663_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row663 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_663_3
  simp only [← c41655, ← c41656, ← c41657] at e_663_3
  have hr := e_663_3
  linear_combination hr

theorem publicBatchWrapper86_f9511 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 663 19) = a (.wire 42 71) * a (.virt 8237) := by
  have c41658 := (publicBatchWrapper86_copies1301 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41659 := (publicBatchWrapper86_copies1301 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41660 := (publicBatchWrapper86_copies1301 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_663_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row663 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_663_4
  simp only [← c41658, ← c41659, ← c41660] at e_663_4
  have hr := e_663_4
  linear_combination hr

theorem publicBatchWrapper86_f9512 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 663 23) = a (.wire 42 71) * a (.virt 8238) := by
  have c41661 := (publicBatchWrapper86_copies1301 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41662 := (publicBatchWrapper86_copies1301 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41663 := (publicBatchWrapper86_copies1301 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_663_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row663 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_663_5
  simp only [← c41661, ← c41662, ← c41663] at e_663_5
  have hr := e_663_5
  linear_combination hr

theorem publicBatchWrapper86_f9513 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 663 27) = a (.wire 42 71) * a (.virt 8239) := by
  have c41664 := (publicBatchWrapper86_copies1302 a h).1
  have c41665 := (publicBatchWrapper86_copies1302 a h).2.1
  have c41666 := (publicBatchWrapper86_copies1302 a h).2.2.1
  have e_663_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row663 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_663_6
  simp only [← c41664, ← c41665, ← c41666] at e_663_6
  have hr := e_663_6
  linear_combination hr

theorem publicBatchWrapper86_f9514 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 663 31) = a (.wire 42 71) * a (.virt 8240) := by
  have c41667 := (publicBatchWrapper86_copies1302 a h).2.2.2.1
  have c41668 := (publicBatchWrapper86_copies1302 a h).2.2.2.2.1
  have c41669 := (publicBatchWrapper86_copies1302 a h).2.2.2.2.2.1
  have e_663_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row663 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_663_7
  simp only [← c41667, ← c41668, ← c41669] at e_663_7
  have hr := e_663_7
  linear_combination hr

theorem publicBatchWrapper86_f9515 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 663 35) = a (.wire 42 71) * a (.virt 8241) := by
  have c41670 := (publicBatchWrapper86_copies1302 a h).2.2.2.2.2.2.1
  have c41671 := (publicBatchWrapper86_copies1302 a h).2.2.2.2.2.2.2.1
  have c41672 := (publicBatchWrapper86_copies1302 a h).2.2.2.2.2.2.2.2.1
  have e_663_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row663 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_663_8
  simp only [← c41670, ← c41671, ← c41672] at e_663_8
  have hr := e_663_8
  linear_combination hr

theorem publicBatchWrapper86_f9516 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 663 39) = a (.wire 42 71) * a (.virt 8242) := by
  have c41673 := (publicBatchWrapper86_copies1302 a h).2.2.2.2.2.2.2.2.2.1
  have c41674 := (publicBatchWrapper86_copies1302 a h).2.2.2.2.2.2.2.2.2.2.1
  have c41675 := (publicBatchWrapper86_copies1302 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_663_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row663 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_663_9
  simp only [← c41673, ← c41674, ← c41675] at e_663_9
  have hr := e_663_9
  linear_combination hr

theorem publicBatchWrapper86_f9517 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 663 43) = a (.wire 42 71) * a (.virt 8243) := by
  have c41676 := (publicBatchWrapper86_copies1302 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41677 := (publicBatchWrapper86_copies1302 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41678 := (publicBatchWrapper86_copies1302 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_663_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row663 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_663_10
  simp only [← c41676, ← c41677, ← c41678] at e_663_10
  have hr := e_663_10
  linear_combination hr

theorem publicBatchWrapper86_f9518 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 663 47) = a (.wire 42 71) * a (.virt 8244) := by
  have c41679 := (publicBatchWrapper86_copies1302 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41680 := (publicBatchWrapper86_copies1302 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41681 := (publicBatchWrapper86_copies1302 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_663_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row663 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_663_11
  simp only [← c41679, ← c41680, ← c41681] at e_663_11
  have hr := e_663_11
  linear_combination hr

theorem publicBatchWrapper86_f9519 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 663 51) = a (.wire 42 71) * a (.virt 8245) := by
  have c41682 := (publicBatchWrapper86_copies1302 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41683 := (publicBatchWrapper86_copies1302 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41684 := (publicBatchWrapper86_copies1302 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_663_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row663 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_663_12
  simp only [← c41682, ← c41683, ← c41684] at e_663_12
  have hr := e_663_12
  linear_combination hr

theorem publicBatchWrapper86_f9520 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 663 55) = a (.wire 42 71) * a (.virt 8246) := by
  have c41685 := (publicBatchWrapper86_copies1302 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41686 := (publicBatchWrapper86_copies1302 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41687 := (publicBatchWrapper86_copies1302 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_663_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row663 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_663_13
  simp only [← c41685, ← c41686, ← c41687] at e_663_13
  have hr := e_663_13
  linear_combination hr

theorem publicBatchWrapper86_f9521 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 663 59) = a (.wire 42 71) * a (.virt 8247) := by
  have c41688 := (publicBatchWrapper86_copies1302 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41689 := (publicBatchWrapper86_copies1302 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41690 := (publicBatchWrapper86_copies1302 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_663_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row663 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_663_14
  simp only [← c41688, ← c41689, ← c41690] at e_663_14
  have hr := e_663_14
  linear_combination hr

theorem publicBatchWrapper86_f9522 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 663 63) = a (.wire 42 71) * a (.virt 8248) := by
  have c41691 := (publicBatchWrapper86_copies1302 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41692 := (publicBatchWrapper86_copies1302 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41693 := (publicBatchWrapper86_copies1302 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_663_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row663 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_663_15
  simp only [← c41691, ← c41692, ← c41693] at e_663_15
  have hr := e_663_15
  linear_combination hr

theorem publicBatchWrapper86_f9523 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 663 67) = a (.wire 42 71) * a (.virt 8249) := by
  have c41694 := (publicBatchWrapper86_copies1302 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41695 := (publicBatchWrapper86_copies1302 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c41696 := (publicBatchWrapper86_copies1303 a h).1
  have e_663_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row663 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_663_16
  simp only [← c41694, ← c41695, ← c41696] at e_663_16
  have hr := e_663_16
  linear_combination hr

theorem publicBatchWrapper86_f9524 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 663 71) = a (.wire 42 71) * a (.virt 8250) := by
  have c41697 := (publicBatchWrapper86_copies1303 a h).2.1
  have c41698 := (publicBatchWrapper86_copies1303 a h).2.2.1
  have c41699 := (publicBatchWrapper86_copies1303 a h).2.2.2.1
  have e_663_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row663 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_663_17
  simp only [← c41697, ← c41698, ← c41699] at e_663_17
  have hr := e_663_17
  linear_combination hr

theorem publicBatchWrapper86_f9525 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 663 75) = a (.wire 42 71) * a (.virt 8251) := by
  have c41700 := (publicBatchWrapper86_copies1303 a h).2.2.2.2.1
  have c41701 := (publicBatchWrapper86_copies1303 a h).2.2.2.2.2.1
  have c41702 := (publicBatchWrapper86_copies1303 a h).2.2.2.2.2.2.1
  have e_663_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row663 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_663_18
  simp only [← c41700, ← c41701, ← c41702] at e_663_18
  have hr := e_663_18
  linear_combination hr

theorem publicBatchWrapper86_f9526 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 663 79) = a (.wire 42 71) * a (.virt 8252) := by
  have c41703 := (publicBatchWrapper86_copies1303 a h).2.2.2.2.2.2.2.1
  have c41704 := (publicBatchWrapper86_copies1303 a h).2.2.2.2.2.2.2.2.1
  have c41705 := (publicBatchWrapper86_copies1303 a h).2.2.2.2.2.2.2.2.2.1
  have e_663_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row663 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_663_19
  simp only [← c41703, ← c41704, ← c41705] at e_663_19
  have hr := e_663_19
  linear_combination hr

theorem publicBatchWrapper86_f9527 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 664 3) = a (.wire 42 71) * a (.virt 8253) := by
  have c41706 := (publicBatchWrapper86_copies1303 a h).2.2.2.2.2.2.2.2.2.2.1
  have c41707 := (publicBatchWrapper86_copies1303 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c41708 := (publicBatchWrapper86_copies1303 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_664_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row664 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_664_0
  simp only [← c41706, ← c41707, ← c41708] at e_664_0
  have hr := e_664_0
  linear_combination hr

theorem publicBatchWrapper86_f9528 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 664 7) = a (.wire 42 71) * a (.virt 8254) := by
  have c41709 := (publicBatchWrapper86_copies1303 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41710 := (publicBatchWrapper86_copies1303 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41711 := (publicBatchWrapper86_copies1303 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_664_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row664 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_664_1
  simp only [← c41709, ← c41710, ← c41711] at e_664_1
  have hr := e_664_1
  linear_combination hr

theorem publicBatchWrapper86_f9529 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 664 11) = a (.wire 42 71) * a (.virt 8255) := by
  have c41712 := (publicBatchWrapper86_copies1303 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41713 := (publicBatchWrapper86_copies1303 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41714 := (publicBatchWrapper86_copies1303 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_664_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row664 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_664_2
  simp only [← c41712, ← c41713, ← c41714] at e_664_2
  have hr := e_664_2
  linear_combination hr

theorem publicBatchWrapper86_f9530 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 664 15) = a (.wire 42 71) * a (.virt 8256) := by
  have c41715 := (publicBatchWrapper86_copies1303 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41716 := (publicBatchWrapper86_copies1303 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41717 := (publicBatchWrapper86_copies1303 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_664_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row664 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_664_3
  simp only [← c41715, ← c41716, ← c41717] at e_664_3
  have hr := e_664_3
  linear_combination hr

theorem publicBatchWrapper86_f9531 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 664 19) = a (.wire 42 71) * a (.virt 8257) := by
  have c41718 := (publicBatchWrapper86_copies1303 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41719 := (publicBatchWrapper86_copies1303 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41720 := (publicBatchWrapper86_copies1303 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_664_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row664 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_664_4
  simp only [← c41718, ← c41719, ← c41720] at e_664_4
  have hr := e_664_4
  linear_combination hr

theorem publicBatchWrapper86_f9532 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 664 23) = a (.wire 42 71) * a (.virt 8258) := by
  have c41721 := (publicBatchWrapper86_copies1303 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41722 := (publicBatchWrapper86_copies1303 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41723 := (publicBatchWrapper86_copies1303 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_664_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row664 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_664_5
  simp only [← c41721, ← c41722, ← c41723] at e_664_5
  have hr := e_664_5
  linear_combination hr

theorem publicBatchWrapper86_f9533 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 664 27) = a (.wire 42 71) * a (.virt 8259) := by
  have c41724 := (publicBatchWrapper86_copies1303 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41725 := (publicBatchWrapper86_copies1303 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41726 := (publicBatchWrapper86_copies1303 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_664_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row664 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_664_6
  simp only [← c41724, ← c41725, ← c41726] at e_664_6
  have hr := e_664_6
  linear_combination hr

theorem publicBatchWrapper86_f9534 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 664 31) = a (.wire 42 71) * a (.virt 8260) := by
  have c41727 := (publicBatchWrapper86_copies1303 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c41728 := (publicBatchWrapper86_copies1304 a h).1
  have c41729 := (publicBatchWrapper86_copies1304 a h).2.1
  have e_664_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row664 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_664_7
  simp only [← c41727, ← c41728, ← c41729] at e_664_7
  have hr := e_664_7
  linear_combination hr

theorem publicBatchWrapper86_f9535 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 664 35) = a (.wire 42 71) * a (.virt 8261) := by
  have c41730 := (publicBatchWrapper86_copies1304 a h).2.2.1
  have c41731 := (publicBatchWrapper86_copies1304 a h).2.2.2.1
  have c41732 := (publicBatchWrapper86_copies1304 a h).2.2.2.2.1
  have e_664_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row664 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_664_8
  simp only [← c41730, ← c41731, ← c41732] at e_664_8
  have hr := e_664_8
  linear_combination hr

theorem publicBatchWrapper86_f9536 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 664 39) = a (.wire 42 71) * a (.virt 8262) := by
  have c41733 := (publicBatchWrapper86_copies1304 a h).2.2.2.2.2.1
  have c41734 := (publicBatchWrapper86_copies1304 a h).2.2.2.2.2.2.1
  have c41735 := (publicBatchWrapper86_copies1304 a h).2.2.2.2.2.2.2.1
  have e_664_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row664 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_664_9
  simp only [← c41733, ← c41734, ← c41735] at e_664_9
  have hr := e_664_9
  linear_combination hr

theorem publicBatchWrapper86_f9537 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 664 43) = a (.wire 42 71) * a (.virt 8263) := by
  have c41736 := (publicBatchWrapper86_copies1304 a h).2.2.2.2.2.2.2.2.1
  have c41737 := (publicBatchWrapper86_copies1304 a h).2.2.2.2.2.2.2.2.2.1
  have c41738 := (publicBatchWrapper86_copies1304 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_664_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row664 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_664_10
  simp only [← c41736, ← c41737, ← c41738] at e_664_10
  have hr := e_664_10
  linear_combination hr

theorem publicBatchWrapper86_f9538 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 664 47) = a (.wire 42 71) * a (.virt 8264) := by
  have c41739 := (publicBatchWrapper86_copies1304 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c41740 := (publicBatchWrapper86_copies1304 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41741 := (publicBatchWrapper86_copies1304 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_664_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row664 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_664_11
  simp only [← c41739, ← c41740, ← c41741] at e_664_11
  have hr := e_664_11
  linear_combination hr

theorem publicBatchWrapper86_f9539 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 664 51) = a (.wire 42 71) * a (.virt 8265) := by
  have c41742 := (publicBatchWrapper86_copies1304 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41743 := (publicBatchWrapper86_copies1304 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41744 := (publicBatchWrapper86_copies1304 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_664_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row664 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_664_12
  simp only [← c41742, ← c41743, ← c41744] at e_664_12
  have hr := e_664_12
  linear_combination hr

theorem publicBatchWrapper86_f9540 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 664 55) = a (.wire 42 71) * a (.virt 8266) := by
  have c41745 := (publicBatchWrapper86_copies1304 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41746 := (publicBatchWrapper86_copies1304 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41747 := (publicBatchWrapper86_copies1304 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_664_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row664 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_664_13
  simp only [← c41745, ← c41746, ← c41747] at e_664_13
  have hr := e_664_13
  linear_combination hr

theorem publicBatchWrapper86_f9541 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 664 59) = a (.wire 42 71) * a (.virt 8267) := by
  have c41748 := (publicBatchWrapper86_copies1304 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41749 := (publicBatchWrapper86_copies1304 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41750 := (publicBatchWrapper86_copies1304 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_664_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row664 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_664_14
  simp only [← c41748, ← c41749, ← c41750] at e_664_14
  have hr := e_664_14
  linear_combination hr

theorem publicBatchWrapper86_f9542 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 664 63) = a (.wire 42 71) * a (.virt 8268) := by
  have c41751 := (publicBatchWrapper86_copies1304 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41752 := (publicBatchWrapper86_copies1304 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41753 := (publicBatchWrapper86_copies1304 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_664_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row664 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_664_15
  simp only [← c41751, ← c41752, ← c41753] at e_664_15
  have hr := e_664_15
  linear_combination hr

theorem publicBatchWrapper86_f9543 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 664 67) = a (.wire 42 71) * a (.virt 8269) := by
  have c41754 := (publicBatchWrapper86_copies1304 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41755 := (publicBatchWrapper86_copies1304 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41756 := (publicBatchWrapper86_copies1304 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_664_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row664 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_664_16
  simp only [← c41754, ← c41755, ← c41756] at e_664_16
  have hr := e_664_16
  linear_combination hr

theorem publicBatchWrapper86_f9544 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 664 71) = a (.wire 42 71) * a (.virt 8270) := by
  have c41757 := (publicBatchWrapper86_copies1304 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41758 := (publicBatchWrapper86_copies1304 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41759 := (publicBatchWrapper86_copies1304 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_664_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row664 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_664_17
  simp only [← c41757, ← c41758, ← c41759] at e_664_17
  have hr := e_664_17
  linear_combination hr

theorem publicBatchWrapper86_f9545 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 664 75) = a (.wire 42 71) * a (.virt 8271) := by
  have c41760 := (publicBatchWrapper86_copies1305 a h).1
  have c41761 := (publicBatchWrapper86_copies1305 a h).2.1
  have c41762 := (publicBatchWrapper86_copies1305 a h).2.2.1
  have e_664_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row664 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_664_18
  simp only [← c41760, ← c41761, ← c41762] at e_664_18
  have hr := e_664_18
  linear_combination hr

theorem publicBatchWrapper86_f9546 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 664 79) = a (.wire 42 71) * a (.virt 8272) := by
  have c41763 := (publicBatchWrapper86_copies1305 a h).2.2.2.1
  have c41764 := (publicBatchWrapper86_copies1305 a h).2.2.2.2.1
  have c41765 := (publicBatchWrapper86_copies1305 a h).2.2.2.2.2.1
  have e_664_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row664 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_664_19
  simp only [← c41763, ← c41764, ← c41765] at e_664_19
  have hr := e_664_19
  linear_combination hr

theorem publicBatchWrapper86_f9547 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 665 3) = a (.wire 42 71) * a (.virt 8273) := by
  have c41766 := (publicBatchWrapper86_copies1305 a h).2.2.2.2.2.2.1
  have c41767 := (publicBatchWrapper86_copies1305 a h).2.2.2.2.2.2.2.1
  have c41768 := (publicBatchWrapper86_copies1305 a h).2.2.2.2.2.2.2.2.1
  have e_665_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row665 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_665_0
  simp only [← c41766, ← c41767, ← c41768] at e_665_0
  have hr := e_665_0
  linear_combination hr

theorem publicBatchWrapper86_f9548 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 665 7) = a (.wire 42 71) * a (.virt 8274) := by
  have c41769 := (publicBatchWrapper86_copies1305 a h).2.2.2.2.2.2.2.2.2.1
  have c41770 := (publicBatchWrapper86_copies1305 a h).2.2.2.2.2.2.2.2.2.2.1
  have c41771 := (publicBatchWrapper86_copies1305 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_665_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row665 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_665_1
  simp only [← c41769, ← c41770, ← c41771] at e_665_1
  have hr := e_665_1
  linear_combination hr

theorem publicBatchWrapper86_f9549 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 665 11) = a (.wire 42 71) * a (.virt 8275) := by
  have c41772 := (publicBatchWrapper86_copies1305 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41773 := (publicBatchWrapper86_copies1305 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41774 := (publicBatchWrapper86_copies1305 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_665_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row665 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_665_2
  simp only [← c41772, ← c41773, ← c41774] at e_665_2
  have hr := e_665_2
  linear_combination hr

theorem publicBatchWrapper86_f9550 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 665 15) = a (.wire 42 71) * a (.virt 8276) := by
  have c41775 := (publicBatchWrapper86_copies1305 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41776 := (publicBatchWrapper86_copies1305 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41777 := (publicBatchWrapper86_copies1305 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_665_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row665 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_665_3
  simp only [← c41775, ← c41776, ← c41777] at e_665_3
  have hr := e_665_3
  linear_combination hr

theorem publicBatchWrapper86_f9551 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 665 19) = a (.wire 42 71) * a (.virt 8277) := by
  have c41778 := (publicBatchWrapper86_copies1305 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41779 := (publicBatchWrapper86_copies1305 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41780 := (publicBatchWrapper86_copies1305 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_665_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row665 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_665_4
  simp only [← c41778, ← c41779, ← c41780] at e_665_4
  have hr := e_665_4
  linear_combination hr

theorem publicBatchWrapper86_f9552 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 665 23) = a (.wire 42 71) * a (.virt 8278) := by
  have c41781 := (publicBatchWrapper86_copies1305 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41782 := (publicBatchWrapper86_copies1305 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41783 := (publicBatchWrapper86_copies1305 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_665_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row665 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_665_5
  simp only [← c41781, ← c41782, ← c41783] at e_665_5
  have hr := e_665_5
  linear_combination hr

theorem publicBatchWrapper86_f9553 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 665 27) = a (.wire 42 71) * a (.virt 8279) := by
  have c41784 := (publicBatchWrapper86_copies1305 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41785 := (publicBatchWrapper86_copies1305 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41786 := (publicBatchWrapper86_copies1305 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_665_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row665 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_665_6
  simp only [← c41784, ← c41785, ← c41786] at e_665_6
  have hr := e_665_6
  linear_combination hr

theorem publicBatchWrapper86_f9554 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 665 31) = a (.wire 42 71) * a (.virt 8280) := by
  have c41787 := (publicBatchWrapper86_copies1305 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41788 := (publicBatchWrapper86_copies1305 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41789 := (publicBatchWrapper86_copies1305 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_665_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row665 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_665_7
  simp only [← c41787, ← c41788, ← c41789] at e_665_7
  have hr := e_665_7
  linear_combination hr

theorem publicBatchWrapper86_f9555 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 665 35) = a (.wire 42 71) * a (.virt 8281) := by
  have c41790 := (publicBatchWrapper86_copies1305 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41791 := (publicBatchWrapper86_copies1305 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c41792 := (publicBatchWrapper86_copies1306 a h).1
  have e_665_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row665 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_665_8
  simp only [← c41790, ← c41791, ← c41792] at e_665_8
  have hr := e_665_8
  linear_combination hr

theorem publicBatchWrapper86_f9556 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 665 39) = a (.wire 42 71) * a (.virt 8282) := by
  have c41793 := (publicBatchWrapper86_copies1306 a h).2.1
  have c41794 := (publicBatchWrapper86_copies1306 a h).2.2.1
  have c41795 := (publicBatchWrapper86_copies1306 a h).2.2.2.1
  have e_665_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row665 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_665_9
  simp only [← c41793, ← c41794, ← c41795] at e_665_9
  have hr := e_665_9
  linear_combination hr

theorem publicBatchWrapper86_f9557 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 665 43) = a (.wire 42 71) * a (.virt 8283) := by
  have c41796 := (publicBatchWrapper86_copies1306 a h).2.2.2.2.1
  have c41797 := (publicBatchWrapper86_copies1306 a h).2.2.2.2.2.1
  have c41798 := (publicBatchWrapper86_copies1306 a h).2.2.2.2.2.2.1
  have e_665_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row665 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_665_10
  simp only [← c41796, ← c41797, ← c41798] at e_665_10
  have hr := e_665_10
  linear_combination hr

theorem publicBatchWrapper86_f9558 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 665 47) = a (.wire 42 71) * a (.virt 8284) := by
  have c41799 := (publicBatchWrapper86_copies1306 a h).2.2.2.2.2.2.2.1
  have c41800 := (publicBatchWrapper86_copies1306 a h).2.2.2.2.2.2.2.2.1
  have c41801 := (publicBatchWrapper86_copies1306 a h).2.2.2.2.2.2.2.2.2.1
  have e_665_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row665 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_665_11
  simp only [← c41799, ← c41800, ← c41801] at e_665_11
  have hr := e_665_11
  linear_combination hr

theorem publicBatchWrapper86_f9559 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 665 51) = a (.wire 42 71) * a (.virt 8285) := by
  have c41802 := (publicBatchWrapper86_copies1306 a h).2.2.2.2.2.2.2.2.2.2.1
  have c41803 := (publicBatchWrapper86_copies1306 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c41804 := (publicBatchWrapper86_copies1306 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_665_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row665 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_665_12
  simp only [← c41802, ← c41803, ← c41804] at e_665_12
  have hr := e_665_12
  linear_combination hr

theorem publicBatchWrapper86_f9560 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 665 55) = a (.wire 42 71) * a (.virt 8286) := by
  have c41805 := (publicBatchWrapper86_copies1306 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41806 := (publicBatchWrapper86_copies1306 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41807 := (publicBatchWrapper86_copies1306 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_665_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row665 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_665_13
  simp only [← c41805, ← c41806, ← c41807] at e_665_13
  have hr := e_665_13
  linear_combination hr

theorem publicBatchWrapper86_f9561 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 665 59) = a (.wire 42 71) * a (.virt 8287) := by
  have c41808 := (publicBatchWrapper86_copies1306 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41809 := (publicBatchWrapper86_copies1306 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41810 := (publicBatchWrapper86_copies1306 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_665_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row665 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_665_14
  simp only [← c41808, ← c41809, ← c41810] at e_665_14
  have hr := e_665_14
  linear_combination hr

theorem publicBatchWrapper86_f9562 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 665 63) = a (.wire 42 71) * a (.virt 8288) := by
  have c41811 := (publicBatchWrapper86_copies1306 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41812 := (publicBatchWrapper86_copies1306 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41813 := (publicBatchWrapper86_copies1306 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_665_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row665 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_665_15
  simp only [← c41811, ← c41812, ← c41813] at e_665_15
  have hr := e_665_15
  linear_combination hr

theorem publicBatchWrapper86_f9563 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 665 67) = a (.wire 42 71) * a (.virt 8289) := by
  have c41814 := (publicBatchWrapper86_copies1306 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41815 := (publicBatchWrapper86_copies1306 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41816 := (publicBatchWrapper86_copies1306 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_665_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row665 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_665_16
  simp only [← c41814, ← c41815, ← c41816] at e_665_16
  have hr := e_665_16
  linear_combination hr

theorem publicBatchWrapper86_f9564 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 665 71) = a (.wire 42 71) * a (.virt 8290) := by
  have c41817 := (publicBatchWrapper86_copies1306 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41818 := (publicBatchWrapper86_copies1306 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41819 := (publicBatchWrapper86_copies1306 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_665_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row665 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_665_17
  simp only [← c41817, ← c41818, ← c41819] at e_665_17
  have hr := e_665_17
  linear_combination hr

theorem publicBatchWrapper86_f9565 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 665 75) = a (.wire 42 71) * a (.virt 8291) := by
  have c41820 := (publicBatchWrapper86_copies1306 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41821 := (publicBatchWrapper86_copies1306 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41822 := (publicBatchWrapper86_copies1306 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_665_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row665 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_665_18
  simp only [← c41820, ← c41821, ← c41822] at e_665_18
  have hr := e_665_18
  linear_combination hr

theorem publicBatchWrapper86_f9566 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 665 79) = a (.wire 42 71) * a (.virt 8292) := by
  have c41823 := (publicBatchWrapper86_copies1306 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c41824 := (publicBatchWrapper86_copies1307 a h).1
  have c41825 := (publicBatchWrapper86_copies1307 a h).2.1
  have e_665_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row665 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_665_19
  simp only [← c41823, ← c41824, ← c41825] at e_665_19
  have hr := e_665_19
  linear_combination hr

theorem publicBatchWrapper86_f9567 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 666 3) = a (.wire 42 71) * a (.virt 8293) := by
  have c41826 := (publicBatchWrapper86_copies1307 a h).2.2.1
  have c41827 := (publicBatchWrapper86_copies1307 a h).2.2.2.1
  have c41828 := (publicBatchWrapper86_copies1307 a h).2.2.2.2.1
  have e_666_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row666 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_666_0
  simp only [← c41826, ← c41827, ← c41828] at e_666_0
  have hr := e_666_0
  linear_combination hr

theorem publicBatchWrapper86_f9568 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 666 7) = a (.wire 42 71) * a (.virt 8294) := by
  have c41829 := (publicBatchWrapper86_copies1307 a h).2.2.2.2.2.1
  have c41830 := (publicBatchWrapper86_copies1307 a h).2.2.2.2.2.2.1
  have c41831 := (publicBatchWrapper86_copies1307 a h).2.2.2.2.2.2.2.1
  have e_666_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row666 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_666_1
  simp only [← c41829, ← c41830, ← c41831] at e_666_1
  have hr := e_666_1
  linear_combination hr

theorem publicBatchWrapper86_f9569 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 666 11) = a (.wire 42 71) * a (.virt 8295) := by
  have c41832 := (publicBatchWrapper86_copies1307 a h).2.2.2.2.2.2.2.2.1
  have c41833 := (publicBatchWrapper86_copies1307 a h).2.2.2.2.2.2.2.2.2.1
  have c41834 := (publicBatchWrapper86_copies1307 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_666_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row666 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_666_2
  simp only [← c41832, ← c41833, ← c41834] at e_666_2
  have hr := e_666_2
  linear_combination hr

theorem publicBatchWrapper86_f9570 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 666 15) = a (.wire 42 71) * a (.virt 8296) := by
  have c41835 := (publicBatchWrapper86_copies1307 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c41836 := (publicBatchWrapper86_copies1307 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41837 := (publicBatchWrapper86_copies1307 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_666_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row666 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_666_3
  simp only [← c41835, ← c41836, ← c41837] at e_666_3
  have hr := e_666_3
  linear_combination hr

theorem publicBatchWrapper86_f9571 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 666 19) = a (.wire 42 71) * a (.virt 8297) := by
  have c41838 := (publicBatchWrapper86_copies1307 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41839 := (publicBatchWrapper86_copies1307 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41840 := (publicBatchWrapper86_copies1307 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_666_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row666 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_666_4
  simp only [← c41838, ← c41839, ← c41840] at e_666_4
  have hr := e_666_4
  linear_combination hr

theorem publicBatchWrapper86_f9572 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 666 23) = a (.wire 42 71) * a (.virt 8298) := by
  have c41841 := (publicBatchWrapper86_copies1307 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41842 := (publicBatchWrapper86_copies1307 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41843 := (publicBatchWrapper86_copies1307 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_666_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row666 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_666_5
  simp only [← c41841, ← c41842, ← c41843] at e_666_5
  have hr := e_666_5
  linear_combination hr

theorem publicBatchWrapper86_f9573 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 666 27) = a (.wire 42 71) * a (.virt 8299) := by
  have c41844 := (publicBatchWrapper86_copies1307 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41845 := (publicBatchWrapper86_copies1307 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41846 := (publicBatchWrapper86_copies1307 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_666_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row666 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_666_6
  simp only [← c41844, ← c41845, ← c41846] at e_666_6
  have hr := e_666_6
  linear_combination hr

theorem publicBatchWrapper86_f9574 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 666 31) = a (.wire 42 71) * a (.virt 8300) := by
  have c41847 := (publicBatchWrapper86_copies1307 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41848 := (publicBatchWrapper86_copies1307 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41849 := (publicBatchWrapper86_copies1307 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_666_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row666 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_666_7
  simp only [← c41847, ← c41848, ← c41849] at e_666_7
  have hr := e_666_7
  linear_combination hr

theorem publicBatchWrapper86_f9575 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 666 35) = a (.wire 42 71) * a (.virt 8301) := by
  have c41850 := (publicBatchWrapper86_copies1307 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41851 := (publicBatchWrapper86_copies1307 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41852 := (publicBatchWrapper86_copies1307 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_666_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row666 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_666_8
  simp only [← c41850, ← c41851, ← c41852] at e_666_8
  have hr := e_666_8
  linear_combination hr

theorem publicBatchWrapper86_f9576 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 666 39) = a (.wire 42 71) * a (.virt 8302) := by
  have c41853 := (publicBatchWrapper86_copies1307 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41854 := (publicBatchWrapper86_copies1307 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41855 := (publicBatchWrapper86_copies1307 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_666_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row666 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_666_9
  simp only [← c41853, ← c41854, ← c41855] at e_666_9
  have hr := e_666_9
  linear_combination hr

theorem publicBatchWrapper86_f9577 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 666 43) = a (.wire 42 71) * a (.virt 8303) := by
  have c41856 := (publicBatchWrapper86_copies1308 a h).1
  have c41857 := (publicBatchWrapper86_copies1308 a h).2.1
  have c41858 := (publicBatchWrapper86_copies1308 a h).2.2.1
  have e_666_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row666 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_666_10
  simp only [← c41856, ← c41857, ← c41858] at e_666_10
  have hr := e_666_10
  linear_combination hr

theorem publicBatchWrapper86_f9578 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 666 47) = a (.wire 42 71) * a (.virt 8304) := by
  have c41859 := (publicBatchWrapper86_copies1308 a h).2.2.2.1
  have c41860 := (publicBatchWrapper86_copies1308 a h).2.2.2.2.1
  have c41861 := (publicBatchWrapper86_copies1308 a h).2.2.2.2.2.1
  have e_666_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row666 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_666_11
  simp only [← c41859, ← c41860, ← c41861] at e_666_11
  have hr := e_666_11
  linear_combination hr

theorem publicBatchWrapper86_f9579 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 666 51) = a (.wire 42 71) * a (.virt 8305) := by
  have c41862 := (publicBatchWrapper86_copies1308 a h).2.2.2.2.2.2.1
  have c41863 := (publicBatchWrapper86_copies1308 a h).2.2.2.2.2.2.2.1
  have c41864 := (publicBatchWrapper86_copies1308 a h).2.2.2.2.2.2.2.2.1
  have e_666_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row666 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_666_12
  simp only [← c41862, ← c41863, ← c41864] at e_666_12
  have hr := e_666_12
  linear_combination hr

theorem publicBatchWrapper86_f9580 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 666 55) = a (.wire 42 71) * a (.virt 8306) := by
  have c41865 := (publicBatchWrapper86_copies1308 a h).2.2.2.2.2.2.2.2.2.1
  have c41866 := (publicBatchWrapper86_copies1308 a h).2.2.2.2.2.2.2.2.2.2.1
  have c41867 := (publicBatchWrapper86_copies1308 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_666_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row666 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_666_13
  simp only [← c41865, ← c41866, ← c41867] at e_666_13
  have hr := e_666_13
  linear_combination hr

theorem publicBatchWrapper86_f9581 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 666 59) = a (.wire 42 71) * a (.virt 8307) := by
  have c41868 := (publicBatchWrapper86_copies1308 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41869 := (publicBatchWrapper86_copies1308 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41870 := (publicBatchWrapper86_copies1308 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_666_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row666 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_666_14
  simp only [← c41868, ← c41869, ← c41870] at e_666_14
  have hr := e_666_14
  linear_combination hr

theorem publicBatchWrapper86_f9582 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 666 63) = a (.wire 42 71) * a (.virt 8308) := by
  have c41871 := (publicBatchWrapper86_copies1308 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41872 := (publicBatchWrapper86_copies1308 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41873 := (publicBatchWrapper86_copies1308 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_666_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row666 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_666_15
  simp only [← c41871, ← c41872, ← c41873] at e_666_15
  have hr := e_666_15
  linear_combination hr

theorem publicBatchWrapper86_f9583 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 666 67) = a (.wire 42 71) * a (.virt 8309) := by
  have c41874 := (publicBatchWrapper86_copies1308 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41875 := (publicBatchWrapper86_copies1308 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41876 := (publicBatchWrapper86_copies1308 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_666_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row666 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_666_16
  simp only [← c41874, ← c41875, ← c41876] at e_666_16
  have hr := e_666_16
  linear_combination hr

theorem publicBatchWrapper86_f9584 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 666 71) = a (.wire 42 71) * a (.virt 8310) := by
  have c41877 := (publicBatchWrapper86_copies1308 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41878 := (publicBatchWrapper86_copies1308 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41879 := (publicBatchWrapper86_copies1308 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_666_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row666 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_666_17
  simp only [← c41877, ← c41878, ← c41879] at e_666_17
  have hr := e_666_17
  linear_combination hr

theorem publicBatchWrapper86_f9585 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 666 75) = a (.wire 42 71) * a (.virt 8311) := by
  have c41880 := (publicBatchWrapper86_copies1308 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41881 := (publicBatchWrapper86_copies1308 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41882 := (publicBatchWrapper86_copies1308 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_666_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row666 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_666_18
  simp only [← c41880, ← c41881, ← c41882] at e_666_18
  have hr := e_666_18
  linear_combination hr

theorem publicBatchWrapper86_f9586 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 666 79) = a (.wire 42 71) * a (.virt 8312) := by
  have c41883 := (publicBatchWrapper86_copies1308 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41884 := (publicBatchWrapper86_copies1308 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41885 := (publicBatchWrapper86_copies1308 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_666_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row666 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_666_19
  simp only [← c41883, ← c41884, ← c41885] at e_666_19
  have hr := e_666_19
  linear_combination hr

theorem publicBatchWrapper86_f9587 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 667 3) = a (.wire 42 71) * a (.virt 8313) := by
  have c41886 := (publicBatchWrapper86_copies1308 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41887 := (publicBatchWrapper86_copies1308 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c41888 := (publicBatchWrapper86_copies1309 a h).1
  have e_667_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row667 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_667_0
  simp only [← c41886, ← c41887, ← c41888] at e_667_0
  have hr := e_667_0
  linear_combination hr

theorem publicBatchWrapper86_f9588 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 667 7) = a (.wire 42 71) * a (.virt 8314) := by
  have c41889 := (publicBatchWrapper86_copies1309 a h).2.1
  have c41890 := (publicBatchWrapper86_copies1309 a h).2.2.1
  have c41891 := (publicBatchWrapper86_copies1309 a h).2.2.2.1
  have e_667_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row667 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_667_1
  simp only [← c41889, ← c41890, ← c41891] at e_667_1
  have hr := e_667_1
  linear_combination hr

theorem publicBatchWrapper86_f9589 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 667 11) = a (.wire 42 71) * a (.virt 8315) := by
  have c41892 := (publicBatchWrapper86_copies1309 a h).2.2.2.2.1
  have c41893 := (publicBatchWrapper86_copies1309 a h).2.2.2.2.2.1
  have c41894 := (publicBatchWrapper86_copies1309 a h).2.2.2.2.2.2.1
  have e_667_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row667 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_667_2
  simp only [← c41892, ← c41893, ← c41894] at e_667_2
  have hr := e_667_2
  linear_combination hr

theorem publicBatchWrapper86_f9590 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 667 15) = a (.wire 42 71) * a (.virt 8316) := by
  have c41895 := (publicBatchWrapper86_copies1309 a h).2.2.2.2.2.2.2.1
  have c41896 := (publicBatchWrapper86_copies1309 a h).2.2.2.2.2.2.2.2.1
  have c41897 := (publicBatchWrapper86_copies1309 a h).2.2.2.2.2.2.2.2.2.1
  have e_667_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row667 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_667_3
  simp only [← c41895, ← c41896, ← c41897] at e_667_3
  have hr := e_667_3
  linear_combination hr

theorem publicBatchWrapper86_f9591 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 667 19) = a (.wire 42 71) * a (.virt 8317) := by
  have c41898 := (publicBatchWrapper86_copies1309 a h).2.2.2.2.2.2.2.2.2.2.1
  have c41899 := (publicBatchWrapper86_copies1309 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c41900 := (publicBatchWrapper86_copies1309 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_667_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row667 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_667_4
  simp only [← c41898, ← c41899, ← c41900] at e_667_4
  have hr := e_667_4
  linear_combination hr

theorem publicBatchWrapper86_f9592 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 667 23) = a (.wire 42 71) * a (.virt 8318) := by
  have c41901 := (publicBatchWrapper86_copies1309 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41902 := (publicBatchWrapper86_copies1309 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41903 := (publicBatchWrapper86_copies1309 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_667_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row667 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_667_5
  simp only [← c41901, ← c41902, ← c41903] at e_667_5
  have hr := e_667_5
  linear_combination hr

theorem publicBatchWrapper86_f9593 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 667 27) = a (.wire 42 71) * a (.virt 8319) := by
  have c41904 := (publicBatchWrapper86_copies1309 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41905 := (publicBatchWrapper86_copies1309 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41906 := (publicBatchWrapper86_copies1309 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_667_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row667 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_667_6
  simp only [← c41904, ← c41905, ← c41906] at e_667_6
  have hr := e_667_6
  linear_combination hr

theorem publicBatchWrapper86_f9594 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 667 31) = a (.wire 42 71) * a (.virt 8320) := by
  have c41907 := (publicBatchWrapper86_copies1309 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41908 := (publicBatchWrapper86_copies1309 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41909 := (publicBatchWrapper86_copies1309 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_667_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row667 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_667_7
  simp only [← c41907, ← c41908, ← c41909] at e_667_7
  have hr := e_667_7
  linear_combination hr

theorem publicBatchWrapper86_f9595 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 667 35) = a (.wire 42 71) * a (.virt 8321) := by
  have c41910 := (publicBatchWrapper86_copies1309 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41911 := (publicBatchWrapper86_copies1309 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41912 := (publicBatchWrapper86_copies1309 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_667_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row667 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_667_8
  simp only [← c41910, ← c41911, ← c41912] at e_667_8
  have hr := e_667_8
  linear_combination hr

theorem publicBatchWrapper86_f9596 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 667 39) = a (.wire 42 71) * a (.virt 8322) := by
  have c41913 := (publicBatchWrapper86_copies1309 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41914 := (publicBatchWrapper86_copies1309 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41915 := (publicBatchWrapper86_copies1309 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_667_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row667 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_667_9
  simp only [← c41913, ← c41914, ← c41915] at e_667_9
  have hr := e_667_9
  linear_combination hr

theorem publicBatchWrapper86_f9597 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 667 43) = a (.wire 42 71) * a (.virt 8323) := by
  have c41916 := (publicBatchWrapper86_copies1309 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41917 := (publicBatchWrapper86_copies1309 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41918 := (publicBatchWrapper86_copies1309 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_667_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row667 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_667_10
  simp only [← c41916, ← c41917, ← c41918] at e_667_10
  have hr := e_667_10
  linear_combination hr

theorem publicBatchWrapper86_f9598 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 667 47) = a (.wire 42 71) * a (.virt 8324) := by
  have c41919 := (publicBatchWrapper86_copies1309 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c41920 := (publicBatchWrapper86_copies1310 a h).1
  have c41921 := (publicBatchWrapper86_copies1310 a h).2.1
  have e_667_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row667 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_667_11
  simp only [← c41919, ← c41920, ← c41921] at e_667_11
  have hr := e_667_11
  linear_combination hr

theorem publicBatchWrapper86_f9599 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 667 51) = a (.wire 42 71) * a (.virt 8325) := by
  have c41922 := (publicBatchWrapper86_copies1310 a h).2.2.1
  have c41923 := (publicBatchWrapper86_copies1310 a h).2.2.2.1
  have c41924 := (publicBatchWrapper86_copies1310 a h).2.2.2.2.1
  have e_667_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row667 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_667_12
  simp only [← c41922, ← c41923, ← c41924] at e_667_12
  have hr := e_667_12
  linear_combination hr

theorem publicBatchWrapper86_f9600 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 667 55) = a (.wire 42 71) * a (.virt 8326) := by
  have c41925 := (publicBatchWrapper86_copies1310 a h).2.2.2.2.2.1
  have c41926 := (publicBatchWrapper86_copies1310 a h).2.2.2.2.2.2.1
  have c41927 := (publicBatchWrapper86_copies1310 a h).2.2.2.2.2.2.2.1
  have e_667_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row667 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_667_13
  simp only [← c41925, ← c41926, ← c41927] at e_667_13
  have hr := e_667_13
  linear_combination hr

theorem publicBatchWrapper86_f9601 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 667 59) = a (.wire 42 71) * a (.virt 8327) := by
  have c41928 := (publicBatchWrapper86_copies1310 a h).2.2.2.2.2.2.2.2.1
  have c41929 := (publicBatchWrapper86_copies1310 a h).2.2.2.2.2.2.2.2.2.1
  have c41930 := (publicBatchWrapper86_copies1310 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_667_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row667 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_667_14
  simp only [← c41928, ← c41929, ← c41930] at e_667_14
  have hr := e_667_14
  linear_combination hr

theorem publicBatchWrapper86_f9602 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 667 63) = a (.wire 42 71) * a (.virt 8328) := by
  have c41931 := (publicBatchWrapper86_copies1310 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c41932 := (publicBatchWrapper86_copies1310 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41933 := (publicBatchWrapper86_copies1310 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_667_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row667 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_667_15
  simp only [← c41931, ← c41932, ← c41933] at e_667_15
  have hr := e_667_15
  linear_combination hr

theorem publicBatchWrapper86_f9603 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 667 67) = a (.wire 42 71) * a (.virt 8329) := by
  have c41934 := (publicBatchWrapper86_copies1310 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41935 := (publicBatchWrapper86_copies1310 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41936 := (publicBatchWrapper86_copies1310 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_667_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row667 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_667_16
  simp only [← c41934, ← c41935, ← c41936] at e_667_16
  have hr := e_667_16
  linear_combination hr

theorem publicBatchWrapper86_f9604 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 667 71) = a (.wire 42 71) * a (.virt 8330) := by
  have c41937 := (publicBatchWrapper86_copies1310 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41938 := (publicBatchWrapper86_copies1310 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41939 := (publicBatchWrapper86_copies1310 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_667_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row667 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_667_17
  simp only [← c41937, ← c41938, ← c41939] at e_667_17
  have hr := e_667_17
  linear_combination hr

theorem publicBatchWrapper86_f9605 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 667 75) = a (.wire 42 71) * a (.virt 8331) := by
  have c41940 := (publicBatchWrapper86_copies1310 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41941 := (publicBatchWrapper86_copies1310 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41942 := (publicBatchWrapper86_copies1310 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_667_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row667 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_667_18
  simp only [← c41940, ← c41941, ← c41942] at e_667_18
  have hr := e_667_18
  linear_combination hr

theorem publicBatchWrapper86_f9606 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 667 79) = a (.wire 42 71) * a (.virt 8332) := by
  have c41943 := (publicBatchWrapper86_copies1310 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41944 := (publicBatchWrapper86_copies1310 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41945 := (publicBatchWrapper86_copies1310 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_667_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row667 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_667_19
  simp only [← c41943, ← c41944, ← c41945] at e_667_19
  have hr := e_667_19
  linear_combination hr

theorem publicBatchWrapper86_f9607 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 668 3) = a (.wire 42 71) * a (.virt 8333) := by
  have c41946 := (publicBatchWrapper86_copies1310 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41947 := (publicBatchWrapper86_copies1310 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41948 := (publicBatchWrapper86_copies1310 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_668_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row668 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_668_0
  simp only [← c41946, ← c41947, ← c41948] at e_668_0
  have hr := e_668_0
  linear_combination hr

theorem publicBatchWrapper86_f9608 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 668 7) = a (.wire 42 71) * a (.virt 8334) := by
  have c41949 := (publicBatchWrapper86_copies1310 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41950 := (publicBatchWrapper86_copies1310 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41951 := (publicBatchWrapper86_copies1310 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_668_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row668 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_668_1
  simp only [← c41949, ← c41950, ← c41951] at e_668_1
  have hr := e_668_1
  linear_combination hr

theorem publicBatchWrapper86_f9609 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 668 11) = a (.wire 42 71) * a (.virt 8335) := by
  have c41952 := (publicBatchWrapper86_copies1311 a h).1
  have c41953 := (publicBatchWrapper86_copies1311 a h).2.1
  have c41954 := (publicBatchWrapper86_copies1311 a h).2.2.1
  have e_668_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row668 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_668_2
  simp only [← c41952, ← c41953, ← c41954] at e_668_2
  have hr := e_668_2
  linear_combination hr

theorem publicBatchWrapper86_f9610 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 668 15) = a (.wire 42 71) * a (.virt 8336) := by
  have c41955 := (publicBatchWrapper86_copies1311 a h).2.2.2.1
  have c41956 := (publicBatchWrapper86_copies1311 a h).2.2.2.2.1
  have c41957 := (publicBatchWrapper86_copies1311 a h).2.2.2.2.2.1
  have e_668_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row668 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_668_3
  simp only [← c41955, ← c41956, ← c41957] at e_668_3
  have hr := e_668_3
  linear_combination hr

theorem publicBatchWrapper86_f9611 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 668 19) = a (.wire 42 71) * a (.virt 8337) := by
  have c41958 := (publicBatchWrapper86_copies1311 a h).2.2.2.2.2.2.1
  have c41959 := (publicBatchWrapper86_copies1311 a h).2.2.2.2.2.2.2.1
  have c41960 := (publicBatchWrapper86_copies1311 a h).2.2.2.2.2.2.2.2.1
  have e_668_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row668 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_668_4
  simp only [← c41958, ← c41959, ← c41960] at e_668_4
  have hr := e_668_4
  linear_combination hr

theorem publicBatchWrapper86_f9612 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 668 23) = a (.wire 42 71) * a (.virt 8338) := by
  have c41961 := (publicBatchWrapper86_copies1311 a h).2.2.2.2.2.2.2.2.2.1
  have c41962 := (publicBatchWrapper86_copies1311 a h).2.2.2.2.2.2.2.2.2.2.1
  have c41963 := (publicBatchWrapper86_copies1311 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_668_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row668 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_668_5
  simp only [← c41961, ← c41962, ← c41963] at e_668_5
  have hr := e_668_5
  linear_combination hr

theorem publicBatchWrapper86_f9613 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 668 27) = a (.wire 42 71) * a (.virt 8339) := by
  have c41964 := (publicBatchWrapper86_copies1311 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41965 := (publicBatchWrapper86_copies1311 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41966 := (publicBatchWrapper86_copies1311 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_668_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row668 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_668_6
  simp only [← c41964, ← c41965, ← c41966] at e_668_6
  have hr := e_668_6
  linear_combination hr

theorem publicBatchWrapper86_f9614 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 668 31) = a (.wire 42 71) * a (.virt 8340) := by
  have c41967 := (publicBatchWrapper86_copies1311 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41968 := (publicBatchWrapper86_copies1311 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41969 := (publicBatchWrapper86_copies1311 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_668_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row668 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_668_7
  simp only [← c41967, ← c41968, ← c41969] at e_668_7
  have hr := e_668_7
  linear_combination hr

theorem publicBatchWrapper86_f9615 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 668 35) = a (.wire 42 71) * a (.virt 8341) := by
  have c41970 := (publicBatchWrapper86_copies1311 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41971 := (publicBatchWrapper86_copies1311 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41972 := (publicBatchWrapper86_copies1311 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_668_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row668 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_668_8
  simp only [← c41970, ← c41971, ← c41972] at e_668_8
  have hr := e_668_8
  linear_combination hr

theorem publicBatchWrapper86_f9616 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 668 39) = a (.wire 42 71) * a (.virt 8342) := by
  have c41973 := (publicBatchWrapper86_copies1311 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41974 := (publicBatchWrapper86_copies1311 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41975 := (publicBatchWrapper86_copies1311 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_668_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row668 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_668_9
  simp only [← c41973, ← c41974, ← c41975] at e_668_9
  have hr := e_668_9
  linear_combination hr

theorem publicBatchWrapper86_f9617 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 668 43) = a (.wire 42 71) * a (.virt 8343) := by
  have c41976 := (publicBatchWrapper86_copies1311 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41977 := (publicBatchWrapper86_copies1311 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41978 := (publicBatchWrapper86_copies1311 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_668_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row668 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_668_10
  simp only [← c41976, ← c41977, ← c41978] at e_668_10
  have hr := e_668_10
  linear_combination hr

theorem publicBatchWrapper86_f9618 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 668 47) = a (.wire 42 71) * a (.virt 8344) := by
  have c41979 := (publicBatchWrapper86_copies1311 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41980 := (publicBatchWrapper86_copies1311 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41981 := (publicBatchWrapper86_copies1311 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_668_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row668 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_668_11
  simp only [← c41979, ← c41980, ← c41981] at e_668_11
  have hr := e_668_11
  linear_combination hr

theorem publicBatchWrapper86_f9619 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 668 51) = a (.wire 42 71) * a (.virt 8345) := by
  have c41982 := (publicBatchWrapper86_copies1311 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41983 := (publicBatchWrapper86_copies1311 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c41984 := (publicBatchWrapper86_copies1312 a h).1
  have e_668_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row668 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_668_12
  simp only [← c41982, ← c41983, ← c41984] at e_668_12
  have hr := e_668_12
  linear_combination hr

theorem publicBatchWrapper86_f9620 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 668 55) = a (.wire 42 71) * a (.virt 8346) := by
  have c41985 := (publicBatchWrapper86_copies1312 a h).2.1
  have c41986 := (publicBatchWrapper86_copies1312 a h).2.2.1
  have c41987 := (publicBatchWrapper86_copies1312 a h).2.2.2.1
  have e_668_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row668 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_668_13
  simp only [← c41985, ← c41986, ← c41987] at e_668_13
  have hr := e_668_13
  linear_combination hr

theorem publicBatchWrapper86_f9621 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 668 59) = a (.wire 42 71) * a (.virt 8347) := by
  have c41988 := (publicBatchWrapper86_copies1312 a h).2.2.2.2.1
  have c41989 := (publicBatchWrapper86_copies1312 a h).2.2.2.2.2.1
  have c41990 := (publicBatchWrapper86_copies1312 a h).2.2.2.2.2.2.1
  have e_668_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row668 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_668_14
  simp only [← c41988, ← c41989, ← c41990] at e_668_14
  have hr := e_668_14
  linear_combination hr

theorem publicBatchWrapper86_f9622 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 668 63) = a (.wire 42 71) * a (.virt 8348) := by
  have c41991 := (publicBatchWrapper86_copies1312 a h).2.2.2.2.2.2.2.1
  have c41992 := (publicBatchWrapper86_copies1312 a h).2.2.2.2.2.2.2.2.1
  have c41993 := (publicBatchWrapper86_copies1312 a h).2.2.2.2.2.2.2.2.2.1
  have e_668_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row668 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_668_15
  simp only [← c41991, ← c41992, ← c41993] at e_668_15
  have hr := e_668_15
  linear_combination hr

theorem publicBatchWrapper86_f9623 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 668 67) = a (.wire 42 71) * a (.virt 8349) := by
  have c41994 := (publicBatchWrapper86_copies1312 a h).2.2.2.2.2.2.2.2.2.2.1
  have c41995 := (publicBatchWrapper86_copies1312 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c41996 := (publicBatchWrapper86_copies1312 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_668_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row668 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_668_16
  simp only [← c41994, ← c41995, ← c41996] at e_668_16
  have hr := e_668_16
  linear_combination hr

theorem publicBatchWrapper86_f9624 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 668 71) = a (.wire 42 71) * a (.virt 8350) := by
  have c41997 := (publicBatchWrapper86_copies1312 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41998 := (publicBatchWrapper86_copies1312 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c41999 := (publicBatchWrapper86_copies1312 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_668_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row668 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_668_17
  simp only [← c41997, ← c41998, ← c41999] at e_668_17
  have hr := e_668_17
  linear_combination hr

theorem publicBatchWrapper86_f9625 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 668 75) = a (.wire 42 71) * a (.virt 8351) := by
  have c42000 := (publicBatchWrapper86_copies1312 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42001 := (publicBatchWrapper86_copies1312 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42002 := (publicBatchWrapper86_copies1312 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_668_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row668 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_668_18
  simp only [← c42000, ← c42001, ← c42002] at e_668_18
  have hr := e_668_18
  linear_combination hr

theorem publicBatchWrapper86_f9626 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 668 79) = a (.wire 42 71) * a (.virt 8352) := by
  have c42003 := (publicBatchWrapper86_copies1312 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42004 := (publicBatchWrapper86_copies1312 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42005 := (publicBatchWrapper86_copies1312 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_668_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row668 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_668_19
  simp only [← c42003, ← c42004, ← c42005] at e_668_19
  have hr := e_668_19
  linear_combination hr

theorem publicBatchWrapper86_f9627 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 669 3) = a (.wire 42 71) * a (.virt 8353) := by
  have c42006 := (publicBatchWrapper86_copies1312 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42007 := (publicBatchWrapper86_copies1312 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42008 := (publicBatchWrapper86_copies1312 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_669_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row669 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_669_0
  simp only [← c42006, ← c42007, ← c42008] at e_669_0
  have hr := e_669_0
  linear_combination hr

theorem publicBatchWrapper86_f9628 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 669 7) = a (.wire 42 71) * a (.virt 8354) := by
  have c42009 := (publicBatchWrapper86_copies1312 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42010 := (publicBatchWrapper86_copies1312 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42011 := (publicBatchWrapper86_copies1312 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_669_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row669 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_669_1
  simp only [← c42009, ← c42010, ← c42011] at e_669_1
  have hr := e_669_1
  linear_combination hr

theorem publicBatchWrapper86_f9629 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 669 11) = a (.wire 42 71) * a (.virt 8355) := by
  have c42012 := (publicBatchWrapper86_copies1312 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42013 := (publicBatchWrapper86_copies1312 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42014 := (publicBatchWrapper86_copies1312 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_669_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row669 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_669_2
  simp only [← c42012, ← c42013, ← c42014] at e_669_2
  have hr := e_669_2
  linear_combination hr

theorem publicBatchWrapper86_f9630 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 669 15) = a (.wire 42 71) * a (.virt 8356) := by
  have c42015 := (publicBatchWrapper86_copies1312 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c42016 := (publicBatchWrapper86_copies1313 a h).1
  have c42017 := (publicBatchWrapper86_copies1313 a h).2.1
  have e_669_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row669 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_669_3
  simp only [← c42015, ← c42016, ← c42017] at e_669_3
  have hr := e_669_3
  linear_combination hr

theorem publicBatchWrapper86_f9631 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 669 19) = a (.wire 42 71) * a (.virt 8357) := by
  have c42018 := (publicBatchWrapper86_copies1313 a h).2.2.1
  have c42019 := (publicBatchWrapper86_copies1313 a h).2.2.2.1
  have c42020 := (publicBatchWrapper86_copies1313 a h).2.2.2.2.1
  have e_669_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row669 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_669_4
  simp only [← c42018, ← c42019, ← c42020] at e_669_4
  have hr := e_669_4
  linear_combination hr

theorem publicBatchWrapper86_f9632 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 669 23) = a (.wire 42 71) * a (.virt 8358) := by
  have c42021 := (publicBatchWrapper86_copies1313 a h).2.2.2.2.2.1
  have c42022 := (publicBatchWrapper86_copies1313 a h).2.2.2.2.2.2.1
  have c42023 := (publicBatchWrapper86_copies1313 a h).2.2.2.2.2.2.2.1
  have e_669_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row669 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_669_5
  simp only [← c42021, ← c42022, ← c42023] at e_669_5
  have hr := e_669_5
  linear_combination hr

theorem publicBatchWrapper86_f9633 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 669 27) = a (.wire 42 71) * a (.virt 8359) := by
  have c42024 := (publicBatchWrapper86_copies1313 a h).2.2.2.2.2.2.2.2.1
  have c42025 := (publicBatchWrapper86_copies1313 a h).2.2.2.2.2.2.2.2.2.1
  have c42026 := (publicBatchWrapper86_copies1313 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_669_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row669 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_669_6
  simp only [← c42024, ← c42025, ← c42026] at e_669_6
  have hr := e_669_6
  linear_combination hr

theorem publicBatchWrapper86_f9634 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 669 31) = a (.wire 42 71) * a (.virt 8360) := by
  have c42027 := (publicBatchWrapper86_copies1313 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c42028 := (publicBatchWrapper86_copies1313 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42029 := (publicBatchWrapper86_copies1313 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_669_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row669 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_669_7
  simp only [← c42027, ← c42028, ← c42029] at e_669_7
  have hr := e_669_7
  linear_combination hr

theorem publicBatchWrapper86_f9635 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 669 35) = a (.wire 42 71) * a (.virt 8361) := by
  have c42030 := (publicBatchWrapper86_copies1313 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42031 := (publicBatchWrapper86_copies1313 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42032 := (publicBatchWrapper86_copies1313 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_669_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row669 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_669_8
  simp only [← c42030, ← c42031, ← c42032] at e_669_8
  have hr := e_669_8
  linear_combination hr

theorem publicBatchWrapper86_f9636 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 669 39) = a (.wire 42 71) * a (.virt 8362) := by
  have c42033 := (publicBatchWrapper86_copies1313 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42034 := (publicBatchWrapper86_copies1313 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42035 := (publicBatchWrapper86_copies1313 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_669_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row669 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_669_9
  simp only [← c42033, ← c42034, ← c42035] at e_669_9
  have hr := e_669_9
  linear_combination hr

theorem publicBatchWrapper86_f9637 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 669 43) = a (.wire 42 71) * a (.virt 8363) := by
  have c42036 := (publicBatchWrapper86_copies1313 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42037 := (publicBatchWrapper86_copies1313 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42038 := (publicBatchWrapper86_copies1313 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_669_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row669 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_669_10
  simp only [← c42036, ← c42037, ← c42038] at e_669_10
  have hr := e_669_10
  linear_combination hr

theorem publicBatchWrapper86_f9638 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 669 47) = a (.wire 42 71) * a (.virt 8364) := by
  have c42039 := (publicBatchWrapper86_copies1313 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42040 := (publicBatchWrapper86_copies1313 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42041 := (publicBatchWrapper86_copies1313 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_669_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row669 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_669_11
  simp only [← c42039, ← c42040, ← c42041] at e_669_11
  have hr := e_669_11
  linear_combination hr

theorem publicBatchWrapper86_f9639 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 669 51) = a (.wire 42 71) * a (.virt 8365) := by
  have c42042 := (publicBatchWrapper86_copies1313 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42043 := (publicBatchWrapper86_copies1313 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42044 := (publicBatchWrapper86_copies1313 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_669_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row669 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_669_12
  simp only [← c42042, ← c42043, ← c42044] at e_669_12
  have hr := e_669_12
  linear_combination hr

theorem publicBatchWrapper86_f9640 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 669 55) = a (.wire 42 71) * a (.virt 8366) := by
  have c42045 := (publicBatchWrapper86_copies1313 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42046 := (publicBatchWrapper86_copies1313 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42047 := (publicBatchWrapper86_copies1313 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_669_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row669 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_669_13
  simp only [← c42045, ← c42046, ← c42047] at e_669_13
  have hr := e_669_13
  linear_combination hr

theorem publicBatchWrapper86_f9641 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 669 59) = a (.wire 42 71) * a (.virt 8367) := by
  have c42048 := (publicBatchWrapper86_copies1314 a h).1
  have c42049 := (publicBatchWrapper86_copies1314 a h).2.1
  have c42050 := (publicBatchWrapper86_copies1314 a h).2.2.1
  have e_669_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row669 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_669_14
  simp only [← c42048, ← c42049, ← c42050] at e_669_14
  have hr := e_669_14
  linear_combination hr

theorem publicBatchWrapper86_f9642 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 669 63) = a (.wire 42 71) * a (.virt 8368) := by
  have c42051 := (publicBatchWrapper86_copies1314 a h).2.2.2.1
  have c42052 := (publicBatchWrapper86_copies1314 a h).2.2.2.2.1
  have c42053 := (publicBatchWrapper86_copies1314 a h).2.2.2.2.2.1
  have e_669_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row669 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_669_15
  simp only [← c42051, ← c42052, ← c42053] at e_669_15
  have hr := e_669_15
  linear_combination hr

theorem publicBatchWrapper86_f9643 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 669 67) = a (.wire 42 71) * a (.virt 8369) := by
  have c42054 := (publicBatchWrapper86_copies1314 a h).2.2.2.2.2.2.1
  have c42055 := (publicBatchWrapper86_copies1314 a h).2.2.2.2.2.2.2.1
  have c42056 := (publicBatchWrapper86_copies1314 a h).2.2.2.2.2.2.2.2.1
  have e_669_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row669 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_669_16
  simp only [← c42054, ← c42055, ← c42056] at e_669_16
  have hr := e_669_16
  linear_combination hr

theorem publicBatchWrapper86_f9644 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 669 71) = a (.wire 44 27) * a (.virt 8410) := by
  have c42057 := (publicBatchWrapper86_copies1314 a h).2.2.2.2.2.2.2.2.2.1
  have c42058 := (publicBatchWrapper86_copies1314 a h).2.2.2.2.2.2.2.2.2.2.1
  have c42059 := (publicBatchWrapper86_copies1314 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_669_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row669 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_669_17
  simp only [← c42057, ← c42058, ← c42059] at e_669_17
  have hr := e_669_17
  linear_combination hr

theorem publicBatchWrapper86_f9645 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 669 75) = a (.wire 44 27) * a (.virt 8411) := by
  have c42060 := (publicBatchWrapper86_copies1314 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42061 := (publicBatchWrapper86_copies1314 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42062 := (publicBatchWrapper86_copies1314 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_669_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row669 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_669_18
  simp only [← c42060, ← c42061, ← c42062] at e_669_18
  have hr := e_669_18
  linear_combination hr

theorem publicBatchWrapper86_f9646 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 669 79) = a (.wire 44 27) * a (.virt 8412) := by
  have c42063 := (publicBatchWrapper86_copies1314 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42064 := (publicBatchWrapper86_copies1314 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42065 := (publicBatchWrapper86_copies1314 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_669_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row669 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_669_19
  simp only [← c42063, ← c42064, ← c42065] at e_669_19
  have hr := e_669_19
  linear_combination hr

theorem publicBatchWrapper86_f9647 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 670 3) = a (.wire 44 27) * a (.virt 8413) := by
  have c42066 := (publicBatchWrapper86_copies1314 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42067 := (publicBatchWrapper86_copies1314 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42068 := (publicBatchWrapper86_copies1314 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_670_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row670 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_670_0
  simp only [← c42066, ← c42067, ← c42068] at e_670_0
  have hr := e_670_0
  linear_combination hr

theorem publicBatchWrapper86_f9648 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 670 7) = a (.wire 44 27) * a (.virt 8414) := by
  have c42069 := (publicBatchWrapper86_copies1314 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42070 := (publicBatchWrapper86_copies1314 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42071 := (publicBatchWrapper86_copies1314 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_670_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row670 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_670_1
  simp only [← c42069, ← c42070, ← c42071] at e_670_1
  have hr := e_670_1
  linear_combination hr

theorem publicBatchWrapper86_f9649 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 670 11) = a (.wire 44 27) * a (.virt 8415) := by
  have c42072 := (publicBatchWrapper86_copies1314 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42073 := (publicBatchWrapper86_copies1314 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42074 := (publicBatchWrapper86_copies1314 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_670_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row670 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_670_2
  simp only [← c42072, ← c42073, ← c42074] at e_670_2
  have hr := e_670_2
  linear_combination hr

theorem publicBatchWrapper86_f9650 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 670 15) = a (.wire 44 27) * a (.virt 8416) := by
  have c42075 := (publicBatchWrapper86_copies1314 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42076 := (publicBatchWrapper86_copies1314 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42077 := (publicBatchWrapper86_copies1314 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_670_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row670 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_670_3
  simp only [← c42075, ← c42076, ← c42077] at e_670_3
  have hr := e_670_3
  linear_combination hr

theorem publicBatchWrapper86_f9651 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 670 19) = a (.wire 44 27) * a (.virt 8417) := by
  have c42078 := (publicBatchWrapper86_copies1314 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42079 := (publicBatchWrapper86_copies1314 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c42080 := (publicBatchWrapper86_copies1315 a h).1
  have e_670_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row670 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_670_4
  simp only [← c42078, ← c42079, ← c42080] at e_670_4
  have hr := e_670_4
  linear_combination hr

theorem publicBatchWrapper86_f9652 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 670 23) = a (.wire 44 27) * a (.virt 8418) := by
  have c42081 := (publicBatchWrapper86_copies1315 a h).2.1
  have c42082 := (publicBatchWrapper86_copies1315 a h).2.2.1
  have c42083 := (publicBatchWrapper86_copies1315 a h).2.2.2.1
  have e_670_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row670 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_670_5
  simp only [← c42081, ← c42082, ← c42083] at e_670_5
  have hr := e_670_5
  linear_combination hr

theorem publicBatchWrapper86_f9653 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 670 27) = a (.wire 44 27) * a (.virt 8419) := by
  have c42084 := (publicBatchWrapper86_copies1315 a h).2.2.2.2.1
  have c42085 := (publicBatchWrapper86_copies1315 a h).2.2.2.2.2.1
  have c42086 := (publicBatchWrapper86_copies1315 a h).2.2.2.2.2.2.1
  have e_670_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row670 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_670_6
  simp only [← c42084, ← c42085, ← c42086] at e_670_6
  have hr := e_670_6
  linear_combination hr

theorem publicBatchWrapper86_f9654 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 670 31) = a (.wire 44 27) * a (.virt 8420) := by
  have c42087 := (publicBatchWrapper86_copies1315 a h).2.2.2.2.2.2.2.1
  have c42088 := (publicBatchWrapper86_copies1315 a h).2.2.2.2.2.2.2.2.1
  have c42089 := (publicBatchWrapper86_copies1315 a h).2.2.2.2.2.2.2.2.2.1
  have e_670_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row670 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_670_7
  simp only [← c42087, ← c42088, ← c42089] at e_670_7
  have hr := e_670_7
  linear_combination hr

theorem publicBatchWrapper86_f9655 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 670 35) = a (.wire 44 27) * a (.virt 8421) := by
  have c42090 := (publicBatchWrapper86_copies1315 a h).2.2.2.2.2.2.2.2.2.2.1
  have c42091 := (publicBatchWrapper86_copies1315 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c42092 := (publicBatchWrapper86_copies1315 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_670_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row670 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_670_8
  simp only [← c42090, ← c42091, ← c42092] at e_670_8
  have hr := e_670_8
  linear_combination hr

theorem publicBatchWrapper86_f9656 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 670 39) = a (.wire 44 27) * a (.virt 8422) := by
  have c42093 := (publicBatchWrapper86_copies1315 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42094 := (publicBatchWrapper86_copies1315 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42095 := (publicBatchWrapper86_copies1315 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_670_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row670 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_670_9
  simp only [← c42093, ← c42094, ← c42095] at e_670_9
  have hr := e_670_9
  linear_combination hr

theorem publicBatchWrapper86_f9657 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 670 43) = a (.wire 44 27) * a (.virt 8423) := by
  have c42096 := (publicBatchWrapper86_copies1315 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42097 := (publicBatchWrapper86_copies1315 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42098 := (publicBatchWrapper86_copies1315 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_670_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row670 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_670_10
  simp only [← c42096, ← c42097, ← c42098] at e_670_10
  have hr := e_670_10
  linear_combination hr

theorem publicBatchWrapper86_f9658 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 670 47) = a (.wire 44 27) * a (.virt 8424) := by
  have c42099 := (publicBatchWrapper86_copies1315 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42100 := (publicBatchWrapper86_copies1315 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42101 := (publicBatchWrapper86_copies1315 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_670_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row670 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_670_11
  simp only [← c42099, ← c42100, ← c42101] at e_670_11
  have hr := e_670_11
  linear_combination hr

theorem publicBatchWrapper86_f9659 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 670 51) = a (.wire 44 27) * a (.virt 8425) := by
  have c42102 := (publicBatchWrapper86_copies1315 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42103 := (publicBatchWrapper86_copies1315 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42104 := (publicBatchWrapper86_copies1315 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_670_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row670 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_670_12
  simp only [← c42102, ← c42103, ← c42104] at e_670_12
  have hr := e_670_12
  linear_combination hr

theorem publicBatchWrapper86_f9660 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 670 55) = a (.wire 44 27) * a (.virt 8426) := by
  have c42105 := (publicBatchWrapper86_copies1315 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42106 := (publicBatchWrapper86_copies1315 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42107 := (publicBatchWrapper86_copies1315 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_670_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row670 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_670_13
  simp only [← c42105, ← c42106, ← c42107] at e_670_13
  have hr := e_670_13
  linear_combination hr

theorem publicBatchWrapper86_f9661 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 670 59) = a (.wire 44 27) * a (.virt 8427) := by
  have c42108 := (publicBatchWrapper86_copies1315 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42109 := (publicBatchWrapper86_copies1315 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42110 := (publicBatchWrapper86_copies1315 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_670_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row670 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_670_14
  simp only [← c42108, ← c42109, ← c42110] at e_670_14
  have hr := e_670_14
  linear_combination hr

theorem publicBatchWrapper86_f9662 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 670 63) = a (.wire 44 27) * a (.virt 8428) := by
  have c42111 := (publicBatchWrapper86_copies1315 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c42112 := (publicBatchWrapper86_copies1316 a h).1
  have c42113 := (publicBatchWrapper86_copies1316 a h).2.1
  have e_670_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row670 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_670_15
  simp only [← c42111, ← c42112, ← c42113] at e_670_15
  have hr := e_670_15
  linear_combination hr

theorem publicBatchWrapper86_f9663 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 670 67) = a (.wire 44 27) * a (.virt 8429) := by
  have c42114 := (publicBatchWrapper86_copies1316 a h).2.2.1
  have c42115 := (publicBatchWrapper86_copies1316 a h).2.2.2.1
  have c42116 := (publicBatchWrapper86_copies1316 a h).2.2.2.2.1
  have e_670_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row670 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_670_16
  simp only [← c42114, ← c42115, ← c42116] at e_670_16
  have hr := e_670_16
  linear_combination hr

theorem publicBatchWrapper86_f9664 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 670 71) = a (.wire 44 27) * a (.virt 8430) := by
  have c42117 := (publicBatchWrapper86_copies1316 a h).2.2.2.2.2.1
  have c42118 := (publicBatchWrapper86_copies1316 a h).2.2.2.2.2.2.1
  have c42119 := (publicBatchWrapper86_copies1316 a h).2.2.2.2.2.2.2.1
  have e_670_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row670 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_670_17
  simp only [← c42117, ← c42118, ← c42119] at e_670_17
  have hr := e_670_17
  linear_combination hr

theorem publicBatchWrapper86_f9665 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 670 75) = a (.wire 44 27) * a (.virt 8431) := by
  have c42120 := (publicBatchWrapper86_copies1316 a h).2.2.2.2.2.2.2.2.1
  have c42121 := (publicBatchWrapper86_copies1316 a h).2.2.2.2.2.2.2.2.2.1
  have c42122 := (publicBatchWrapper86_copies1316 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_670_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row670 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_670_18
  simp only [← c42120, ← c42121, ← c42122] at e_670_18
  have hr := e_670_18
  linear_combination hr

theorem publicBatchWrapper86_f9666 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 670 79) = a (.wire 44 27) * a (.virt 8432) := by
  have c42123 := (publicBatchWrapper86_copies1316 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c42124 := (publicBatchWrapper86_copies1316 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42125 := (publicBatchWrapper86_copies1316 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_670_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row670 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_670_19
  simp only [← c42123, ← c42124, ← c42125] at e_670_19
  have hr := e_670_19
  linear_combination hr

theorem publicBatchWrapper86_f9667 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 671 3) = a (.wire 44 27) * a (.virt 8433) := by
  have c42126 := (publicBatchWrapper86_copies1316 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42127 := (publicBatchWrapper86_copies1316 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42128 := (publicBatchWrapper86_copies1316 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_671_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row671 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_671_0
  simp only [← c42126, ← c42127, ← c42128] at e_671_0
  have hr := e_671_0
  linear_combination hr

theorem publicBatchWrapper86_f9668 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 671 7) = a (.wire 44 27) * a (.virt 8434) := by
  have c42129 := (publicBatchWrapper86_copies1316 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42130 := (publicBatchWrapper86_copies1316 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42131 := (publicBatchWrapper86_copies1316 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_671_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row671 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_671_1
  simp only [← c42129, ← c42130, ← c42131] at e_671_1
  have hr := e_671_1
  linear_combination hr

theorem publicBatchWrapper86_f9669 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 671 11) = a (.wire 44 27) * a (.virt 8435) := by
  have c42132 := (publicBatchWrapper86_copies1316 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42133 := (publicBatchWrapper86_copies1316 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42134 := (publicBatchWrapper86_copies1316 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_671_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row671 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_671_2
  simp only [← c42132, ← c42133, ← c42134] at e_671_2
  have hr := e_671_2
  linear_combination hr

theorem publicBatchWrapper86_f9670 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 671 15) = a (.wire 44 27) * a (.virt 8436) := by
  have c42135 := (publicBatchWrapper86_copies1316 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42136 := (publicBatchWrapper86_copies1316 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42137 := (publicBatchWrapper86_copies1316 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_671_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row671 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_671_3
  simp only [← c42135, ← c42136, ← c42137] at e_671_3
  have hr := e_671_3
  linear_combination hr

theorem publicBatchWrapper86_f9671 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 671 19) = a (.wire 44 27) * a (.virt 8437) := by
  have c42138 := (publicBatchWrapper86_copies1316 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42139 := (publicBatchWrapper86_copies1316 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42140 := (publicBatchWrapper86_copies1316 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_671_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row671 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_671_4
  simp only [← c42138, ← c42139, ← c42140] at e_671_4
  have hr := e_671_4
  linear_combination hr

theorem publicBatchWrapper86_f9672 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 671 23) = a (.wire 44 27) * a (.virt 8438) := by
  have c42141 := (publicBatchWrapper86_copies1316 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42142 := (publicBatchWrapper86_copies1316 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42143 := (publicBatchWrapper86_copies1316 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_671_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row671 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_671_5
  simp only [← c42141, ← c42142, ← c42143] at e_671_5
  have hr := e_671_5
  linear_combination hr

theorem publicBatchWrapper86_f9673 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 671 27) = a (.wire 44 27) * a (.virt 8439) := by
  have c42144 := (publicBatchWrapper86_copies1317 a h).1
  have c42145 := (publicBatchWrapper86_copies1317 a h).2.1
  have c42146 := (publicBatchWrapper86_copies1317 a h).2.2.1
  have e_671_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row671 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_671_6
  simp only [← c42144, ← c42145, ← c42146] at e_671_6
  have hr := e_671_6
  linear_combination hr

theorem publicBatchWrapper86_f9674 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 671 31) = a (.wire 44 27) * a (.virt 8440) := by
  have c42147 := (publicBatchWrapper86_copies1317 a h).2.2.2.1
  have c42148 := (publicBatchWrapper86_copies1317 a h).2.2.2.2.1
  have c42149 := (publicBatchWrapper86_copies1317 a h).2.2.2.2.2.1
  have e_671_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row671 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_671_7
  simp only [← c42147, ← c42148, ← c42149] at e_671_7
  have hr := e_671_7
  linear_combination hr

theorem publicBatchWrapper86_f9675 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 671 35) = a (.wire 44 27) * a (.virt 8441) := by
  have c42150 := (publicBatchWrapper86_copies1317 a h).2.2.2.2.2.2.1
  have c42151 := (publicBatchWrapper86_copies1317 a h).2.2.2.2.2.2.2.1
  have c42152 := (publicBatchWrapper86_copies1317 a h).2.2.2.2.2.2.2.2.1
  have e_671_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row671 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_671_8
  simp only [← c42150, ← c42151, ← c42152] at e_671_8
  have hr := e_671_8
  linear_combination hr

theorem publicBatchWrapper86_f9676 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 671 39) = a (.wire 44 27) * a (.virt 8442) := by
  have c42153 := (publicBatchWrapper86_copies1317 a h).2.2.2.2.2.2.2.2.2.1
  have c42154 := (publicBatchWrapper86_copies1317 a h).2.2.2.2.2.2.2.2.2.2.1
  have c42155 := (publicBatchWrapper86_copies1317 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_671_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row671 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_671_9
  simp only [← c42153, ← c42154, ← c42155] at e_671_9
  have hr := e_671_9
  linear_combination hr

theorem publicBatchWrapper86_f9677 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 671 43) = a (.wire 44 27) * a (.virt 8443) := by
  have c42156 := (publicBatchWrapper86_copies1317 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42157 := (publicBatchWrapper86_copies1317 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42158 := (publicBatchWrapper86_copies1317 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_671_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row671 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_671_10
  simp only [← c42156, ← c42157, ← c42158] at e_671_10
  have hr := e_671_10
  linear_combination hr

theorem publicBatchWrapper86_f9678 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 671 47) = a (.wire 44 27) * a (.virt 8444) := by
  have c42159 := (publicBatchWrapper86_copies1317 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42160 := (publicBatchWrapper86_copies1317 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42161 := (publicBatchWrapper86_copies1317 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_671_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row671 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_671_11
  simp only [← c42159, ← c42160, ← c42161] at e_671_11
  have hr := e_671_11
  linear_combination hr

theorem publicBatchWrapper86_f9679 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 671 51) = a (.wire 44 27) * a (.virt 8445) := by
  have c42162 := (publicBatchWrapper86_copies1317 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42163 := (publicBatchWrapper86_copies1317 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42164 := (publicBatchWrapper86_copies1317 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_671_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row671 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_671_12
  simp only [← c42162, ← c42163, ← c42164] at e_671_12
  have hr := e_671_12
  linear_combination hr

theorem publicBatchWrapper86_f9680 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 671 55) = a (.wire 44 27) * a (.virt 8446) := by
  have c42165 := (publicBatchWrapper86_copies1317 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42166 := (publicBatchWrapper86_copies1317 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42167 := (publicBatchWrapper86_copies1317 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_671_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row671 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_671_13
  simp only [← c42165, ← c42166, ← c42167] at e_671_13
  have hr := e_671_13
  linear_combination hr

theorem publicBatchWrapper86_f9681 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 671 59) = a (.wire 44 27) * a (.virt 8447) := by
  have c42168 := (publicBatchWrapper86_copies1317 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42169 := (publicBatchWrapper86_copies1317 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42170 := (publicBatchWrapper86_copies1317 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_671_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row671 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_671_14
  simp only [← c42168, ← c42169, ← c42170] at e_671_14
  have hr := e_671_14
  linear_combination hr

theorem publicBatchWrapper86_f9682 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 671 63) = a (.wire 44 27) * a (.virt 8448) := by
  have c42171 := (publicBatchWrapper86_copies1317 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42172 := (publicBatchWrapper86_copies1317 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42173 := (publicBatchWrapper86_copies1317 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_671_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row671 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_671_15
  simp only [← c42171, ← c42172, ← c42173] at e_671_15
  have hr := e_671_15
  linear_combination hr

theorem publicBatchWrapper86_f9683 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 671 67) = a (.wire 44 27) * a (.virt 8449) := by
  have c42174 := (publicBatchWrapper86_copies1317 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42175 := (publicBatchWrapper86_copies1317 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c42176 := (publicBatchWrapper86_copies1318 a h).1
  have e_671_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row671 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_671_16
  simp only [← c42174, ← c42175, ← c42176] at e_671_16
  have hr := e_671_16
  linear_combination hr

theorem publicBatchWrapper86_f9684 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 671 71) = a (.wire 44 27) * a (.virt 8450) := by
  have c42177 := (publicBatchWrapper86_copies1318 a h).2.1
  have c42178 := (publicBatchWrapper86_copies1318 a h).2.2.1
  have c42179 := (publicBatchWrapper86_copies1318 a h).2.2.2.1
  have e_671_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row671 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_671_17
  simp only [← c42177, ← c42178, ← c42179] at e_671_17
  have hr := e_671_17
  linear_combination hr

theorem publicBatchWrapper86_f9685 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 671 75) = a (.wire 44 27) * a (.virt 8451) := by
  have c42180 := (publicBatchWrapper86_copies1318 a h).2.2.2.2.1
  have c42181 := (publicBatchWrapper86_copies1318 a h).2.2.2.2.2.1
  have c42182 := (publicBatchWrapper86_copies1318 a h).2.2.2.2.2.2.1
  have e_671_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row671 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_671_18
  simp only [← c42180, ← c42181, ← c42182] at e_671_18
  have hr := e_671_18
  linear_combination hr

theorem publicBatchWrapper86_f9686 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 671 79) = a (.wire 44 27) * a (.virt 8452) := by
  have c42183 := (publicBatchWrapper86_copies1318 a h).2.2.2.2.2.2.2.1
  have c42184 := (publicBatchWrapper86_copies1318 a h).2.2.2.2.2.2.2.2.1
  have c42185 := (publicBatchWrapper86_copies1318 a h).2.2.2.2.2.2.2.2.2.1
  have e_671_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row671 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_671_19
  simp only [← c42183, ← c42184, ← c42185] at e_671_19
  have hr := e_671_19
  linear_combination hr

theorem publicBatchWrapper86_f9687 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 672 3) = a (.wire 44 27) * a (.virt 8453) := by
  have c42186 := (publicBatchWrapper86_copies1318 a h).2.2.2.2.2.2.2.2.2.2.1
  have c42187 := (publicBatchWrapper86_copies1318 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c42188 := (publicBatchWrapper86_copies1318 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_672_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row672 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_672_0
  simp only [← c42186, ← c42187, ← c42188] at e_672_0
  have hr := e_672_0
  linear_combination hr

theorem publicBatchWrapper86_f9688 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 672 7) = a (.wire 44 27) * a (.virt 8454) := by
  have c42189 := (publicBatchWrapper86_copies1318 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42190 := (publicBatchWrapper86_copies1318 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42191 := (publicBatchWrapper86_copies1318 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_672_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row672 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_672_1
  simp only [← c42189, ← c42190, ← c42191] at e_672_1
  have hr := e_672_1
  linear_combination hr

theorem publicBatchWrapper86_f9689 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 672 11) = a (.wire 44 27) * a (.virt 8455) := by
  have c42192 := (publicBatchWrapper86_copies1318 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42193 := (publicBatchWrapper86_copies1318 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42194 := (publicBatchWrapper86_copies1318 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_672_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row672 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_672_2
  simp only [← c42192, ← c42193, ← c42194] at e_672_2
  have hr := e_672_2
  linear_combination hr

theorem publicBatchWrapper86_f9690 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 672 15) = a (.wire 44 27) * a (.virt 8456) := by
  have c42195 := (publicBatchWrapper86_copies1318 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42196 := (publicBatchWrapper86_copies1318 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42197 := (publicBatchWrapper86_copies1318 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_672_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row672 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_672_3
  simp only [← c42195, ← c42196, ← c42197] at e_672_3
  have hr := e_672_3
  linear_combination hr

theorem publicBatchWrapper86_f9691 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 672 19) = a (.wire 44 27) * a (.virt 8457) := by
  have c42198 := (publicBatchWrapper86_copies1318 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42199 := (publicBatchWrapper86_copies1318 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42200 := (publicBatchWrapper86_copies1318 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_672_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row672 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_672_4
  simp only [← c42198, ← c42199, ← c42200] at e_672_4
  have hr := e_672_4
  linear_combination hr

theorem publicBatchWrapper86_f9692 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 672 23) = a (.wire 44 27) * a (.virt 8458) := by
  have c42201 := (publicBatchWrapper86_copies1318 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42202 := (publicBatchWrapper86_copies1318 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42203 := (publicBatchWrapper86_copies1318 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_672_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row672 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_672_5
  simp only [← c42201, ← c42202, ← c42203] at e_672_5
  have hr := e_672_5
  linear_combination hr

theorem publicBatchWrapper86_f9693 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 672 27) = a (.wire 44 27) * a (.virt 8459) := by
  have c42204 := (publicBatchWrapper86_copies1318 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42205 := (publicBatchWrapper86_copies1318 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42206 := (publicBatchWrapper86_copies1318 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_672_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row672 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_672_6
  simp only [← c42204, ← c42205, ← c42206] at e_672_6
  have hr := e_672_6
  linear_combination hr

theorem publicBatchWrapper86_f9694 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 672 31) = a (.wire 44 27) * a (.virt 8460) := by
  have c42207 := (publicBatchWrapper86_copies1318 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c42208 := (publicBatchWrapper86_copies1319 a h).1
  have c42209 := (publicBatchWrapper86_copies1319 a h).2.1
  have e_672_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row672 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_672_7
  simp only [← c42207, ← c42208, ← c42209] at e_672_7
  have hr := e_672_7
  linear_combination hr

theorem publicBatchWrapper86_f9695 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 672 35) = a (.wire 44 27) * a (.virt 8461) := by
  have c42210 := (publicBatchWrapper86_copies1319 a h).2.2.1
  have c42211 := (publicBatchWrapper86_copies1319 a h).2.2.2.1
  have c42212 := (publicBatchWrapper86_copies1319 a h).2.2.2.2.1
  have e_672_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row672 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_672_8
  simp only [← c42210, ← c42211, ← c42212] at e_672_8
  have hr := e_672_8
  linear_combination hr

theorem publicBatchWrapper86_f9696 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 672 39) = a (.wire 44 27) * a (.virt 8462) := by
  have c42213 := (publicBatchWrapper86_copies1319 a h).2.2.2.2.2.1
  have c42214 := (publicBatchWrapper86_copies1319 a h).2.2.2.2.2.2.1
  have c42215 := (publicBatchWrapper86_copies1319 a h).2.2.2.2.2.2.2.1
  have e_672_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row672 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_672_9
  simp only [← c42213, ← c42214, ← c42215] at e_672_9
  have hr := e_672_9
  linear_combination hr

theorem publicBatchWrapper86_f9697 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 672 43) = a (.wire 44 27) * a (.virt 8463) := by
  have c42216 := (publicBatchWrapper86_copies1319 a h).2.2.2.2.2.2.2.2.1
  have c42217 := (publicBatchWrapper86_copies1319 a h).2.2.2.2.2.2.2.2.2.1
  have c42218 := (publicBatchWrapper86_copies1319 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_672_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row672 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_672_10
  simp only [← c42216, ← c42217, ← c42218] at e_672_10
  have hr := e_672_10
  linear_combination hr

theorem publicBatchWrapper86_f9698 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 672 47) = a (.wire 44 27) * a (.virt 8464) := by
  have c42219 := (publicBatchWrapper86_copies1319 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c42220 := (publicBatchWrapper86_copies1319 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42221 := (publicBatchWrapper86_copies1319 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_672_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row672 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_672_11
  simp only [← c42219, ← c42220, ← c42221] at e_672_11
  have hr := e_672_11
  linear_combination hr

theorem publicBatchWrapper86_f9699 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 672 51) = a (.wire 44 27) * a (.virt 8465) := by
  have c42222 := (publicBatchWrapper86_copies1319 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42223 := (publicBatchWrapper86_copies1319 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42224 := (publicBatchWrapper86_copies1319 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_672_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row672 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_672_12
  simp only [← c42222, ← c42223, ← c42224] at e_672_12
  have hr := e_672_12
  linear_combination hr

theorem publicBatchWrapper86_f9700 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 672 55) = a (.wire 44 27) * a (.virt 8466) := by
  have c42225 := (publicBatchWrapper86_copies1319 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42226 := (publicBatchWrapper86_copies1319 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42227 := (publicBatchWrapper86_copies1319 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_672_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row672 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_672_13
  simp only [← c42225, ← c42226, ← c42227] at e_672_13
  have hr := e_672_13
  linear_combination hr

theorem publicBatchWrapper86_f9701 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 672 59) = a (.wire 44 27) * a (.virt 8467) := by
  have c42228 := (publicBatchWrapper86_copies1319 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42229 := (publicBatchWrapper86_copies1319 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42230 := (publicBatchWrapper86_copies1319 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_672_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row672 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_672_14
  simp only [← c42228, ← c42229, ← c42230] at e_672_14
  have hr := e_672_14
  linear_combination hr

theorem publicBatchWrapper86_f9702 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 672 63) = a (.wire 44 27) * a (.virt 8468) := by
  have c42231 := (publicBatchWrapper86_copies1319 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42232 := (publicBatchWrapper86_copies1319 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42233 := (publicBatchWrapper86_copies1319 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_672_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row672 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_672_15
  simp only [← c42231, ← c42232, ← c42233] at e_672_15
  have hr := e_672_15
  linear_combination hr

theorem publicBatchWrapper86_f9703 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 672 67) = a (.wire 44 27) * a (.virt 8469) := by
  have c42234 := (publicBatchWrapper86_copies1319 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42235 := (publicBatchWrapper86_copies1319 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42236 := (publicBatchWrapper86_copies1319 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_672_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row672 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_672_16
  simp only [← c42234, ← c42235, ← c42236] at e_672_16
  have hr := e_672_16
  linear_combination hr

theorem publicBatchWrapper86_f9704 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 672 71) = a (.wire 44 27) * a (.virt 8470) := by
  have c42237 := (publicBatchWrapper86_copies1319 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42238 := (publicBatchWrapper86_copies1319 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42239 := (publicBatchWrapper86_copies1319 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_672_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row672 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_672_17
  simp only [← c42237, ← c42238, ← c42239] at e_672_17
  have hr := e_672_17
  linear_combination hr

theorem publicBatchWrapper86_f9705 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 672 75) = a (.wire 44 27) * a (.virt 8471) := by
  have c42240 := (publicBatchWrapper86_copies1320 a h).1
  have c42241 := (publicBatchWrapper86_copies1320 a h).2.1
  have c42242 := (publicBatchWrapper86_copies1320 a h).2.2.1
  have e_672_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row672 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_672_18
  simp only [← c42240, ← c42241, ← c42242] at e_672_18
  have hr := e_672_18
  linear_combination hr

theorem publicBatchWrapper86_f9706 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 672 79) = a (.wire 44 27) * a (.virt 8472) := by
  have c42243 := (publicBatchWrapper86_copies1320 a h).2.2.2.1
  have c42244 := (publicBatchWrapper86_copies1320 a h).2.2.2.2.1
  have c42245 := (publicBatchWrapper86_copies1320 a h).2.2.2.2.2.1
  have e_672_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row672 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_672_19
  simp only [← c42243, ← c42244, ← c42245] at e_672_19
  have hr := e_672_19
  linear_combination hr

theorem publicBatchWrapper86_f9707 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 673 3) = a (.wire 44 27) * a (.virt 8473) := by
  have c42246 := (publicBatchWrapper86_copies1320 a h).2.2.2.2.2.2.1
  have c42247 := (publicBatchWrapper86_copies1320 a h).2.2.2.2.2.2.2.1
  have c42248 := (publicBatchWrapper86_copies1320 a h).2.2.2.2.2.2.2.2.1
  have e_673_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row673 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_673_0
  simp only [← c42246, ← c42247, ← c42248] at e_673_0
  have hr := e_673_0
  linear_combination hr

theorem publicBatchWrapper86_f9708 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 673 7) = a (.wire 44 27) * a (.virt 8474) := by
  have c42249 := (publicBatchWrapper86_copies1320 a h).2.2.2.2.2.2.2.2.2.1
  have c42250 := (publicBatchWrapper86_copies1320 a h).2.2.2.2.2.2.2.2.2.2.1
  have c42251 := (publicBatchWrapper86_copies1320 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_673_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row673 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_673_1
  simp only [← c42249, ← c42250, ← c42251] at e_673_1
  have hr := e_673_1
  linear_combination hr

theorem publicBatchWrapper86_f9709 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 673 11) = a (.wire 44 27) * a (.virt 8475) := by
  have c42252 := (publicBatchWrapper86_copies1320 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42253 := (publicBatchWrapper86_copies1320 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42254 := (publicBatchWrapper86_copies1320 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_673_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row673 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_673_2
  simp only [← c42252, ← c42253, ← c42254] at e_673_2
  have hr := e_673_2
  linear_combination hr

theorem publicBatchWrapper86_f9710 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 673 15) = a (.wire 44 27) * a (.virt 8476) := by
  have c42255 := (publicBatchWrapper86_copies1320 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42256 := (publicBatchWrapper86_copies1320 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42257 := (publicBatchWrapper86_copies1320 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_673_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row673 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_673_3
  simp only [← c42255, ← c42256, ← c42257] at e_673_3
  have hr := e_673_3
  linear_combination hr

theorem publicBatchWrapper86_f9711 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 673 19) = a (.wire 44 27) * a (.virt 8477) := by
  have c42258 := (publicBatchWrapper86_copies1320 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42259 := (publicBatchWrapper86_copies1320 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42260 := (publicBatchWrapper86_copies1320 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_673_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row673 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_673_4
  simp only [← c42258, ← c42259, ← c42260] at e_673_4
  have hr := e_673_4
  linear_combination hr

theorem publicBatchWrapper86_f9712 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 673 23) = a (.wire 44 27) * a (.virt 8478) := by
  have c42261 := (publicBatchWrapper86_copies1320 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42262 := (publicBatchWrapper86_copies1320 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42263 := (publicBatchWrapper86_copies1320 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_673_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row673 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_673_5
  simp only [← c42261, ← c42262, ← c42263] at e_673_5
  have hr := e_673_5
  linear_combination hr

theorem publicBatchWrapper86_f9713 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 673 27) = a (.wire 44 27) * a (.virt 8479) := by
  have c42264 := (publicBatchWrapper86_copies1320 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42265 := (publicBatchWrapper86_copies1320 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42266 := (publicBatchWrapper86_copies1320 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_673_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row673 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_673_6
  simp only [← c42264, ← c42265, ← c42266] at e_673_6
  have hr := e_673_6
  linear_combination hr

theorem publicBatchWrapper86_f9714 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 673 31) = a (.wire 44 27) * a (.virt 8480) := by
  have c42267 := (publicBatchWrapper86_copies1320 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42268 := (publicBatchWrapper86_copies1320 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42269 := (publicBatchWrapper86_copies1320 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_673_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row673 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_673_7
  simp only [← c42267, ← c42268, ← c42269] at e_673_7
  have hr := e_673_7
  linear_combination hr

theorem publicBatchWrapper86_f9715 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 673 35) = a (.wire 44 27) * a (.virt 8481) := by
  have c42270 := (publicBatchWrapper86_copies1320 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42271 := (publicBatchWrapper86_copies1320 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c42272 := (publicBatchWrapper86_copies1321 a h).1
  have e_673_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row673 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_673_8
  simp only [← c42270, ← c42271, ← c42272] at e_673_8
  have hr := e_673_8
  linear_combination hr

theorem publicBatchWrapper86_f9716 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 673 39) = a (.wire 44 27) * a (.virt 8482) := by
  have c42273 := (publicBatchWrapper86_copies1321 a h).2.1
  have c42274 := (publicBatchWrapper86_copies1321 a h).2.2.1
  have c42275 := (publicBatchWrapper86_copies1321 a h).2.2.2.1
  have e_673_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row673 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_673_9
  simp only [← c42273, ← c42274, ← c42275] at e_673_9
  have hr := e_673_9
  linear_combination hr

theorem publicBatchWrapper86_f9717 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 673 43) = a (.wire 44 27) * a (.virt 8483) := by
  have c42276 := (publicBatchWrapper86_copies1321 a h).2.2.2.2.1
  have c42277 := (publicBatchWrapper86_copies1321 a h).2.2.2.2.2.1
  have c42278 := (publicBatchWrapper86_copies1321 a h).2.2.2.2.2.2.1
  have e_673_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row673 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_673_10
  simp only [← c42276, ← c42277, ← c42278] at e_673_10
  have hr := e_673_10
  linear_combination hr

theorem publicBatchWrapper86_f9718 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 673 47) = a (.wire 44 27) * a (.virt 8484) := by
  have c42279 := (publicBatchWrapper86_copies1321 a h).2.2.2.2.2.2.2.1
  have c42280 := (publicBatchWrapper86_copies1321 a h).2.2.2.2.2.2.2.2.1
  have c42281 := (publicBatchWrapper86_copies1321 a h).2.2.2.2.2.2.2.2.2.1
  have e_673_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row673 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_673_11
  simp only [← c42279, ← c42280, ← c42281] at e_673_11
  have hr := e_673_11
  linear_combination hr

theorem publicBatchWrapper86_f9719 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 673 51) = a (.wire 44 27) * a (.virt 8485) := by
  have c42282 := (publicBatchWrapper86_copies1321 a h).2.2.2.2.2.2.2.2.2.2.1
  have c42283 := (publicBatchWrapper86_copies1321 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c42284 := (publicBatchWrapper86_copies1321 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_673_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row673 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_673_12
  simp only [← c42282, ← c42283, ← c42284] at e_673_12
  have hr := e_673_12
  linear_combination hr

theorem publicBatchWrapper86_f9720 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 673 55) = a (.wire 44 27) * a (.virt 8486) := by
  have c42285 := (publicBatchWrapper86_copies1321 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42286 := (publicBatchWrapper86_copies1321 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42287 := (publicBatchWrapper86_copies1321 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_673_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row673 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_673_13
  simp only [← c42285, ← c42286, ← c42287] at e_673_13
  have hr := e_673_13
  linear_combination hr

theorem publicBatchWrapper86_f9721 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 673 59) = a (.wire 44 27) * a (.virt 8487) := by
  have c42288 := (publicBatchWrapper86_copies1321 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42289 := (publicBatchWrapper86_copies1321 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42290 := (publicBatchWrapper86_copies1321 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_673_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row673 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_673_14
  simp only [← c42288, ← c42289, ← c42290] at e_673_14
  have hr := e_673_14
  linear_combination hr

theorem publicBatchWrapper86_f9722 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 673 63) = a (.wire 44 27) * a (.virt 8488) := by
  have c42291 := (publicBatchWrapper86_copies1321 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42292 := (publicBatchWrapper86_copies1321 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42293 := (publicBatchWrapper86_copies1321 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_673_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row673 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_673_15
  simp only [← c42291, ← c42292, ← c42293] at e_673_15
  have hr := e_673_15
  linear_combination hr

theorem publicBatchWrapper86_f9723 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 673 67) = a (.wire 44 27) * a (.virt 8489) := by
  have c42294 := (publicBatchWrapper86_copies1321 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42295 := (publicBatchWrapper86_copies1321 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42296 := (publicBatchWrapper86_copies1321 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_673_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row673 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_673_16
  simp only [← c42294, ← c42295, ← c42296] at e_673_16
  have hr := e_673_16
  linear_combination hr

theorem publicBatchWrapper86_f9724 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 673 71) = a (.wire 44 27) * a (.virt 8490) := by
  have c42297 := (publicBatchWrapper86_copies1321 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42298 := (publicBatchWrapper86_copies1321 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42299 := (publicBatchWrapper86_copies1321 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_673_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row673 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_673_17
  simp only [← c42297, ← c42298, ← c42299] at e_673_17
  have hr := e_673_17
  linear_combination hr

theorem publicBatchWrapper86_f9725 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 673 75) = a (.wire 44 27) * a (.virt 8491) := by
  have c42300 := (publicBatchWrapper86_copies1321 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42301 := (publicBatchWrapper86_copies1321 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42302 := (publicBatchWrapper86_copies1321 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_673_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row673 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_673_18
  simp only [← c42300, ← c42301, ← c42302] at e_673_18
  have hr := e_673_18
  linear_combination hr

theorem publicBatchWrapper86_f9726 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 673 79) = a (.wire 44 27) * a (.virt 8492) := by
  have c42303 := (publicBatchWrapper86_copies1321 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c42304 := (publicBatchWrapper86_copies1322 a h).1
  have c42305 := (publicBatchWrapper86_copies1322 a h).2.1
  have e_673_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row673 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_673_19
  simp only [← c42303, ← c42304, ← c42305] at e_673_19
  have hr := e_673_19
  linear_combination hr

theorem publicBatchWrapper86_f9727 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 674 3) = a (.wire 44 27) * a (.virt 8493) := by
  have c42306 := (publicBatchWrapper86_copies1322 a h).2.2.1
  have c42307 := (publicBatchWrapper86_copies1322 a h).2.2.2.1
  have c42308 := (publicBatchWrapper86_copies1322 a h).2.2.2.2.1
  have e_674_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row674 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_674_0
  simp only [← c42306, ← c42307, ← c42308] at e_674_0
  have hr := e_674_0
  linear_combination hr

theorem publicBatchWrapper86_f9728 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 674 7) = a (.wire 44 27) * a (.virt 8494) := by
  have c42309 := (publicBatchWrapper86_copies1322 a h).2.2.2.2.2.1
  have c42310 := (publicBatchWrapper86_copies1322 a h).2.2.2.2.2.2.1
  have c42311 := (publicBatchWrapper86_copies1322 a h).2.2.2.2.2.2.2.1
  have e_674_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row674 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_674_1
  simp only [← c42309, ← c42310, ← c42311] at e_674_1
  have hr := e_674_1
  linear_combination hr

theorem publicBatchWrapper86_f9729 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 674 11) = a (.wire 44 27) * a (.virt 8495) := by
  have c42312 := (publicBatchWrapper86_copies1322 a h).2.2.2.2.2.2.2.2.1
  have c42313 := (publicBatchWrapper86_copies1322 a h).2.2.2.2.2.2.2.2.2.1
  have c42314 := (publicBatchWrapper86_copies1322 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_674_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row674 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_674_2
  simp only [← c42312, ← c42313, ← c42314] at e_674_2
  have hr := e_674_2
  linear_combination hr

theorem publicBatchWrapper86_f9730 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 674 15) = a (.wire 44 27) * a (.virt 8496) := by
  have c42315 := (publicBatchWrapper86_copies1322 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c42316 := (publicBatchWrapper86_copies1322 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42317 := (publicBatchWrapper86_copies1322 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_674_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row674 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_674_3
  simp only [← c42315, ← c42316, ← c42317] at e_674_3
  have hr := e_674_3
  linear_combination hr

theorem publicBatchWrapper86_f9731 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 674 19) = a (.wire 44 27) * a (.virt 8497) := by
  have c42318 := (publicBatchWrapper86_copies1322 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42319 := (publicBatchWrapper86_copies1322 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42320 := (publicBatchWrapper86_copies1322 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_674_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row674 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_674_4
  simp only [← c42318, ← c42319, ← c42320] at e_674_4
  have hr := e_674_4
  linear_combination hr

theorem publicBatchWrapper86_f9732 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 674 23) = a (.wire 44 27) * a (.virt 8498) := by
  have c42321 := (publicBatchWrapper86_copies1322 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42322 := (publicBatchWrapper86_copies1322 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42323 := (publicBatchWrapper86_copies1322 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_674_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row674 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_674_5
  simp only [← c42321, ← c42322, ← c42323] at e_674_5
  have hr := e_674_5
  linear_combination hr

theorem publicBatchWrapper86_f9733 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 674 27) = a (.wire 44 27) * a (.virt 8499) := by
  have c42324 := (publicBatchWrapper86_copies1322 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42325 := (publicBatchWrapper86_copies1322 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42326 := (publicBatchWrapper86_copies1322 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_674_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row674 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_674_6
  simp only [← c42324, ← c42325, ← c42326] at e_674_6
  have hr := e_674_6
  linear_combination hr

theorem publicBatchWrapper86_f9734 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 674 31) = a (.wire 44 27) * a (.virt 8500) := by
  have c42327 := (publicBatchWrapper86_copies1322 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42328 := (publicBatchWrapper86_copies1322 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42329 := (publicBatchWrapper86_copies1322 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_674_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row674 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_674_7
  simp only [← c42327, ← c42328, ← c42329] at e_674_7
  have hr := e_674_7
  linear_combination hr

theorem publicBatchWrapper86_f9735 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 674 35) = a (.wire 44 27) * a (.virt 8501) := by
  have c42330 := (publicBatchWrapper86_copies1322 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42331 := (publicBatchWrapper86_copies1322 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42332 := (publicBatchWrapper86_copies1322 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_674_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row674 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_674_8
  simp only [← c42330, ← c42331, ← c42332] at e_674_8
  have hr := e_674_8
  linear_combination hr

theorem publicBatchWrapper86_f9736 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 674 39) = a (.wire 44 27) * a (.virt 8502) := by
  have c42333 := (publicBatchWrapper86_copies1322 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42334 := (publicBatchWrapper86_copies1322 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42335 := (publicBatchWrapper86_copies1322 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_674_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row674 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_674_9
  simp only [← c42333, ← c42334, ← c42335] at e_674_9
  have hr := e_674_9
  linear_combination hr

theorem publicBatchWrapper86_f9737 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 674 43) = a (.wire 44 27) * a (.virt 8503) := by
  have c42336 := (publicBatchWrapper86_copies1323 a h).1
  have c42337 := (publicBatchWrapper86_copies1323 a h).2.1
  have c42338 := (publicBatchWrapper86_copies1323 a h).2.2.1
  have e_674_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row674 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_674_10
  simp only [← c42336, ← c42337, ← c42338] at e_674_10
  have hr := e_674_10
  linear_combination hr

theorem publicBatchWrapper86_f9738 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 674 47) = a (.wire 44 27) * a (.virt 8504) := by
  have c42339 := (publicBatchWrapper86_copies1323 a h).2.2.2.1
  have c42340 := (publicBatchWrapper86_copies1323 a h).2.2.2.2.1
  have c42341 := (publicBatchWrapper86_copies1323 a h).2.2.2.2.2.1
  have e_674_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row674 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_674_11
  simp only [← c42339, ← c42340, ← c42341] at e_674_11
  have hr := e_674_11
  linear_combination hr

theorem publicBatchWrapper86_f9739 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 674 51) = a (.wire 44 27) * a (.virt 8505) := by
  have c42342 := (publicBatchWrapper86_copies1323 a h).2.2.2.2.2.2.1
  have c42343 := (publicBatchWrapper86_copies1323 a h).2.2.2.2.2.2.2.1
  have c42344 := (publicBatchWrapper86_copies1323 a h).2.2.2.2.2.2.2.2.1
  have e_674_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row674 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_674_12
  simp only [← c42342, ← c42343, ← c42344] at e_674_12
  have hr := e_674_12
  linear_combination hr

theorem publicBatchWrapper86_f9740 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 674 55) = a (.wire 44 27) * a (.virt 8506) := by
  have c42345 := (publicBatchWrapper86_copies1323 a h).2.2.2.2.2.2.2.2.2.1
  have c42346 := (publicBatchWrapper86_copies1323 a h).2.2.2.2.2.2.2.2.2.2.1
  have c42347 := (publicBatchWrapper86_copies1323 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_674_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row674 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_674_13
  simp only [← c42345, ← c42346, ← c42347] at e_674_13
  have hr := e_674_13
  linear_combination hr

theorem publicBatchWrapper86_f9741 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 674 59) = a (.wire 44 27) * a (.virt 8507) := by
  have c42348 := (publicBatchWrapper86_copies1323 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42349 := (publicBatchWrapper86_copies1323 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42350 := (publicBatchWrapper86_copies1323 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_674_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row674 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_674_14
  simp only [← c42348, ← c42349, ← c42350] at e_674_14
  have hr := e_674_14
  linear_combination hr

theorem publicBatchWrapper86_f9742 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 674 63) = a (.wire 44 27) * a (.virt 8508) := by
  have c42351 := (publicBatchWrapper86_copies1323 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42352 := (publicBatchWrapper86_copies1323 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42353 := (publicBatchWrapper86_copies1323 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_674_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row674 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_674_15
  simp only [← c42351, ← c42352, ← c42353] at e_674_15
  have hr := e_674_15
  linear_combination hr

theorem publicBatchWrapper86_f9743 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 674 67) = a (.wire 44 27) * a (.virt 8509) := by
  have c42354 := (publicBatchWrapper86_copies1323 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42355 := (publicBatchWrapper86_copies1323 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42356 := (publicBatchWrapper86_copies1323 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_674_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row674 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_674_16
  simp only [← c42354, ← c42355, ← c42356] at e_674_16
  have hr := e_674_16
  linear_combination hr

theorem publicBatchWrapper86_f9744 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 674 71) = a (.wire 44 27) * a (.virt 8510) := by
  have c42357 := (publicBatchWrapper86_copies1323 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42358 := (publicBatchWrapper86_copies1323 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42359 := (publicBatchWrapper86_copies1323 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_674_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row674 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_674_17
  simp only [← c42357, ← c42358, ← c42359] at e_674_17
  have hr := e_674_17
  linear_combination hr

theorem publicBatchWrapper86_f9745 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 674 75) = a (.wire 44 27) * a (.virt 8511) := by
  have c42360 := (publicBatchWrapper86_copies1323 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42361 := (publicBatchWrapper86_copies1323 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42362 := (publicBatchWrapper86_copies1323 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_674_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row674 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_674_18
  simp only [← c42360, ← c42361, ← c42362] at e_674_18
  have hr := e_674_18
  linear_combination hr

theorem publicBatchWrapper86_f9746 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 674 79) = a (.wire 44 27) * a (.virt 8512) := by
  have c42363 := (publicBatchWrapper86_copies1323 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42364 := (publicBatchWrapper86_copies1323 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42365 := (publicBatchWrapper86_copies1323 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_674_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row674 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_674_19
  simp only [← c42363, ← c42364, ← c42365] at e_674_19
  have hr := e_674_19
  linear_combination hr

theorem publicBatchWrapper86_f9747 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 675 3) = a (.wire 44 27) * a (.virt 8513) := by
  have c42366 := (publicBatchWrapper86_copies1323 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42367 := (publicBatchWrapper86_copies1323 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c42368 := (publicBatchWrapper86_copies1324 a h).1
  have e_675_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row675 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_675_0
  simp only [← c42366, ← c42367, ← c42368] at e_675_0
  have hr := e_675_0
  linear_combination hr

theorem publicBatchWrapper86_f9748 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 675 7) = a (.wire 44 27) * a (.virt 8514) := by
  have c42369 := (publicBatchWrapper86_copies1324 a h).2.1
  have c42370 := (publicBatchWrapper86_copies1324 a h).2.2.1
  have c42371 := (publicBatchWrapper86_copies1324 a h).2.2.2.1
  have e_675_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row675 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_675_1
  simp only [← c42369, ← c42370, ← c42371] at e_675_1
  have hr := e_675_1
  linear_combination hr

theorem publicBatchWrapper86_f9749 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 675 11) = a (.wire 44 27) * a (.virt 8515) := by
  have c42372 := (publicBatchWrapper86_copies1324 a h).2.2.2.2.1
  have c42373 := (publicBatchWrapper86_copies1324 a h).2.2.2.2.2.1
  have c42374 := (publicBatchWrapper86_copies1324 a h).2.2.2.2.2.2.1
  have e_675_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row675 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_675_2
  simp only [← c42372, ← c42373, ← c42374] at e_675_2
  have hr := e_675_2
  linear_combination hr

theorem publicBatchWrapper86_f9750 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 675 15) = a (.wire 44 27) * a (.virt 8516) := by
  have c42375 := (publicBatchWrapper86_copies1324 a h).2.2.2.2.2.2.2.1
  have c42376 := (publicBatchWrapper86_copies1324 a h).2.2.2.2.2.2.2.2.1
  have c42377 := (publicBatchWrapper86_copies1324 a h).2.2.2.2.2.2.2.2.2.1
  have e_675_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row675 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_675_3
  simp only [← c42375, ← c42376, ← c42377] at e_675_3
  have hr := e_675_3
  linear_combination hr

theorem publicBatchWrapper86_f9751 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 675 19) = a (.wire 44 27) * a (.virt 8517) := by
  have c42378 := (publicBatchWrapper86_copies1324 a h).2.2.2.2.2.2.2.2.2.2.1
  have c42379 := (publicBatchWrapper86_copies1324 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c42380 := (publicBatchWrapper86_copies1324 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_675_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row675 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_675_4
  simp only [← c42378, ← c42379, ← c42380] at e_675_4
  have hr := e_675_4
  linear_combination hr

theorem publicBatchWrapper86_f9752 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 675 23) = a (.wire 44 27) * a (.virt 8518) := by
  have c42381 := (publicBatchWrapper86_copies1324 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42382 := (publicBatchWrapper86_copies1324 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42383 := (publicBatchWrapper86_copies1324 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_675_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row675 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_675_5
  simp only [← c42381, ← c42382, ← c42383] at e_675_5
  have hr := e_675_5
  linear_combination hr

theorem publicBatchWrapper86_f9753 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 675 27) = a (.wire 44 27) * a (.virt 8519) := by
  have c42384 := (publicBatchWrapper86_copies1324 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42385 := (publicBatchWrapper86_copies1324 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42386 := (publicBatchWrapper86_copies1324 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_675_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row675 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_675_6
  simp only [← c42384, ← c42385, ← c42386] at e_675_6
  have hr := e_675_6
  linear_combination hr

theorem publicBatchWrapper86_f9754 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 675 31) = a (.wire 44 27) * a (.virt 8520) := by
  have c42387 := (publicBatchWrapper86_copies1324 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42388 := (publicBatchWrapper86_copies1324 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42389 := (publicBatchWrapper86_copies1324 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_675_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row675 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_675_7
  simp only [← c42387, ← c42388, ← c42389] at e_675_7
  have hr := e_675_7
  linear_combination hr

theorem publicBatchWrapper86_f9755 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 675 35) = a (.wire 44 27) * a (.virt 8521) := by
  have c42390 := (publicBatchWrapper86_copies1324 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42391 := (publicBatchWrapper86_copies1324 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42392 := (publicBatchWrapper86_copies1324 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_675_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row675 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_675_8
  simp only [← c42390, ← c42391, ← c42392] at e_675_8
  have hr := e_675_8
  linear_combination hr

theorem publicBatchWrapper86_f9756 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 675 39) = a (.wire 44 27) * a (.virt 8522) := by
  have c42393 := (publicBatchWrapper86_copies1324 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42394 := (publicBatchWrapper86_copies1324 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42395 := (publicBatchWrapper86_copies1324 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_675_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row675 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_675_9
  simp only [← c42393, ← c42394, ← c42395] at e_675_9
  have hr := e_675_9
  linear_combination hr

theorem publicBatchWrapper86_f9757 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 675 43) = a (.wire 44 27) * a (.virt 8523) := by
  have c42396 := (publicBatchWrapper86_copies1324 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42397 := (publicBatchWrapper86_copies1324 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42398 := (publicBatchWrapper86_copies1324 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_675_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row675 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_675_10
  simp only [← c42396, ← c42397, ← c42398] at e_675_10
  have hr := e_675_10
  linear_combination hr

theorem publicBatchWrapper86_f9758 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 675 47) = a (.wire 44 27) * a (.virt 8524) := by
  have c42399 := (publicBatchWrapper86_copies1324 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c42400 := (publicBatchWrapper86_copies1325 a h).1
  have c42401 := (publicBatchWrapper86_copies1325 a h).2.1
  have e_675_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row675 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_675_11
  simp only [← c42399, ← c42400, ← c42401] at e_675_11
  have hr := e_675_11
  linear_combination hr

theorem publicBatchWrapper86_f9759 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 675 51) = a (.wire 44 27) * a (.virt 8525) := by
  have c42402 := (publicBatchWrapper86_copies1325 a h).2.2.1
  have c42403 := (publicBatchWrapper86_copies1325 a h).2.2.2.1
  have c42404 := (publicBatchWrapper86_copies1325 a h).2.2.2.2.1
  have e_675_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row675 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_675_12
  simp only [← c42402, ← c42403, ← c42404] at e_675_12
  have hr := e_675_12
  linear_combination hr

theorem publicBatchWrapper86_f9760 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 675 55) = a (.wire 44 27) * a (.virt 8526) := by
  have c42405 := (publicBatchWrapper86_copies1325 a h).2.2.2.2.2.1
  have c42406 := (publicBatchWrapper86_copies1325 a h).2.2.2.2.2.2.1
  have c42407 := (publicBatchWrapper86_copies1325 a h).2.2.2.2.2.2.2.1
  have e_675_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row675 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_675_13
  simp only [← c42405, ← c42406, ← c42407] at e_675_13
  have hr := e_675_13
  linear_combination hr

theorem publicBatchWrapper86_f9761 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 675 59) = a (.wire 44 27) * a (.virt 8527) := by
  have c42408 := (publicBatchWrapper86_copies1325 a h).2.2.2.2.2.2.2.2.1
  have c42409 := (publicBatchWrapper86_copies1325 a h).2.2.2.2.2.2.2.2.2.1
  have c42410 := (publicBatchWrapper86_copies1325 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_675_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row675 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_675_14
  simp only [← c42408, ← c42409, ← c42410] at e_675_14
  have hr := e_675_14
  linear_combination hr

theorem publicBatchWrapper86_f9762 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 675 63) = a (.wire 44 27) * a (.virt 8528) := by
  have c42411 := (publicBatchWrapper86_copies1325 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c42412 := (publicBatchWrapper86_copies1325 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42413 := (publicBatchWrapper86_copies1325 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_675_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row675 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_675_15
  simp only [← c42411, ← c42412, ← c42413] at e_675_15
  have hr := e_675_15
  linear_combination hr

theorem publicBatchWrapper86_f9763 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 675 67) = a (.wire 44 27) * a (.virt 8529) := by
  have c42414 := (publicBatchWrapper86_copies1325 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42415 := (publicBatchWrapper86_copies1325 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42416 := (publicBatchWrapper86_copies1325 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_675_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row675 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_675_16
  simp only [← c42414, ← c42415, ← c42416] at e_675_16
  have hr := e_675_16
  linear_combination hr

theorem publicBatchWrapper86_f9764 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 675 71) = a (.wire 44 27) * a (.virt 8530) := by
  have c42417 := (publicBatchWrapper86_copies1325 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42418 := (publicBatchWrapper86_copies1325 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42419 := (publicBatchWrapper86_copies1325 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_675_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row675 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_675_17
  simp only [← c42417, ← c42418, ← c42419] at e_675_17
  have hr := e_675_17
  linear_combination hr

theorem publicBatchWrapper86_f9765 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 675 75) = a (.wire 44 27) * a (.virt 8531) := by
  have c42420 := (publicBatchWrapper86_copies1325 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42421 := (publicBatchWrapper86_copies1325 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42422 := (publicBatchWrapper86_copies1325 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_675_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row675 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_675_18
  simp only [← c42420, ← c42421, ← c42422] at e_675_18
  have hr := e_675_18
  linear_combination hr

theorem publicBatchWrapper86_f9766 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 675 79) = a (.wire 44 27) * a (.virt 8532) := by
  have c42423 := (publicBatchWrapper86_copies1325 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42424 := (publicBatchWrapper86_copies1325 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42425 := (publicBatchWrapper86_copies1325 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_675_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row675 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_675_19
  simp only [← c42423, ← c42424, ← c42425] at e_675_19
  have hr := e_675_19
  linear_combination hr

theorem publicBatchWrapper86_f9767 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 676 3) = a (.wire 44 27) * a (.virt 8533) := by
  have c42426 := (publicBatchWrapper86_copies1325 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42427 := (publicBatchWrapper86_copies1325 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42428 := (publicBatchWrapper86_copies1325 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_676_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row676 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_676_0
  simp only [← c42426, ← c42427, ← c42428] at e_676_0
  have hr := e_676_0
  linear_combination hr

theorem publicBatchWrapper86_f9768 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 676 7) = a (.wire 44 27) * a (.virt 8534) := by
  have c42429 := (publicBatchWrapper86_copies1325 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42430 := (publicBatchWrapper86_copies1325 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42431 := (publicBatchWrapper86_copies1325 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_676_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row676 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_676_1
  simp only [← c42429, ← c42430, ← c42431] at e_676_1
  have hr := e_676_1
  linear_combination hr

theorem publicBatchWrapper86_f9769 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 676 11) = a (.wire 44 27) * a (.virt 8535) := by
  have c42432 := (publicBatchWrapper86_copies1326 a h).1
  have c42433 := (publicBatchWrapper86_copies1326 a h).2.1
  have c42434 := (publicBatchWrapper86_copies1326 a h).2.2.1
  have e_676_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row676 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_676_2
  simp only [← c42432, ← c42433, ← c42434] at e_676_2
  have hr := e_676_2
  linear_combination hr

theorem publicBatchWrapper86_f9770 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 676 15) = a (.wire 44 27) * a (.virt 8536) := by
  have c42435 := (publicBatchWrapper86_copies1326 a h).2.2.2.1
  have c42436 := (publicBatchWrapper86_copies1326 a h).2.2.2.2.1
  have c42437 := (publicBatchWrapper86_copies1326 a h).2.2.2.2.2.1
  have e_676_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row676 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_676_3
  simp only [← c42435, ← c42436, ← c42437] at e_676_3
  have hr := e_676_3
  linear_combination hr

theorem publicBatchWrapper86_f9771 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 676 19) = a (.wire 44 27) * a (.virt 8537) := by
  have c42438 := (publicBatchWrapper86_copies1326 a h).2.2.2.2.2.2.1
  have c42439 := (publicBatchWrapper86_copies1326 a h).2.2.2.2.2.2.2.1
  have c42440 := (publicBatchWrapper86_copies1326 a h).2.2.2.2.2.2.2.2.1
  have e_676_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row676 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_676_4
  simp only [← c42438, ← c42439, ← c42440] at e_676_4
  have hr := e_676_4
  linear_combination hr

theorem publicBatchWrapper86_f9772 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 676 23) = a (.wire 44 27) * a (.virt 8538) := by
  have c42441 := (publicBatchWrapper86_copies1326 a h).2.2.2.2.2.2.2.2.2.1
  have c42442 := (publicBatchWrapper86_copies1326 a h).2.2.2.2.2.2.2.2.2.2.1
  have c42443 := (publicBatchWrapper86_copies1326 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_676_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row676 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_676_5
  simp only [← c42441, ← c42442, ← c42443] at e_676_5
  have hr := e_676_5
  linear_combination hr

theorem publicBatchWrapper86_f9773 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 676 27) = a (.wire 44 27) * a (.virt 8539) := by
  have c42444 := (publicBatchWrapper86_copies1326 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42445 := (publicBatchWrapper86_copies1326 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42446 := (publicBatchWrapper86_copies1326 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_676_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row676 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_676_6
  simp only [← c42444, ← c42445, ← c42446] at e_676_6
  have hr := e_676_6
  linear_combination hr

theorem publicBatchWrapper86_f9774 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 676 31) = a (.wire 44 27) * a (.virt 8540) := by
  have c42447 := (publicBatchWrapper86_copies1326 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42448 := (publicBatchWrapper86_copies1326 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42449 := (publicBatchWrapper86_copies1326 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_676_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row676 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_676_7
  simp only [← c42447, ← c42448, ← c42449] at e_676_7
  have hr := e_676_7
  linear_combination hr

theorem publicBatchWrapper86_f9775 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 676 35) = a (.wire 44 27) * a (.virt 8541) := by
  have c42450 := (publicBatchWrapper86_copies1326 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42451 := (publicBatchWrapper86_copies1326 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42452 := (publicBatchWrapper86_copies1326 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_676_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row676 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_676_8
  simp only [← c42450, ← c42451, ← c42452] at e_676_8
  have hr := e_676_8
  linear_combination hr

theorem publicBatchWrapper86_f9776 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 676 39) = a (.wire 44 27) * a (.virt 8542) := by
  have c42453 := (publicBatchWrapper86_copies1326 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42454 := (publicBatchWrapper86_copies1326 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42455 := (publicBatchWrapper86_copies1326 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_676_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row676 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_676_9
  simp only [← c42453, ← c42454, ← c42455] at e_676_9
  have hr := e_676_9
  linear_combination hr

theorem publicBatchWrapper86_f9777 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 676 43) = a (.wire 44 27) * a (.virt 8543) := by
  have c42456 := (publicBatchWrapper86_copies1326 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42457 := (publicBatchWrapper86_copies1326 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42458 := (publicBatchWrapper86_copies1326 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_676_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row676 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_676_10
  simp only [← c42456, ← c42457, ← c42458] at e_676_10
  have hr := e_676_10
  linear_combination hr

theorem publicBatchWrapper86_f9778 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 676 47) = a (.wire 44 27) * a (.virt 8544) := by
  have c42459 := (publicBatchWrapper86_copies1326 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42460 := (publicBatchWrapper86_copies1326 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42461 := (publicBatchWrapper86_copies1326 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_676_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row676 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_676_11
  simp only [← c42459, ← c42460, ← c42461] at e_676_11
  have hr := e_676_11
  linear_combination hr

theorem publicBatchWrapper86_f9779 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 676 51) = a (.wire 44 27) * a (.virt 8545) := by
  have c42462 := (publicBatchWrapper86_copies1326 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42463 := (publicBatchWrapper86_copies1326 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c42464 := (publicBatchWrapper86_copies1327 a h).1
  have e_676_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row676 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_676_12
  simp only [← c42462, ← c42463, ← c42464] at e_676_12
  have hr := e_676_12
  linear_combination hr

theorem publicBatchWrapper86_f9780 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 676 55) = a (.wire 44 27) * a (.virt 8546) := by
  have c42465 := (publicBatchWrapper86_copies1327 a h).2.1
  have c42466 := (publicBatchWrapper86_copies1327 a h).2.2.1
  have c42467 := (publicBatchWrapper86_copies1327 a h).2.2.2.1
  have e_676_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row676 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_676_13
  simp only [← c42465, ← c42466, ← c42467] at e_676_13
  have hr := e_676_13
  linear_combination hr

theorem publicBatchWrapper86_f9781 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 676 59) = a (.wire 44 27) * a (.virt 8547) := by
  have c42468 := (publicBatchWrapper86_copies1327 a h).2.2.2.2.1
  have c42469 := (publicBatchWrapper86_copies1327 a h).2.2.2.2.2.1
  have c42470 := (publicBatchWrapper86_copies1327 a h).2.2.2.2.2.2.1
  have e_676_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row676 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_676_14
  simp only [← c42468, ← c42469, ← c42470] at e_676_14
  have hr := e_676_14
  linear_combination hr

theorem publicBatchWrapper86_f9782 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 676 63) = a (.wire 44 27) * a (.virt 8548) := by
  have c42471 := (publicBatchWrapper86_copies1327 a h).2.2.2.2.2.2.2.1
  have c42472 := (publicBatchWrapper86_copies1327 a h).2.2.2.2.2.2.2.2.1
  have c42473 := (publicBatchWrapper86_copies1327 a h).2.2.2.2.2.2.2.2.2.1
  have e_676_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row676 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_676_15
  simp only [← c42471, ← c42472, ← c42473] at e_676_15
  have hr := e_676_15
  linear_combination hr

theorem publicBatchWrapper86_f9783 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 676 67) = a (.wire 44 27) * a (.virt 8549) := by
  have c42474 := (publicBatchWrapper86_copies1327 a h).2.2.2.2.2.2.2.2.2.2.1
  have c42475 := (publicBatchWrapper86_copies1327 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c42476 := (publicBatchWrapper86_copies1327 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_676_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row676 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_676_16
  simp only [← c42474, ← c42475, ← c42476] at e_676_16
  have hr := e_676_16
  linear_combination hr

theorem publicBatchWrapper86_f9784 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 676 71) = a (.wire 44 27) * a (.virt 8550) := by
  have c42477 := (publicBatchWrapper86_copies1327 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42478 := (publicBatchWrapper86_copies1327 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42479 := (publicBatchWrapper86_copies1327 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_676_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row676 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_676_17
  simp only [← c42477, ← c42478, ← c42479] at e_676_17
  have hr := e_676_17
  linear_combination hr

theorem publicBatchWrapper86_f9785 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 676 75) = a (.wire 44 27) * a (.virt 8551) := by
  have c42480 := (publicBatchWrapper86_copies1327 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42481 := (publicBatchWrapper86_copies1327 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42482 := (publicBatchWrapper86_copies1327 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_676_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row676 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_676_18
  simp only [← c42480, ← c42481, ← c42482] at e_676_18
  have hr := e_676_18
  linear_combination hr

theorem publicBatchWrapper86_f9786 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 676 79) = a (.wire 44 27) * a (.virt 8552) := by
  have c42483 := (publicBatchWrapper86_copies1327 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42484 := (publicBatchWrapper86_copies1327 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42485 := (publicBatchWrapper86_copies1327 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_676_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row676 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_676_19
  simp only [← c42483, ← c42484, ← c42485] at e_676_19
  have hr := e_676_19
  linear_combination hr

theorem publicBatchWrapper86_f9787 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 677 3) = a (.wire 44 27) * a (.virt 8553) := by
  have c42486 := (publicBatchWrapper86_copies1327 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42487 := (publicBatchWrapper86_copies1327 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42488 := (publicBatchWrapper86_copies1327 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_677_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row677 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_677_0
  simp only [← c42486, ← c42487, ← c42488] at e_677_0
  have hr := e_677_0
  linear_combination hr

theorem publicBatchWrapper86_f9788 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 677 7) = a (.wire 44 27) * a (.virt 8554) := by
  have c42489 := (publicBatchWrapper86_copies1327 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42490 := (publicBatchWrapper86_copies1327 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42491 := (publicBatchWrapper86_copies1327 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_677_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row677 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_677_1
  simp only [← c42489, ← c42490, ← c42491] at e_677_1
  have hr := e_677_1
  linear_combination hr

theorem publicBatchWrapper86_f9789 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 677 11) = a (.wire 44 27) * a (.virt 8555) := by
  have c42492 := (publicBatchWrapper86_copies1327 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42493 := (publicBatchWrapper86_copies1327 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42494 := (publicBatchWrapper86_copies1327 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_677_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row677 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_677_2
  simp only [← c42492, ← c42493, ← c42494] at e_677_2
  have hr := e_677_2
  linear_combination hr

theorem publicBatchWrapper86_f9790 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 677 15) = a (.wire 44 27) * a (.virt 8556) := by
  have c42495 := (publicBatchWrapper86_copies1327 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c42496 := (publicBatchWrapper86_copies1328 a h).1
  have c42497 := (publicBatchWrapper86_copies1328 a h).2.1
  have e_677_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row677 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_677_3
  simp only [← c42495, ← c42496, ← c42497] at e_677_3
  have hr := e_677_3
  linear_combination hr

theorem publicBatchWrapper86_f9791 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 677 19) = a (.wire 44 27) * a (.virt 8557) := by
  have c42498 := (publicBatchWrapper86_copies1328 a h).2.2.1
  have c42499 := (publicBatchWrapper86_copies1328 a h).2.2.2.1
  have c42500 := (publicBatchWrapper86_copies1328 a h).2.2.2.2.1
  have e_677_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row677 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_677_4
  simp only [← c42498, ← c42499, ← c42500] at e_677_4
  have hr := e_677_4
  linear_combination hr

theorem publicBatchWrapper86_f9792 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 677 23) = a (.wire 44 27) * a (.virt 8558) := by
  have c42501 := (publicBatchWrapper86_copies1328 a h).2.2.2.2.2.1
  have c42502 := (publicBatchWrapper86_copies1328 a h).2.2.2.2.2.2.1
  have c42503 := (publicBatchWrapper86_copies1328 a h).2.2.2.2.2.2.2.1
  have e_677_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row677 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_677_5
  simp only [← c42501, ← c42502, ← c42503] at e_677_5
  have hr := e_677_5
  linear_combination hr

theorem publicBatchWrapper86_f9793 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 677 27) = a (.wire 44 27) * a (.virt 8559) := by
  have c42504 := (publicBatchWrapper86_copies1328 a h).2.2.2.2.2.2.2.2.1
  have c42505 := (publicBatchWrapper86_copies1328 a h).2.2.2.2.2.2.2.2.2.1
  have c42506 := (publicBatchWrapper86_copies1328 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_677_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row677 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_677_6
  simp only [← c42504, ← c42505, ← c42506] at e_677_6
  have hr := e_677_6
  linear_combination hr

theorem publicBatchWrapper86_f9794 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 677 31) = a (.wire 44 27) * a (.virt 8560) := by
  have c42507 := (publicBatchWrapper86_copies1328 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c42508 := (publicBatchWrapper86_copies1328 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42509 := (publicBatchWrapper86_copies1328 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_677_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row677 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_677_7
  simp only [← c42507, ← c42508, ← c42509] at e_677_7
  have hr := e_677_7
  linear_combination hr

theorem publicBatchWrapper86_f9795 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 677 35) = a (.wire 44 27) * a (.virt 8561) := by
  have c42510 := (publicBatchWrapper86_copies1328 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42511 := (publicBatchWrapper86_copies1328 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42512 := (publicBatchWrapper86_copies1328 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_677_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row677 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_677_8
  simp only [← c42510, ← c42511, ← c42512] at e_677_8
  have hr := e_677_8
  linear_combination hr

theorem publicBatchWrapper86_f9796 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 677 39) = a (.wire 44 27) * a (.virt 8562) := by
  have c42513 := (publicBatchWrapper86_copies1328 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42514 := (publicBatchWrapper86_copies1328 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42515 := (publicBatchWrapper86_copies1328 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_677_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row677 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_677_9
  simp only [← c42513, ← c42514, ← c42515] at e_677_9
  have hr := e_677_9
  linear_combination hr

theorem publicBatchWrapper86_f9797 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 677 43) = a (.wire 44 27) * a (.virt 8563) := by
  have c42516 := (publicBatchWrapper86_copies1328 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42517 := (publicBatchWrapper86_copies1328 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42518 := (publicBatchWrapper86_copies1328 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_677_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row677 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_677_10
  simp only [← c42516, ← c42517, ← c42518] at e_677_10
  have hr := e_677_10
  linear_combination hr

theorem publicBatchWrapper86_f9798 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 677 47) = a (.wire 44 27) * a (.virt 8564) := by
  have c42519 := (publicBatchWrapper86_copies1328 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42520 := (publicBatchWrapper86_copies1328 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42521 := (publicBatchWrapper86_copies1328 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_677_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row677 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_677_11
  simp only [← c42519, ← c42520, ← c42521] at e_677_11
  have hr := e_677_11
  linear_combination hr

theorem publicBatchWrapper86_f9799 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 677 51) = a (.wire 44 27) * a (.virt 8565) := by
  have c42522 := (publicBatchWrapper86_copies1328 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42523 := (publicBatchWrapper86_copies1328 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42524 := (publicBatchWrapper86_copies1328 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_677_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row677 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_677_12
  simp only [← c42522, ← c42523, ← c42524] at e_677_12
  have hr := e_677_12
  linear_combination hr

theorem publicBatchWrapper86_f9800 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 677 55) = a (.wire 44 27) * a (.virt 8566) := by
  have c42525 := (publicBatchWrapper86_copies1328 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42526 := (publicBatchWrapper86_copies1328 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42527 := (publicBatchWrapper86_copies1328 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_677_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row677 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_677_13
  simp only [← c42525, ← c42526, ← c42527] at e_677_13
  have hr := e_677_13
  linear_combination hr

theorem publicBatchWrapper86_f9801 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 677 59) = a (.wire 44 27) * a (.virt 8567) := by
  have c42528 := (publicBatchWrapper86_copies1329 a h).1
  have c42529 := (publicBatchWrapper86_copies1329 a h).2.1
  have c42530 := (publicBatchWrapper86_copies1329 a h).2.2.1
  have e_677_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row677 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_677_14
  simp only [← c42528, ← c42529, ← c42530] at e_677_14
  have hr := e_677_14
  linear_combination hr

theorem publicBatchWrapper86_f9802 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 677 63) = a (.wire 44 27) * a (.virt 8568) := by
  have c42531 := (publicBatchWrapper86_copies1329 a h).2.2.2.1
  have c42532 := (publicBatchWrapper86_copies1329 a h).2.2.2.2.1
  have c42533 := (publicBatchWrapper86_copies1329 a h).2.2.2.2.2.1
  have e_677_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row677 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_677_15
  simp only [← c42531, ← c42532, ← c42533] at e_677_15
  have hr := e_677_15
  linear_combination hr

theorem publicBatchWrapper86_f9803 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 677 67) = a (.wire 44 27) * a (.virt 8569) := by
  have c42534 := (publicBatchWrapper86_copies1329 a h).2.2.2.2.2.2.1
  have c42535 := (publicBatchWrapper86_copies1329 a h).2.2.2.2.2.2.2.1
  have c42536 := (publicBatchWrapper86_copies1329 a h).2.2.2.2.2.2.2.2.1
  have e_677_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row677 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_677_16
  simp only [← c42534, ← c42535, ← c42536] at e_677_16
  have hr := e_677_16
  linear_combination hr

theorem publicBatchWrapper86_f9804 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 677 71) = a (.wire 44 63) * a (.virt 8610) := by
  have c42537 := (publicBatchWrapper86_copies1329 a h).2.2.2.2.2.2.2.2.2.1
  have c42538 := (publicBatchWrapper86_copies1329 a h).2.2.2.2.2.2.2.2.2.2.1
  have c42539 := (publicBatchWrapper86_copies1329 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_677_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row677 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_677_17
  simp only [← c42537, ← c42538, ← c42539] at e_677_17
  have hr := e_677_17
  linear_combination hr

theorem publicBatchWrapper86_f9805 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 677 75) = a (.wire 44 63) * a (.virt 8611) := by
  have c42540 := (publicBatchWrapper86_copies1329 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42541 := (publicBatchWrapper86_copies1329 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42542 := (publicBatchWrapper86_copies1329 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_677_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row677 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_677_18
  simp only [← c42540, ← c42541, ← c42542] at e_677_18
  have hr := e_677_18
  linear_combination hr

theorem publicBatchWrapper86_f9806 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 677 79) = a (.wire 44 63) * a (.virt 8612) := by
  have c42543 := (publicBatchWrapper86_copies1329 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42544 := (publicBatchWrapper86_copies1329 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42545 := (publicBatchWrapper86_copies1329 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_677_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row677 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_677_19
  simp only [← c42543, ← c42544, ← c42545] at e_677_19
  have hr := e_677_19
  linear_combination hr

theorem publicBatchWrapper86_f9807 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 678 3) = a (.wire 44 63) * a (.virt 8613) := by
  have c42546 := (publicBatchWrapper86_copies1329 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42547 := (publicBatchWrapper86_copies1329 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42548 := (publicBatchWrapper86_copies1329 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_678_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row678 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_678_0
  simp only [← c42546, ← c42547, ← c42548] at e_678_0
  have hr := e_678_0
  linear_combination hr

theorem publicBatchWrapper86_f9808 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 678 7) = a (.wire 44 63) * a (.virt 8614) := by
  have c42549 := (publicBatchWrapper86_copies1329 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42550 := (publicBatchWrapper86_copies1329 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42551 := (publicBatchWrapper86_copies1329 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_678_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row678 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_678_1
  simp only [← c42549, ← c42550, ← c42551] at e_678_1
  have hr := e_678_1
  linear_combination hr

theorem publicBatchWrapper86_f9809 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 678 11) = a (.wire 44 63) * a (.virt 8615) := by
  have c42552 := (publicBatchWrapper86_copies1329 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42553 := (publicBatchWrapper86_copies1329 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42554 := (publicBatchWrapper86_copies1329 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_678_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row678 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_678_2
  simp only [← c42552, ← c42553, ← c42554] at e_678_2
  have hr := e_678_2
  linear_combination hr

theorem publicBatchWrapper86_f9810 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 678 15) = a (.wire 44 63) * a (.virt 8616) := by
  have c42555 := (publicBatchWrapper86_copies1329 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42556 := (publicBatchWrapper86_copies1329 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42557 := (publicBatchWrapper86_copies1329 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_678_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row678 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_678_3
  simp only [← c42555, ← c42556, ← c42557] at e_678_3
  have hr := e_678_3
  linear_combination hr

theorem publicBatchWrapper86_f9811 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 678 19) = a (.wire 44 63) * a (.virt 8617) := by
  have c42558 := (publicBatchWrapper86_copies1329 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42559 := (publicBatchWrapper86_copies1329 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c42560 := (publicBatchWrapper86_copies1330 a h).1
  have e_678_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row678 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_678_4
  simp only [← c42558, ← c42559, ← c42560] at e_678_4
  have hr := e_678_4
  linear_combination hr

theorem publicBatchWrapper86_f9812 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 678 23) = a (.wire 44 63) * a (.virt 8618) := by
  have c42561 := (publicBatchWrapper86_copies1330 a h).2.1
  have c42562 := (publicBatchWrapper86_copies1330 a h).2.2.1
  have c42563 := (publicBatchWrapper86_copies1330 a h).2.2.2.1
  have e_678_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row678 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_678_5
  simp only [← c42561, ← c42562, ← c42563] at e_678_5
  have hr := e_678_5
  linear_combination hr

theorem publicBatchWrapper86_f9813 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 678 27) = a (.wire 44 63) * a (.virt 8619) := by
  have c42564 := (publicBatchWrapper86_copies1330 a h).2.2.2.2.1
  have c42565 := (publicBatchWrapper86_copies1330 a h).2.2.2.2.2.1
  have c42566 := (publicBatchWrapper86_copies1330 a h).2.2.2.2.2.2.1
  have e_678_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row678 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_678_6
  simp only [← c42564, ← c42565, ← c42566] at e_678_6
  have hr := e_678_6
  linear_combination hr

theorem publicBatchWrapper86_f9814 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 678 31) = a (.wire 44 63) * a (.virt 8620) := by
  have c42567 := (publicBatchWrapper86_copies1330 a h).2.2.2.2.2.2.2.1
  have c42568 := (publicBatchWrapper86_copies1330 a h).2.2.2.2.2.2.2.2.1
  have c42569 := (publicBatchWrapper86_copies1330 a h).2.2.2.2.2.2.2.2.2.1
  have e_678_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row678 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_678_7
  simp only [← c42567, ← c42568, ← c42569] at e_678_7
  have hr := e_678_7
  linear_combination hr

theorem publicBatchWrapper86_f9815 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 678 35) = a (.wire 44 63) * a (.virt 8621) := by
  have c42570 := (publicBatchWrapper86_copies1330 a h).2.2.2.2.2.2.2.2.2.2.1
  have c42571 := (publicBatchWrapper86_copies1330 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c42572 := (publicBatchWrapper86_copies1330 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_678_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row678 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_678_8
  simp only [← c42570, ← c42571, ← c42572] at e_678_8
  have hr := e_678_8
  linear_combination hr

theorem publicBatchWrapper86_f9816 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 678 39) = a (.wire 44 63) * a (.virt 8622) := by
  have c42573 := (publicBatchWrapper86_copies1330 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42574 := (publicBatchWrapper86_copies1330 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42575 := (publicBatchWrapper86_copies1330 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_678_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row678 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_678_9
  simp only [← c42573, ← c42574, ← c42575] at e_678_9
  have hr := e_678_9
  linear_combination hr

theorem publicBatchWrapper86_f9817 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 678 43) = a (.wire 44 63) * a (.virt 8623) := by
  have c42576 := (publicBatchWrapper86_copies1330 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42577 := (publicBatchWrapper86_copies1330 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42578 := (publicBatchWrapper86_copies1330 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_678_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row678 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_678_10
  simp only [← c42576, ← c42577, ← c42578] at e_678_10
  have hr := e_678_10
  linear_combination hr

theorem publicBatchWrapper86_f9818 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 678 47) = a (.wire 44 63) * a (.virt 8624) := by
  have c42579 := (publicBatchWrapper86_copies1330 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42580 := (publicBatchWrapper86_copies1330 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42581 := (publicBatchWrapper86_copies1330 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_678_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row678 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_678_11
  simp only [← c42579, ← c42580, ← c42581] at e_678_11
  have hr := e_678_11
  linear_combination hr

theorem publicBatchWrapper86_f9819 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 678 51) = a (.wire 44 63) * a (.virt 8625) := by
  have c42582 := (publicBatchWrapper86_copies1330 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42583 := (publicBatchWrapper86_copies1330 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42584 := (publicBatchWrapper86_copies1330 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_678_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row678 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_678_12
  simp only [← c42582, ← c42583, ← c42584] at e_678_12
  have hr := e_678_12
  linear_combination hr

theorem publicBatchWrapper86_f9820 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 678 55) = a (.wire 44 63) * a (.virt 8626) := by
  have c42585 := (publicBatchWrapper86_copies1330 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42586 := (publicBatchWrapper86_copies1330 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42587 := (publicBatchWrapper86_copies1330 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_678_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row678 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_678_13
  simp only [← c42585, ← c42586, ← c42587] at e_678_13
  have hr := e_678_13
  linear_combination hr

theorem publicBatchWrapper86_f9821 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 678 59) = a (.wire 44 63) * a (.virt 8627) := by
  have c42588 := (publicBatchWrapper86_copies1330 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42589 := (publicBatchWrapper86_copies1330 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c42590 := (publicBatchWrapper86_copies1330 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_678_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row678 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_678_14
  simp only [← c42588, ← c42589, ← c42590] at e_678_14
  have hr := e_678_14
  linear_combination hr

theorem publicBatchWrapper86_f9822 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 678 63) = a (.wire 44 63) * a (.virt 8628) := by
  have c42591 := (publicBatchWrapper86_copies1330 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c42592 := (publicBatchWrapper86_copies1331 a h).1
  have c42593 := (publicBatchWrapper86_copies1331 a h).2.1
  have e_678_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row678 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_678_15
  simp only [← c42591, ← c42592, ← c42593] at e_678_15
  have hr := e_678_15
  linear_combination hr

theorem publicBatchWrapper86_f9823 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 678 67) = a (.wire 44 63) * a (.virt 8629) := by
  have c42594 := (publicBatchWrapper86_copies1331 a h).2.2.1
  have c42595 := (publicBatchWrapper86_copies1331 a h).2.2.2.1
  have c42596 := (publicBatchWrapper86_copies1331 a h).2.2.2.2.1
  have e_678_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row678 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_678_16
  simp only [← c42594, ← c42595, ← c42596] at e_678_16
  have hr := e_678_16
  linear_combination hr

theorem publicBatchWrapper86_f9824 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 678 71) = a (.wire 44 63) * a (.virt 8630) := by
  have c42597 := (publicBatchWrapper86_copies1331 a h).2.2.2.2.2.1
  have c42598 := (publicBatchWrapper86_copies1331 a h).2.2.2.2.2.2.1
  have c42599 := (publicBatchWrapper86_copies1331 a h).2.2.2.2.2.2.2.1
  have e_678_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row678 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_678_17
  simp only [← c42597, ← c42598, ← c42599] at e_678_17
  have hr := e_678_17
  linear_combination hr

theorem publicBatchWrapper86_f9825 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 678 75) = a (.wire 44 63) * a (.virt 8631) := by
  have c42600 := (publicBatchWrapper86_copies1331 a h).2.2.2.2.2.2.2.2.1
  have c42601 := (publicBatchWrapper86_copies1331 a h).2.2.2.2.2.2.2.2.2.1
  have c42602 := (publicBatchWrapper86_copies1331 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_678_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row678 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_678_18
  simp only [← c42600, ← c42601, ← c42602] at e_678_18
  have hr := e_678_18
  linear_combination hr

end Plonky2Spec.Generated
