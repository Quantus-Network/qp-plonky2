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

theorem publicBatchWrapper86_f11826 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 778 79) = a (.wire 58 15) * a (.virt 11112) := by
  have c48603 := (publicBatchWrapper86_copies1518 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48604 := (publicBatchWrapper86_copies1518 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48605 := (publicBatchWrapper86_copies1518 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_778_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row778 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_778_19
  simp only [← c48603, ← c48604, ← c48605] at e_778_19
  have hr := e_778_19
  linear_combination hr

theorem publicBatchWrapper86_f11827 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 779 3) = a (.wire 58 15) * a (.virt 11113) := by
  have c48606 := (publicBatchWrapper86_copies1518 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48607 := (publicBatchWrapper86_copies1518 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c48608 := (publicBatchWrapper86_copies1519 a h).1
  have e_779_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row779 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_779_0
  simp only [← c48606, ← c48607, ← c48608] at e_779_0
  have hr := e_779_0
  linear_combination hr

theorem publicBatchWrapper86_f11828 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 779 7) = a (.wire 58 15) * a (.virt 11114) := by
  have c48609 := (publicBatchWrapper86_copies1519 a h).2.1
  have c48610 := (publicBatchWrapper86_copies1519 a h).2.2.1
  have c48611 := (publicBatchWrapper86_copies1519 a h).2.2.2.1
  have e_779_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row779 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_779_1
  simp only [← c48609, ← c48610, ← c48611] at e_779_1
  have hr := e_779_1
  linear_combination hr

theorem publicBatchWrapper86_f11829 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 779 11) = a (.wire 58 15) * a (.virt 11115) := by
  have c48612 := (publicBatchWrapper86_copies1519 a h).2.2.2.2.1
  have c48613 := (publicBatchWrapper86_copies1519 a h).2.2.2.2.2.1
  have c48614 := (publicBatchWrapper86_copies1519 a h).2.2.2.2.2.2.1
  have e_779_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row779 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_779_2
  simp only [← c48612, ← c48613, ← c48614] at e_779_2
  have hr := e_779_2
  linear_combination hr

theorem publicBatchWrapper86_f11830 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 779 15) = a (.wire 58 15) * a (.virt 11116) := by
  have c48615 := (publicBatchWrapper86_copies1519 a h).2.2.2.2.2.2.2.1
  have c48616 := (publicBatchWrapper86_copies1519 a h).2.2.2.2.2.2.2.2.1
  have c48617 := (publicBatchWrapper86_copies1519 a h).2.2.2.2.2.2.2.2.2.1
  have e_779_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row779 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_779_3
  simp only [← c48615, ← c48616, ← c48617] at e_779_3
  have hr := e_779_3
  linear_combination hr

theorem publicBatchWrapper86_f11831 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 779 19) = a (.wire 58 15) * a (.virt 11117) := by
  have c48618 := (publicBatchWrapper86_copies1519 a h).2.2.2.2.2.2.2.2.2.2.1
  have c48619 := (publicBatchWrapper86_copies1519 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c48620 := (publicBatchWrapper86_copies1519 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_779_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row779 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_779_4
  simp only [← c48618, ← c48619, ← c48620] at e_779_4
  have hr := e_779_4
  linear_combination hr

theorem publicBatchWrapper86_f11832 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 779 23) = a (.wire 58 15) * a (.virt 11118) := by
  have c48621 := (publicBatchWrapper86_copies1519 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48622 := (publicBatchWrapper86_copies1519 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48623 := (publicBatchWrapper86_copies1519 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_779_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row779 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_779_5
  simp only [← c48621, ← c48622, ← c48623] at e_779_5
  have hr := e_779_5
  linear_combination hr

theorem publicBatchWrapper86_f11833 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 779 27) = a (.wire 58 15) * a (.virt 11119) := by
  have c48624 := (publicBatchWrapper86_copies1519 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48625 := (publicBatchWrapper86_copies1519 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48626 := (publicBatchWrapper86_copies1519 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_779_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row779 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_779_6
  simp only [← c48624, ← c48625, ← c48626] at e_779_6
  have hr := e_779_6
  linear_combination hr

theorem publicBatchWrapper86_f11834 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 779 31) = a (.wire 58 15) * a (.virt 11120) := by
  have c48627 := (publicBatchWrapper86_copies1519 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48628 := (publicBatchWrapper86_copies1519 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48629 := (publicBatchWrapper86_copies1519 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_779_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row779 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_779_7
  simp only [← c48627, ← c48628, ← c48629] at e_779_7
  have hr := e_779_7
  linear_combination hr

theorem publicBatchWrapper86_f11835 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 779 35) = a (.wire 58 15) * a (.virt 11121) := by
  have c48630 := (publicBatchWrapper86_copies1519 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48631 := (publicBatchWrapper86_copies1519 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48632 := (publicBatchWrapper86_copies1519 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_779_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row779 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_779_8
  simp only [← c48630, ← c48631, ← c48632] at e_779_8
  have hr := e_779_8
  linear_combination hr

theorem publicBatchWrapper86_f11836 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 779 39) = a (.wire 58 15) * a (.virt 11122) := by
  have c48633 := (publicBatchWrapper86_copies1519 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48634 := (publicBatchWrapper86_copies1519 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48635 := (publicBatchWrapper86_copies1519 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_779_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row779 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_779_9
  simp only [← c48633, ← c48634, ← c48635] at e_779_9
  have hr := e_779_9
  linear_combination hr

theorem publicBatchWrapper86_f11837 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 779 43) = a (.wire 58 15) * a (.virt 11123) := by
  have c48636 := (publicBatchWrapper86_copies1519 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48637 := (publicBatchWrapper86_copies1519 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48638 := (publicBatchWrapper86_copies1519 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_779_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row779 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_779_10
  simp only [← c48636, ← c48637, ← c48638] at e_779_10
  have hr := e_779_10
  linear_combination hr

theorem publicBatchWrapper86_f11838 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 779 47) = a (.wire 58 15) * a (.virt 11124) := by
  have c48639 := (publicBatchWrapper86_copies1519 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c48640 := (publicBatchWrapper86_copies1520 a h).1
  have c48641 := (publicBatchWrapper86_copies1520 a h).2.1
  have e_779_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row779 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_779_11
  simp only [← c48639, ← c48640, ← c48641] at e_779_11
  have hr := e_779_11
  linear_combination hr

theorem publicBatchWrapper86_f11839 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 779 51) = a (.wire 58 15) * a (.virt 11125) := by
  have c48642 := (publicBatchWrapper86_copies1520 a h).2.2.1
  have c48643 := (publicBatchWrapper86_copies1520 a h).2.2.2.1
  have c48644 := (publicBatchWrapper86_copies1520 a h).2.2.2.2.1
  have e_779_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row779 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_779_12
  simp only [← c48642, ← c48643, ← c48644] at e_779_12
  have hr := e_779_12
  linear_combination hr

theorem publicBatchWrapper86_f11840 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 779 55) = a (.wire 58 15) * a (.virt 11126) := by
  have c48645 := (publicBatchWrapper86_copies1520 a h).2.2.2.2.2.1
  have c48646 := (publicBatchWrapper86_copies1520 a h).2.2.2.2.2.2.1
  have c48647 := (publicBatchWrapper86_copies1520 a h).2.2.2.2.2.2.2.1
  have e_779_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row779 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_779_13
  simp only [← c48645, ← c48646, ← c48647] at e_779_13
  have hr := e_779_13
  linear_combination hr

theorem publicBatchWrapper86_f11841 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 779 59) = a (.wire 58 15) * a (.virt 11127) := by
  have c48648 := (publicBatchWrapper86_copies1520 a h).2.2.2.2.2.2.2.2.1
  have c48649 := (publicBatchWrapper86_copies1520 a h).2.2.2.2.2.2.2.2.2.1
  have c48650 := (publicBatchWrapper86_copies1520 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_779_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row779 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_779_14
  simp only [← c48648, ← c48649, ← c48650] at e_779_14
  have hr := e_779_14
  linear_combination hr

theorem publicBatchWrapper86_f11842 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 779 63) = a (.wire 58 15) * a (.virt 11128) := by
  have c48651 := (publicBatchWrapper86_copies1520 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c48652 := (publicBatchWrapper86_copies1520 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48653 := (publicBatchWrapper86_copies1520 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_779_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row779 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_779_15
  simp only [← c48651, ← c48652, ← c48653] at e_779_15
  have hr := e_779_15
  linear_combination hr

theorem publicBatchWrapper86_f11843 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 779 67) = a (.wire 58 15) * a (.virt 11129) := by
  have c48654 := (publicBatchWrapper86_copies1520 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48655 := (publicBatchWrapper86_copies1520 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48656 := (publicBatchWrapper86_copies1520 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_779_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row779 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_779_16
  simp only [← c48654, ← c48655, ← c48656] at e_779_16
  have hr := e_779_16
  linear_combination hr

theorem publicBatchWrapper86_f11844 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 779 71) = a (.wire 58 15) * a (.virt 11130) := by
  have c48657 := (publicBatchWrapper86_copies1520 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48658 := (publicBatchWrapper86_copies1520 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48659 := (publicBatchWrapper86_copies1520 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_779_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row779 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_779_17
  simp only [← c48657, ← c48658, ← c48659] at e_779_17
  have hr := e_779_17
  linear_combination hr

theorem publicBatchWrapper86_f11845 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 779 75) = a (.wire 58 15) * a (.virt 11131) := by
  have c48660 := (publicBatchWrapper86_copies1520 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48661 := (publicBatchWrapper86_copies1520 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48662 := (publicBatchWrapper86_copies1520 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_779_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row779 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_779_18
  simp only [← c48660, ← c48661, ← c48662] at e_779_18
  have hr := e_779_18
  linear_combination hr

theorem publicBatchWrapper86_f11846 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 779 79) = a (.wire 58 15) * a (.virt 11132) := by
  have c48663 := (publicBatchWrapper86_copies1520 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48664 := (publicBatchWrapper86_copies1520 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48665 := (publicBatchWrapper86_copies1520 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_779_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row779 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_779_19
  simp only [← c48663, ← c48664, ← c48665] at e_779_19
  have hr := e_779_19
  linear_combination hr

theorem publicBatchWrapper86_f11847 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 780 3) = a (.wire 58 15) * a (.virt 11133) := by
  have c48666 := (publicBatchWrapper86_copies1520 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48667 := (publicBatchWrapper86_copies1520 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48668 := (publicBatchWrapper86_copies1520 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_780_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row780 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_780_0
  simp only [← c48666, ← c48667, ← c48668] at e_780_0
  have hr := e_780_0
  linear_combination hr

theorem publicBatchWrapper86_f11848 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 780 7) = a (.wire 58 15) * a (.virt 11134) := by
  have c48669 := (publicBatchWrapper86_copies1520 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48670 := (publicBatchWrapper86_copies1520 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48671 := (publicBatchWrapper86_copies1520 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_780_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row780 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_780_1
  simp only [← c48669, ← c48670, ← c48671] at e_780_1
  have hr := e_780_1
  linear_combination hr

theorem publicBatchWrapper86_f11849 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 780 11) = a (.wire 58 15) * a (.virt 11135) := by
  have c48672 := (publicBatchWrapper86_copies1521 a h).1
  have c48673 := (publicBatchWrapper86_copies1521 a h).2.1
  have c48674 := (publicBatchWrapper86_copies1521 a h).2.2.1
  have e_780_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row780 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_780_2
  simp only [← c48672, ← c48673, ← c48674] at e_780_2
  have hr := e_780_2
  linear_combination hr

theorem publicBatchWrapper86_f11850 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 780 15) = a (.wire 58 15) * a (.virt 11136) := by
  have c48675 := (publicBatchWrapper86_copies1521 a h).2.2.2.1
  have c48676 := (publicBatchWrapper86_copies1521 a h).2.2.2.2.1
  have c48677 := (publicBatchWrapper86_copies1521 a h).2.2.2.2.2.1
  have e_780_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row780 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_780_3
  simp only [← c48675, ← c48676, ← c48677] at e_780_3
  have hr := e_780_3
  linear_combination hr

theorem publicBatchWrapper86_f11851 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 780 19) = a (.wire 58 15) * a (.virt 11137) := by
  have c48678 := (publicBatchWrapper86_copies1521 a h).2.2.2.2.2.2.1
  have c48679 := (publicBatchWrapper86_copies1521 a h).2.2.2.2.2.2.2.1
  have c48680 := (publicBatchWrapper86_copies1521 a h).2.2.2.2.2.2.2.2.1
  have e_780_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row780 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_780_4
  simp only [← c48678, ← c48679, ← c48680] at e_780_4
  have hr := e_780_4
  linear_combination hr

theorem publicBatchWrapper86_f11852 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 780 23) = a (.wire 58 15) * a (.virt 11138) := by
  have c48681 := (publicBatchWrapper86_copies1521 a h).2.2.2.2.2.2.2.2.2.1
  have c48682 := (publicBatchWrapper86_copies1521 a h).2.2.2.2.2.2.2.2.2.2.1
  have c48683 := (publicBatchWrapper86_copies1521 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_780_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row780 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_780_5
  simp only [← c48681, ← c48682, ← c48683] at e_780_5
  have hr := e_780_5
  linear_combination hr

theorem publicBatchWrapper86_f11853 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 780 27) = a (.wire 58 15) * a (.virt 11139) := by
  have c48684 := (publicBatchWrapper86_copies1521 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48685 := (publicBatchWrapper86_copies1521 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48686 := (publicBatchWrapper86_copies1521 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_780_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row780 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_780_6
  simp only [← c48684, ← c48685, ← c48686] at e_780_6
  have hr := e_780_6
  linear_combination hr

theorem publicBatchWrapper86_f11854 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 780 31) = a (.wire 58 15) * a (.virt 11140) := by
  have c48687 := (publicBatchWrapper86_copies1521 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48688 := (publicBatchWrapper86_copies1521 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48689 := (publicBatchWrapper86_copies1521 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_780_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row780 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_780_7
  simp only [← c48687, ← c48688, ← c48689] at e_780_7
  have hr := e_780_7
  linear_combination hr

theorem publicBatchWrapper86_f11855 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 780 35) = a (.wire 58 15) * a (.virt 11141) := by
  have c48690 := (publicBatchWrapper86_copies1521 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48691 := (publicBatchWrapper86_copies1521 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48692 := (publicBatchWrapper86_copies1521 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_780_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row780 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_780_8
  simp only [← c48690, ← c48691, ← c48692] at e_780_8
  have hr := e_780_8
  linear_combination hr

theorem publicBatchWrapper86_f11856 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 780 39) = a (.wire 58 15) * a (.virt 11142) := by
  have c48693 := (publicBatchWrapper86_copies1521 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48694 := (publicBatchWrapper86_copies1521 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48695 := (publicBatchWrapper86_copies1521 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_780_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row780 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_780_9
  simp only [← c48693, ← c48694, ← c48695] at e_780_9
  have hr := e_780_9
  linear_combination hr

theorem publicBatchWrapper86_f11857 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 780 43) = a (.wire 58 15) * a (.virt 11143) := by
  have c48696 := (publicBatchWrapper86_copies1521 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48697 := (publicBatchWrapper86_copies1521 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48698 := (publicBatchWrapper86_copies1521 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_780_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row780 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_780_10
  simp only [← c48696, ← c48697, ← c48698] at e_780_10
  have hr := e_780_10
  linear_combination hr

theorem publicBatchWrapper86_f11858 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 780 47) = a (.wire 58 15) * a (.virt 11144) := by
  have c48699 := (publicBatchWrapper86_copies1521 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48700 := (publicBatchWrapper86_copies1521 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48701 := (publicBatchWrapper86_copies1521 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_780_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row780 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_780_11
  simp only [← c48699, ← c48700, ← c48701] at e_780_11
  have hr := e_780_11
  linear_combination hr

theorem publicBatchWrapper86_f11859 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 780 51) = a (.wire 58 15) * a (.virt 11145) := by
  have c48702 := (publicBatchWrapper86_copies1521 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48703 := (publicBatchWrapper86_copies1521 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c48704 := (publicBatchWrapper86_copies1522 a h).1
  have e_780_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row780 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_780_12
  simp only [← c48702, ← c48703, ← c48704] at e_780_12
  have hr := e_780_12
  linear_combination hr

theorem publicBatchWrapper86_f11860 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 780 55) = a (.wire 58 15) * a (.virt 11146) := by
  have c48705 := (publicBatchWrapper86_copies1522 a h).2.1
  have c48706 := (publicBatchWrapper86_copies1522 a h).2.2.1
  have c48707 := (publicBatchWrapper86_copies1522 a h).2.2.2.1
  have e_780_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row780 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_780_13
  simp only [← c48705, ← c48706, ← c48707] at e_780_13
  have hr := e_780_13
  linear_combination hr

theorem publicBatchWrapper86_f11861 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 780 59) = a (.wire 58 15) * a (.virt 11147) := by
  have c48708 := (publicBatchWrapper86_copies1522 a h).2.2.2.2.1
  have c48709 := (publicBatchWrapper86_copies1522 a h).2.2.2.2.2.1
  have c48710 := (publicBatchWrapper86_copies1522 a h).2.2.2.2.2.2.1
  have e_780_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row780 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_780_14
  simp only [← c48708, ← c48709, ← c48710] at e_780_14
  have hr := e_780_14
  linear_combination hr

theorem publicBatchWrapper86_f11862 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 780 63) = a (.wire 58 15) * a (.virt 11148) := by
  have c48711 := (publicBatchWrapper86_copies1522 a h).2.2.2.2.2.2.2.1
  have c48712 := (publicBatchWrapper86_copies1522 a h).2.2.2.2.2.2.2.2.1
  have c48713 := (publicBatchWrapper86_copies1522 a h).2.2.2.2.2.2.2.2.2.1
  have e_780_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row780 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_780_15
  simp only [← c48711, ← c48712, ← c48713] at e_780_15
  have hr := e_780_15
  linear_combination hr

theorem publicBatchWrapper86_f11863 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 780 67) = a (.wire 58 15) * a (.virt 11149) := by
  have c48714 := (publicBatchWrapper86_copies1522 a h).2.2.2.2.2.2.2.2.2.2.1
  have c48715 := (publicBatchWrapper86_copies1522 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c48716 := (publicBatchWrapper86_copies1522 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_780_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row780 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_780_16
  simp only [← c48714, ← c48715, ← c48716] at e_780_16
  have hr := e_780_16
  linear_combination hr

theorem publicBatchWrapper86_f11864 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 780 71) = a (.wire 58 15) * a (.virt 11150) := by
  have c48717 := (publicBatchWrapper86_copies1522 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48718 := (publicBatchWrapper86_copies1522 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48719 := (publicBatchWrapper86_copies1522 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_780_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row780 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_780_17
  simp only [← c48717, ← c48718, ← c48719] at e_780_17
  have hr := e_780_17
  linear_combination hr

theorem publicBatchWrapper86_f11865 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 780 75) = a (.wire 58 15) * a (.virt 11151) := by
  have c48720 := (publicBatchWrapper86_copies1522 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48721 := (publicBatchWrapper86_copies1522 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48722 := (publicBatchWrapper86_copies1522 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_780_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row780 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_780_18
  simp only [← c48720, ← c48721, ← c48722] at e_780_18
  have hr := e_780_18
  linear_combination hr

theorem publicBatchWrapper86_f11866 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 780 79) = a (.wire 58 15) * a (.virt 11152) := by
  have c48723 := (publicBatchWrapper86_copies1522 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48724 := (publicBatchWrapper86_copies1522 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48725 := (publicBatchWrapper86_copies1522 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_780_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row780 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_780_19
  simp only [← c48723, ← c48724, ← c48725] at e_780_19
  have hr := e_780_19
  linear_combination hr

theorem publicBatchWrapper86_f11867 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 781 3) = a (.wire 58 15) * a (.virt 11153) := by
  have c48726 := (publicBatchWrapper86_copies1522 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48727 := (publicBatchWrapper86_copies1522 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48728 := (publicBatchWrapper86_copies1522 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_781_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row781 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_781_0
  simp only [← c48726, ← c48727, ← c48728] at e_781_0
  have hr := e_781_0
  linear_combination hr

theorem publicBatchWrapper86_f11868 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 781 7) = a (.wire 58 15) * a (.virt 11154) := by
  have c48729 := (publicBatchWrapper86_copies1522 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48730 := (publicBatchWrapper86_copies1522 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48731 := (publicBatchWrapper86_copies1522 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_781_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row781 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_781_1
  simp only [← c48729, ← c48730, ← c48731] at e_781_1
  have hr := e_781_1
  linear_combination hr

theorem publicBatchWrapper86_f11869 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 781 11) = a (.wire 58 15) * a (.virt 11155) := by
  have c48732 := (publicBatchWrapper86_copies1522 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48733 := (publicBatchWrapper86_copies1522 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48734 := (publicBatchWrapper86_copies1522 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_781_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row781 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_781_2
  simp only [← c48732, ← c48733, ← c48734] at e_781_2
  have hr := e_781_2
  linear_combination hr

theorem publicBatchWrapper86_f11870 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 781 15) = a (.wire 58 15) * a (.virt 11156) := by
  have c48735 := (publicBatchWrapper86_copies1522 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c48736 := (publicBatchWrapper86_copies1523 a h).1
  have c48737 := (publicBatchWrapper86_copies1523 a h).2.1
  have e_781_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row781 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_781_3
  simp only [← c48735, ← c48736, ← c48737] at e_781_3
  have hr := e_781_3
  linear_combination hr

theorem publicBatchWrapper86_f11871 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 781 19) = a (.wire 58 15) * a (.virt 11157) := by
  have c48738 := (publicBatchWrapper86_copies1523 a h).2.2.1
  have c48739 := (publicBatchWrapper86_copies1523 a h).2.2.2.1
  have c48740 := (publicBatchWrapper86_copies1523 a h).2.2.2.2.1
  have e_781_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row781 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_781_4
  simp only [← c48738, ← c48739, ← c48740] at e_781_4
  have hr := e_781_4
  linear_combination hr

theorem publicBatchWrapper86_f11872 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 781 23) = a (.wire 58 15) * a (.virt 11158) := by
  have c48741 := (publicBatchWrapper86_copies1523 a h).2.2.2.2.2.1
  have c48742 := (publicBatchWrapper86_copies1523 a h).2.2.2.2.2.2.1
  have c48743 := (publicBatchWrapper86_copies1523 a h).2.2.2.2.2.2.2.1
  have e_781_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row781 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_781_5
  simp only [← c48741, ← c48742, ← c48743] at e_781_5
  have hr := e_781_5
  linear_combination hr

theorem publicBatchWrapper86_f11873 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 781 27) = a (.wire 58 15) * a (.virt 11159) := by
  have c48744 := (publicBatchWrapper86_copies1523 a h).2.2.2.2.2.2.2.2.1
  have c48745 := (publicBatchWrapper86_copies1523 a h).2.2.2.2.2.2.2.2.2.1
  have c48746 := (publicBatchWrapper86_copies1523 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_781_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row781 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_781_6
  simp only [← c48744, ← c48745, ← c48746] at e_781_6
  have hr := e_781_6
  linear_combination hr

theorem publicBatchWrapper86_f11874 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 781 31) = a (.wire 58 15) * a (.virt 11160) := by
  have c48747 := (publicBatchWrapper86_copies1523 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c48748 := (publicBatchWrapper86_copies1523 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48749 := (publicBatchWrapper86_copies1523 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_781_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row781 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_781_7
  simp only [← c48747, ← c48748, ← c48749] at e_781_7
  have hr := e_781_7
  linear_combination hr

theorem publicBatchWrapper86_f11875 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 781 35) = a (.wire 58 15) * a (.virt 11161) := by
  have c48750 := (publicBatchWrapper86_copies1523 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48751 := (publicBatchWrapper86_copies1523 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48752 := (publicBatchWrapper86_copies1523 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_781_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row781 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_781_8
  simp only [← c48750, ← c48751, ← c48752] at e_781_8
  have hr := e_781_8
  linear_combination hr

theorem publicBatchWrapper86_f11876 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 781 39) = a (.wire 58 15) * a (.virt 11162) := by
  have c48753 := (publicBatchWrapper86_copies1523 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48754 := (publicBatchWrapper86_copies1523 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48755 := (publicBatchWrapper86_copies1523 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_781_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row781 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_781_9
  simp only [← c48753, ← c48754, ← c48755] at e_781_9
  have hr := e_781_9
  linear_combination hr

theorem publicBatchWrapper86_f11877 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 781 43) = a (.wire 58 15) * a (.virt 11163) := by
  have c48756 := (publicBatchWrapper86_copies1523 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48757 := (publicBatchWrapper86_copies1523 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48758 := (publicBatchWrapper86_copies1523 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_781_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row781 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_781_10
  simp only [← c48756, ← c48757, ← c48758] at e_781_10
  have hr := e_781_10
  linear_combination hr

theorem publicBatchWrapper86_f11878 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 781 47) = a (.wire 58 15) * a (.virt 11164) := by
  have c48759 := (publicBatchWrapper86_copies1523 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48760 := (publicBatchWrapper86_copies1523 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48761 := (publicBatchWrapper86_copies1523 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_781_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row781 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_781_11
  simp only [← c48759, ← c48760, ← c48761] at e_781_11
  have hr := e_781_11
  linear_combination hr

theorem publicBatchWrapper86_f11879 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 781 51) = a (.wire 58 15) * a (.virt 11165) := by
  have c48762 := (publicBatchWrapper86_copies1523 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48763 := (publicBatchWrapper86_copies1523 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48764 := (publicBatchWrapper86_copies1523 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_781_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row781 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_781_12
  simp only [← c48762, ← c48763, ← c48764] at e_781_12
  have hr := e_781_12
  linear_combination hr

theorem publicBatchWrapper86_f11880 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 781 55) = a (.wire 58 15) * a (.virt 11166) := by
  have c48765 := (publicBatchWrapper86_copies1523 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48766 := (publicBatchWrapper86_copies1523 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48767 := (publicBatchWrapper86_copies1523 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_781_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row781 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_781_13
  simp only [← c48765, ← c48766, ← c48767] at e_781_13
  have hr := e_781_13
  linear_combination hr

theorem publicBatchWrapper86_f11881 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 781 59) = a (.wire 58 15) * a (.virt 11167) := by
  have c48768 := (publicBatchWrapper86_copies1524 a h).1
  have c48769 := (publicBatchWrapper86_copies1524 a h).2.1
  have c48770 := (publicBatchWrapper86_copies1524 a h).2.2.1
  have e_781_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row781 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_781_14
  simp only [← c48768, ← c48769, ← c48770] at e_781_14
  have hr := e_781_14
  linear_combination hr

theorem publicBatchWrapper86_f11882 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 781 63) = a (.wire 58 15) * a (.virt 11168) := by
  have c48771 := (publicBatchWrapper86_copies1524 a h).2.2.2.1
  have c48772 := (publicBatchWrapper86_copies1524 a h).2.2.2.2.1
  have c48773 := (publicBatchWrapper86_copies1524 a h).2.2.2.2.2.1
  have e_781_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row781 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_781_15
  simp only [← c48771, ← c48772, ← c48773] at e_781_15
  have hr := e_781_15
  linear_combination hr

theorem publicBatchWrapper86_f11883 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 781 67) = a (.wire 58 15) * a (.virt 11169) := by
  have c48774 := (publicBatchWrapper86_copies1524 a h).2.2.2.2.2.2.1
  have c48775 := (publicBatchWrapper86_copies1524 a h).2.2.2.2.2.2.2.1
  have c48776 := (publicBatchWrapper86_copies1524 a h).2.2.2.2.2.2.2.2.1
  have e_781_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row781 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_781_16
  simp only [← c48774, ← c48775, ← c48776] at e_781_16
  have hr := e_781_16
  linear_combination hr

theorem publicBatchWrapper86_f11884 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 781 71) = a (.wire 58 51) * a (.virt 11210) := by
  have c48777 := (publicBatchWrapper86_copies1524 a h).2.2.2.2.2.2.2.2.2.1
  have c48778 := (publicBatchWrapper86_copies1524 a h).2.2.2.2.2.2.2.2.2.2.1
  have c48779 := (publicBatchWrapper86_copies1524 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_781_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row781 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_781_17
  simp only [← c48777, ← c48778, ← c48779] at e_781_17
  have hr := e_781_17
  linear_combination hr

theorem publicBatchWrapper86_f11885 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 781 75) = a (.wire 58 51) * a (.virt 11211) := by
  have c48780 := (publicBatchWrapper86_copies1524 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48781 := (publicBatchWrapper86_copies1524 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48782 := (publicBatchWrapper86_copies1524 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_781_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row781 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_781_18
  simp only [← c48780, ← c48781, ← c48782] at e_781_18
  have hr := e_781_18
  linear_combination hr

theorem publicBatchWrapper86_f11886 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 781 79) = a (.wire 58 51) * a (.virt 11212) := by
  have c48783 := (publicBatchWrapper86_copies1524 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48784 := (publicBatchWrapper86_copies1524 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48785 := (publicBatchWrapper86_copies1524 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_781_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row781 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_781_19
  simp only [← c48783, ← c48784, ← c48785] at e_781_19
  have hr := e_781_19
  linear_combination hr

theorem publicBatchWrapper86_f11887 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 782 3) = a (.wire 58 51) * a (.virt 11213) := by
  have c48786 := (publicBatchWrapper86_copies1524 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48787 := (publicBatchWrapper86_copies1524 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48788 := (publicBatchWrapper86_copies1524 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_782_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row782 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_782_0
  simp only [← c48786, ← c48787, ← c48788] at e_782_0
  have hr := e_782_0
  linear_combination hr

theorem publicBatchWrapper86_f11888 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 782 7) = a (.wire 58 51) * a (.virt 11214) := by
  have c48789 := (publicBatchWrapper86_copies1524 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48790 := (publicBatchWrapper86_copies1524 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48791 := (publicBatchWrapper86_copies1524 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_782_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row782 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_782_1
  simp only [← c48789, ← c48790, ← c48791] at e_782_1
  have hr := e_782_1
  linear_combination hr

theorem publicBatchWrapper86_f11889 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 782 11) = a (.wire 58 51) * a (.virt 11215) := by
  have c48792 := (publicBatchWrapper86_copies1524 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48793 := (publicBatchWrapper86_copies1524 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48794 := (publicBatchWrapper86_copies1524 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_782_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row782 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_782_2
  simp only [← c48792, ← c48793, ← c48794] at e_782_2
  have hr := e_782_2
  linear_combination hr

theorem publicBatchWrapper86_f11890 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 782 15) = a (.wire 58 51) * a (.virt 11216) := by
  have c48795 := (publicBatchWrapper86_copies1524 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48796 := (publicBatchWrapper86_copies1524 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48797 := (publicBatchWrapper86_copies1524 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_782_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row782 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_782_3
  simp only [← c48795, ← c48796, ← c48797] at e_782_3
  have hr := e_782_3
  linear_combination hr

theorem publicBatchWrapper86_f11891 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 782 19) = a (.wire 58 51) * a (.virt 11217) := by
  have c48798 := (publicBatchWrapper86_copies1524 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48799 := (publicBatchWrapper86_copies1524 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c48800 := (publicBatchWrapper86_copies1525 a h).1
  have e_782_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row782 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_782_4
  simp only [← c48798, ← c48799, ← c48800] at e_782_4
  have hr := e_782_4
  linear_combination hr

theorem publicBatchWrapper86_f11892 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 782 23) = a (.wire 58 51) * a (.virt 11218) := by
  have c48801 := (publicBatchWrapper86_copies1525 a h).2.1
  have c48802 := (publicBatchWrapper86_copies1525 a h).2.2.1
  have c48803 := (publicBatchWrapper86_copies1525 a h).2.2.2.1
  have e_782_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row782 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_782_5
  simp only [← c48801, ← c48802, ← c48803] at e_782_5
  have hr := e_782_5
  linear_combination hr

theorem publicBatchWrapper86_f11893 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 782 27) = a (.wire 58 51) * a (.virt 11219) := by
  have c48804 := (publicBatchWrapper86_copies1525 a h).2.2.2.2.1
  have c48805 := (publicBatchWrapper86_copies1525 a h).2.2.2.2.2.1
  have c48806 := (publicBatchWrapper86_copies1525 a h).2.2.2.2.2.2.1
  have e_782_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row782 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_782_6
  simp only [← c48804, ← c48805, ← c48806] at e_782_6
  have hr := e_782_6
  linear_combination hr

theorem publicBatchWrapper86_f11894 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 782 31) = a (.wire 58 51) * a (.virt 11220) := by
  have c48807 := (publicBatchWrapper86_copies1525 a h).2.2.2.2.2.2.2.1
  have c48808 := (publicBatchWrapper86_copies1525 a h).2.2.2.2.2.2.2.2.1
  have c48809 := (publicBatchWrapper86_copies1525 a h).2.2.2.2.2.2.2.2.2.1
  have e_782_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row782 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_782_7
  simp only [← c48807, ← c48808, ← c48809] at e_782_7
  have hr := e_782_7
  linear_combination hr

theorem publicBatchWrapper86_f11895 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 782 35) = a (.wire 58 51) * a (.virt 11221) := by
  have c48810 := (publicBatchWrapper86_copies1525 a h).2.2.2.2.2.2.2.2.2.2.1
  have c48811 := (publicBatchWrapper86_copies1525 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c48812 := (publicBatchWrapper86_copies1525 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_782_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row782 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_782_8
  simp only [← c48810, ← c48811, ← c48812] at e_782_8
  have hr := e_782_8
  linear_combination hr

theorem publicBatchWrapper86_f11896 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 782 39) = a (.wire 58 51) * a (.virt 11222) := by
  have c48813 := (publicBatchWrapper86_copies1525 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48814 := (publicBatchWrapper86_copies1525 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48815 := (publicBatchWrapper86_copies1525 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_782_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row782 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_782_9
  simp only [← c48813, ← c48814, ← c48815] at e_782_9
  have hr := e_782_9
  linear_combination hr

theorem publicBatchWrapper86_f11897 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 782 43) = a (.wire 58 51) * a (.virt 11223) := by
  have c48816 := (publicBatchWrapper86_copies1525 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48817 := (publicBatchWrapper86_copies1525 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48818 := (publicBatchWrapper86_copies1525 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_782_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row782 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_782_10
  simp only [← c48816, ← c48817, ← c48818] at e_782_10
  have hr := e_782_10
  linear_combination hr

theorem publicBatchWrapper86_f11898 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 782 47) = a (.wire 58 51) * a (.virt 11224) := by
  have c48819 := (publicBatchWrapper86_copies1525 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48820 := (publicBatchWrapper86_copies1525 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48821 := (publicBatchWrapper86_copies1525 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_782_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row782 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_782_11
  simp only [← c48819, ← c48820, ← c48821] at e_782_11
  have hr := e_782_11
  linear_combination hr

theorem publicBatchWrapper86_f11899 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 782 51) = a (.wire 58 51) * a (.virt 11225) := by
  have c48822 := (publicBatchWrapper86_copies1525 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48823 := (publicBatchWrapper86_copies1525 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48824 := (publicBatchWrapper86_copies1525 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_782_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row782 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_782_12
  simp only [← c48822, ← c48823, ← c48824] at e_782_12
  have hr := e_782_12
  linear_combination hr

theorem publicBatchWrapper86_f11900 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 782 55) = a (.wire 58 51) * a (.virt 11226) := by
  have c48825 := (publicBatchWrapper86_copies1525 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48826 := (publicBatchWrapper86_copies1525 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48827 := (publicBatchWrapper86_copies1525 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_782_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row782 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_782_13
  simp only [← c48825, ← c48826, ← c48827] at e_782_13
  have hr := e_782_13
  linear_combination hr

theorem publicBatchWrapper86_f11901 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 782 59) = a (.wire 58 51) * a (.virt 11227) := by
  have c48828 := (publicBatchWrapper86_copies1525 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48829 := (publicBatchWrapper86_copies1525 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48830 := (publicBatchWrapper86_copies1525 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_782_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row782 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_782_14
  simp only [← c48828, ← c48829, ← c48830] at e_782_14
  have hr := e_782_14
  linear_combination hr

theorem publicBatchWrapper86_f11902 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 782 63) = a (.wire 58 51) * a (.virt 11228) := by
  have c48831 := (publicBatchWrapper86_copies1525 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c48832 := (publicBatchWrapper86_copies1526 a h).1
  have c48833 := (publicBatchWrapper86_copies1526 a h).2.1
  have e_782_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row782 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_782_15
  simp only [← c48831, ← c48832, ← c48833] at e_782_15
  have hr := e_782_15
  linear_combination hr

theorem publicBatchWrapper86_f11903 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 782 67) = a (.wire 58 51) * a (.virt 11229) := by
  have c48834 := (publicBatchWrapper86_copies1526 a h).2.2.1
  have c48835 := (publicBatchWrapper86_copies1526 a h).2.2.2.1
  have c48836 := (publicBatchWrapper86_copies1526 a h).2.2.2.2.1
  have e_782_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row782 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_782_16
  simp only [← c48834, ← c48835, ← c48836] at e_782_16
  have hr := e_782_16
  linear_combination hr

theorem publicBatchWrapper86_f11904 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 782 71) = a (.wire 58 51) * a (.virt 11230) := by
  have c48837 := (publicBatchWrapper86_copies1526 a h).2.2.2.2.2.1
  have c48838 := (publicBatchWrapper86_copies1526 a h).2.2.2.2.2.2.1
  have c48839 := (publicBatchWrapper86_copies1526 a h).2.2.2.2.2.2.2.1
  have e_782_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row782 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_782_17
  simp only [← c48837, ← c48838, ← c48839] at e_782_17
  have hr := e_782_17
  linear_combination hr

theorem publicBatchWrapper86_f11905 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 782 75) = a (.wire 58 51) * a (.virt 11231) := by
  have c48840 := (publicBatchWrapper86_copies1526 a h).2.2.2.2.2.2.2.2.1
  have c48841 := (publicBatchWrapper86_copies1526 a h).2.2.2.2.2.2.2.2.2.1
  have c48842 := (publicBatchWrapper86_copies1526 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_782_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row782 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_782_18
  simp only [← c48840, ← c48841, ← c48842] at e_782_18
  have hr := e_782_18
  linear_combination hr

theorem publicBatchWrapper86_f11906 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 782 79) = a (.wire 58 51) * a (.virt 11232) := by
  have c48843 := (publicBatchWrapper86_copies1526 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c48844 := (publicBatchWrapper86_copies1526 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48845 := (publicBatchWrapper86_copies1526 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_782_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row782 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_782_19
  simp only [← c48843, ← c48844, ← c48845] at e_782_19
  have hr := e_782_19
  linear_combination hr

theorem publicBatchWrapper86_f11907 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 783 3) = a (.wire 58 51) * a (.virt 11233) := by
  have c48846 := (publicBatchWrapper86_copies1526 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48847 := (publicBatchWrapper86_copies1526 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48848 := (publicBatchWrapper86_copies1526 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_783_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row783 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_783_0
  simp only [← c48846, ← c48847, ← c48848] at e_783_0
  have hr := e_783_0
  linear_combination hr

theorem publicBatchWrapper86_f11908 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 783 7) = a (.wire 58 51) * a (.virt 11234) := by
  have c48849 := (publicBatchWrapper86_copies1526 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48850 := (publicBatchWrapper86_copies1526 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48851 := (publicBatchWrapper86_copies1526 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_783_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row783 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_783_1
  simp only [← c48849, ← c48850, ← c48851] at e_783_1
  have hr := e_783_1
  linear_combination hr

theorem publicBatchWrapper86_f11909 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 783 11) = a (.wire 58 51) * a (.virt 11235) := by
  have c48852 := (publicBatchWrapper86_copies1526 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48853 := (publicBatchWrapper86_copies1526 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48854 := (publicBatchWrapper86_copies1526 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_783_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row783 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_783_2
  simp only [← c48852, ← c48853, ← c48854] at e_783_2
  have hr := e_783_2
  linear_combination hr

theorem publicBatchWrapper86_f11910 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 783 15) = a (.wire 58 51) * a (.virt 11236) := by
  have c48855 := (publicBatchWrapper86_copies1526 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48856 := (publicBatchWrapper86_copies1526 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48857 := (publicBatchWrapper86_copies1526 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_783_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row783 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_783_3
  simp only [← c48855, ← c48856, ← c48857] at e_783_3
  have hr := e_783_3
  linear_combination hr

theorem publicBatchWrapper86_f11911 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 783 19) = a (.wire 58 51) * a (.virt 11237) := by
  have c48858 := (publicBatchWrapper86_copies1526 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48859 := (publicBatchWrapper86_copies1526 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48860 := (publicBatchWrapper86_copies1526 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_783_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row783 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_783_4
  simp only [← c48858, ← c48859, ← c48860] at e_783_4
  have hr := e_783_4
  linear_combination hr

theorem publicBatchWrapper86_f11912 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 783 23) = a (.wire 58 51) * a (.virt 11238) := by
  have c48861 := (publicBatchWrapper86_copies1526 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48862 := (publicBatchWrapper86_copies1526 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48863 := (publicBatchWrapper86_copies1526 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_783_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row783 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_783_5
  simp only [← c48861, ← c48862, ← c48863] at e_783_5
  have hr := e_783_5
  linear_combination hr

theorem publicBatchWrapper86_f11913 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 783 27) = a (.wire 58 51) * a (.virt 11239) := by
  have c48864 := (publicBatchWrapper86_copies1527 a h).1
  have c48865 := (publicBatchWrapper86_copies1527 a h).2.1
  have c48866 := (publicBatchWrapper86_copies1527 a h).2.2.1
  have e_783_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row783 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_783_6
  simp only [← c48864, ← c48865, ← c48866] at e_783_6
  have hr := e_783_6
  linear_combination hr

theorem publicBatchWrapper86_f11914 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 783 31) = a (.wire 58 51) * a (.virt 11240) := by
  have c48867 := (publicBatchWrapper86_copies1527 a h).2.2.2.1
  have c48868 := (publicBatchWrapper86_copies1527 a h).2.2.2.2.1
  have c48869 := (publicBatchWrapper86_copies1527 a h).2.2.2.2.2.1
  have e_783_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row783 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_783_7
  simp only [← c48867, ← c48868, ← c48869] at e_783_7
  have hr := e_783_7
  linear_combination hr

theorem publicBatchWrapper86_f11915 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 783 35) = a (.wire 58 51) * a (.virt 11241) := by
  have c48870 := (publicBatchWrapper86_copies1527 a h).2.2.2.2.2.2.1
  have c48871 := (publicBatchWrapper86_copies1527 a h).2.2.2.2.2.2.2.1
  have c48872 := (publicBatchWrapper86_copies1527 a h).2.2.2.2.2.2.2.2.1
  have e_783_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row783 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_783_8
  simp only [← c48870, ← c48871, ← c48872] at e_783_8
  have hr := e_783_8
  linear_combination hr

theorem publicBatchWrapper86_f11916 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 783 39) = a (.wire 58 51) * a (.virt 11242) := by
  have c48873 := (publicBatchWrapper86_copies1527 a h).2.2.2.2.2.2.2.2.2.1
  have c48874 := (publicBatchWrapper86_copies1527 a h).2.2.2.2.2.2.2.2.2.2.1
  have c48875 := (publicBatchWrapper86_copies1527 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_783_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row783 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_783_9
  simp only [← c48873, ← c48874, ← c48875] at e_783_9
  have hr := e_783_9
  linear_combination hr

theorem publicBatchWrapper86_f11917 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 783 43) = a (.wire 58 51) * a (.virt 11243) := by
  have c48876 := (publicBatchWrapper86_copies1527 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48877 := (publicBatchWrapper86_copies1527 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48878 := (publicBatchWrapper86_copies1527 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_783_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row783 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_783_10
  simp only [← c48876, ← c48877, ← c48878] at e_783_10
  have hr := e_783_10
  linear_combination hr

theorem publicBatchWrapper86_f11918 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 783 47) = a (.wire 58 51) * a (.virt 11244) := by
  have c48879 := (publicBatchWrapper86_copies1527 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48880 := (publicBatchWrapper86_copies1527 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48881 := (publicBatchWrapper86_copies1527 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_783_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row783 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_783_11
  simp only [← c48879, ← c48880, ← c48881] at e_783_11
  have hr := e_783_11
  linear_combination hr

theorem publicBatchWrapper86_f11919 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 783 51) = a (.wire 58 51) * a (.virt 11245) := by
  have c48882 := (publicBatchWrapper86_copies1527 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48883 := (publicBatchWrapper86_copies1527 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48884 := (publicBatchWrapper86_copies1527 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_783_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row783 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_783_12
  simp only [← c48882, ← c48883, ← c48884] at e_783_12
  have hr := e_783_12
  linear_combination hr

theorem publicBatchWrapper86_f11920 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 783 55) = a (.wire 58 51) * a (.virt 11246) := by
  have c48885 := (publicBatchWrapper86_copies1527 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48886 := (publicBatchWrapper86_copies1527 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48887 := (publicBatchWrapper86_copies1527 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_783_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row783 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_783_13
  simp only [← c48885, ← c48886, ← c48887] at e_783_13
  have hr := e_783_13
  linear_combination hr

theorem publicBatchWrapper86_f11921 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 783 59) = a (.wire 58 51) * a (.virt 11247) := by
  have c48888 := (publicBatchWrapper86_copies1527 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48889 := (publicBatchWrapper86_copies1527 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48890 := (publicBatchWrapper86_copies1527 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_783_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row783 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_783_14
  simp only [← c48888, ← c48889, ← c48890] at e_783_14
  have hr := e_783_14
  linear_combination hr

theorem publicBatchWrapper86_f11922 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 783 63) = a (.wire 58 51) * a (.virt 11248) := by
  have c48891 := (publicBatchWrapper86_copies1527 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48892 := (publicBatchWrapper86_copies1527 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48893 := (publicBatchWrapper86_copies1527 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_783_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row783 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_783_15
  simp only [← c48891, ← c48892, ← c48893] at e_783_15
  have hr := e_783_15
  linear_combination hr

theorem publicBatchWrapper86_f11923 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 783 67) = a (.wire 58 51) * a (.virt 11249) := by
  have c48894 := (publicBatchWrapper86_copies1527 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48895 := (publicBatchWrapper86_copies1527 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c48896 := (publicBatchWrapper86_copies1528 a h).1
  have e_783_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row783 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_783_16
  simp only [← c48894, ← c48895, ← c48896] at e_783_16
  have hr := e_783_16
  linear_combination hr

theorem publicBatchWrapper86_f11924 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 783 71) = a (.wire 58 51) * a (.virt 11250) := by
  have c48897 := (publicBatchWrapper86_copies1528 a h).2.1
  have c48898 := (publicBatchWrapper86_copies1528 a h).2.2.1
  have c48899 := (publicBatchWrapper86_copies1528 a h).2.2.2.1
  have e_783_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row783 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_783_17
  simp only [← c48897, ← c48898, ← c48899] at e_783_17
  have hr := e_783_17
  linear_combination hr

theorem publicBatchWrapper86_f11925 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 783 75) = a (.wire 58 51) * a (.virt 11251) := by
  have c48900 := (publicBatchWrapper86_copies1528 a h).2.2.2.2.1
  have c48901 := (publicBatchWrapper86_copies1528 a h).2.2.2.2.2.1
  have c48902 := (publicBatchWrapper86_copies1528 a h).2.2.2.2.2.2.1
  have e_783_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row783 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_783_18
  simp only [← c48900, ← c48901, ← c48902] at e_783_18
  have hr := e_783_18
  linear_combination hr

theorem publicBatchWrapper86_f11926 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 783 79) = a (.wire 58 51) * a (.virt 11252) := by
  have c48903 := (publicBatchWrapper86_copies1528 a h).2.2.2.2.2.2.2.1
  have c48904 := (publicBatchWrapper86_copies1528 a h).2.2.2.2.2.2.2.2.1
  have c48905 := (publicBatchWrapper86_copies1528 a h).2.2.2.2.2.2.2.2.2.1
  have e_783_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row783 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_783_19
  simp only [← c48903, ← c48904, ← c48905] at e_783_19
  have hr := e_783_19
  linear_combination hr

theorem publicBatchWrapper86_f11927 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 784 3) = a (.wire 58 51) * a (.virt 11253) := by
  have c48906 := (publicBatchWrapper86_copies1528 a h).2.2.2.2.2.2.2.2.2.2.1
  have c48907 := (publicBatchWrapper86_copies1528 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c48908 := (publicBatchWrapper86_copies1528 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_784_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row784 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_784_0
  simp only [← c48906, ← c48907, ← c48908] at e_784_0
  have hr := e_784_0
  linear_combination hr

theorem publicBatchWrapper86_f11928 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 784 7) = a (.wire 58 51) * a (.virt 11254) := by
  have c48909 := (publicBatchWrapper86_copies1528 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48910 := (publicBatchWrapper86_copies1528 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48911 := (publicBatchWrapper86_copies1528 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_784_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row784 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_784_1
  simp only [← c48909, ← c48910, ← c48911] at e_784_1
  have hr := e_784_1
  linear_combination hr

theorem publicBatchWrapper86_f11929 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 784 11) = a (.wire 58 51) * a (.virt 11255) := by
  have c48912 := (publicBatchWrapper86_copies1528 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48913 := (publicBatchWrapper86_copies1528 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48914 := (publicBatchWrapper86_copies1528 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_784_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row784 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_784_2
  simp only [← c48912, ← c48913, ← c48914] at e_784_2
  have hr := e_784_2
  linear_combination hr

theorem publicBatchWrapper86_f11930 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 784 15) = a (.wire 58 51) * a (.virt 11256) := by
  have c48915 := (publicBatchWrapper86_copies1528 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48916 := (publicBatchWrapper86_copies1528 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48917 := (publicBatchWrapper86_copies1528 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_784_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row784 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_784_3
  simp only [← c48915, ← c48916, ← c48917] at e_784_3
  have hr := e_784_3
  linear_combination hr

theorem publicBatchWrapper86_f11931 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 784 19) = a (.wire 58 51) * a (.virt 11257) := by
  have c48918 := (publicBatchWrapper86_copies1528 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48919 := (publicBatchWrapper86_copies1528 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48920 := (publicBatchWrapper86_copies1528 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_784_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row784 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_784_4
  simp only [← c48918, ← c48919, ← c48920] at e_784_4
  have hr := e_784_4
  linear_combination hr

theorem publicBatchWrapper86_f11932 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 784 23) = a (.wire 58 51) * a (.virt 11258) := by
  have c48921 := (publicBatchWrapper86_copies1528 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48922 := (publicBatchWrapper86_copies1528 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48923 := (publicBatchWrapper86_copies1528 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_784_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row784 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_784_5
  simp only [← c48921, ← c48922, ← c48923] at e_784_5
  have hr := e_784_5
  linear_combination hr

theorem publicBatchWrapper86_f11933 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 784 27) = a (.wire 58 51) * a (.virt 11259) := by
  have c48924 := (publicBatchWrapper86_copies1528 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48925 := (publicBatchWrapper86_copies1528 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48926 := (publicBatchWrapper86_copies1528 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_784_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row784 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_784_6
  simp only [← c48924, ← c48925, ← c48926] at e_784_6
  have hr := e_784_6
  linear_combination hr

theorem publicBatchWrapper86_f11934 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 784 31) = a (.wire 58 51) * a (.virt 11260) := by
  have c48927 := (publicBatchWrapper86_copies1528 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c48928 := (publicBatchWrapper86_copies1529 a h).1
  have c48929 := (publicBatchWrapper86_copies1529 a h).2.1
  have e_784_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row784 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_784_7
  simp only [← c48927, ← c48928, ← c48929] at e_784_7
  have hr := e_784_7
  linear_combination hr

theorem publicBatchWrapper86_f11935 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 784 35) = a (.wire 58 51) * a (.virt 11261) := by
  have c48930 := (publicBatchWrapper86_copies1529 a h).2.2.1
  have c48931 := (publicBatchWrapper86_copies1529 a h).2.2.2.1
  have c48932 := (publicBatchWrapper86_copies1529 a h).2.2.2.2.1
  have e_784_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row784 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_784_8
  simp only [← c48930, ← c48931, ← c48932] at e_784_8
  have hr := e_784_8
  linear_combination hr

theorem publicBatchWrapper86_f11936 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 784 39) = a (.wire 58 51) * a (.virt 11262) := by
  have c48933 := (publicBatchWrapper86_copies1529 a h).2.2.2.2.2.1
  have c48934 := (publicBatchWrapper86_copies1529 a h).2.2.2.2.2.2.1
  have c48935 := (publicBatchWrapper86_copies1529 a h).2.2.2.2.2.2.2.1
  have e_784_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row784 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_784_9
  simp only [← c48933, ← c48934, ← c48935] at e_784_9
  have hr := e_784_9
  linear_combination hr

theorem publicBatchWrapper86_f11937 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 784 43) = a (.wire 58 51) * a (.virt 11263) := by
  have c48936 := (publicBatchWrapper86_copies1529 a h).2.2.2.2.2.2.2.2.1
  have c48937 := (publicBatchWrapper86_copies1529 a h).2.2.2.2.2.2.2.2.2.1
  have c48938 := (publicBatchWrapper86_copies1529 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_784_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row784 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_784_10
  simp only [← c48936, ← c48937, ← c48938] at e_784_10
  have hr := e_784_10
  linear_combination hr

theorem publicBatchWrapper86_f11938 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 784 47) = a (.wire 58 51) * a (.virt 11264) := by
  have c48939 := (publicBatchWrapper86_copies1529 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c48940 := (publicBatchWrapper86_copies1529 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48941 := (publicBatchWrapper86_copies1529 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_784_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row784 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_784_11
  simp only [← c48939, ← c48940, ← c48941] at e_784_11
  have hr := e_784_11
  linear_combination hr

theorem publicBatchWrapper86_f11939 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 784 51) = a (.wire 58 51) * a (.virt 11265) := by
  have c48942 := (publicBatchWrapper86_copies1529 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48943 := (publicBatchWrapper86_copies1529 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48944 := (publicBatchWrapper86_copies1529 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_784_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row784 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_784_12
  simp only [← c48942, ← c48943, ← c48944] at e_784_12
  have hr := e_784_12
  linear_combination hr

theorem publicBatchWrapper86_f11940 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 784 55) = a (.wire 58 51) * a (.virt 11266) := by
  have c48945 := (publicBatchWrapper86_copies1529 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48946 := (publicBatchWrapper86_copies1529 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48947 := (publicBatchWrapper86_copies1529 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_784_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row784 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_784_13
  simp only [← c48945, ← c48946, ← c48947] at e_784_13
  have hr := e_784_13
  linear_combination hr

theorem publicBatchWrapper86_f11941 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 784 59) = a (.wire 58 51) * a (.virt 11267) := by
  have c48948 := (publicBatchWrapper86_copies1529 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48949 := (publicBatchWrapper86_copies1529 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48950 := (publicBatchWrapper86_copies1529 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_784_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row784 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_784_14
  simp only [← c48948, ← c48949, ← c48950] at e_784_14
  have hr := e_784_14
  linear_combination hr

theorem publicBatchWrapper86_f11942 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 784 63) = a (.wire 58 51) * a (.virt 11268) := by
  have c48951 := (publicBatchWrapper86_copies1529 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48952 := (publicBatchWrapper86_copies1529 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48953 := (publicBatchWrapper86_copies1529 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_784_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row784 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_784_15
  simp only [← c48951, ← c48952, ← c48953] at e_784_15
  have hr := e_784_15
  linear_combination hr

theorem publicBatchWrapper86_f11943 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 784 67) = a (.wire 58 51) * a (.virt 11269) := by
  have c48954 := (publicBatchWrapper86_copies1529 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48955 := (publicBatchWrapper86_copies1529 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48956 := (publicBatchWrapper86_copies1529 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_784_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row784 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_784_16
  simp only [← c48954, ← c48955, ← c48956] at e_784_16
  have hr := e_784_16
  linear_combination hr

theorem publicBatchWrapper86_f11944 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 784 71) = a (.wire 58 51) * a (.virt 11270) := by
  have c48957 := (publicBatchWrapper86_copies1529 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48958 := (publicBatchWrapper86_copies1529 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48959 := (publicBatchWrapper86_copies1529 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_784_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row784 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_784_17
  simp only [← c48957, ← c48958, ← c48959] at e_784_17
  have hr := e_784_17
  linear_combination hr

theorem publicBatchWrapper86_f11945 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 784 75) = a (.wire 58 51) * a (.virt 11271) := by
  have c48960 := (publicBatchWrapper86_copies1530 a h).1
  have c48961 := (publicBatchWrapper86_copies1530 a h).2.1
  have c48962 := (publicBatchWrapper86_copies1530 a h).2.2.1
  have e_784_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row784 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_784_18
  simp only [← c48960, ← c48961, ← c48962] at e_784_18
  have hr := e_784_18
  linear_combination hr

theorem publicBatchWrapper86_f11946 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 784 79) = a (.wire 58 51) * a (.virt 11272) := by
  have c48963 := (publicBatchWrapper86_copies1530 a h).2.2.2.1
  have c48964 := (publicBatchWrapper86_copies1530 a h).2.2.2.2.1
  have c48965 := (publicBatchWrapper86_copies1530 a h).2.2.2.2.2.1
  have e_784_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row784 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_784_19
  simp only [← c48963, ← c48964, ← c48965] at e_784_19
  have hr := e_784_19
  linear_combination hr

theorem publicBatchWrapper86_f11947 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 785 3) = a (.wire 58 51) * a (.virt 11273) := by
  have c48966 := (publicBatchWrapper86_copies1530 a h).2.2.2.2.2.2.1
  have c48967 := (publicBatchWrapper86_copies1530 a h).2.2.2.2.2.2.2.1
  have c48968 := (publicBatchWrapper86_copies1530 a h).2.2.2.2.2.2.2.2.1
  have e_785_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row785 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_785_0
  simp only [← c48966, ← c48967, ← c48968] at e_785_0
  have hr := e_785_0
  linear_combination hr

theorem publicBatchWrapper86_f11948 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 785 7) = a (.wire 58 51) * a (.virt 11274) := by
  have c48969 := (publicBatchWrapper86_copies1530 a h).2.2.2.2.2.2.2.2.2.1
  have c48970 := (publicBatchWrapper86_copies1530 a h).2.2.2.2.2.2.2.2.2.2.1
  have c48971 := (publicBatchWrapper86_copies1530 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_785_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row785 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_785_1
  simp only [← c48969, ← c48970, ← c48971] at e_785_1
  have hr := e_785_1
  linear_combination hr

theorem publicBatchWrapper86_f11949 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 785 11) = a (.wire 58 51) * a (.virt 11275) := by
  have c48972 := (publicBatchWrapper86_copies1530 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48973 := (publicBatchWrapper86_copies1530 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48974 := (publicBatchWrapper86_copies1530 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_785_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row785 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_785_2
  simp only [← c48972, ← c48973, ← c48974] at e_785_2
  have hr := e_785_2
  linear_combination hr

theorem publicBatchWrapper86_f11950 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 785 15) = a (.wire 58 51) * a (.virt 11276) := by
  have c48975 := (publicBatchWrapper86_copies1530 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48976 := (publicBatchWrapper86_copies1530 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48977 := (publicBatchWrapper86_copies1530 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_785_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row785 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_785_3
  simp only [← c48975, ← c48976, ← c48977] at e_785_3
  have hr := e_785_3
  linear_combination hr

theorem publicBatchWrapper86_f11951 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 785 19) = a (.wire 58 51) * a (.virt 11277) := by
  have c48978 := (publicBatchWrapper86_copies1530 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48979 := (publicBatchWrapper86_copies1530 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48980 := (publicBatchWrapper86_copies1530 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_785_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row785 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_785_4
  simp only [← c48978, ← c48979, ← c48980] at e_785_4
  have hr := e_785_4
  linear_combination hr

theorem publicBatchWrapper86_f11952 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 785 23) = a (.wire 58 51) * a (.virt 11278) := by
  have c48981 := (publicBatchWrapper86_copies1530 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48982 := (publicBatchWrapper86_copies1530 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48983 := (publicBatchWrapper86_copies1530 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_785_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row785 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_785_5
  simp only [← c48981, ← c48982, ← c48983] at e_785_5
  have hr := e_785_5
  linear_combination hr

theorem publicBatchWrapper86_f11953 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 785 27) = a (.wire 58 51) * a (.virt 11279) := by
  have c48984 := (publicBatchWrapper86_copies1530 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48985 := (publicBatchWrapper86_copies1530 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48986 := (publicBatchWrapper86_copies1530 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_785_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row785 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_785_6
  simp only [← c48984, ← c48985, ← c48986] at e_785_6
  have hr := e_785_6
  linear_combination hr

theorem publicBatchWrapper86_f11954 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 785 31) = a (.wire 58 51) * a (.virt 11280) := by
  have c48987 := (publicBatchWrapper86_copies1530 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48988 := (publicBatchWrapper86_copies1530 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48989 := (publicBatchWrapper86_copies1530 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_785_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row785 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_785_7
  simp only [← c48987, ← c48988, ← c48989] at e_785_7
  have hr := e_785_7
  linear_combination hr

theorem publicBatchWrapper86_f11955 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 785 35) = a (.wire 58 51) * a (.virt 11281) := by
  have c48990 := (publicBatchWrapper86_copies1530 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c48991 := (publicBatchWrapper86_copies1530 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c48992 := (publicBatchWrapper86_copies1531 a h).1
  have e_785_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row785 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_785_8
  simp only [← c48990, ← c48991, ← c48992] at e_785_8
  have hr := e_785_8
  linear_combination hr

theorem publicBatchWrapper86_f11956 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 785 39) = a (.wire 58 51) * a (.virt 11282) := by
  have c48993 := (publicBatchWrapper86_copies1531 a h).2.1
  have c48994 := (publicBatchWrapper86_copies1531 a h).2.2.1
  have c48995 := (publicBatchWrapper86_copies1531 a h).2.2.2.1
  have e_785_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row785 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_785_9
  simp only [← c48993, ← c48994, ← c48995] at e_785_9
  have hr := e_785_9
  linear_combination hr

theorem publicBatchWrapper86_f11957 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 785 43) = a (.wire 58 51) * a (.virt 11283) := by
  have c48996 := (publicBatchWrapper86_copies1531 a h).2.2.2.2.1
  have c48997 := (publicBatchWrapper86_copies1531 a h).2.2.2.2.2.1
  have c48998 := (publicBatchWrapper86_copies1531 a h).2.2.2.2.2.2.1
  have e_785_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row785 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_785_10
  simp only [← c48996, ← c48997, ← c48998] at e_785_10
  have hr := e_785_10
  linear_combination hr

theorem publicBatchWrapper86_f11958 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 785 47) = a (.wire 58 51) * a (.virt 11284) := by
  have c48999 := (publicBatchWrapper86_copies1531 a h).2.2.2.2.2.2.2.1
  have c49000 := (publicBatchWrapper86_copies1531 a h).2.2.2.2.2.2.2.2.1
  have c49001 := (publicBatchWrapper86_copies1531 a h).2.2.2.2.2.2.2.2.2.1
  have e_785_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row785 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_785_11
  simp only [← c48999, ← c49000, ← c49001] at e_785_11
  have hr := e_785_11
  linear_combination hr

theorem publicBatchWrapper86_f11959 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 785 51) = a (.wire 58 51) * a (.virt 11285) := by
  have c49002 := (publicBatchWrapper86_copies1531 a h).2.2.2.2.2.2.2.2.2.2.1
  have c49003 := (publicBatchWrapper86_copies1531 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c49004 := (publicBatchWrapper86_copies1531 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_785_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row785 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_785_12
  simp only [← c49002, ← c49003, ← c49004] at e_785_12
  have hr := e_785_12
  linear_combination hr

theorem publicBatchWrapper86_f11960 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 785 55) = a (.wire 58 51) * a (.virt 11286) := by
  have c49005 := (publicBatchWrapper86_copies1531 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49006 := (publicBatchWrapper86_copies1531 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49007 := (publicBatchWrapper86_copies1531 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_785_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row785 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_785_13
  simp only [← c49005, ← c49006, ← c49007] at e_785_13
  have hr := e_785_13
  linear_combination hr

theorem publicBatchWrapper86_f11961 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 785 59) = a (.wire 58 51) * a (.virt 11287) := by
  have c49008 := (publicBatchWrapper86_copies1531 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49009 := (publicBatchWrapper86_copies1531 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49010 := (publicBatchWrapper86_copies1531 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_785_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row785 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_785_14
  simp only [← c49008, ← c49009, ← c49010] at e_785_14
  have hr := e_785_14
  linear_combination hr

theorem publicBatchWrapper86_f11962 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 785 63) = a (.wire 58 51) * a (.virt 11288) := by
  have c49011 := (publicBatchWrapper86_copies1531 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49012 := (publicBatchWrapper86_copies1531 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49013 := (publicBatchWrapper86_copies1531 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_785_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row785 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_785_15
  simp only [← c49011, ← c49012, ← c49013] at e_785_15
  have hr := e_785_15
  linear_combination hr

theorem publicBatchWrapper86_f11963 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 785 67) = a (.wire 58 51) * a (.virt 11289) := by
  have c49014 := (publicBatchWrapper86_copies1531 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49015 := (publicBatchWrapper86_copies1531 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49016 := (publicBatchWrapper86_copies1531 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_785_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row785 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_785_16
  simp only [← c49014, ← c49015, ← c49016] at e_785_16
  have hr := e_785_16
  linear_combination hr

theorem publicBatchWrapper86_f11964 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 785 71) = a (.wire 58 51) * a (.virt 11290) := by
  have c49017 := (publicBatchWrapper86_copies1531 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49018 := (publicBatchWrapper86_copies1531 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49019 := (publicBatchWrapper86_copies1531 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_785_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row785 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_785_17
  simp only [← c49017, ← c49018, ← c49019] at e_785_17
  have hr := e_785_17
  linear_combination hr

theorem publicBatchWrapper86_f11965 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 785 75) = a (.wire 58 51) * a (.virt 11291) := by
  have c49020 := (publicBatchWrapper86_copies1531 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49021 := (publicBatchWrapper86_copies1531 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49022 := (publicBatchWrapper86_copies1531 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_785_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row785 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_785_18
  simp only [← c49020, ← c49021, ← c49022] at e_785_18
  have hr := e_785_18
  linear_combination hr

theorem publicBatchWrapper86_f11966 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 785 79) = a (.wire 58 51) * a (.virt 11292) := by
  have c49023 := (publicBatchWrapper86_copies1531 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c49024 := (publicBatchWrapper86_copies1532 a h).1
  have c49025 := (publicBatchWrapper86_copies1532 a h).2.1
  have e_785_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row785 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_785_19
  simp only [← c49023, ← c49024, ← c49025] at e_785_19
  have hr := e_785_19
  linear_combination hr

theorem publicBatchWrapper86_f11967 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 786 3) = a (.wire 58 51) * a (.virt 11293) := by
  have c49026 := (publicBatchWrapper86_copies1532 a h).2.2.1
  have c49027 := (publicBatchWrapper86_copies1532 a h).2.2.2.1
  have c49028 := (publicBatchWrapper86_copies1532 a h).2.2.2.2.1
  have e_786_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row786 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_786_0
  simp only [← c49026, ← c49027, ← c49028] at e_786_0
  have hr := e_786_0
  linear_combination hr

theorem publicBatchWrapper86_f11968 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 786 7) = a (.wire 58 51) * a (.virt 11294) := by
  have c49029 := (publicBatchWrapper86_copies1532 a h).2.2.2.2.2.1
  have c49030 := (publicBatchWrapper86_copies1532 a h).2.2.2.2.2.2.1
  have c49031 := (publicBatchWrapper86_copies1532 a h).2.2.2.2.2.2.2.1
  have e_786_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row786 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_786_1
  simp only [← c49029, ← c49030, ← c49031] at e_786_1
  have hr := e_786_1
  linear_combination hr

theorem publicBatchWrapper86_f11969 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 786 11) = a (.wire 58 51) * a (.virt 11295) := by
  have c49032 := (publicBatchWrapper86_copies1532 a h).2.2.2.2.2.2.2.2.1
  have c49033 := (publicBatchWrapper86_copies1532 a h).2.2.2.2.2.2.2.2.2.1
  have c49034 := (publicBatchWrapper86_copies1532 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_786_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row786 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_786_2
  simp only [← c49032, ← c49033, ← c49034] at e_786_2
  have hr := e_786_2
  linear_combination hr

theorem publicBatchWrapper86_f11970 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 786 15) = a (.wire 58 51) * a (.virt 11296) := by
  have c49035 := (publicBatchWrapper86_copies1532 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c49036 := (publicBatchWrapper86_copies1532 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49037 := (publicBatchWrapper86_copies1532 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_786_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row786 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_786_3
  simp only [← c49035, ← c49036, ← c49037] at e_786_3
  have hr := e_786_3
  linear_combination hr

theorem publicBatchWrapper86_f11971 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 786 19) = a (.wire 58 51) * a (.virt 11297) := by
  have c49038 := (publicBatchWrapper86_copies1532 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49039 := (publicBatchWrapper86_copies1532 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49040 := (publicBatchWrapper86_copies1532 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_786_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row786 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_786_4
  simp only [← c49038, ← c49039, ← c49040] at e_786_4
  have hr := e_786_4
  linear_combination hr

theorem publicBatchWrapper86_f11972 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 786 23) = a (.wire 58 51) * a (.virt 11298) := by
  have c49041 := (publicBatchWrapper86_copies1532 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49042 := (publicBatchWrapper86_copies1532 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49043 := (publicBatchWrapper86_copies1532 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_786_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row786 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_786_5
  simp only [← c49041, ← c49042, ← c49043] at e_786_5
  have hr := e_786_5
  linear_combination hr

theorem publicBatchWrapper86_f11973 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 786 27) = a (.wire 58 51) * a (.virt 11299) := by
  have c49044 := (publicBatchWrapper86_copies1532 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49045 := (publicBatchWrapper86_copies1532 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49046 := (publicBatchWrapper86_copies1532 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_786_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row786 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_786_6
  simp only [← c49044, ← c49045, ← c49046] at e_786_6
  have hr := e_786_6
  linear_combination hr

theorem publicBatchWrapper86_f11974 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 786 31) = a (.wire 58 51) * a (.virt 11300) := by
  have c49047 := (publicBatchWrapper86_copies1532 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49048 := (publicBatchWrapper86_copies1532 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49049 := (publicBatchWrapper86_copies1532 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_786_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row786 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_786_7
  simp only [← c49047, ← c49048, ← c49049] at e_786_7
  have hr := e_786_7
  linear_combination hr

theorem publicBatchWrapper86_f11975 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 786 35) = a (.wire 58 51) * a (.virt 11301) := by
  have c49050 := (publicBatchWrapper86_copies1532 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49051 := (publicBatchWrapper86_copies1532 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49052 := (publicBatchWrapper86_copies1532 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_786_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row786 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_786_8
  simp only [← c49050, ← c49051, ← c49052] at e_786_8
  have hr := e_786_8
  linear_combination hr

theorem publicBatchWrapper86_f11976 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 786 39) = a (.wire 58 51) * a (.virt 11302) := by
  have c49053 := (publicBatchWrapper86_copies1532 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49054 := (publicBatchWrapper86_copies1532 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49055 := (publicBatchWrapper86_copies1532 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_786_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row786 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_786_9
  simp only [← c49053, ← c49054, ← c49055] at e_786_9
  have hr := e_786_9
  linear_combination hr

theorem publicBatchWrapper86_f11977 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 786 43) = a (.wire 58 51) * a (.virt 11303) := by
  have c49056 := (publicBatchWrapper86_copies1533 a h).1
  have c49057 := (publicBatchWrapper86_copies1533 a h).2.1
  have c49058 := (publicBatchWrapper86_copies1533 a h).2.2.1
  have e_786_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row786 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_786_10
  simp only [← c49056, ← c49057, ← c49058] at e_786_10
  have hr := e_786_10
  linear_combination hr

theorem publicBatchWrapper86_f11978 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 786 47) = a (.wire 58 51) * a (.virt 11304) := by
  have c49059 := (publicBatchWrapper86_copies1533 a h).2.2.2.1
  have c49060 := (publicBatchWrapper86_copies1533 a h).2.2.2.2.1
  have c49061 := (publicBatchWrapper86_copies1533 a h).2.2.2.2.2.1
  have e_786_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row786 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_786_11
  simp only [← c49059, ← c49060, ← c49061] at e_786_11
  have hr := e_786_11
  linear_combination hr

theorem publicBatchWrapper86_f11979 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 786 51) = a (.wire 58 51) * a (.virt 11305) := by
  have c49062 := (publicBatchWrapper86_copies1533 a h).2.2.2.2.2.2.1
  have c49063 := (publicBatchWrapper86_copies1533 a h).2.2.2.2.2.2.2.1
  have c49064 := (publicBatchWrapper86_copies1533 a h).2.2.2.2.2.2.2.2.1
  have e_786_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row786 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_786_12
  simp only [← c49062, ← c49063, ← c49064] at e_786_12
  have hr := e_786_12
  linear_combination hr

theorem publicBatchWrapper86_f11980 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 786 55) = a (.wire 58 51) * a (.virt 11306) := by
  have c49065 := (publicBatchWrapper86_copies1533 a h).2.2.2.2.2.2.2.2.2.1
  have c49066 := (publicBatchWrapper86_copies1533 a h).2.2.2.2.2.2.2.2.2.2.1
  have c49067 := (publicBatchWrapper86_copies1533 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_786_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row786 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_786_13
  simp only [← c49065, ← c49066, ← c49067] at e_786_13
  have hr := e_786_13
  linear_combination hr

theorem publicBatchWrapper86_f11981 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 786 59) = a (.wire 58 51) * a (.virt 11307) := by
  have c49068 := (publicBatchWrapper86_copies1533 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49069 := (publicBatchWrapper86_copies1533 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49070 := (publicBatchWrapper86_copies1533 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_786_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row786 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_786_14
  simp only [← c49068, ← c49069, ← c49070] at e_786_14
  have hr := e_786_14
  linear_combination hr

theorem publicBatchWrapper86_f11982 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 786 63) = a (.wire 58 51) * a (.virt 11308) := by
  have c49071 := (publicBatchWrapper86_copies1533 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49072 := (publicBatchWrapper86_copies1533 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49073 := (publicBatchWrapper86_copies1533 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_786_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row786 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_786_15
  simp only [← c49071, ← c49072, ← c49073] at e_786_15
  have hr := e_786_15
  linear_combination hr

theorem publicBatchWrapper86_f11983 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 786 67) = a (.wire 58 51) * a (.virt 11309) := by
  have c49074 := (publicBatchWrapper86_copies1533 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49075 := (publicBatchWrapper86_copies1533 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49076 := (publicBatchWrapper86_copies1533 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_786_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row786 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_786_16
  simp only [← c49074, ← c49075, ← c49076] at e_786_16
  have hr := e_786_16
  linear_combination hr

theorem publicBatchWrapper86_f11984 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 786 71) = a (.wire 58 51) * a (.virt 11310) := by
  have c49077 := (publicBatchWrapper86_copies1533 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49078 := (publicBatchWrapper86_copies1533 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49079 := (publicBatchWrapper86_copies1533 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_786_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row786 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_786_17
  simp only [← c49077, ← c49078, ← c49079] at e_786_17
  have hr := e_786_17
  linear_combination hr

theorem publicBatchWrapper86_f11985 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 786 75) = a (.wire 58 51) * a (.virt 11311) := by
  have c49080 := (publicBatchWrapper86_copies1533 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49081 := (publicBatchWrapper86_copies1533 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49082 := (publicBatchWrapper86_copies1533 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_786_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row786 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_786_18
  simp only [← c49080, ← c49081, ← c49082] at e_786_18
  have hr := e_786_18
  linear_combination hr

theorem publicBatchWrapper86_f11986 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 786 79) = a (.wire 58 51) * a (.virt 11312) := by
  have c49083 := (publicBatchWrapper86_copies1533 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49084 := (publicBatchWrapper86_copies1533 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49085 := (publicBatchWrapper86_copies1533 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_786_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row786 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_786_19
  simp only [← c49083, ← c49084, ← c49085] at e_786_19
  have hr := e_786_19
  linear_combination hr

theorem publicBatchWrapper86_f11987 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 787 3) = a (.wire 58 51) * a (.virt 11313) := by
  have c49086 := (publicBatchWrapper86_copies1533 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49087 := (publicBatchWrapper86_copies1533 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c49088 := (publicBatchWrapper86_copies1534 a h).1
  have e_787_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row787 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_787_0
  simp only [← c49086, ← c49087, ← c49088] at e_787_0
  have hr := e_787_0
  linear_combination hr

theorem publicBatchWrapper86_f11988 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 787 7) = a (.wire 58 51) * a (.virt 11314) := by
  have c49089 := (publicBatchWrapper86_copies1534 a h).2.1
  have c49090 := (publicBatchWrapper86_copies1534 a h).2.2.1
  have c49091 := (publicBatchWrapper86_copies1534 a h).2.2.2.1
  have e_787_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row787 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_787_1
  simp only [← c49089, ← c49090, ← c49091] at e_787_1
  have hr := e_787_1
  linear_combination hr

theorem publicBatchWrapper86_f11989 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 787 11) = a (.wire 58 51) * a (.virt 11315) := by
  have c49092 := (publicBatchWrapper86_copies1534 a h).2.2.2.2.1
  have c49093 := (publicBatchWrapper86_copies1534 a h).2.2.2.2.2.1
  have c49094 := (publicBatchWrapper86_copies1534 a h).2.2.2.2.2.2.1
  have e_787_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row787 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_787_2
  simp only [← c49092, ← c49093, ← c49094] at e_787_2
  have hr := e_787_2
  linear_combination hr

theorem publicBatchWrapper86_f11990 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 787 15) = a (.wire 58 51) * a (.virt 11316) := by
  have c49095 := (publicBatchWrapper86_copies1534 a h).2.2.2.2.2.2.2.1
  have c49096 := (publicBatchWrapper86_copies1534 a h).2.2.2.2.2.2.2.2.1
  have c49097 := (publicBatchWrapper86_copies1534 a h).2.2.2.2.2.2.2.2.2.1
  have e_787_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row787 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_787_3
  simp only [← c49095, ← c49096, ← c49097] at e_787_3
  have hr := e_787_3
  linear_combination hr

theorem publicBatchWrapper86_f11991 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 787 19) = a (.wire 58 51) * a (.virt 11317) := by
  have c49098 := (publicBatchWrapper86_copies1534 a h).2.2.2.2.2.2.2.2.2.2.1
  have c49099 := (publicBatchWrapper86_copies1534 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c49100 := (publicBatchWrapper86_copies1534 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_787_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row787 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_787_4
  simp only [← c49098, ← c49099, ← c49100] at e_787_4
  have hr := e_787_4
  linear_combination hr

theorem publicBatchWrapper86_f11992 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 787 23) = a (.wire 58 51) * a (.virt 11318) := by
  have c49101 := (publicBatchWrapper86_copies1534 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49102 := (publicBatchWrapper86_copies1534 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49103 := (publicBatchWrapper86_copies1534 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_787_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row787 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_787_5
  simp only [← c49101, ← c49102, ← c49103] at e_787_5
  have hr := e_787_5
  linear_combination hr

theorem publicBatchWrapper86_f11993 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 787 27) = a (.wire 58 51) * a (.virt 11319) := by
  have c49104 := (publicBatchWrapper86_copies1534 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49105 := (publicBatchWrapper86_copies1534 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49106 := (publicBatchWrapper86_copies1534 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_787_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row787 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_787_6
  simp only [← c49104, ← c49105, ← c49106] at e_787_6
  have hr := e_787_6
  linear_combination hr

theorem publicBatchWrapper86_f11994 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 787 31) = a (.wire 58 51) * a (.virt 11320) := by
  have c49107 := (publicBatchWrapper86_copies1534 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49108 := (publicBatchWrapper86_copies1534 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49109 := (publicBatchWrapper86_copies1534 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_787_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row787 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_787_7
  simp only [← c49107, ← c49108, ← c49109] at e_787_7
  have hr := e_787_7
  linear_combination hr

theorem publicBatchWrapper86_f11995 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 787 35) = a (.wire 58 51) * a (.virt 11321) := by
  have c49110 := (publicBatchWrapper86_copies1534 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49111 := (publicBatchWrapper86_copies1534 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49112 := (publicBatchWrapper86_copies1534 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_787_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row787 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_787_8
  simp only [← c49110, ← c49111, ← c49112] at e_787_8
  have hr := e_787_8
  linear_combination hr

theorem publicBatchWrapper86_f11996 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 787 39) = a (.wire 58 51) * a (.virt 11322) := by
  have c49113 := (publicBatchWrapper86_copies1534 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49114 := (publicBatchWrapper86_copies1534 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49115 := (publicBatchWrapper86_copies1534 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_787_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row787 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_787_9
  simp only [← c49113, ← c49114, ← c49115] at e_787_9
  have hr := e_787_9
  linear_combination hr

theorem publicBatchWrapper86_f11997 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 787 43) = a (.wire 58 51) * a (.virt 11323) := by
  have c49116 := (publicBatchWrapper86_copies1534 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49117 := (publicBatchWrapper86_copies1534 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49118 := (publicBatchWrapper86_copies1534 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_787_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row787 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_787_10
  simp only [← c49116, ← c49117, ← c49118] at e_787_10
  have hr := e_787_10
  linear_combination hr

theorem publicBatchWrapper86_f11998 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 787 47) = a (.wire 58 51) * a (.virt 11324) := by
  have c49119 := (publicBatchWrapper86_copies1534 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c49120 := (publicBatchWrapper86_copies1535 a h).1
  have c49121 := (publicBatchWrapper86_copies1535 a h).2.1
  have e_787_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row787 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_787_11
  simp only [← c49119, ← c49120, ← c49121] at e_787_11
  have hr := e_787_11
  linear_combination hr

theorem publicBatchWrapper86_f11999 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 787 51) = a (.wire 58 51) * a (.virt 11325) := by
  have c49122 := (publicBatchWrapper86_copies1535 a h).2.2.1
  have c49123 := (publicBatchWrapper86_copies1535 a h).2.2.2.1
  have c49124 := (publicBatchWrapper86_copies1535 a h).2.2.2.2.1
  have e_787_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row787 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_787_12
  simp only [← c49122, ← c49123, ← c49124] at e_787_12
  have hr := e_787_12
  linear_combination hr

theorem publicBatchWrapper86_f12000 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 787 55) = a (.wire 58 51) * a (.virt 11326) := by
  have c49125 := (publicBatchWrapper86_copies1535 a h).2.2.2.2.2.1
  have c49126 := (publicBatchWrapper86_copies1535 a h).2.2.2.2.2.2.1
  have c49127 := (publicBatchWrapper86_copies1535 a h).2.2.2.2.2.2.2.1
  have e_787_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row787 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_787_13
  simp only [← c49125, ← c49126, ← c49127] at e_787_13
  have hr := e_787_13
  linear_combination hr

theorem publicBatchWrapper86_f12001 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 787 59) = a (.wire 58 51) * a (.virt 11327) := by
  have c49128 := (publicBatchWrapper86_copies1535 a h).2.2.2.2.2.2.2.2.1
  have c49129 := (publicBatchWrapper86_copies1535 a h).2.2.2.2.2.2.2.2.2.1
  have c49130 := (publicBatchWrapper86_copies1535 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_787_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row787 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_787_14
  simp only [← c49128, ← c49129, ← c49130] at e_787_14
  have hr := e_787_14
  linear_combination hr

theorem publicBatchWrapper86_f12002 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 787 63) = a (.wire 58 51) * a (.virt 11328) := by
  have c49131 := (publicBatchWrapper86_copies1535 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c49132 := (publicBatchWrapper86_copies1535 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49133 := (publicBatchWrapper86_copies1535 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_787_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row787 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_787_15
  simp only [← c49131, ← c49132, ← c49133] at e_787_15
  have hr := e_787_15
  linear_combination hr

theorem publicBatchWrapper86_f12003 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 787 67) = a (.wire 58 51) * a (.virt 11329) := by
  have c49134 := (publicBatchWrapper86_copies1535 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49135 := (publicBatchWrapper86_copies1535 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49136 := (publicBatchWrapper86_copies1535 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_787_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row787 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_787_16
  simp only [← c49134, ← c49135, ← c49136] at e_787_16
  have hr := e_787_16
  linear_combination hr

theorem publicBatchWrapper86_f12004 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 787 71) = a (.wire 58 51) * a (.virt 11330) := by
  have c49137 := (publicBatchWrapper86_copies1535 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49138 := (publicBatchWrapper86_copies1535 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49139 := (publicBatchWrapper86_copies1535 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_787_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row787 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_787_17
  simp only [← c49137, ← c49138, ← c49139] at e_787_17
  have hr := e_787_17
  linear_combination hr

theorem publicBatchWrapper86_f12005 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 787 75) = a (.wire 58 51) * a (.virt 11331) := by
  have c49140 := (publicBatchWrapper86_copies1535 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49141 := (publicBatchWrapper86_copies1535 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49142 := (publicBatchWrapper86_copies1535 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_787_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row787 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_787_18
  simp only [← c49140, ← c49141, ← c49142] at e_787_18
  have hr := e_787_18
  linear_combination hr

theorem publicBatchWrapper86_f12006 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 787 79) = a (.wire 58 51) * a (.virt 11332) := by
  have c49143 := (publicBatchWrapper86_copies1535 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49144 := (publicBatchWrapper86_copies1535 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49145 := (publicBatchWrapper86_copies1535 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_787_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row787 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_787_19
  simp only [← c49143, ← c49144, ← c49145] at e_787_19
  have hr := e_787_19
  linear_combination hr

theorem publicBatchWrapper86_f12007 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 788 3) = a (.wire 58 51) * a (.virt 11333) := by
  have c49146 := (publicBatchWrapper86_copies1535 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49147 := (publicBatchWrapper86_copies1535 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49148 := (publicBatchWrapper86_copies1535 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_788_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row788 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_788_0
  simp only [← c49146, ← c49147, ← c49148] at e_788_0
  have hr := e_788_0
  linear_combination hr

theorem publicBatchWrapper86_f12008 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 788 7) = a (.wire 58 51) * a (.virt 11334) := by
  have c49149 := (publicBatchWrapper86_copies1535 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49150 := (publicBatchWrapper86_copies1535 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49151 := (publicBatchWrapper86_copies1535 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_788_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row788 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_788_1
  simp only [← c49149, ← c49150, ← c49151] at e_788_1
  have hr := e_788_1
  linear_combination hr

theorem publicBatchWrapper86_f12009 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 788 11) = a (.wire 58 51) * a (.virt 11335) := by
  have c49152 := (publicBatchWrapper86_copies1536 a h).1
  have c49153 := (publicBatchWrapper86_copies1536 a h).2.1
  have c49154 := (publicBatchWrapper86_copies1536 a h).2.2.1
  have e_788_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row788 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_788_2
  simp only [← c49152, ← c49153, ← c49154] at e_788_2
  have hr := e_788_2
  linear_combination hr

theorem publicBatchWrapper86_f12010 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 788 15) = a (.wire 58 51) * a (.virt 11336) := by
  have c49155 := (publicBatchWrapper86_copies1536 a h).2.2.2.1
  have c49156 := (publicBatchWrapper86_copies1536 a h).2.2.2.2.1
  have c49157 := (publicBatchWrapper86_copies1536 a h).2.2.2.2.2.1
  have e_788_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row788 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_788_3
  simp only [← c49155, ← c49156, ← c49157] at e_788_3
  have hr := e_788_3
  linear_combination hr

theorem publicBatchWrapper86_f12011 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 788 19) = a (.wire 58 51) * a (.virt 11337) := by
  have c49158 := (publicBatchWrapper86_copies1536 a h).2.2.2.2.2.2.1
  have c49159 := (publicBatchWrapper86_copies1536 a h).2.2.2.2.2.2.2.1
  have c49160 := (publicBatchWrapper86_copies1536 a h).2.2.2.2.2.2.2.2.1
  have e_788_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row788 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_788_4
  simp only [← c49158, ← c49159, ← c49160] at e_788_4
  have hr := e_788_4
  linear_combination hr

theorem publicBatchWrapper86_f12012 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 788 23) = a (.wire 58 51) * a (.virt 11338) := by
  have c49161 := (publicBatchWrapper86_copies1536 a h).2.2.2.2.2.2.2.2.2.1
  have c49162 := (publicBatchWrapper86_copies1536 a h).2.2.2.2.2.2.2.2.2.2.1
  have c49163 := (publicBatchWrapper86_copies1536 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_788_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row788 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_788_5
  simp only [← c49161, ← c49162, ← c49163] at e_788_5
  have hr := e_788_5
  linear_combination hr

theorem publicBatchWrapper86_f12013 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 788 27) = a (.wire 58 51) * a (.virt 11339) := by
  have c49164 := (publicBatchWrapper86_copies1536 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49165 := (publicBatchWrapper86_copies1536 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49166 := (publicBatchWrapper86_copies1536 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_788_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row788 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_788_6
  simp only [← c49164, ← c49165, ← c49166] at e_788_6
  have hr := e_788_6
  linear_combination hr

theorem publicBatchWrapper86_f12014 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 788 31) = a (.wire 58 51) * a (.virt 11340) := by
  have c49167 := (publicBatchWrapper86_copies1536 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49168 := (publicBatchWrapper86_copies1536 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49169 := (publicBatchWrapper86_copies1536 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_788_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row788 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_788_7
  simp only [← c49167, ← c49168, ← c49169] at e_788_7
  have hr := e_788_7
  linear_combination hr

theorem publicBatchWrapper86_f12015 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 788 35) = a (.wire 58 51) * a (.virt 11341) := by
  have c49170 := (publicBatchWrapper86_copies1536 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49171 := (publicBatchWrapper86_copies1536 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49172 := (publicBatchWrapper86_copies1536 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_788_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row788 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_788_8
  simp only [← c49170, ← c49171, ← c49172] at e_788_8
  have hr := e_788_8
  linear_combination hr

theorem publicBatchWrapper86_f12016 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 788 39) = a (.wire 58 51) * a (.virt 11342) := by
  have c49173 := (publicBatchWrapper86_copies1536 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49174 := (publicBatchWrapper86_copies1536 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49175 := (publicBatchWrapper86_copies1536 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_788_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row788 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_788_9
  simp only [← c49173, ← c49174, ← c49175] at e_788_9
  have hr := e_788_9
  linear_combination hr

theorem publicBatchWrapper86_f12017 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 788 43) = a (.wire 58 51) * a (.virt 11343) := by
  have c49176 := (publicBatchWrapper86_copies1536 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49177 := (publicBatchWrapper86_copies1536 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49178 := (publicBatchWrapper86_copies1536 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_788_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row788 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_788_10
  simp only [← c49176, ← c49177, ← c49178] at e_788_10
  have hr := e_788_10
  linear_combination hr

theorem publicBatchWrapper86_f12018 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 788 47) = a (.wire 58 51) * a (.virt 11344) := by
  have c49179 := (publicBatchWrapper86_copies1536 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49180 := (publicBatchWrapper86_copies1536 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49181 := (publicBatchWrapper86_copies1536 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_788_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row788 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_788_11
  simp only [← c49179, ← c49180, ← c49181] at e_788_11
  have hr := e_788_11
  linear_combination hr

theorem publicBatchWrapper86_f12019 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 788 51) = a (.wire 58 51) * a (.virt 11345) := by
  have c49182 := (publicBatchWrapper86_copies1536 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49183 := (publicBatchWrapper86_copies1536 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c49184 := (publicBatchWrapper86_copies1537 a h).1
  have e_788_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row788 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_788_12
  simp only [← c49182, ← c49183, ← c49184] at e_788_12
  have hr := e_788_12
  linear_combination hr

theorem publicBatchWrapper86_f12020 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 788 55) = a (.wire 58 51) * a (.virt 11346) := by
  have c49185 := (publicBatchWrapper86_copies1537 a h).2.1
  have c49186 := (publicBatchWrapper86_copies1537 a h).2.2.1
  have c49187 := (publicBatchWrapper86_copies1537 a h).2.2.2.1
  have e_788_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row788 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_788_13
  simp only [← c49185, ← c49186, ← c49187] at e_788_13
  have hr := e_788_13
  linear_combination hr

theorem publicBatchWrapper86_f12021 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 788 59) = a (.wire 58 51) * a (.virt 11347) := by
  have c49188 := (publicBatchWrapper86_copies1537 a h).2.2.2.2.1
  have c49189 := (publicBatchWrapper86_copies1537 a h).2.2.2.2.2.1
  have c49190 := (publicBatchWrapper86_copies1537 a h).2.2.2.2.2.2.1
  have e_788_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row788 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_788_14
  simp only [← c49188, ← c49189, ← c49190] at e_788_14
  have hr := e_788_14
  linear_combination hr

theorem publicBatchWrapper86_f12022 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 788 63) = a (.wire 58 51) * a (.virt 11348) := by
  have c49191 := (publicBatchWrapper86_copies1537 a h).2.2.2.2.2.2.2.1
  have c49192 := (publicBatchWrapper86_copies1537 a h).2.2.2.2.2.2.2.2.1
  have c49193 := (publicBatchWrapper86_copies1537 a h).2.2.2.2.2.2.2.2.2.1
  have e_788_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row788 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_788_15
  simp only [← c49191, ← c49192, ← c49193] at e_788_15
  have hr := e_788_15
  linear_combination hr

theorem publicBatchWrapper86_f12023 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 788 67) = a (.wire 58 51) * a (.virt 11349) := by
  have c49194 := (publicBatchWrapper86_copies1537 a h).2.2.2.2.2.2.2.2.2.2.1
  have c49195 := (publicBatchWrapper86_copies1537 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c49196 := (publicBatchWrapper86_copies1537 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_788_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row788 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_788_16
  simp only [← c49194, ← c49195, ← c49196] at e_788_16
  have hr := e_788_16
  linear_combination hr

theorem publicBatchWrapper86_f12024 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 788 71) = a (.wire 58 51) * a (.virt 11350) := by
  have c49197 := (publicBatchWrapper86_copies1537 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49198 := (publicBatchWrapper86_copies1537 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49199 := (publicBatchWrapper86_copies1537 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_788_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row788 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_788_17
  simp only [← c49197, ← c49198, ← c49199] at e_788_17
  have hr := e_788_17
  linear_combination hr

theorem publicBatchWrapper86_f12025 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 788 75) = a (.wire 58 51) * a (.virt 11351) := by
  have c49200 := (publicBatchWrapper86_copies1537 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49201 := (publicBatchWrapper86_copies1537 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49202 := (publicBatchWrapper86_copies1537 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_788_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row788 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_788_18
  simp only [← c49200, ← c49201, ← c49202] at e_788_18
  have hr := e_788_18
  linear_combination hr

theorem publicBatchWrapper86_f12026 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 788 79) = a (.wire 58 51) * a (.virt 11352) := by
  have c49203 := (publicBatchWrapper86_copies1537 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49204 := (publicBatchWrapper86_copies1537 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49205 := (publicBatchWrapper86_copies1537 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_788_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row788 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_788_19
  simp only [← c49203, ← c49204, ← c49205] at e_788_19
  have hr := e_788_19
  linear_combination hr

theorem publicBatchWrapper86_f12027 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 789 3) = a (.wire 58 51) * a (.virt 11353) := by
  have c49206 := (publicBatchWrapper86_copies1537 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49207 := (publicBatchWrapper86_copies1537 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49208 := (publicBatchWrapper86_copies1537 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_789_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row789 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_789_0
  simp only [← c49206, ← c49207, ← c49208] at e_789_0
  have hr := e_789_0
  linear_combination hr

theorem publicBatchWrapper86_f12028 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 789 7) = a (.wire 58 51) * a (.virt 11354) := by
  have c49209 := (publicBatchWrapper86_copies1537 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49210 := (publicBatchWrapper86_copies1537 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49211 := (publicBatchWrapper86_copies1537 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_789_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row789 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_789_1
  simp only [← c49209, ← c49210, ← c49211] at e_789_1
  have hr := e_789_1
  linear_combination hr

theorem publicBatchWrapper86_f12029 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 789 11) = a (.wire 58 51) * a (.virt 11355) := by
  have c49212 := (publicBatchWrapper86_copies1537 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49213 := (publicBatchWrapper86_copies1537 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49214 := (publicBatchWrapper86_copies1537 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_789_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row789 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_789_2
  simp only [← c49212, ← c49213, ← c49214] at e_789_2
  have hr := e_789_2
  linear_combination hr

theorem publicBatchWrapper86_f12030 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 789 15) = a (.wire 58 51) * a (.virt 11356) := by
  have c49215 := (publicBatchWrapper86_copies1537 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c49216 := (publicBatchWrapper86_copies1538 a h).1
  have c49217 := (publicBatchWrapper86_copies1538 a h).2.1
  have e_789_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row789 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_789_3
  simp only [← c49215, ← c49216, ← c49217] at e_789_3
  have hr := e_789_3
  linear_combination hr

theorem publicBatchWrapper86_f12031 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 789 19) = a (.wire 58 51) * a (.virt 11357) := by
  have c49218 := (publicBatchWrapper86_copies1538 a h).2.2.1
  have c49219 := (publicBatchWrapper86_copies1538 a h).2.2.2.1
  have c49220 := (publicBatchWrapper86_copies1538 a h).2.2.2.2.1
  have e_789_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row789 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_789_4
  simp only [← c49218, ← c49219, ← c49220] at e_789_4
  have hr := e_789_4
  linear_combination hr

theorem publicBatchWrapper86_f12032 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 789 23) = a (.wire 58 51) * a (.virt 11358) := by
  have c49221 := (publicBatchWrapper86_copies1538 a h).2.2.2.2.2.1
  have c49222 := (publicBatchWrapper86_copies1538 a h).2.2.2.2.2.2.1
  have c49223 := (publicBatchWrapper86_copies1538 a h).2.2.2.2.2.2.2.1
  have e_789_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row789 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_789_5
  simp only [← c49221, ← c49222, ← c49223] at e_789_5
  have hr := e_789_5
  linear_combination hr

theorem publicBatchWrapper86_f12033 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 789 27) = a (.wire 58 51) * a (.virt 11359) := by
  have c49224 := (publicBatchWrapper86_copies1538 a h).2.2.2.2.2.2.2.2.1
  have c49225 := (publicBatchWrapper86_copies1538 a h).2.2.2.2.2.2.2.2.2.1
  have c49226 := (publicBatchWrapper86_copies1538 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_789_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row789 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_789_6
  simp only [← c49224, ← c49225, ← c49226] at e_789_6
  have hr := e_789_6
  linear_combination hr

theorem publicBatchWrapper86_f12034 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 789 31) = a (.wire 58 51) * a (.virt 11360) := by
  have c49227 := (publicBatchWrapper86_copies1538 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c49228 := (publicBatchWrapper86_copies1538 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49229 := (publicBatchWrapper86_copies1538 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_789_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row789 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_789_7
  simp only [← c49227, ← c49228, ← c49229] at e_789_7
  have hr := e_789_7
  linear_combination hr

theorem publicBatchWrapper86_f12035 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 789 35) = a (.wire 58 51) * a (.virt 11361) := by
  have c49230 := (publicBatchWrapper86_copies1538 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49231 := (publicBatchWrapper86_copies1538 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49232 := (publicBatchWrapper86_copies1538 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_789_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row789 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_789_8
  simp only [← c49230, ← c49231, ← c49232] at e_789_8
  have hr := e_789_8
  linear_combination hr

theorem publicBatchWrapper86_f12036 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 789 39) = a (.wire 58 51) * a (.virt 11362) := by
  have c49233 := (publicBatchWrapper86_copies1538 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49234 := (publicBatchWrapper86_copies1538 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49235 := (publicBatchWrapper86_copies1538 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_789_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row789 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_789_9
  simp only [← c49233, ← c49234, ← c49235] at e_789_9
  have hr := e_789_9
  linear_combination hr

theorem publicBatchWrapper86_f12037 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 789 43) = a (.wire 58 51) * a (.virt 11363) := by
  have c49236 := (publicBatchWrapper86_copies1538 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49237 := (publicBatchWrapper86_copies1538 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49238 := (publicBatchWrapper86_copies1538 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_789_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row789 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_789_10
  simp only [← c49236, ← c49237, ← c49238] at e_789_10
  have hr := e_789_10
  linear_combination hr

theorem publicBatchWrapper86_f12038 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 789 47) = a (.wire 58 51) * a (.virt 11364) := by
  have c49239 := (publicBatchWrapper86_copies1538 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49240 := (publicBatchWrapper86_copies1538 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49241 := (publicBatchWrapper86_copies1538 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_789_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row789 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_789_11
  simp only [← c49239, ← c49240, ← c49241] at e_789_11
  have hr := e_789_11
  linear_combination hr

theorem publicBatchWrapper86_f12039 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 789 51) = a (.wire 58 51) * a (.virt 11365) := by
  have c49242 := (publicBatchWrapper86_copies1538 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49243 := (publicBatchWrapper86_copies1538 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49244 := (publicBatchWrapper86_copies1538 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_789_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row789 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_789_12
  simp only [← c49242, ← c49243, ← c49244] at e_789_12
  have hr := e_789_12
  linear_combination hr

theorem publicBatchWrapper86_f12040 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 789 55) = a (.wire 58 51) * a (.virt 11366) := by
  have c49245 := (publicBatchWrapper86_copies1538 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49246 := (publicBatchWrapper86_copies1538 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49247 := (publicBatchWrapper86_copies1538 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_789_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row789 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_789_13
  simp only [← c49245, ← c49246, ← c49247] at e_789_13
  have hr := e_789_13
  linear_combination hr

theorem publicBatchWrapper86_f12041 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 789 59) = a (.wire 58 51) * a (.virt 11367) := by
  have c49248 := (publicBatchWrapper86_copies1539 a h).1
  have c49249 := (publicBatchWrapper86_copies1539 a h).2.1
  have c49250 := (publicBatchWrapper86_copies1539 a h).2.2.1
  have e_789_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row789 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_789_14
  simp only [← c49248, ← c49249, ← c49250] at e_789_14
  have hr := e_789_14
  linear_combination hr

theorem publicBatchWrapper86_f12042 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 789 63) = a (.wire 58 51) * a (.virt 11368) := by
  have c49251 := (publicBatchWrapper86_copies1539 a h).2.2.2.1
  have c49252 := (publicBatchWrapper86_copies1539 a h).2.2.2.2.1
  have c49253 := (publicBatchWrapper86_copies1539 a h).2.2.2.2.2.1
  have e_789_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row789 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_789_15
  simp only [← c49251, ← c49252, ← c49253] at e_789_15
  have hr := e_789_15
  linear_combination hr

theorem publicBatchWrapper86_f12043 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 789 67) = a (.wire 58 51) * a (.virt 11369) := by
  have c49254 := (publicBatchWrapper86_copies1539 a h).2.2.2.2.2.2.1
  have c49255 := (publicBatchWrapper86_copies1539 a h).2.2.2.2.2.2.2.1
  have c49256 := (publicBatchWrapper86_copies1539 a h).2.2.2.2.2.2.2.2.1
  have e_789_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row789 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_789_16
  simp only [← c49254, ← c49255, ← c49256] at e_789_16
  have hr := e_789_16
  linear_combination hr

theorem publicBatchWrapper86_f12044 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 789 71) = a (.wire 60 7) * a (.virt 11410) := by
  have c49257 := (publicBatchWrapper86_copies1539 a h).2.2.2.2.2.2.2.2.2.1
  have c49258 := (publicBatchWrapper86_copies1539 a h).2.2.2.2.2.2.2.2.2.2.1
  have c49259 := (publicBatchWrapper86_copies1539 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_789_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row789 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_789_17
  simp only [← c49257, ← c49258, ← c49259] at e_789_17
  have hr := e_789_17
  linear_combination hr

theorem publicBatchWrapper86_f12045 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 789 75) = a (.wire 60 7) * a (.virt 11411) := by
  have c49260 := (publicBatchWrapper86_copies1539 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49261 := (publicBatchWrapper86_copies1539 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49262 := (publicBatchWrapper86_copies1539 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_789_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row789 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_789_18
  simp only [← c49260, ← c49261, ← c49262] at e_789_18
  have hr := e_789_18
  linear_combination hr

theorem publicBatchWrapper86_f12046 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 789 79) = a (.wire 60 7) * a (.virt 11412) := by
  have c49263 := (publicBatchWrapper86_copies1539 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49264 := (publicBatchWrapper86_copies1539 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49265 := (publicBatchWrapper86_copies1539 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_789_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row789 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_789_19
  simp only [← c49263, ← c49264, ← c49265] at e_789_19
  have hr := e_789_19
  linear_combination hr

theorem publicBatchWrapper86_f12047 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 790 3) = a (.wire 60 7) * a (.virt 11413) := by
  have c49266 := (publicBatchWrapper86_copies1539 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49267 := (publicBatchWrapper86_copies1539 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49268 := (publicBatchWrapper86_copies1539 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_790_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row790 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_790_0
  simp only [← c49266, ← c49267, ← c49268] at e_790_0
  have hr := e_790_0
  linear_combination hr

theorem publicBatchWrapper86_f12048 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 790 7) = a (.wire 60 7) * a (.virt 11414) := by
  have c49269 := (publicBatchWrapper86_copies1539 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49270 := (publicBatchWrapper86_copies1539 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49271 := (publicBatchWrapper86_copies1539 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_790_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row790 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_790_1
  simp only [← c49269, ← c49270, ← c49271] at e_790_1
  have hr := e_790_1
  linear_combination hr

theorem publicBatchWrapper86_f12049 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 790 11) = a (.wire 60 7) * a (.virt 11415) := by
  have c49272 := (publicBatchWrapper86_copies1539 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49273 := (publicBatchWrapper86_copies1539 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49274 := (publicBatchWrapper86_copies1539 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_790_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row790 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_790_2
  simp only [← c49272, ← c49273, ← c49274] at e_790_2
  have hr := e_790_2
  linear_combination hr

theorem publicBatchWrapper86_f12050 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 790 15) = a (.wire 60 7) * a (.virt 11416) := by
  have c49275 := (publicBatchWrapper86_copies1539 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49276 := (publicBatchWrapper86_copies1539 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49277 := (publicBatchWrapper86_copies1539 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_790_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row790 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_790_3
  simp only [← c49275, ← c49276, ← c49277] at e_790_3
  have hr := e_790_3
  linear_combination hr

theorem publicBatchWrapper86_f12051 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 790 19) = a (.wire 60 7) * a (.virt 11417) := by
  have c49278 := (publicBatchWrapper86_copies1539 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49279 := (publicBatchWrapper86_copies1539 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c49280 := (publicBatchWrapper86_copies1540 a h).1
  have e_790_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row790 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_790_4
  simp only [← c49278, ← c49279, ← c49280] at e_790_4
  have hr := e_790_4
  linear_combination hr

theorem publicBatchWrapper86_f12052 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 790 23) = a (.wire 60 7) * a (.virt 11418) := by
  have c49281 := (publicBatchWrapper86_copies1540 a h).2.1
  have c49282 := (publicBatchWrapper86_copies1540 a h).2.2.1
  have c49283 := (publicBatchWrapper86_copies1540 a h).2.2.2.1
  have e_790_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row790 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_790_5
  simp only [← c49281, ← c49282, ← c49283] at e_790_5
  have hr := e_790_5
  linear_combination hr

theorem publicBatchWrapper86_f12053 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 790 27) = a (.wire 60 7) * a (.virt 11419) := by
  have c49284 := (publicBatchWrapper86_copies1540 a h).2.2.2.2.1
  have c49285 := (publicBatchWrapper86_copies1540 a h).2.2.2.2.2.1
  have c49286 := (publicBatchWrapper86_copies1540 a h).2.2.2.2.2.2.1
  have e_790_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row790 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_790_6
  simp only [← c49284, ← c49285, ← c49286] at e_790_6
  have hr := e_790_6
  linear_combination hr

theorem publicBatchWrapper86_f12054 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 790 31) = a (.wire 60 7) * a (.virt 11420) := by
  have c49287 := (publicBatchWrapper86_copies1540 a h).2.2.2.2.2.2.2.1
  have c49288 := (publicBatchWrapper86_copies1540 a h).2.2.2.2.2.2.2.2.1
  have c49289 := (publicBatchWrapper86_copies1540 a h).2.2.2.2.2.2.2.2.2.1
  have e_790_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row790 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_790_7
  simp only [← c49287, ← c49288, ← c49289] at e_790_7
  have hr := e_790_7
  linear_combination hr

theorem publicBatchWrapper86_f12055 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 790 35) = a (.wire 60 7) * a (.virt 11421) := by
  have c49290 := (publicBatchWrapper86_copies1540 a h).2.2.2.2.2.2.2.2.2.2.1
  have c49291 := (publicBatchWrapper86_copies1540 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c49292 := (publicBatchWrapper86_copies1540 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_790_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row790 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_790_8
  simp only [← c49290, ← c49291, ← c49292] at e_790_8
  have hr := e_790_8
  linear_combination hr

theorem publicBatchWrapper86_f12056 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 790 39) = a (.wire 60 7) * a (.virt 11422) := by
  have c49293 := (publicBatchWrapper86_copies1540 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49294 := (publicBatchWrapper86_copies1540 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49295 := (publicBatchWrapper86_copies1540 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_790_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row790 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_790_9
  simp only [← c49293, ← c49294, ← c49295] at e_790_9
  have hr := e_790_9
  linear_combination hr

theorem publicBatchWrapper86_f12057 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 790 43) = a (.wire 60 7) * a (.virt 11423) := by
  have c49296 := (publicBatchWrapper86_copies1540 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49297 := (publicBatchWrapper86_copies1540 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49298 := (publicBatchWrapper86_copies1540 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_790_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row790 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_790_10
  simp only [← c49296, ← c49297, ← c49298] at e_790_10
  have hr := e_790_10
  linear_combination hr

theorem publicBatchWrapper86_f12058 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 790 47) = a (.wire 60 7) * a (.virt 11424) := by
  have c49299 := (publicBatchWrapper86_copies1540 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49300 := (publicBatchWrapper86_copies1540 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49301 := (publicBatchWrapper86_copies1540 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_790_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row790 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_790_11
  simp only [← c49299, ← c49300, ← c49301] at e_790_11
  have hr := e_790_11
  linear_combination hr

theorem publicBatchWrapper86_f12059 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 790 51) = a (.wire 60 7) * a (.virt 11425) := by
  have c49302 := (publicBatchWrapper86_copies1540 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49303 := (publicBatchWrapper86_copies1540 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49304 := (publicBatchWrapper86_copies1540 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_790_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row790 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_790_12
  simp only [← c49302, ← c49303, ← c49304] at e_790_12
  have hr := e_790_12
  linear_combination hr

theorem publicBatchWrapper86_f12060 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 790 55) = a (.wire 60 7) * a (.virt 11426) := by
  have c49305 := (publicBatchWrapper86_copies1540 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49306 := (publicBatchWrapper86_copies1540 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49307 := (publicBatchWrapper86_copies1540 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_790_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row790 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_790_13
  simp only [← c49305, ← c49306, ← c49307] at e_790_13
  have hr := e_790_13
  linear_combination hr

theorem publicBatchWrapper86_f12061 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 790 59) = a (.wire 60 7) * a (.virt 11427) := by
  have c49308 := (publicBatchWrapper86_copies1540 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49309 := (publicBatchWrapper86_copies1540 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49310 := (publicBatchWrapper86_copies1540 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_790_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row790 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_790_14
  simp only [← c49308, ← c49309, ← c49310] at e_790_14
  have hr := e_790_14
  linear_combination hr

theorem publicBatchWrapper86_f12062 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 790 63) = a (.wire 60 7) * a (.virt 11428) := by
  have c49311 := (publicBatchWrapper86_copies1540 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c49312 := (publicBatchWrapper86_copies1541 a h).1
  have c49313 := (publicBatchWrapper86_copies1541 a h).2.1
  have e_790_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row790 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_790_15
  simp only [← c49311, ← c49312, ← c49313] at e_790_15
  have hr := e_790_15
  linear_combination hr

theorem publicBatchWrapper86_f12063 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 790 67) = a (.wire 60 7) * a (.virt 11429) := by
  have c49314 := (publicBatchWrapper86_copies1541 a h).2.2.1
  have c49315 := (publicBatchWrapper86_copies1541 a h).2.2.2.1
  have c49316 := (publicBatchWrapper86_copies1541 a h).2.2.2.2.1
  have e_790_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row790 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_790_16
  simp only [← c49314, ← c49315, ← c49316] at e_790_16
  have hr := e_790_16
  linear_combination hr

theorem publicBatchWrapper86_f12064 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 790 71) = a (.wire 60 7) * a (.virt 11430) := by
  have c49317 := (publicBatchWrapper86_copies1541 a h).2.2.2.2.2.1
  have c49318 := (publicBatchWrapper86_copies1541 a h).2.2.2.2.2.2.1
  have c49319 := (publicBatchWrapper86_copies1541 a h).2.2.2.2.2.2.2.1
  have e_790_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row790 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_790_17
  simp only [← c49317, ← c49318, ← c49319] at e_790_17
  have hr := e_790_17
  linear_combination hr

theorem publicBatchWrapper86_f12065 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 790 75) = a (.wire 60 7) * a (.virt 11431) := by
  have c49320 := (publicBatchWrapper86_copies1541 a h).2.2.2.2.2.2.2.2.1
  have c49321 := (publicBatchWrapper86_copies1541 a h).2.2.2.2.2.2.2.2.2.1
  have c49322 := (publicBatchWrapper86_copies1541 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_790_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row790 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_790_18
  simp only [← c49320, ← c49321, ← c49322] at e_790_18
  have hr := e_790_18
  linear_combination hr

theorem publicBatchWrapper86_f12066 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 790 79) = a (.wire 60 7) * a (.virt 11432) := by
  have c49323 := (publicBatchWrapper86_copies1541 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c49324 := (publicBatchWrapper86_copies1541 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49325 := (publicBatchWrapper86_copies1541 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_790_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row790 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_790_19
  simp only [← c49323, ← c49324, ← c49325] at e_790_19
  have hr := e_790_19
  linear_combination hr

theorem publicBatchWrapper86_f12067 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 791 3) = a (.wire 60 7) * a (.virt 11433) := by
  have c49326 := (publicBatchWrapper86_copies1541 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49327 := (publicBatchWrapper86_copies1541 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49328 := (publicBatchWrapper86_copies1541 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_791_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row791 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_791_0
  simp only [← c49326, ← c49327, ← c49328] at e_791_0
  have hr := e_791_0
  linear_combination hr

theorem publicBatchWrapper86_f12068 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 791 7) = a (.wire 60 7) * a (.virt 11434) := by
  have c49329 := (publicBatchWrapper86_copies1541 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49330 := (publicBatchWrapper86_copies1541 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49331 := (publicBatchWrapper86_copies1541 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_791_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row791 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_791_1
  simp only [← c49329, ← c49330, ← c49331] at e_791_1
  have hr := e_791_1
  linear_combination hr

theorem publicBatchWrapper86_f12069 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 791 11) = a (.wire 60 7) * a (.virt 11435) := by
  have c49332 := (publicBatchWrapper86_copies1541 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49333 := (publicBatchWrapper86_copies1541 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49334 := (publicBatchWrapper86_copies1541 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_791_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row791 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_791_2
  simp only [← c49332, ← c49333, ← c49334] at e_791_2
  have hr := e_791_2
  linear_combination hr

theorem publicBatchWrapper86_f12070 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 791 15) = a (.wire 60 7) * a (.virt 11436) := by
  have c49335 := (publicBatchWrapper86_copies1541 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49336 := (publicBatchWrapper86_copies1541 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49337 := (publicBatchWrapper86_copies1541 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_791_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row791 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_791_3
  simp only [← c49335, ← c49336, ← c49337] at e_791_3
  have hr := e_791_3
  linear_combination hr

theorem publicBatchWrapper86_f12071 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 791 19) = a (.wire 60 7) * a (.virt 11437) := by
  have c49338 := (publicBatchWrapper86_copies1541 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49339 := (publicBatchWrapper86_copies1541 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49340 := (publicBatchWrapper86_copies1541 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_791_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row791 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_791_4
  simp only [← c49338, ← c49339, ← c49340] at e_791_4
  have hr := e_791_4
  linear_combination hr

theorem publicBatchWrapper86_f12072 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 791 23) = a (.wire 60 7) * a (.virt 11438) := by
  have c49341 := (publicBatchWrapper86_copies1541 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49342 := (publicBatchWrapper86_copies1541 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49343 := (publicBatchWrapper86_copies1541 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_791_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row791 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_791_5
  simp only [← c49341, ← c49342, ← c49343] at e_791_5
  have hr := e_791_5
  linear_combination hr

theorem publicBatchWrapper86_f12073 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 791 27) = a (.wire 60 7) * a (.virt 11439) := by
  have c49344 := (publicBatchWrapper86_copies1542 a h).1
  have c49345 := (publicBatchWrapper86_copies1542 a h).2.1
  have c49346 := (publicBatchWrapper86_copies1542 a h).2.2.1
  have e_791_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row791 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_791_6
  simp only [← c49344, ← c49345, ← c49346] at e_791_6
  have hr := e_791_6
  linear_combination hr

theorem publicBatchWrapper86_f12074 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 791 31) = a (.wire 60 7) * a (.virt 11440) := by
  have c49347 := (publicBatchWrapper86_copies1542 a h).2.2.2.1
  have c49348 := (publicBatchWrapper86_copies1542 a h).2.2.2.2.1
  have c49349 := (publicBatchWrapper86_copies1542 a h).2.2.2.2.2.1
  have e_791_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row791 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_791_7
  simp only [← c49347, ← c49348, ← c49349] at e_791_7
  have hr := e_791_7
  linear_combination hr

theorem publicBatchWrapper86_f12075 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 791 35) = a (.wire 60 7) * a (.virt 11441) := by
  have c49350 := (publicBatchWrapper86_copies1542 a h).2.2.2.2.2.2.1
  have c49351 := (publicBatchWrapper86_copies1542 a h).2.2.2.2.2.2.2.1
  have c49352 := (publicBatchWrapper86_copies1542 a h).2.2.2.2.2.2.2.2.1
  have e_791_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row791 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_791_8
  simp only [← c49350, ← c49351, ← c49352] at e_791_8
  have hr := e_791_8
  linear_combination hr

theorem publicBatchWrapper86_f12076 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 791 39) = a (.wire 60 7) * a (.virt 11442) := by
  have c49353 := (publicBatchWrapper86_copies1542 a h).2.2.2.2.2.2.2.2.2.1
  have c49354 := (publicBatchWrapper86_copies1542 a h).2.2.2.2.2.2.2.2.2.2.1
  have c49355 := (publicBatchWrapper86_copies1542 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_791_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row791 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_791_9
  simp only [← c49353, ← c49354, ← c49355] at e_791_9
  have hr := e_791_9
  linear_combination hr

theorem publicBatchWrapper86_f12077 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 791 43) = a (.wire 60 7) * a (.virt 11443) := by
  have c49356 := (publicBatchWrapper86_copies1542 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49357 := (publicBatchWrapper86_copies1542 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49358 := (publicBatchWrapper86_copies1542 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_791_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row791 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_791_10
  simp only [← c49356, ← c49357, ← c49358] at e_791_10
  have hr := e_791_10
  linear_combination hr

theorem publicBatchWrapper86_f12078 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 791 47) = a (.wire 60 7) * a (.virt 11444) := by
  have c49359 := (publicBatchWrapper86_copies1542 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49360 := (publicBatchWrapper86_copies1542 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49361 := (publicBatchWrapper86_copies1542 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_791_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row791 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_791_11
  simp only [← c49359, ← c49360, ← c49361] at e_791_11
  have hr := e_791_11
  linear_combination hr

theorem publicBatchWrapper86_f12079 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 791 51) = a (.wire 60 7) * a (.virt 11445) := by
  have c49362 := (publicBatchWrapper86_copies1542 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49363 := (publicBatchWrapper86_copies1542 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49364 := (publicBatchWrapper86_copies1542 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_791_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row791 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_791_12
  simp only [← c49362, ← c49363, ← c49364] at e_791_12
  have hr := e_791_12
  linear_combination hr

theorem publicBatchWrapper86_f12080 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 791 55) = a (.wire 60 7) * a (.virt 11446) := by
  have c49365 := (publicBatchWrapper86_copies1542 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49366 := (publicBatchWrapper86_copies1542 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49367 := (publicBatchWrapper86_copies1542 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_791_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row791 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_791_13
  simp only [← c49365, ← c49366, ← c49367] at e_791_13
  have hr := e_791_13
  linear_combination hr

theorem publicBatchWrapper86_f12081 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 791 59) = a (.wire 60 7) * a (.virt 11447) := by
  have c49368 := (publicBatchWrapper86_copies1542 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49369 := (publicBatchWrapper86_copies1542 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49370 := (publicBatchWrapper86_copies1542 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_791_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row791 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_791_14
  simp only [← c49368, ← c49369, ← c49370] at e_791_14
  have hr := e_791_14
  linear_combination hr

theorem publicBatchWrapper86_f12082 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 791 63) = a (.wire 60 7) * a (.virt 11448) := by
  have c49371 := (publicBatchWrapper86_copies1542 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49372 := (publicBatchWrapper86_copies1542 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49373 := (publicBatchWrapper86_copies1542 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_791_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row791 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_791_15
  simp only [← c49371, ← c49372, ← c49373] at e_791_15
  have hr := e_791_15
  linear_combination hr

theorem publicBatchWrapper86_f12083 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 791 67) = a (.wire 60 7) * a (.virt 11449) := by
  have c49374 := (publicBatchWrapper86_copies1542 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49375 := (publicBatchWrapper86_copies1542 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c49376 := (publicBatchWrapper86_copies1543 a h).1
  have e_791_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row791 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_791_16
  simp only [← c49374, ← c49375, ← c49376] at e_791_16
  have hr := e_791_16
  linear_combination hr

theorem publicBatchWrapper86_f12084 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 791 71) = a (.wire 60 7) * a (.virt 11450) := by
  have c49377 := (publicBatchWrapper86_copies1543 a h).2.1
  have c49378 := (publicBatchWrapper86_copies1543 a h).2.2.1
  have c49379 := (publicBatchWrapper86_copies1543 a h).2.2.2.1
  have e_791_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row791 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_791_17
  simp only [← c49377, ← c49378, ← c49379] at e_791_17
  have hr := e_791_17
  linear_combination hr

theorem publicBatchWrapper86_f12085 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 791 75) = a (.wire 60 7) * a (.virt 11451) := by
  have c49380 := (publicBatchWrapper86_copies1543 a h).2.2.2.2.1
  have c49381 := (publicBatchWrapper86_copies1543 a h).2.2.2.2.2.1
  have c49382 := (publicBatchWrapper86_copies1543 a h).2.2.2.2.2.2.1
  have e_791_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row791 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_791_18
  simp only [← c49380, ← c49381, ← c49382] at e_791_18
  have hr := e_791_18
  linear_combination hr

theorem publicBatchWrapper86_f12086 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 791 79) = a (.wire 60 7) * a (.virt 11452) := by
  have c49383 := (publicBatchWrapper86_copies1543 a h).2.2.2.2.2.2.2.1
  have c49384 := (publicBatchWrapper86_copies1543 a h).2.2.2.2.2.2.2.2.1
  have c49385 := (publicBatchWrapper86_copies1543 a h).2.2.2.2.2.2.2.2.2.1
  have e_791_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row791 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_791_19
  simp only [← c49383, ← c49384, ← c49385] at e_791_19
  have hr := e_791_19
  linear_combination hr

theorem publicBatchWrapper86_f12087 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 792 3) = a (.wire 60 7) * a (.virt 11453) := by
  have c49386 := (publicBatchWrapper86_copies1543 a h).2.2.2.2.2.2.2.2.2.2.1
  have c49387 := (publicBatchWrapper86_copies1543 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c49388 := (publicBatchWrapper86_copies1543 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_792_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row792 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_792_0
  simp only [← c49386, ← c49387, ← c49388] at e_792_0
  have hr := e_792_0
  linear_combination hr

theorem publicBatchWrapper86_f12088 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 792 7) = a (.wire 60 7) * a (.virt 11454) := by
  have c49389 := (publicBatchWrapper86_copies1543 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49390 := (publicBatchWrapper86_copies1543 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49391 := (publicBatchWrapper86_copies1543 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_792_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row792 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_792_1
  simp only [← c49389, ← c49390, ← c49391] at e_792_1
  have hr := e_792_1
  linear_combination hr

theorem publicBatchWrapper86_f12089 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 792 11) = a (.wire 60 7) * a (.virt 11455) := by
  have c49392 := (publicBatchWrapper86_copies1543 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49393 := (publicBatchWrapper86_copies1543 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49394 := (publicBatchWrapper86_copies1543 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_792_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row792 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_792_2
  simp only [← c49392, ← c49393, ← c49394] at e_792_2
  have hr := e_792_2
  linear_combination hr

theorem publicBatchWrapper86_f12090 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 792 15) = a (.wire 60 7) * a (.virt 11456) := by
  have c49395 := (publicBatchWrapper86_copies1543 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49396 := (publicBatchWrapper86_copies1543 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49397 := (publicBatchWrapper86_copies1543 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_792_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row792 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_792_3
  simp only [← c49395, ← c49396, ← c49397] at e_792_3
  have hr := e_792_3
  linear_combination hr

theorem publicBatchWrapper86_f12091 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 792 19) = a (.wire 60 7) * a (.virt 11457) := by
  have c49398 := (publicBatchWrapper86_copies1543 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49399 := (publicBatchWrapper86_copies1543 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49400 := (publicBatchWrapper86_copies1543 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_792_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row792 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_792_4
  simp only [← c49398, ← c49399, ← c49400] at e_792_4
  have hr := e_792_4
  linear_combination hr

theorem publicBatchWrapper86_f12092 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 792 23) = a (.wire 60 7) * a (.virt 11458) := by
  have c49401 := (publicBatchWrapper86_copies1543 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49402 := (publicBatchWrapper86_copies1543 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49403 := (publicBatchWrapper86_copies1543 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_792_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row792 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_792_5
  simp only [← c49401, ← c49402, ← c49403] at e_792_5
  have hr := e_792_5
  linear_combination hr

theorem publicBatchWrapper86_f12093 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 792 27) = a (.wire 60 7) * a (.virt 11459) := by
  have c49404 := (publicBatchWrapper86_copies1543 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49405 := (publicBatchWrapper86_copies1543 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49406 := (publicBatchWrapper86_copies1543 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_792_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row792 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_792_6
  simp only [← c49404, ← c49405, ← c49406] at e_792_6
  have hr := e_792_6
  linear_combination hr

theorem publicBatchWrapper86_f12094 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 792 31) = a (.wire 60 7) * a (.virt 11460) := by
  have c49407 := (publicBatchWrapper86_copies1543 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c49408 := (publicBatchWrapper86_copies1544 a h).1
  have c49409 := (publicBatchWrapper86_copies1544 a h).2.1
  have e_792_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row792 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_792_7
  simp only [← c49407, ← c49408, ← c49409] at e_792_7
  have hr := e_792_7
  linear_combination hr

theorem publicBatchWrapper86_f12095 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 792 35) = a (.wire 60 7) * a (.virt 11461) := by
  have c49410 := (publicBatchWrapper86_copies1544 a h).2.2.1
  have c49411 := (publicBatchWrapper86_copies1544 a h).2.2.2.1
  have c49412 := (publicBatchWrapper86_copies1544 a h).2.2.2.2.1
  have e_792_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row792 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_792_8
  simp only [← c49410, ← c49411, ← c49412] at e_792_8
  have hr := e_792_8
  linear_combination hr

theorem publicBatchWrapper86_f12096 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 792 39) = a (.wire 60 7) * a (.virt 11462) := by
  have c49413 := (publicBatchWrapper86_copies1544 a h).2.2.2.2.2.1
  have c49414 := (publicBatchWrapper86_copies1544 a h).2.2.2.2.2.2.1
  have c49415 := (publicBatchWrapper86_copies1544 a h).2.2.2.2.2.2.2.1
  have e_792_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row792 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_792_9
  simp only [← c49413, ← c49414, ← c49415] at e_792_9
  have hr := e_792_9
  linear_combination hr

theorem publicBatchWrapper86_f12097 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 792 43) = a (.wire 60 7) * a (.virt 11463) := by
  have c49416 := (publicBatchWrapper86_copies1544 a h).2.2.2.2.2.2.2.2.1
  have c49417 := (publicBatchWrapper86_copies1544 a h).2.2.2.2.2.2.2.2.2.1
  have c49418 := (publicBatchWrapper86_copies1544 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_792_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row792 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_792_10
  simp only [← c49416, ← c49417, ← c49418] at e_792_10
  have hr := e_792_10
  linear_combination hr

theorem publicBatchWrapper86_f12098 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 792 47) = a (.wire 60 7) * a (.virt 11464) := by
  have c49419 := (publicBatchWrapper86_copies1544 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c49420 := (publicBatchWrapper86_copies1544 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49421 := (publicBatchWrapper86_copies1544 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_792_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row792 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_792_11
  simp only [← c49419, ← c49420, ← c49421] at e_792_11
  have hr := e_792_11
  linear_combination hr

theorem publicBatchWrapper86_f12099 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 792 51) = a (.wire 60 7) * a (.virt 11465) := by
  have c49422 := (publicBatchWrapper86_copies1544 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49423 := (publicBatchWrapper86_copies1544 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49424 := (publicBatchWrapper86_copies1544 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_792_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row792 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_792_12
  simp only [← c49422, ← c49423, ← c49424] at e_792_12
  have hr := e_792_12
  linear_combination hr

theorem publicBatchWrapper86_f12100 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 792 55) = a (.wire 60 7) * a (.virt 11466) := by
  have c49425 := (publicBatchWrapper86_copies1544 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49426 := (publicBatchWrapper86_copies1544 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49427 := (publicBatchWrapper86_copies1544 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_792_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row792 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_792_13
  simp only [← c49425, ← c49426, ← c49427] at e_792_13
  have hr := e_792_13
  linear_combination hr

theorem publicBatchWrapper86_f12101 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 792 59) = a (.wire 60 7) * a (.virt 11467) := by
  have c49428 := (publicBatchWrapper86_copies1544 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49429 := (publicBatchWrapper86_copies1544 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49430 := (publicBatchWrapper86_copies1544 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_792_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row792 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_792_14
  simp only [← c49428, ← c49429, ← c49430] at e_792_14
  have hr := e_792_14
  linear_combination hr

theorem publicBatchWrapper86_f12102 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 792 63) = a (.wire 60 7) * a (.virt 11468) := by
  have c49431 := (publicBatchWrapper86_copies1544 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49432 := (publicBatchWrapper86_copies1544 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49433 := (publicBatchWrapper86_copies1544 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_792_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row792 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_792_15
  simp only [← c49431, ← c49432, ← c49433] at e_792_15
  have hr := e_792_15
  linear_combination hr

theorem publicBatchWrapper86_f12103 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 792 67) = a (.wire 60 7) * a (.virt 11469) := by
  have c49434 := (publicBatchWrapper86_copies1544 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49435 := (publicBatchWrapper86_copies1544 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49436 := (publicBatchWrapper86_copies1544 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_792_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row792 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_792_16
  simp only [← c49434, ← c49435, ← c49436] at e_792_16
  have hr := e_792_16
  linear_combination hr

theorem publicBatchWrapper86_f12104 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 792 71) = a (.wire 60 7) * a (.virt 11470) := by
  have c49437 := (publicBatchWrapper86_copies1544 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49438 := (publicBatchWrapper86_copies1544 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49439 := (publicBatchWrapper86_copies1544 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_792_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row792 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_792_17
  simp only [← c49437, ← c49438, ← c49439] at e_792_17
  have hr := e_792_17
  linear_combination hr

theorem publicBatchWrapper86_f12105 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 792 75) = a (.wire 60 7) * a (.virt 11471) := by
  have c49440 := (publicBatchWrapper86_copies1545 a h).1
  have c49441 := (publicBatchWrapper86_copies1545 a h).2.1
  have c49442 := (publicBatchWrapper86_copies1545 a h).2.2.1
  have e_792_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row792 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_792_18
  simp only [← c49440, ← c49441, ← c49442] at e_792_18
  have hr := e_792_18
  linear_combination hr

theorem publicBatchWrapper86_f12106 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 792 79) = a (.wire 60 7) * a (.virt 11472) := by
  have c49443 := (publicBatchWrapper86_copies1545 a h).2.2.2.1
  have c49444 := (publicBatchWrapper86_copies1545 a h).2.2.2.2.1
  have c49445 := (publicBatchWrapper86_copies1545 a h).2.2.2.2.2.1
  have e_792_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row792 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_792_19
  simp only [← c49443, ← c49444, ← c49445] at e_792_19
  have hr := e_792_19
  linear_combination hr

theorem publicBatchWrapper86_f12107 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 793 3) = a (.wire 60 7) * a (.virt 11473) := by
  have c49446 := (publicBatchWrapper86_copies1545 a h).2.2.2.2.2.2.1
  have c49447 := (publicBatchWrapper86_copies1545 a h).2.2.2.2.2.2.2.1
  have c49448 := (publicBatchWrapper86_copies1545 a h).2.2.2.2.2.2.2.2.1
  have e_793_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row793 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_793_0
  simp only [← c49446, ← c49447, ← c49448] at e_793_0
  have hr := e_793_0
  linear_combination hr

theorem publicBatchWrapper86_f12108 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 793 7) = a (.wire 60 7) * a (.virt 11474) := by
  have c49449 := (publicBatchWrapper86_copies1545 a h).2.2.2.2.2.2.2.2.2.1
  have c49450 := (publicBatchWrapper86_copies1545 a h).2.2.2.2.2.2.2.2.2.2.1
  have c49451 := (publicBatchWrapper86_copies1545 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_793_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row793 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_793_1
  simp only [← c49449, ← c49450, ← c49451] at e_793_1
  have hr := e_793_1
  linear_combination hr

theorem publicBatchWrapper86_f12109 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 793 11) = a (.wire 60 7) * a (.virt 11475) := by
  have c49452 := (publicBatchWrapper86_copies1545 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49453 := (publicBatchWrapper86_copies1545 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49454 := (publicBatchWrapper86_copies1545 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_793_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row793 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_793_2
  simp only [← c49452, ← c49453, ← c49454] at e_793_2
  have hr := e_793_2
  linear_combination hr

theorem publicBatchWrapper86_f12110 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 793 15) = a (.wire 60 7) * a (.virt 11476) := by
  have c49455 := (publicBatchWrapper86_copies1545 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49456 := (publicBatchWrapper86_copies1545 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49457 := (publicBatchWrapper86_copies1545 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_793_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row793 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_793_3
  simp only [← c49455, ← c49456, ← c49457] at e_793_3
  have hr := e_793_3
  linear_combination hr

theorem publicBatchWrapper86_f12111 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 793 19) = a (.wire 60 7) * a (.virt 11477) := by
  have c49458 := (publicBatchWrapper86_copies1545 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49459 := (publicBatchWrapper86_copies1545 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49460 := (publicBatchWrapper86_copies1545 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_793_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row793 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_793_4
  simp only [← c49458, ← c49459, ← c49460] at e_793_4
  have hr := e_793_4
  linear_combination hr

theorem publicBatchWrapper86_f12112 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 793 23) = a (.wire 60 7) * a (.virt 11478) := by
  have c49461 := (publicBatchWrapper86_copies1545 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49462 := (publicBatchWrapper86_copies1545 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49463 := (publicBatchWrapper86_copies1545 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_793_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row793 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_793_5
  simp only [← c49461, ← c49462, ← c49463] at e_793_5
  have hr := e_793_5
  linear_combination hr

theorem publicBatchWrapper86_f12113 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 793 27) = a (.wire 60 7) * a (.virt 11479) := by
  have c49464 := (publicBatchWrapper86_copies1545 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49465 := (publicBatchWrapper86_copies1545 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49466 := (publicBatchWrapper86_copies1545 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_793_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row793 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_793_6
  simp only [← c49464, ← c49465, ← c49466] at e_793_6
  have hr := e_793_6
  linear_combination hr

theorem publicBatchWrapper86_f12114 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 793 31) = a (.wire 60 7) * a (.virt 11480) := by
  have c49467 := (publicBatchWrapper86_copies1545 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49468 := (publicBatchWrapper86_copies1545 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49469 := (publicBatchWrapper86_copies1545 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_793_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row793 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_793_7
  simp only [← c49467, ← c49468, ← c49469] at e_793_7
  have hr := e_793_7
  linear_combination hr

theorem publicBatchWrapper86_f12115 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 793 35) = a (.wire 60 7) * a (.virt 11481) := by
  have c49470 := (publicBatchWrapper86_copies1545 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49471 := (publicBatchWrapper86_copies1545 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c49472 := (publicBatchWrapper86_copies1546 a h).1
  have e_793_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row793 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_793_8
  simp only [← c49470, ← c49471, ← c49472] at e_793_8
  have hr := e_793_8
  linear_combination hr

theorem publicBatchWrapper86_f12116 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 793 39) = a (.wire 60 7) * a (.virt 11482) := by
  have c49473 := (publicBatchWrapper86_copies1546 a h).2.1
  have c49474 := (publicBatchWrapper86_copies1546 a h).2.2.1
  have c49475 := (publicBatchWrapper86_copies1546 a h).2.2.2.1
  have e_793_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row793 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_793_9
  simp only [← c49473, ← c49474, ← c49475] at e_793_9
  have hr := e_793_9
  linear_combination hr

theorem publicBatchWrapper86_f12117 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 793 43) = a (.wire 60 7) * a (.virt 11483) := by
  have c49476 := (publicBatchWrapper86_copies1546 a h).2.2.2.2.1
  have c49477 := (publicBatchWrapper86_copies1546 a h).2.2.2.2.2.1
  have c49478 := (publicBatchWrapper86_copies1546 a h).2.2.2.2.2.2.1
  have e_793_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row793 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_793_10
  simp only [← c49476, ← c49477, ← c49478] at e_793_10
  have hr := e_793_10
  linear_combination hr

theorem publicBatchWrapper86_f12118 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 793 47) = a (.wire 60 7) * a (.virt 11484) := by
  have c49479 := (publicBatchWrapper86_copies1546 a h).2.2.2.2.2.2.2.1
  have c49480 := (publicBatchWrapper86_copies1546 a h).2.2.2.2.2.2.2.2.1
  have c49481 := (publicBatchWrapper86_copies1546 a h).2.2.2.2.2.2.2.2.2.1
  have e_793_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row793 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_793_11
  simp only [← c49479, ← c49480, ← c49481] at e_793_11
  have hr := e_793_11
  linear_combination hr

theorem publicBatchWrapper86_f12119 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 793 51) = a (.wire 60 7) * a (.virt 11485) := by
  have c49482 := (publicBatchWrapper86_copies1546 a h).2.2.2.2.2.2.2.2.2.2.1
  have c49483 := (publicBatchWrapper86_copies1546 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c49484 := (publicBatchWrapper86_copies1546 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_793_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row793 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_793_12
  simp only [← c49482, ← c49483, ← c49484] at e_793_12
  have hr := e_793_12
  linear_combination hr

theorem publicBatchWrapper86_f12120 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 793 55) = a (.wire 60 7) * a (.virt 11486) := by
  have c49485 := (publicBatchWrapper86_copies1546 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49486 := (publicBatchWrapper86_copies1546 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49487 := (publicBatchWrapper86_copies1546 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_793_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row793 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_793_13
  simp only [← c49485, ← c49486, ← c49487] at e_793_13
  have hr := e_793_13
  linear_combination hr

theorem publicBatchWrapper86_f12121 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 793 59) = a (.wire 60 7) * a (.virt 11487) := by
  have c49488 := (publicBatchWrapper86_copies1546 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49489 := (publicBatchWrapper86_copies1546 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49490 := (publicBatchWrapper86_copies1546 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_793_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row793 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_793_14
  simp only [← c49488, ← c49489, ← c49490] at e_793_14
  have hr := e_793_14
  linear_combination hr

theorem publicBatchWrapper86_f12122 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 793 63) = a (.wire 60 7) * a (.virt 11488) := by
  have c49491 := (publicBatchWrapper86_copies1546 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49492 := (publicBatchWrapper86_copies1546 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49493 := (publicBatchWrapper86_copies1546 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_793_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row793 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_793_15
  simp only [← c49491, ← c49492, ← c49493] at e_793_15
  have hr := e_793_15
  linear_combination hr

theorem publicBatchWrapper86_f12123 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 793 67) = a (.wire 60 7) * a (.virt 11489) := by
  have c49494 := (publicBatchWrapper86_copies1546 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49495 := (publicBatchWrapper86_copies1546 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49496 := (publicBatchWrapper86_copies1546 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_793_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row793 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_793_16
  simp only [← c49494, ← c49495, ← c49496] at e_793_16
  have hr := e_793_16
  linear_combination hr

theorem publicBatchWrapper86_f12124 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 793 71) = a (.wire 60 7) * a (.virt 11490) := by
  have c49497 := (publicBatchWrapper86_copies1546 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49498 := (publicBatchWrapper86_copies1546 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49499 := (publicBatchWrapper86_copies1546 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_793_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row793 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_793_17
  simp only [← c49497, ← c49498, ← c49499] at e_793_17
  have hr := e_793_17
  linear_combination hr

theorem publicBatchWrapper86_f12125 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 793 75) = a (.wire 60 7) * a (.virt 11491) := by
  have c49500 := (publicBatchWrapper86_copies1546 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49501 := (publicBatchWrapper86_copies1546 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49502 := (publicBatchWrapper86_copies1546 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_793_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row793 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_793_18
  simp only [← c49500, ← c49501, ← c49502] at e_793_18
  have hr := e_793_18
  linear_combination hr

theorem publicBatchWrapper86_f12126 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 793 79) = a (.wire 60 7) * a (.virt 11492) := by
  have c49503 := (publicBatchWrapper86_copies1546 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c49504 := (publicBatchWrapper86_copies1547 a h).1
  have c49505 := (publicBatchWrapper86_copies1547 a h).2.1
  have e_793_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row793 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_793_19
  simp only [← c49503, ← c49504, ← c49505] at e_793_19
  have hr := e_793_19
  linear_combination hr

theorem publicBatchWrapper86_f12127 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 794 3) = a (.wire 60 7) * a (.virt 11493) := by
  have c49506 := (publicBatchWrapper86_copies1547 a h).2.2.1
  have c49507 := (publicBatchWrapper86_copies1547 a h).2.2.2.1
  have c49508 := (publicBatchWrapper86_copies1547 a h).2.2.2.2.1
  have e_794_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row794 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_794_0
  simp only [← c49506, ← c49507, ← c49508] at e_794_0
  have hr := e_794_0
  linear_combination hr

theorem publicBatchWrapper86_f12128 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 794 7) = a (.wire 60 7) * a (.virt 11494) := by
  have c49509 := (publicBatchWrapper86_copies1547 a h).2.2.2.2.2.1
  have c49510 := (publicBatchWrapper86_copies1547 a h).2.2.2.2.2.2.1
  have c49511 := (publicBatchWrapper86_copies1547 a h).2.2.2.2.2.2.2.1
  have e_794_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row794 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_794_1
  simp only [← c49509, ← c49510, ← c49511] at e_794_1
  have hr := e_794_1
  linear_combination hr

theorem publicBatchWrapper86_f12129 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 794 11) = a (.wire 60 7) * a (.virt 11495) := by
  have c49512 := (publicBatchWrapper86_copies1547 a h).2.2.2.2.2.2.2.2.1
  have c49513 := (publicBatchWrapper86_copies1547 a h).2.2.2.2.2.2.2.2.2.1
  have c49514 := (publicBatchWrapper86_copies1547 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_794_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row794 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_794_2
  simp only [← c49512, ← c49513, ← c49514] at e_794_2
  have hr := e_794_2
  linear_combination hr

theorem publicBatchWrapper86_f12130 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 794 15) = a (.wire 60 7) * a (.virt 11496) := by
  have c49515 := (publicBatchWrapper86_copies1547 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c49516 := (publicBatchWrapper86_copies1547 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49517 := (publicBatchWrapper86_copies1547 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_794_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row794 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_794_3
  simp only [← c49515, ← c49516, ← c49517] at e_794_3
  have hr := e_794_3
  linear_combination hr

theorem publicBatchWrapper86_f12131 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 794 19) = a (.wire 60 7) * a (.virt 11497) := by
  have c49518 := (publicBatchWrapper86_copies1547 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49519 := (publicBatchWrapper86_copies1547 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49520 := (publicBatchWrapper86_copies1547 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_794_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row794 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_794_4
  simp only [← c49518, ← c49519, ← c49520] at e_794_4
  have hr := e_794_4
  linear_combination hr

theorem publicBatchWrapper86_f12132 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 794 23) = a (.wire 60 7) * a (.virt 11498) := by
  have c49521 := (publicBatchWrapper86_copies1547 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49522 := (publicBatchWrapper86_copies1547 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49523 := (publicBatchWrapper86_copies1547 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_794_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row794 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_794_5
  simp only [← c49521, ← c49522, ← c49523] at e_794_5
  have hr := e_794_5
  linear_combination hr

theorem publicBatchWrapper86_f12133 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 794 27) = a (.wire 60 7) * a (.virt 11499) := by
  have c49524 := (publicBatchWrapper86_copies1547 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49525 := (publicBatchWrapper86_copies1547 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49526 := (publicBatchWrapper86_copies1547 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_794_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row794 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_794_6
  simp only [← c49524, ← c49525, ← c49526] at e_794_6
  have hr := e_794_6
  linear_combination hr

theorem publicBatchWrapper86_f12134 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 794 31) = a (.wire 60 7) * a (.virt 11500) := by
  have c49527 := (publicBatchWrapper86_copies1547 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49528 := (publicBatchWrapper86_copies1547 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49529 := (publicBatchWrapper86_copies1547 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_794_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row794 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_794_7
  simp only [← c49527, ← c49528, ← c49529] at e_794_7
  have hr := e_794_7
  linear_combination hr

theorem publicBatchWrapper86_f12135 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 794 35) = a (.wire 60 7) * a (.virt 11501) := by
  have c49530 := (publicBatchWrapper86_copies1547 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49531 := (publicBatchWrapper86_copies1547 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49532 := (publicBatchWrapper86_copies1547 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_794_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row794 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_794_8
  simp only [← c49530, ← c49531, ← c49532] at e_794_8
  have hr := e_794_8
  linear_combination hr

theorem publicBatchWrapper86_f12136 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 794 39) = a (.wire 60 7) * a (.virt 11502) := by
  have c49533 := (publicBatchWrapper86_copies1547 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49534 := (publicBatchWrapper86_copies1547 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49535 := (publicBatchWrapper86_copies1547 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_794_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row794 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_794_9
  simp only [← c49533, ← c49534, ← c49535] at e_794_9
  have hr := e_794_9
  linear_combination hr

theorem publicBatchWrapper86_f12137 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 794 43) = a (.wire 60 7) * a (.virt 11503) := by
  have c49536 := (publicBatchWrapper86_copies1548 a h).1
  have c49537 := (publicBatchWrapper86_copies1548 a h).2.1
  have c49538 := (publicBatchWrapper86_copies1548 a h).2.2.1
  have e_794_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row794 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_794_10
  simp only [← c49536, ← c49537, ← c49538] at e_794_10
  have hr := e_794_10
  linear_combination hr

theorem publicBatchWrapper86_f12138 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 794 47) = a (.wire 60 7) * a (.virt 11504) := by
  have c49539 := (publicBatchWrapper86_copies1548 a h).2.2.2.1
  have c49540 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.1
  have c49541 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.1
  have e_794_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row794 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_794_11
  simp only [← c49539, ← c49540, ← c49541] at e_794_11
  have hr := e_794_11
  linear_combination hr

theorem publicBatchWrapper86_f12139 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 794 51) = a (.wire 60 7) * a (.virt 11505) := by
  have c49542 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.1
  have c49543 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.1
  have c49544 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.1
  have e_794_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row794 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_794_12
  simp only [← c49542, ← c49543, ← c49544] at e_794_12
  have hr := e_794_12
  linear_combination hr

theorem publicBatchWrapper86_f12140 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 794 55) = a (.wire 60 7) * a (.virt 11506) := by
  have c49545 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.2.1
  have c49546 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.2.2.1
  have c49547 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_794_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row794 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_794_13
  simp only [← c49545, ← c49546, ← c49547] at e_794_13
  have hr := e_794_13
  linear_combination hr

theorem publicBatchWrapper86_f12141 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 794 59) = a (.wire 60 7) * a (.virt 11507) := by
  have c49548 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49549 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49550 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_794_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row794 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_794_14
  simp only [← c49548, ← c49549, ← c49550] at e_794_14
  have hr := e_794_14
  linear_combination hr

theorem publicBatchWrapper86_f12142 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 794 63) = a (.wire 60 7) * a (.virt 11508) := by
  have c49551 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49552 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49553 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_794_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row794 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_794_15
  simp only [← c49551, ← c49552, ← c49553] at e_794_15
  have hr := e_794_15
  linear_combination hr

theorem publicBatchWrapper86_f12143 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 794 67) = a (.wire 60 7) * a (.virt 11509) := by
  have c49554 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49555 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49556 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_794_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row794 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_794_16
  simp only [← c49554, ← c49555, ← c49556] at e_794_16
  have hr := e_794_16
  linear_combination hr

theorem publicBatchWrapper86_f12144 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 794 71) = a (.wire 60 7) * a (.virt 11510) := by
  have c49557 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49558 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49559 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_794_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row794 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_794_17
  simp only [← c49557, ← c49558, ← c49559] at e_794_17
  have hr := e_794_17
  linear_combination hr

theorem publicBatchWrapper86_f12145 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 794 75) = a (.wire 60 7) * a (.virt 11511) := by
  have c49560 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49561 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49562 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_794_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row794 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_794_18
  simp only [← c49560, ← c49561, ← c49562] at e_794_18
  have hr := e_794_18
  linear_combination hr

theorem publicBatchWrapper86_f12146 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 794 79) = a (.wire 60 7) * a (.virt 11512) := by
  have c49563 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49564 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49565 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_794_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row794 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_794_19
  simp only [← c49563, ← c49564, ← c49565] at e_794_19
  have hr := e_794_19
  linear_combination hr

theorem publicBatchWrapper86_f12147 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 795 3) = a (.wire 60 7) * a (.virt 11513) := by
  have c49566 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49567 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c49568 := (publicBatchWrapper86_copies1549 a h).1
  have e_795_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row795 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_795_0
  simp only [← c49566, ← c49567, ← c49568] at e_795_0
  have hr := e_795_0
  linear_combination hr

theorem publicBatchWrapper86_f12148 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 795 7) = a (.wire 60 7) * a (.virt 11514) := by
  have c49569 := (publicBatchWrapper86_copies1549 a h).2.1
  have c49570 := (publicBatchWrapper86_copies1549 a h).2.2.1
  have c49571 := (publicBatchWrapper86_copies1549 a h).2.2.2.1
  have e_795_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row795 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_795_1
  simp only [← c49569, ← c49570, ← c49571] at e_795_1
  have hr := e_795_1
  linear_combination hr

theorem publicBatchWrapper86_f12149 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 795 11) = a (.wire 60 7) * a (.virt 11515) := by
  have c49572 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.1
  have c49573 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.1
  have c49574 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.1
  have e_795_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row795 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_795_2
  simp only [← c49572, ← c49573, ← c49574] at e_795_2
  have hr := e_795_2
  linear_combination hr

theorem publicBatchWrapper86_f12150 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 795 15) = a (.wire 60 7) * a (.virt 11516) := by
  have c49575 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.1
  have c49576 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.1
  have c49577 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.2.1
  have e_795_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row795 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_795_3
  simp only [← c49575, ← c49576, ← c49577] at e_795_3
  have hr := e_795_3
  linear_combination hr

theorem publicBatchWrapper86_f12151 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 795 19) = a (.wire 60 7) * a (.virt 11517) := by
  have c49578 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.2.2.1
  have c49579 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c49580 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_795_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row795 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_795_4
  simp only [← c49578, ← c49579, ← c49580] at e_795_4
  have hr := e_795_4
  linear_combination hr

theorem publicBatchWrapper86_f12152 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 795 23) = a (.wire 60 7) * a (.virt 11518) := by
  have c49581 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49582 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49583 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_795_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row795 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_795_5
  simp only [← c49581, ← c49582, ← c49583] at e_795_5
  have hr := e_795_5
  linear_combination hr

theorem publicBatchWrapper86_f12153 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 795 27) = a (.wire 60 7) * a (.virt 11519) := by
  have c49584 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49585 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49586 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_795_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row795 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_795_6
  simp only [← c49584, ← c49585, ← c49586] at e_795_6
  have hr := e_795_6
  linear_combination hr

theorem publicBatchWrapper86_f12154 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 795 31) = a (.wire 60 7) * a (.virt 11520) := by
  have c49587 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49588 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49589 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_795_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row795 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_795_7
  simp only [← c49587, ← c49588, ← c49589] at e_795_7
  have hr := e_795_7
  linear_combination hr

theorem publicBatchWrapper86_f12155 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 795 35) = a (.wire 60 7) * a (.virt 11521) := by
  have c49590 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49591 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49592 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_795_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row795 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_795_8
  simp only [← c49590, ← c49591, ← c49592] at e_795_8
  have hr := e_795_8
  linear_combination hr

theorem publicBatchWrapper86_f12156 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 795 39) = a (.wire 60 7) * a (.virt 11522) := by
  have c49593 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49594 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49595 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_795_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row795 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_795_9
  simp only [← c49593, ← c49594, ← c49595] at e_795_9
  have hr := e_795_9
  linear_combination hr

theorem publicBatchWrapper86_f12157 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 795 43) = a (.wire 60 7) * a (.virt 11523) := by
  have c49596 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49597 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49598 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_795_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row795 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_795_10
  simp only [← c49596, ← c49597, ← c49598] at e_795_10
  have hr := e_795_10
  linear_combination hr

theorem publicBatchWrapper86_f12158 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 795 47) = a (.wire 60 7) * a (.virt 11524) := by
  have c49599 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c49600 := (publicBatchWrapper86_copies1550 a h).1
  have c49601 := (publicBatchWrapper86_copies1550 a h).2.1
  have e_795_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row795 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_795_11
  simp only [← c49599, ← c49600, ← c49601] at e_795_11
  have hr := e_795_11
  linear_combination hr

theorem publicBatchWrapper86_f12159 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 795 51) = a (.wire 60 7) * a (.virt 11525) := by
  have c49602 := (publicBatchWrapper86_copies1550 a h).2.2.1
  have c49603 := (publicBatchWrapper86_copies1550 a h).2.2.2.1
  have c49604 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.1
  have e_795_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row795 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_795_12
  simp only [← c49602, ← c49603, ← c49604] at e_795_12
  have hr := e_795_12
  linear_combination hr

theorem publicBatchWrapper86_f12160 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 795 55) = a (.wire 60 7) * a (.virt 11526) := by
  have c49605 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.1
  have c49606 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.1
  have c49607 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.1
  have e_795_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row795 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_795_13
  simp only [← c49605, ← c49606, ← c49607] at e_795_13
  have hr := e_795_13
  linear_combination hr

theorem publicBatchWrapper86_f12161 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 795 59) = a (.wire 60 7) * a (.virt 11527) := by
  have c49608 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.1
  have c49609 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.2.1
  have c49610 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_795_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row795 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_795_14
  simp only [← c49608, ← c49609, ← c49610] at e_795_14
  have hr := e_795_14
  linear_combination hr

theorem publicBatchWrapper86_f12162 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 795 63) = a (.wire 60 7) * a (.virt 11528) := by
  have c49611 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c49612 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49613 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_795_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row795 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_795_15
  simp only [← c49611, ← c49612, ← c49613] at e_795_15
  have hr := e_795_15
  linear_combination hr

theorem publicBatchWrapper86_f12163 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 795 67) = a (.wire 60 7) * a (.virt 11529) := by
  have c49614 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49615 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49616 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_795_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row795 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_795_16
  simp only [← c49614, ← c49615, ← c49616] at e_795_16
  have hr := e_795_16
  linear_combination hr

theorem publicBatchWrapper86_f12164 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 795 71) = a (.wire 60 7) * a (.virt 11530) := by
  have c49617 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49618 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49619 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_795_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row795 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_795_17
  simp only [← c49617, ← c49618, ← c49619] at e_795_17
  have hr := e_795_17
  linear_combination hr

theorem publicBatchWrapper86_f12165 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 795 75) = a (.wire 60 7) * a (.virt 11531) := by
  have c49620 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49621 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49622 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_795_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row795 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_795_18
  simp only [← c49620, ← c49621, ← c49622] at e_795_18
  have hr := e_795_18
  linear_combination hr

theorem publicBatchWrapper86_f12166 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 795 79) = a (.wire 60 7) * a (.virt 11532) := by
  have c49623 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49624 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49625 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_795_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row795 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_795_19
  simp only [← c49623, ← c49624, ← c49625] at e_795_19
  have hr := e_795_19
  linear_combination hr

theorem publicBatchWrapper86_f12167 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 796 3) = a (.wire 60 7) * a (.virt 11533) := by
  have c49626 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49627 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49628 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_796_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row796 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_796_0
  simp only [← c49626, ← c49627, ← c49628] at e_796_0
  have hr := e_796_0
  linear_combination hr

theorem publicBatchWrapper86_f12168 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 796 7) = a (.wire 60 7) * a (.virt 11534) := by
  have c49629 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49630 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49631 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_796_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row796 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_796_1
  simp only [← c49629, ← c49630, ← c49631] at e_796_1
  have hr := e_796_1
  linear_combination hr

theorem publicBatchWrapper86_f12169 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 796 11) = a (.wire 60 7) * a (.virt 11535) := by
  have c49632 := (publicBatchWrapper86_copies1551 a h).1
  have c49633 := (publicBatchWrapper86_copies1551 a h).2.1
  have c49634 := (publicBatchWrapper86_copies1551 a h).2.2.1
  have e_796_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row796 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_796_2
  simp only [← c49632, ← c49633, ← c49634] at e_796_2
  have hr := e_796_2
  linear_combination hr

theorem publicBatchWrapper86_f12170 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 796 15) = a (.wire 60 7) * a (.virt 11536) := by
  have c49635 := (publicBatchWrapper86_copies1551 a h).2.2.2.1
  have c49636 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.1
  have c49637 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.1
  have e_796_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row796 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_796_3
  simp only [← c49635, ← c49636, ← c49637] at e_796_3
  have hr := e_796_3
  linear_combination hr

theorem publicBatchWrapper86_f12171 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 796 19) = a (.wire 60 7) * a (.virt 11537) := by
  have c49638 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.1
  have c49639 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.1
  have c49640 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.1
  have e_796_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row796 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_796_4
  simp only [← c49638, ← c49639, ← c49640] at e_796_4
  have hr := e_796_4
  linear_combination hr

theorem publicBatchWrapper86_f12172 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 796 23) = a (.wire 60 7) * a (.virt 11538) := by
  have c49641 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.2.1
  have c49642 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.2.2.1
  have c49643 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_796_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row796 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_796_5
  simp only [← c49641, ← c49642, ← c49643] at e_796_5
  have hr := e_796_5
  linear_combination hr

theorem publicBatchWrapper86_f12173 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 796 27) = a (.wire 60 7) * a (.virt 11539) := by
  have c49644 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49645 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49646 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_796_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row796 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_796_6
  simp only [← c49644, ← c49645, ← c49646] at e_796_6
  have hr := e_796_6
  linear_combination hr

theorem publicBatchWrapper86_f12174 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 796 31) = a (.wire 60 7) * a (.virt 11540) := by
  have c49647 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49648 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49649 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_796_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row796 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_796_7
  simp only [← c49647, ← c49648, ← c49649] at e_796_7
  have hr := e_796_7
  linear_combination hr

theorem publicBatchWrapper86_f12175 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 796 35) = a (.wire 60 7) * a (.virt 11541) := by
  have c49650 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49651 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49652 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_796_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row796 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_796_8
  simp only [← c49650, ← c49651, ← c49652] at e_796_8
  have hr := e_796_8
  linear_combination hr

theorem publicBatchWrapper86_f12176 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 796 39) = a (.wire 60 7) * a (.virt 11542) := by
  have c49653 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49654 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49655 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_796_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row796 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_796_9
  simp only [← c49653, ← c49654, ← c49655] at e_796_9
  have hr := e_796_9
  linear_combination hr

theorem publicBatchWrapper86_f12177 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 796 43) = a (.wire 60 7) * a (.virt 11543) := by
  have c49656 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49657 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49658 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_796_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row796 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_796_10
  simp only [← c49656, ← c49657, ← c49658] at e_796_10
  have hr := e_796_10
  linear_combination hr

theorem publicBatchWrapper86_f12178 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 796 47) = a (.wire 60 7) * a (.virt 11544) := by
  have c49659 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49660 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49661 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_796_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row796 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_796_11
  simp only [← c49659, ← c49660, ← c49661] at e_796_11
  have hr := e_796_11
  linear_combination hr

theorem publicBatchWrapper86_f12179 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 796 51) = a (.wire 60 7) * a (.virt 11545) := by
  have c49662 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49663 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c49664 := (publicBatchWrapper86_copies1552 a h).1
  have e_796_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row796 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_796_12
  simp only [← c49662, ← c49663, ← c49664] at e_796_12
  have hr := e_796_12
  linear_combination hr

theorem publicBatchWrapper86_f12180 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 796 55) = a (.wire 60 7) * a (.virt 11546) := by
  have c49665 := (publicBatchWrapper86_copies1552 a h).2.1
  have c49666 := (publicBatchWrapper86_copies1552 a h).2.2.1
  have c49667 := (publicBatchWrapper86_copies1552 a h).2.2.2.1
  have e_796_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row796 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_796_13
  simp only [← c49665, ← c49666, ← c49667] at e_796_13
  have hr := e_796_13
  linear_combination hr

theorem publicBatchWrapper86_f12181 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 796 59) = a (.wire 60 7) * a (.virt 11547) := by
  have c49668 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.1
  have c49669 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.1
  have c49670 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.1
  have e_796_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row796 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_796_14
  simp only [← c49668, ← c49669, ← c49670] at e_796_14
  have hr := e_796_14
  linear_combination hr

theorem publicBatchWrapper86_f12182 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 796 63) = a (.wire 60 7) * a (.virt 11548) := by
  have c49671 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.1
  have c49672 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.1
  have c49673 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.2.1
  have e_796_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row796 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_796_15
  simp only [← c49671, ← c49672, ← c49673] at e_796_15
  have hr := e_796_15
  linear_combination hr

theorem publicBatchWrapper86_f12183 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 796 67) = a (.wire 60 7) * a (.virt 11549) := by
  have c49674 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.2.2.1
  have c49675 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c49676 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_796_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row796 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_796_16
  simp only [← c49674, ← c49675, ← c49676] at e_796_16
  have hr := e_796_16
  linear_combination hr

theorem publicBatchWrapper86_f12184 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 796 71) = a (.wire 60 7) * a (.virt 11550) := by
  have c49677 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49678 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49679 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_796_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row796 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_796_17
  simp only [← c49677, ← c49678, ← c49679] at e_796_17
  have hr := e_796_17
  linear_combination hr

theorem publicBatchWrapper86_f12185 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 796 75) = a (.wire 60 7) * a (.virt 11551) := by
  have c49680 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49681 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49682 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_796_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row796 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_796_18
  simp only [← c49680, ← c49681, ← c49682] at e_796_18
  have hr := e_796_18
  linear_combination hr

theorem publicBatchWrapper86_f12186 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 796 79) = a (.wire 60 7) * a (.virt 11552) := by
  have c49683 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49684 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49685 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_796_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row796 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_796_19
  simp only [← c49683, ← c49684, ← c49685] at e_796_19
  have hr := e_796_19
  linear_combination hr

theorem publicBatchWrapper86_f12187 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 797 3) = a (.wire 60 7) * a (.virt 11553) := by
  have c49686 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49687 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49688 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_797_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row797 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_797_0
  simp only [← c49686, ← c49687, ← c49688] at e_797_0
  have hr := e_797_0
  linear_combination hr

theorem publicBatchWrapper86_f12188 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 797 7) = a (.wire 60 7) * a (.virt 11554) := by
  have c49689 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49690 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49691 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_797_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row797 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_797_1
  simp only [← c49689, ← c49690, ← c49691] at e_797_1
  have hr := e_797_1
  linear_combination hr

theorem publicBatchWrapper86_f12189 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 797 11) = a (.wire 60 7) * a (.virt 11555) := by
  have c49692 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49693 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49694 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_797_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row797 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_797_2
  simp only [← c49692, ← c49693, ← c49694] at e_797_2
  have hr := e_797_2
  linear_combination hr

theorem publicBatchWrapper86_f12190 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 797 15) = a (.wire 60 7) * a (.virt 11556) := by
  have c49695 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c49696 := (publicBatchWrapper86_copies1553 a h).1
  have c49697 := (publicBatchWrapper86_copies1553 a h).2.1
  have e_797_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row797 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_797_3
  simp only [← c49695, ← c49696, ← c49697] at e_797_3
  have hr := e_797_3
  linear_combination hr

theorem publicBatchWrapper86_f12191 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 797 19) = a (.wire 60 7) * a (.virt 11557) := by
  have c49698 := (publicBatchWrapper86_copies1553 a h).2.2.1
  have c49699 := (publicBatchWrapper86_copies1553 a h).2.2.2.1
  have c49700 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.1
  have e_797_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row797 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_797_4
  simp only [← c49698, ← c49699, ← c49700] at e_797_4
  have hr := e_797_4
  linear_combination hr

theorem publicBatchWrapper86_f12192 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 797 23) = a (.wire 60 7) * a (.virt 11558) := by
  have c49701 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.1
  have c49702 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.1
  have c49703 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.1
  have e_797_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row797 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_797_5
  simp only [← c49701, ← c49702, ← c49703] at e_797_5
  have hr := e_797_5
  linear_combination hr

theorem publicBatchWrapper86_f12193 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 797 27) = a (.wire 60 7) * a (.virt 11559) := by
  have c49704 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.1
  have c49705 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.2.1
  have c49706 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_797_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row797 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_797_6
  simp only [← c49704, ← c49705, ← c49706] at e_797_6
  have hr := e_797_6
  linear_combination hr

theorem publicBatchWrapper86_f12194 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 797 31) = a (.wire 60 7) * a (.virt 11560) := by
  have c49707 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c49708 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49709 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_797_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row797 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_797_7
  simp only [← c49707, ← c49708, ← c49709] at e_797_7
  have hr := e_797_7
  linear_combination hr

theorem publicBatchWrapper86_f12195 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 797 35) = a (.wire 60 7) * a (.virt 11561) := by
  have c49710 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49711 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49712 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_797_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row797 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_797_8
  simp only [← c49710, ← c49711, ← c49712] at e_797_8
  have hr := e_797_8
  linear_combination hr

theorem publicBatchWrapper86_f12196 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 797 39) = a (.wire 60 7) * a (.virt 11562) := by
  have c49713 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49714 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49715 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_797_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row797 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_797_9
  simp only [← c49713, ← c49714, ← c49715] at e_797_9
  have hr := e_797_9
  linear_combination hr

theorem publicBatchWrapper86_f12197 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 797 43) = a (.wire 60 7) * a (.virt 11563) := by
  have c49716 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49717 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49718 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_797_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row797 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_797_10
  simp only [← c49716, ← c49717, ← c49718] at e_797_10
  have hr := e_797_10
  linear_combination hr

theorem publicBatchWrapper86_f12198 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 797 47) = a (.wire 60 7) * a (.virt 11564) := by
  have c49719 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49720 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49721 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_797_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row797 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_797_11
  simp only [← c49719, ← c49720, ← c49721] at e_797_11
  have hr := e_797_11
  linear_combination hr

theorem publicBatchWrapper86_f12199 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 797 51) = a (.wire 60 7) * a (.virt 11565) := by
  have c49722 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49723 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49724 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_797_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row797 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_797_12
  simp only [← c49722, ← c49723, ← c49724] at e_797_12
  have hr := e_797_12
  linear_combination hr

theorem publicBatchWrapper86_f12200 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 797 55) = a (.wire 60 7) * a (.virt 11566) := by
  have c49725 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49726 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49727 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_797_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row797 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_797_13
  simp only [← c49725, ← c49726, ← c49727] at e_797_13
  have hr := e_797_13
  linear_combination hr

theorem publicBatchWrapper86_f12201 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 797 59) = a (.wire 60 7) * a (.virt 11567) := by
  have c49728 := (publicBatchWrapper86_copies1554 a h).1
  have c49729 := (publicBatchWrapper86_copies1554 a h).2.1
  have c49730 := (publicBatchWrapper86_copies1554 a h).2.2.1
  have e_797_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row797 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_797_14
  simp only [← c49728, ← c49729, ← c49730] at e_797_14
  have hr := e_797_14
  linear_combination hr

theorem publicBatchWrapper86_f12202 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 797 63) = a (.wire 60 7) * a (.virt 11568) := by
  have c49731 := (publicBatchWrapper86_copies1554 a h).2.2.2.1
  have c49732 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.1
  have c49733 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.1
  have e_797_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row797 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_797_15
  simp only [← c49731, ← c49732, ← c49733] at e_797_15
  have hr := e_797_15
  linear_combination hr

theorem publicBatchWrapper86_f12203 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 797 67) = a (.wire 60 7) * a (.virt 11569) := by
  have c49734 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.1
  have c49735 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.1
  have c49736 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.1
  have e_797_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row797 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_797_16
  simp only [← c49734, ← c49735, ← c49736] at e_797_16
  have hr := e_797_16
  linear_combination hr

theorem publicBatchWrapper86_f12204 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 797 71) = a (.wire 60 43) * a (.virt 11610) := by
  have c49737 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.2.1
  have c49738 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.2.2.1
  have c49739 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_797_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row797 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_797_17
  simp only [← c49737, ← c49738, ← c49739] at e_797_17
  have hr := e_797_17
  linear_combination hr

theorem publicBatchWrapper86_f12205 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 797 75) = a (.wire 60 43) * a (.virt 11611) := by
  have c49740 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49741 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49742 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_797_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row797 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_797_18
  simp only [← c49740, ← c49741, ← c49742] at e_797_18
  have hr := e_797_18
  linear_combination hr

theorem publicBatchWrapper86_f12206 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 797 79) = a (.wire 60 43) * a (.virt 11612) := by
  have c49743 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49744 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49745 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_797_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row797 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_797_19
  simp only [← c49743, ← c49744, ← c49745] at e_797_19
  have hr := e_797_19
  linear_combination hr

theorem publicBatchWrapper86_f12207 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 798 3) = a (.wire 60 43) * a (.virt 11613) := by
  have c49746 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49747 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49748 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_798_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row798 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_798_0
  simp only [← c49746, ← c49747, ← c49748] at e_798_0
  have hr := e_798_0
  linear_combination hr

theorem publicBatchWrapper86_f12208 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 798 7) = a (.wire 60 43) * a (.virt 11614) := by
  have c49749 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49750 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49751 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_798_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row798 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_798_1
  simp only [← c49749, ← c49750, ← c49751] at e_798_1
  have hr := e_798_1
  linear_combination hr

theorem publicBatchWrapper86_f12209 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 798 11) = a (.wire 60 43) * a (.virt 11615) := by
  have c49752 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49753 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49754 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_798_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row798 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_798_2
  simp only [← c49752, ← c49753, ← c49754] at e_798_2
  have hr := e_798_2
  linear_combination hr

theorem publicBatchWrapper86_f12210 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 798 15) = a (.wire 60 43) * a (.virt 11616) := by
  have c49755 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49756 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49757 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_798_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row798 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_798_3
  simp only [← c49755, ← c49756, ← c49757] at e_798_3
  have hr := e_798_3
  linear_combination hr

theorem publicBatchWrapper86_f12211 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 798 19) = a (.wire 60 43) * a (.virt 11617) := by
  have c49758 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49759 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c49760 := (publicBatchWrapper86_copies1555 a h).1
  have e_798_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row798 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_798_4
  simp only [← c49758, ← c49759, ← c49760] at e_798_4
  have hr := e_798_4
  linear_combination hr

theorem publicBatchWrapper86_f12212 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 798 23) = a (.wire 60 43) * a (.virt 11618) := by
  have c49761 := (publicBatchWrapper86_copies1555 a h).2.1
  have c49762 := (publicBatchWrapper86_copies1555 a h).2.2.1
  have c49763 := (publicBatchWrapper86_copies1555 a h).2.2.2.1
  have e_798_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row798 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_798_5
  simp only [← c49761, ← c49762, ← c49763] at e_798_5
  have hr := e_798_5
  linear_combination hr

theorem publicBatchWrapper86_f12213 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 798 27) = a (.wire 60 43) * a (.virt 11619) := by
  have c49764 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.1
  have c49765 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.1
  have c49766 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.1
  have e_798_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row798 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_798_6
  simp only [← c49764, ← c49765, ← c49766] at e_798_6
  have hr := e_798_6
  linear_combination hr

theorem publicBatchWrapper86_f12214 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 798 31) = a (.wire 60 43) * a (.virt 11620) := by
  have c49767 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.1
  have c49768 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.1
  have c49769 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.2.1
  have e_798_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row798 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_798_7
  simp only [← c49767, ← c49768, ← c49769] at e_798_7
  have hr := e_798_7
  linear_combination hr

theorem publicBatchWrapper86_f12215 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 798 35) = a (.wire 60 43) * a (.virt 11621) := by
  have c49770 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.2.2.1
  have c49771 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c49772 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_798_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row798 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_798_8
  simp only [← c49770, ← c49771, ← c49772] at e_798_8
  have hr := e_798_8
  linear_combination hr

theorem publicBatchWrapper86_f12216 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 798 39) = a (.wire 60 43) * a (.virt 11622) := by
  have c49773 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49774 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49775 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_798_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row798 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_798_9
  simp only [← c49773, ← c49774, ← c49775] at e_798_9
  have hr := e_798_9
  linear_combination hr

theorem publicBatchWrapper86_f12217 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 798 43) = a (.wire 60 43) * a (.virt 11623) := by
  have c49776 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49777 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49778 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_798_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row798 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_798_10
  simp only [← c49776, ← c49777, ← c49778] at e_798_10
  have hr := e_798_10
  linear_combination hr

theorem publicBatchWrapper86_f12218 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 798 47) = a (.wire 60 43) * a (.virt 11624) := by
  have c49779 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49780 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49781 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_798_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row798 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_798_11
  simp only [← c49779, ← c49780, ← c49781] at e_798_11
  have hr := e_798_11
  linear_combination hr

theorem publicBatchWrapper86_f12219 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 798 51) = a (.wire 60 43) * a (.virt 11625) := by
  have c49782 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49783 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49784 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_798_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row798 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_798_12
  simp only [← c49782, ← c49783, ← c49784] at e_798_12
  have hr := e_798_12
  linear_combination hr

theorem publicBatchWrapper86_f12220 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 798 55) = a (.wire 60 43) * a (.virt 11626) := by
  have c49785 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49786 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49787 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_798_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row798 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_798_13
  simp only [← c49785, ← c49786, ← c49787] at e_798_13
  have hr := e_798_13
  linear_combination hr

theorem publicBatchWrapper86_f12221 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 798 59) = a (.wire 60 43) * a (.virt 11627) := by
  have c49788 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49789 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49790 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_798_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row798 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_798_14
  simp only [← c49788, ← c49789, ← c49790] at e_798_14
  have hr := e_798_14
  linear_combination hr

theorem publicBatchWrapper86_f12222 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 798 63) = a (.wire 60 43) * a (.virt 11628) := by
  have c49791 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c49792 := (publicBatchWrapper86_copies1556 a h).1
  have c49793 := (publicBatchWrapper86_copies1556 a h).2.1
  have e_798_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row798 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_798_15
  simp only [← c49791, ← c49792, ← c49793] at e_798_15
  have hr := e_798_15
  linear_combination hr

theorem publicBatchWrapper86_f12223 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 798 67) = a (.wire 60 43) * a (.virt 11629) := by
  have c49794 := (publicBatchWrapper86_copies1556 a h).2.2.1
  have c49795 := (publicBatchWrapper86_copies1556 a h).2.2.2.1
  have c49796 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.1
  have e_798_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row798 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_798_16
  simp only [← c49794, ← c49795, ← c49796] at e_798_16
  have hr := e_798_16
  linear_combination hr

theorem publicBatchWrapper86_f12224 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 798 71) = a (.wire 60 43) * a (.virt 11630) := by
  have c49797 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.1
  have c49798 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.1
  have c49799 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.1
  have e_798_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row798 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_798_17
  simp only [← c49797, ← c49798, ← c49799] at e_798_17
  have hr := e_798_17
  linear_combination hr

theorem publicBatchWrapper86_f12225 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 798 75) = a (.wire 60 43) * a (.virt 11631) := by
  have c49800 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.1
  have c49801 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.2.1
  have c49802 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_798_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row798 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_798_18
  simp only [← c49800, ← c49801, ← c49802] at e_798_18
  have hr := e_798_18
  linear_combination hr

theorem publicBatchWrapper86_f12226 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 798 79) = a (.wire 60 43) * a (.virt 11632) := by
  have c49803 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c49804 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49805 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_798_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row798 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_798_19
  simp only [← c49803, ← c49804, ← c49805] at e_798_19
  have hr := e_798_19
  linear_combination hr

theorem publicBatchWrapper86_f12227 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 799 3) = a (.wire 60 43) * a (.virt 11633) := by
  have c49806 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49807 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49808 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_799_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row799 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_799_0
  simp only [← c49806, ← c49807, ← c49808] at e_799_0
  have hr := e_799_0
  linear_combination hr

theorem publicBatchWrapper86_f12228 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 799 7) = a (.wire 60 43) * a (.virt 11634) := by
  have c49809 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49810 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49811 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_799_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row799 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_799_1
  simp only [← c49809, ← c49810, ← c49811] at e_799_1
  have hr := e_799_1
  linear_combination hr

theorem publicBatchWrapper86_f12229 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 799 11) = a (.wire 60 43) * a (.virt 11635) := by
  have c49812 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49813 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49814 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_799_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row799 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_799_2
  simp only [← c49812, ← c49813, ← c49814] at e_799_2
  have hr := e_799_2
  linear_combination hr

theorem publicBatchWrapper86_f12230 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 799 15) = a (.wire 60 43) * a (.virt 11636) := by
  have c49815 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49816 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49817 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_799_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row799 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_799_3
  simp only [← c49815, ← c49816, ← c49817] at e_799_3
  have hr := e_799_3
  linear_combination hr

theorem publicBatchWrapper86_f12231 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 799 19) = a (.wire 60 43) * a (.virt 11637) := by
  have c49818 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49819 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49820 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_799_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row799 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_799_4
  simp only [← c49818, ← c49819, ← c49820] at e_799_4
  have hr := e_799_4
  linear_combination hr

theorem publicBatchWrapper86_f12232 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 799 23) = a (.wire 60 43) * a (.virt 11638) := by
  have c49821 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49822 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49823 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_799_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row799 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_799_5
  simp only [← c49821, ← c49822, ← c49823] at e_799_5
  have hr := e_799_5
  linear_combination hr

theorem publicBatchWrapper86_f12233 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 799 27) = a (.wire 60 43) * a (.virt 11639) := by
  have c49824 := (publicBatchWrapper86_copies1557 a h).1
  have c49825 := (publicBatchWrapper86_copies1557 a h).2.1
  have c49826 := (publicBatchWrapper86_copies1557 a h).2.2.1
  have e_799_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row799 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_799_6
  simp only [← c49824, ← c49825, ← c49826] at e_799_6
  have hr := e_799_6
  linear_combination hr

theorem publicBatchWrapper86_f12234 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 799 31) = a (.wire 60 43) * a (.virt 11640) := by
  have c49827 := (publicBatchWrapper86_copies1557 a h).2.2.2.1
  have c49828 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.1
  have c49829 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.1
  have e_799_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row799 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_799_7
  simp only [← c49827, ← c49828, ← c49829] at e_799_7
  have hr := e_799_7
  linear_combination hr

theorem publicBatchWrapper86_f12235 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 799 35) = a (.wire 60 43) * a (.virt 11641) := by
  have c49830 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.1
  have c49831 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.1
  have c49832 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.1
  have e_799_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row799 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_799_8
  simp only [← c49830, ← c49831, ← c49832] at e_799_8
  have hr := e_799_8
  linear_combination hr

theorem publicBatchWrapper86_f12236 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 799 39) = a (.wire 60 43) * a (.virt 11642) := by
  have c49833 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.2.1
  have c49834 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.2.2.1
  have c49835 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_799_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row799 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_799_9
  simp only [← c49833, ← c49834, ← c49835] at e_799_9
  have hr := e_799_9
  linear_combination hr

theorem publicBatchWrapper86_f12237 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 799 43) = a (.wire 60 43) * a (.virt 11643) := by
  have c49836 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49837 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49838 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_799_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row799 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_799_10
  simp only [← c49836, ← c49837, ← c49838] at e_799_10
  have hr := e_799_10
  linear_combination hr

theorem publicBatchWrapper86_f12238 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 799 47) = a (.wire 60 43) * a (.virt 11644) := by
  have c49839 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49840 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49841 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_799_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row799 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_799_11
  simp only [← c49839, ← c49840, ← c49841] at e_799_11
  have hr := e_799_11
  linear_combination hr

theorem publicBatchWrapper86_f12239 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 799 51) = a (.wire 60 43) * a (.virt 11645) := by
  have c49842 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49843 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49844 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_799_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row799 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_799_12
  simp only [← c49842, ← c49843, ← c49844] at e_799_12
  have hr := e_799_12
  linear_combination hr

theorem publicBatchWrapper86_f12240 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 799 55) = a (.wire 60 43) * a (.virt 11646) := by
  have c49845 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49846 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49847 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_799_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row799 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_799_13
  simp only [← c49845, ← c49846, ← c49847] at e_799_13
  have hr := e_799_13
  linear_combination hr

theorem publicBatchWrapper86_f12241 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 799 59) = a (.wire 60 43) * a (.virt 11647) := by
  have c49848 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49849 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49850 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_799_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row799 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_799_14
  simp only [← c49848, ← c49849, ← c49850] at e_799_14
  have hr := e_799_14
  linear_combination hr

theorem publicBatchWrapper86_f12242 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 799 63) = a (.wire 60 43) * a (.virt 11648) := by
  have c49851 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49852 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49853 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_799_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row799 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_799_15
  simp only [← c49851, ← c49852, ← c49853] at e_799_15
  have hr := e_799_15
  linear_combination hr

theorem publicBatchWrapper86_f12243 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 799 67) = a (.wire 60 43) * a (.virt 11649) := by
  have c49854 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49855 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c49856 := (publicBatchWrapper86_copies1558 a h).1
  have e_799_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row799 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_799_16
  simp only [← c49854, ← c49855, ← c49856] at e_799_16
  have hr := e_799_16
  linear_combination hr

theorem publicBatchWrapper86_f12244 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 799 71) = a (.wire 60 43) * a (.virt 11650) := by
  have c49857 := (publicBatchWrapper86_copies1558 a h).2.1
  have c49858 := (publicBatchWrapper86_copies1558 a h).2.2.1
  have c49859 := (publicBatchWrapper86_copies1558 a h).2.2.2.1
  have e_799_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row799 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_799_17
  simp only [← c49857, ← c49858, ← c49859] at e_799_17
  have hr := e_799_17
  linear_combination hr

theorem publicBatchWrapper86_f12245 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 799 75) = a (.wire 60 43) * a (.virt 11651) := by
  have c49860 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.1
  have c49861 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.1
  have c49862 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.1
  have e_799_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row799 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_799_18
  simp only [← c49860, ← c49861, ← c49862] at e_799_18
  have hr := e_799_18
  linear_combination hr

theorem publicBatchWrapper86_f12246 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 799 79) = a (.wire 60 43) * a (.virt 11652) := by
  have c49863 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.1
  have c49864 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.1
  have c49865 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.2.1
  have e_799_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row799 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_799_19
  simp only [← c49863, ← c49864, ← c49865] at e_799_19
  have hr := e_799_19
  linear_combination hr

theorem publicBatchWrapper86_f12247 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 800 3) = a (.wire 60 43) * a (.virt 11653) := by
  have c49866 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.2.2.1
  have c49867 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c49868 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_800_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row800 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_800_0
  simp only [← c49866, ← c49867, ← c49868] at e_800_0
  have hr := e_800_0
  linear_combination hr

theorem publicBatchWrapper86_f12248 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 800 7) = a (.wire 60 43) * a (.virt 11654) := by
  have c49869 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49870 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49871 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_800_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row800 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_800_1
  simp only [← c49869, ← c49870, ← c49871] at e_800_1
  have hr := e_800_1
  linear_combination hr

theorem publicBatchWrapper86_f12249 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 800 11) = a (.wire 60 43) * a (.virt 11655) := by
  have c49872 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49873 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49874 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_800_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row800 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_800_2
  simp only [← c49872, ← c49873, ← c49874] at e_800_2
  have hr := e_800_2
  linear_combination hr

theorem publicBatchWrapper86_f12250 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 800 15) = a (.wire 60 43) * a (.virt 11656) := by
  have c49875 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49876 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49877 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_800_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row800 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_800_3
  simp only [← c49875, ← c49876, ← c49877] at e_800_3
  have hr := e_800_3
  linear_combination hr

theorem publicBatchWrapper86_f12251 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 800 19) = a (.wire 60 43) * a (.virt 11657) := by
  have c49878 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49879 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49880 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_800_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row800 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_800_4
  simp only [← c49878, ← c49879, ← c49880] at e_800_4
  have hr := e_800_4
  linear_combination hr

theorem publicBatchWrapper86_f12252 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 800 23) = a (.wire 60 43) * a (.virt 11658) := by
  have c49881 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49882 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49883 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_800_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row800 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_800_5
  simp only [← c49881, ← c49882, ← c49883] at e_800_5
  have hr := e_800_5
  linear_combination hr

theorem publicBatchWrapper86_f12253 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 800 27) = a (.wire 60 43) * a (.virt 11659) := by
  have c49884 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49885 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49886 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_800_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row800 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_800_6
  simp only [← c49884, ← c49885, ← c49886] at e_800_6
  have hr := e_800_6
  linear_combination hr

theorem publicBatchWrapper86_f12254 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 800 31) = a (.wire 60 43) * a (.virt 11660) := by
  have c49887 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c49888 := (publicBatchWrapper86_copies1559 a h).1
  have c49889 := (publicBatchWrapper86_copies1559 a h).2.1
  have e_800_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row800 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_800_7
  simp only [← c49887, ← c49888, ← c49889] at e_800_7
  have hr := e_800_7
  linear_combination hr

theorem publicBatchWrapper86_f12255 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 800 35) = a (.wire 60 43) * a (.virt 11661) := by
  have c49890 := (publicBatchWrapper86_copies1559 a h).2.2.1
  have c49891 := (publicBatchWrapper86_copies1559 a h).2.2.2.1
  have c49892 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.1
  have e_800_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row800 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_800_8
  simp only [← c49890, ← c49891, ← c49892] at e_800_8
  have hr := e_800_8
  linear_combination hr

theorem publicBatchWrapper86_f12256 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 800 39) = a (.wire 60 43) * a (.virt 11662) := by
  have c49893 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.1
  have c49894 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.1
  have c49895 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.1
  have e_800_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row800 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_800_9
  simp only [← c49893, ← c49894, ← c49895] at e_800_9
  have hr := e_800_9
  linear_combination hr

theorem publicBatchWrapper86_f12257 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 800 43) = a (.wire 60 43) * a (.virt 11663) := by
  have c49896 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.1
  have c49897 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.2.1
  have c49898 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_800_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row800 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_800_10
  simp only [← c49896, ← c49897, ← c49898] at e_800_10
  have hr := e_800_10
  linear_combination hr

theorem publicBatchWrapper86_f12258 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 800 47) = a (.wire 60 43) * a (.virt 11664) := by
  have c49899 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c49900 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49901 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_800_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row800 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_800_11
  simp only [← c49899, ← c49900, ← c49901] at e_800_11
  have hr := e_800_11
  linear_combination hr

theorem publicBatchWrapper86_f12259 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 800 51) = a (.wire 60 43) * a (.virt 11665) := by
  have c49902 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49903 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49904 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_800_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row800 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_800_12
  simp only [← c49902, ← c49903, ← c49904] at e_800_12
  have hr := e_800_12
  linear_combination hr

theorem publicBatchWrapper86_f12260 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 800 55) = a (.wire 60 43) * a (.virt 11666) := by
  have c49905 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49906 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49907 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_800_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row800 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_800_13
  simp only [← c49905, ← c49906, ← c49907] at e_800_13
  have hr := e_800_13
  linear_combination hr

theorem publicBatchWrapper86_f12261 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 800 59) = a (.wire 60 43) * a (.virt 11667) := by
  have c49908 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49909 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49910 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_800_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row800 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_800_14
  simp only [← c49908, ← c49909, ← c49910] at e_800_14
  have hr := e_800_14
  linear_combination hr

theorem publicBatchWrapper86_f12262 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 800 63) = a (.wire 60 43) * a (.virt 11668) := by
  have c49911 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49912 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49913 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_800_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row800 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_800_15
  simp only [← c49911, ← c49912, ← c49913] at e_800_15
  have hr := e_800_15
  linear_combination hr

theorem publicBatchWrapper86_f12263 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 800 67) = a (.wire 60 43) * a (.virt 11669) := by
  have c49914 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49915 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49916 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_800_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row800 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_800_16
  simp only [← c49914, ← c49915, ← c49916] at e_800_16
  have hr := e_800_16
  linear_combination hr

theorem publicBatchWrapper86_f12264 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 800 71) = a (.wire 60 43) * a (.virt 11670) := by
  have c49917 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49918 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49919 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_800_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row800 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_800_17
  simp only [← c49917, ← c49918, ← c49919] at e_800_17
  have hr := e_800_17
  linear_combination hr

theorem publicBatchWrapper86_f12265 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 800 75) = a (.wire 60 43) * a (.virt 11671) := by
  have c49920 := (publicBatchWrapper86_copies1560 a h).1
  have c49921 := (publicBatchWrapper86_copies1560 a h).2.1
  have c49922 := (publicBatchWrapper86_copies1560 a h).2.2.1
  have e_800_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row800 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_800_18
  simp only [← c49920, ← c49921, ← c49922] at e_800_18
  have hr := e_800_18
  linear_combination hr

theorem publicBatchWrapper86_f12266 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 800 79) = a (.wire 60 43) * a (.virt 11672) := by
  have c49923 := (publicBatchWrapper86_copies1560 a h).2.2.2.1
  have c49924 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.1
  have c49925 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.1
  have e_800_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row800 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_800_19
  simp only [← c49923, ← c49924, ← c49925] at e_800_19
  have hr := e_800_19
  linear_combination hr

theorem publicBatchWrapper86_f12267 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 801 3) = a (.wire 60 43) * a (.virt 11673) := by
  have c49926 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.1
  have c49927 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.1
  have c49928 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.1
  have e_801_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row801 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_801_0
  simp only [← c49926, ← c49927, ← c49928] at e_801_0
  have hr := e_801_0
  linear_combination hr

theorem publicBatchWrapper86_f12268 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 801 7) = a (.wire 60 43) * a (.virt 11674) := by
  have c49929 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.2.1
  have c49930 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.2.2.1
  have c49931 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_801_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row801 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_801_1
  simp only [← c49929, ← c49930, ← c49931] at e_801_1
  have hr := e_801_1
  linear_combination hr

theorem publicBatchWrapper86_f12269 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 801 11) = a (.wire 60 43) * a (.virt 11675) := by
  have c49932 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49933 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49934 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_801_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row801 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_801_2
  simp only [← c49932, ← c49933, ← c49934] at e_801_2
  have hr := e_801_2
  linear_combination hr

theorem publicBatchWrapper86_f12270 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 801 15) = a (.wire 60 43) * a (.virt 11676) := by
  have c49935 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49936 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49937 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_801_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row801 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_801_3
  simp only [← c49935, ← c49936, ← c49937] at e_801_3
  have hr := e_801_3
  linear_combination hr

theorem publicBatchWrapper86_f12271 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 801 19) = a (.wire 60 43) * a (.virt 11677) := by
  have c49938 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49939 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49940 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_801_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row801 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_801_4
  simp only [← c49938, ← c49939, ← c49940] at e_801_4
  have hr := e_801_4
  linear_combination hr

theorem publicBatchWrapper86_f12272 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 801 23) = a (.wire 60 43) * a (.virt 11678) := by
  have c49941 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49942 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49943 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_801_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row801 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_801_5
  simp only [← c49941, ← c49942, ← c49943] at e_801_5
  have hr := e_801_5
  linear_combination hr

theorem publicBatchWrapper86_f12273 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 801 27) = a (.wire 60 43) * a (.virt 11679) := by
  have c49944 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49945 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49946 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_801_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row801 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_801_6
  simp only [← c49944, ← c49945, ← c49946] at e_801_6
  have hr := e_801_6
  linear_combination hr

theorem publicBatchWrapper86_f12274 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 801 31) = a (.wire 60 43) * a (.virt 11680) := by
  have c49947 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49948 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49949 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_801_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row801 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_801_7
  simp only [← c49947, ← c49948, ← c49949] at e_801_7
  have hr := e_801_7
  linear_combination hr

theorem publicBatchWrapper86_f12275 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 801 35) = a (.wire 60 43) * a (.virt 11681) := by
  have c49950 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49951 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c49952 := (publicBatchWrapper86_copies1561 a h).1
  have e_801_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row801 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_801_8
  simp only [← c49950, ← c49951, ← c49952] at e_801_8
  have hr := e_801_8
  linear_combination hr

theorem publicBatchWrapper86_f12276 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 801 39) = a (.wire 60 43) * a (.virt 11682) := by
  have c49953 := (publicBatchWrapper86_copies1561 a h).2.1
  have c49954 := (publicBatchWrapper86_copies1561 a h).2.2.1
  have c49955 := (publicBatchWrapper86_copies1561 a h).2.2.2.1
  have e_801_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row801 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_801_9
  simp only [← c49953, ← c49954, ← c49955] at e_801_9
  have hr := e_801_9
  linear_combination hr

theorem publicBatchWrapper86_f12277 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 801 43) = a (.wire 60 43) * a (.virt 11683) := by
  have c49956 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.1
  have c49957 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.1
  have c49958 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.1
  have e_801_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row801 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_801_10
  simp only [← c49956, ← c49957, ← c49958] at e_801_10
  have hr := e_801_10
  linear_combination hr

theorem publicBatchWrapper86_f12278 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 801 47) = a (.wire 60 43) * a (.virt 11684) := by
  have c49959 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.1
  have c49960 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.1
  have c49961 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.2.1
  have e_801_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row801 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_801_11
  simp only [← c49959, ← c49960, ← c49961] at e_801_11
  have hr := e_801_11
  linear_combination hr

theorem publicBatchWrapper86_f12279 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 801 51) = a (.wire 60 43) * a (.virt 11685) := by
  have c49962 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.2.2.1
  have c49963 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c49964 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_801_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row801 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_801_12
  simp only [← c49962, ← c49963, ← c49964] at e_801_12
  have hr := e_801_12
  linear_combination hr

theorem publicBatchWrapper86_f12280 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 801 55) = a (.wire 60 43) * a (.virt 11686) := by
  have c49965 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49966 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49967 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_801_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row801 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_801_13
  simp only [← c49965, ← c49966, ← c49967] at e_801_13
  have hr := e_801_13
  linear_combination hr

theorem publicBatchWrapper86_f12281 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 801 59) = a (.wire 60 43) * a (.virt 11687) := by
  have c49968 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49969 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49970 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_801_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row801 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_801_14
  simp only [← c49968, ← c49969, ← c49970] at e_801_14
  have hr := e_801_14
  linear_combination hr

theorem publicBatchWrapper86_f12282 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 801 63) = a (.wire 60 43) * a (.virt 11688) := by
  have c49971 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49972 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49973 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_801_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row801 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_801_15
  simp only [← c49971, ← c49972, ← c49973] at e_801_15
  have hr := e_801_15
  linear_combination hr

theorem publicBatchWrapper86_f12283 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 801 67) = a (.wire 60 43) * a (.virt 11689) := by
  have c49974 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49975 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49976 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_801_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row801 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_801_16
  simp only [← c49974, ← c49975, ← c49976] at e_801_16
  have hr := e_801_16
  linear_combination hr

theorem publicBatchWrapper86_f12284 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 801 71) = a (.wire 60 43) * a (.virt 11690) := by
  have c49977 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49978 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49979 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_801_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row801 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_801_17
  simp only [← c49977, ← c49978, ← c49979] at e_801_17
  have hr := e_801_17
  linear_combination hr

theorem publicBatchWrapper86_f12285 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 801 75) = a (.wire 60 43) * a (.virt 11691) := by
  have c49980 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49981 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49982 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_801_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row801 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_801_18
  simp only [← c49980, ← c49981, ← c49982] at e_801_18
  have hr := e_801_18
  linear_combination hr

theorem publicBatchWrapper86_f12286 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 801 79) = a (.wire 60 43) * a (.virt 11692) := by
  have c49983 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c49984 := (publicBatchWrapper86_copies1562 a h).1
  have c49985 := (publicBatchWrapper86_copies1562 a h).2.1
  have e_801_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row801 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_801_19
  simp only [← c49983, ← c49984, ← c49985] at e_801_19
  have hr := e_801_19
  linear_combination hr

theorem publicBatchWrapper86_f12287 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 802 3) = a (.wire 60 43) * a (.virt 11693) := by
  have c49986 := (publicBatchWrapper86_copies1562 a h).2.2.1
  have c49987 := (publicBatchWrapper86_copies1562 a h).2.2.2.1
  have c49988 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.1
  have e_802_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row802 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_802_0
  simp only [← c49986, ← c49987, ← c49988] at e_802_0
  have hr := e_802_0
  linear_combination hr

theorem publicBatchWrapper86_f12288 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 802 7) = a (.wire 60 43) * a (.virt 11694) := by
  have c49989 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.1
  have c49990 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.1
  have c49991 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.1
  have e_802_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row802 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_802_1
  simp only [← c49989, ← c49990, ← c49991] at e_802_1
  have hr := e_802_1
  linear_combination hr

theorem publicBatchWrapper86_f12289 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 802 11) = a (.wire 60 43) * a (.virt 11695) := by
  have c49992 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.1
  have c49993 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.2.1
  have c49994 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_802_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row802 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_802_2
  simp only [← c49992, ← c49993, ← c49994] at e_802_2
  have hr := e_802_2
  linear_combination hr

theorem publicBatchWrapper86_f12290 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 802 15) = a (.wire 60 43) * a (.virt 11696) := by
  have c49995 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c49996 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49997 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_802_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row802 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_802_3
  simp only [← c49995, ← c49996, ← c49997] at e_802_3
  have hr := e_802_3
  linear_combination hr

theorem publicBatchWrapper86_f12291 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 802 19) = a (.wire 60 43) * a (.virt 11697) := by
  have c49998 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49999 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50000 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_802_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row802 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_802_4
  simp only [← c49998, ← c49999, ← c50000] at e_802_4
  have hr := e_802_4
  linear_combination hr

theorem publicBatchWrapper86_f12292 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 802 23) = a (.wire 60 43) * a (.virt 11698) := by
  have c50001 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50002 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50003 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_802_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row802 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_802_5
  simp only [← c50001, ← c50002, ← c50003] at e_802_5
  have hr := e_802_5
  linear_combination hr

theorem publicBatchWrapper86_f12293 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 802 27) = a (.wire 60 43) * a (.virt 11699) := by
  have c50004 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50005 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50006 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_802_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row802 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_802_6
  simp only [← c50004, ← c50005, ← c50006] at e_802_6
  have hr := e_802_6
  linear_combination hr

theorem publicBatchWrapper86_f12294 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 802 31) = a (.wire 60 43) * a (.virt 11700) := by
  have c50007 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50008 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50009 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_802_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row802 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_802_7
  simp only [← c50007, ← c50008, ← c50009] at e_802_7
  have hr := e_802_7
  linear_combination hr

theorem publicBatchWrapper86_f12295 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 802 35) = a (.wire 60 43) * a (.virt 11701) := by
  have c50010 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50011 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50012 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_802_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row802 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_802_8
  simp only [← c50010, ← c50011, ← c50012] at e_802_8
  have hr := e_802_8
  linear_combination hr

theorem publicBatchWrapper86_f12296 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 802 39) = a (.wire 60 43) * a (.virt 11702) := by
  have c50013 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50014 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50015 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_802_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row802 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_802_9
  simp only [← c50013, ← c50014, ← c50015] at e_802_9
  have hr := e_802_9
  linear_combination hr

theorem publicBatchWrapper86_f12297 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 802 43) = a (.wire 60 43) * a (.virt 11703) := by
  have c50016 := (publicBatchWrapper86_copies1563 a h).1
  have c50017 := (publicBatchWrapper86_copies1563 a h).2.1
  have c50018 := (publicBatchWrapper86_copies1563 a h).2.2.1
  have e_802_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row802 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_802_10
  simp only [← c50016, ← c50017, ← c50018] at e_802_10
  have hr := e_802_10
  linear_combination hr

theorem publicBatchWrapper86_f12298 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 802 47) = a (.wire 60 43) * a (.virt 11704) := by
  have c50019 := (publicBatchWrapper86_copies1563 a h).2.2.2.1
  have c50020 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.1
  have c50021 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.1
  have e_802_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row802 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_802_11
  simp only [← c50019, ← c50020, ← c50021] at e_802_11
  have hr := e_802_11
  linear_combination hr

theorem publicBatchWrapper86_f12299 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 802 51) = a (.wire 60 43) * a (.virt 11705) := by
  have c50022 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.1
  have c50023 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.1
  have c50024 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.1
  have e_802_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row802 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_802_12
  simp only [← c50022, ← c50023, ← c50024] at e_802_12
  have hr := e_802_12
  linear_combination hr

theorem publicBatchWrapper86_f12300 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 802 55) = a (.wire 60 43) * a (.virt 11706) := by
  have c50025 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.2.1
  have c50026 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.2.2.1
  have c50027 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_802_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row802 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_802_13
  simp only [← c50025, ← c50026, ← c50027] at e_802_13
  have hr := e_802_13
  linear_combination hr

theorem publicBatchWrapper86_f12301 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 802 59) = a (.wire 60 43) * a (.virt 11707) := by
  have c50028 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50029 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50030 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_802_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row802 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_802_14
  simp only [← c50028, ← c50029, ← c50030] at e_802_14
  have hr := e_802_14
  linear_combination hr

theorem publicBatchWrapper86_f12302 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 802 63) = a (.wire 60 43) * a (.virt 11708) := by
  have c50031 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50032 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50033 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_802_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row802 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_802_15
  simp only [← c50031, ← c50032, ← c50033] at e_802_15
  have hr := e_802_15
  linear_combination hr

theorem publicBatchWrapper86_f12303 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 802 67) = a (.wire 60 43) * a (.virt 11709) := by
  have c50034 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50035 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50036 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_802_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row802 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_802_16
  simp only [← c50034, ← c50035, ← c50036] at e_802_16
  have hr := e_802_16
  linear_combination hr

theorem publicBatchWrapper86_f12304 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 802 71) = a (.wire 60 43) * a (.virt 11710) := by
  have c50037 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50038 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50039 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_802_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row802 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_802_17
  simp only [← c50037, ← c50038, ← c50039] at e_802_17
  have hr := e_802_17
  linear_combination hr

theorem publicBatchWrapper86_f12305 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 802 75) = a (.wire 60 43) * a (.virt 11711) := by
  have c50040 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50041 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50042 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_802_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row802 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_802_18
  simp only [← c50040, ← c50041, ← c50042] at e_802_18
  have hr := e_802_18
  linear_combination hr

theorem publicBatchWrapper86_f12306 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 802 79) = a (.wire 60 43) * a (.virt 11712) := by
  have c50043 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50044 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50045 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_802_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row802 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_802_19
  simp only [← c50043, ← c50044, ← c50045] at e_802_19
  have hr := e_802_19
  linear_combination hr

theorem publicBatchWrapper86_f12307 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 803 3) = a (.wire 60 43) * a (.virt 11713) := by
  have c50046 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50047 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c50048 := (publicBatchWrapper86_copies1564 a h).1
  have e_803_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row803 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_803_0
  simp only [← c50046, ← c50047, ← c50048] at e_803_0
  have hr := e_803_0
  linear_combination hr

theorem publicBatchWrapper86_f12308 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 803 7) = a (.wire 60 43) * a (.virt 11714) := by
  have c50049 := (publicBatchWrapper86_copies1564 a h).2.1
  have c50050 := (publicBatchWrapper86_copies1564 a h).2.2.1
  have c50051 := (publicBatchWrapper86_copies1564 a h).2.2.2.1
  have e_803_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row803 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_803_1
  simp only [← c50049, ← c50050, ← c50051] at e_803_1
  have hr := e_803_1
  linear_combination hr

theorem publicBatchWrapper86_f12309 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 803 11) = a (.wire 60 43) * a (.virt 11715) := by
  have c50052 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.1
  have c50053 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.1
  have c50054 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.1
  have e_803_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row803 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_803_2
  simp only [← c50052, ← c50053, ← c50054] at e_803_2
  have hr := e_803_2
  linear_combination hr

theorem publicBatchWrapper86_f12310 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 803 15) = a (.wire 60 43) * a (.virt 11716) := by
  have c50055 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.1
  have c50056 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.1
  have c50057 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.2.1
  have e_803_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row803 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_803_3
  simp only [← c50055, ← c50056, ← c50057] at e_803_3
  have hr := e_803_3
  linear_combination hr

theorem publicBatchWrapper86_f12311 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 803 19) = a (.wire 60 43) * a (.virt 11717) := by
  have c50058 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.2.2.1
  have c50059 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c50060 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_803_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row803 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_803_4
  simp only [← c50058, ← c50059, ← c50060] at e_803_4
  have hr := e_803_4
  linear_combination hr

theorem publicBatchWrapper86_f12312 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 803 23) = a (.wire 60 43) * a (.virt 11718) := by
  have c50061 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50062 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50063 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_803_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row803 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_803_5
  simp only [← c50061, ← c50062, ← c50063] at e_803_5
  have hr := e_803_5
  linear_combination hr

theorem publicBatchWrapper86_f12313 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 803 27) = a (.wire 60 43) * a (.virt 11719) := by
  have c50064 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50065 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50066 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_803_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row803 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_803_6
  simp only [← c50064, ← c50065, ← c50066] at e_803_6
  have hr := e_803_6
  linear_combination hr

theorem publicBatchWrapper86_f12314 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 803 31) = a (.wire 60 43) * a (.virt 11720) := by
  have c50067 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50068 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50069 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_803_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row803 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_803_7
  simp only [← c50067, ← c50068, ← c50069] at e_803_7
  have hr := e_803_7
  linear_combination hr

theorem publicBatchWrapper86_f12315 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 803 35) = a (.wire 60 43) * a (.virt 11721) := by
  have c50070 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50071 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50072 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_803_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row803 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_803_8
  simp only [← c50070, ← c50071, ← c50072] at e_803_8
  have hr := e_803_8
  linear_combination hr

theorem publicBatchWrapper86_f12316 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 803 39) = a (.wire 60 43) * a (.virt 11722) := by
  have c50073 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50074 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50075 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_803_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row803 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_803_9
  simp only [← c50073, ← c50074, ← c50075] at e_803_9
  have hr := e_803_9
  linear_combination hr

theorem publicBatchWrapper86_f12317 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 803 43) = a (.wire 60 43) * a (.virt 11723) := by
  have c50076 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50077 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50078 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_803_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row803 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_803_10
  simp only [← c50076, ← c50077, ← c50078] at e_803_10
  have hr := e_803_10
  linear_combination hr

theorem publicBatchWrapper86_f12318 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 803 47) = a (.wire 60 43) * a (.virt 11724) := by
  have c50079 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c50080 := (publicBatchWrapper86_copies1565 a h).1
  have c50081 := (publicBatchWrapper86_copies1565 a h).2.1
  have e_803_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row803 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_803_11
  simp only [← c50079, ← c50080, ← c50081] at e_803_11
  have hr := e_803_11
  linear_combination hr

theorem publicBatchWrapper86_f12319 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 803 51) = a (.wire 60 43) * a (.virt 11725) := by
  have c50082 := (publicBatchWrapper86_copies1565 a h).2.2.1
  have c50083 := (publicBatchWrapper86_copies1565 a h).2.2.2.1
  have c50084 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.1
  have e_803_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row803 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_803_12
  simp only [← c50082, ← c50083, ← c50084] at e_803_12
  have hr := e_803_12
  linear_combination hr

theorem publicBatchWrapper86_f12320 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 803 55) = a (.wire 60 43) * a (.virt 11726) := by
  have c50085 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.1
  have c50086 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.1
  have c50087 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.1
  have e_803_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row803 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_803_13
  simp only [← c50085, ← c50086, ← c50087] at e_803_13
  have hr := e_803_13
  linear_combination hr

theorem publicBatchWrapper86_f12321 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 803 59) = a (.wire 60 43) * a (.virt 11727) := by
  have c50088 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.1
  have c50089 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.2.1
  have c50090 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_803_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row803 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_803_14
  simp only [← c50088, ← c50089, ← c50090] at e_803_14
  have hr := e_803_14
  linear_combination hr

theorem publicBatchWrapper86_f12322 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 803 63) = a (.wire 60 43) * a (.virt 11728) := by
  have c50091 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c50092 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50093 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_803_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row803 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_803_15
  simp only [← c50091, ← c50092, ← c50093] at e_803_15
  have hr := e_803_15
  linear_combination hr

theorem publicBatchWrapper86_f12323 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 803 67) = a (.wire 60 43) * a (.virt 11729) := by
  have c50094 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50095 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50096 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_803_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row803 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_803_16
  simp only [← c50094, ← c50095, ← c50096] at e_803_16
  have hr := e_803_16
  linear_combination hr

theorem publicBatchWrapper86_f12324 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 803 71) = a (.wire 60 43) * a (.virt 11730) := by
  have c50097 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50098 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50099 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_803_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row803 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_803_17
  simp only [← c50097, ← c50098, ← c50099] at e_803_17
  have hr := e_803_17
  linear_combination hr

theorem publicBatchWrapper86_f12325 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 803 75) = a (.wire 60 43) * a (.virt 11731) := by
  have c50100 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50101 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50102 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_803_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row803 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_803_18
  simp only [← c50100, ← c50101, ← c50102] at e_803_18
  have hr := e_803_18
  linear_combination hr

theorem publicBatchWrapper86_f12326 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 803 79) = a (.wire 60 43) * a (.virt 11732) := by
  have c50103 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50104 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50105 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_803_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row803 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_803_19
  simp only [← c50103, ← c50104, ← c50105] at e_803_19
  have hr := e_803_19
  linear_combination hr

theorem publicBatchWrapper86_f12327 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 804 3) = a (.wire 60 43) * a (.virt 11733) := by
  have c50106 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50107 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50108 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_804_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row804 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_804_0
  simp only [← c50106, ← c50107, ← c50108] at e_804_0
  have hr := e_804_0
  linear_combination hr

theorem publicBatchWrapper86_f12328 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 804 7) = a (.wire 60 43) * a (.virt 11734) := by
  have c50109 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50110 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50111 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_804_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row804 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_804_1
  simp only [← c50109, ← c50110, ← c50111] at e_804_1
  have hr := e_804_1
  linear_combination hr

theorem publicBatchWrapper86_f12329 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 804 11) = a (.wire 60 43) * a (.virt 11735) := by
  have c50112 := (publicBatchWrapper86_copies1566 a h).1
  have c50113 := (publicBatchWrapper86_copies1566 a h).2.1
  have c50114 := (publicBatchWrapper86_copies1566 a h).2.2.1
  have e_804_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row804 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_804_2
  simp only [← c50112, ← c50113, ← c50114] at e_804_2
  have hr := e_804_2
  linear_combination hr

theorem publicBatchWrapper86_f12330 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 804 15) = a (.wire 60 43) * a (.virt 11736) := by
  have c50115 := (publicBatchWrapper86_copies1566 a h).2.2.2.1
  have c50116 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.1
  have c50117 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.1
  have e_804_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row804 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_804_3
  simp only [← c50115, ← c50116, ← c50117] at e_804_3
  have hr := e_804_3
  linear_combination hr

theorem publicBatchWrapper86_f12331 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 804 19) = a (.wire 60 43) * a (.virt 11737) := by
  have c50118 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.1
  have c50119 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.1
  have c50120 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.1
  have e_804_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row804 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_804_4
  simp only [← c50118, ← c50119, ← c50120] at e_804_4
  have hr := e_804_4
  linear_combination hr

theorem publicBatchWrapper86_f12332 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 804 23) = a (.wire 60 43) * a (.virt 11738) := by
  have c50121 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.2.1
  have c50122 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.2.2.1
  have c50123 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_804_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row804 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_804_5
  simp only [← c50121, ← c50122, ← c50123] at e_804_5
  have hr := e_804_5
  linear_combination hr

theorem publicBatchWrapper86_f12333 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 804 27) = a (.wire 60 43) * a (.virt 11739) := by
  have c50124 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50125 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50126 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_804_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row804 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_804_6
  simp only [← c50124, ← c50125, ← c50126] at e_804_6
  have hr := e_804_6
  linear_combination hr

theorem publicBatchWrapper86_f12334 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 804 31) = a (.wire 60 43) * a (.virt 11740) := by
  have c50127 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50128 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50129 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_804_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row804 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_804_7
  simp only [← c50127, ← c50128, ← c50129] at e_804_7
  have hr := e_804_7
  linear_combination hr

theorem publicBatchWrapper86_f12335 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 804 35) = a (.wire 60 43) * a (.virt 11741) := by
  have c50130 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50131 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50132 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_804_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row804 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_804_8
  simp only [← c50130, ← c50131, ← c50132] at e_804_8
  have hr := e_804_8
  linear_combination hr

theorem publicBatchWrapper86_f12336 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 804 39) = a (.wire 60 43) * a (.virt 11742) := by
  have c50133 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50134 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50135 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_804_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row804 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_804_9
  simp only [← c50133, ← c50134, ← c50135] at e_804_9
  have hr := e_804_9
  linear_combination hr

theorem publicBatchWrapper86_f12337 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 804 43) = a (.wire 60 43) * a (.virt 11743) := by
  have c50136 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50137 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50138 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_804_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row804 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_804_10
  simp only [← c50136, ← c50137, ← c50138] at e_804_10
  have hr := e_804_10
  linear_combination hr

theorem publicBatchWrapper86_f12338 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 804 47) = a (.wire 60 43) * a (.virt 11744) := by
  have c50139 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50140 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50141 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_804_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row804 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_804_11
  simp only [← c50139, ← c50140, ← c50141] at e_804_11
  have hr := e_804_11
  linear_combination hr

theorem publicBatchWrapper86_f12339 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 804 51) = a (.wire 60 43) * a (.virt 11745) := by
  have c50142 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50143 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c50144 := (publicBatchWrapper86_copies1567 a h).1
  have e_804_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row804 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_804_12
  simp only [← c50142, ← c50143, ← c50144] at e_804_12
  have hr := e_804_12
  linear_combination hr

theorem publicBatchWrapper86_f12340 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 804 55) = a (.wire 60 43) * a (.virt 11746) := by
  have c50145 := (publicBatchWrapper86_copies1567 a h).2.1
  have c50146 := (publicBatchWrapper86_copies1567 a h).2.2.1
  have c50147 := (publicBatchWrapper86_copies1567 a h).2.2.2.1
  have e_804_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row804 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_804_13
  simp only [← c50145, ← c50146, ← c50147] at e_804_13
  have hr := e_804_13
  linear_combination hr

theorem publicBatchWrapper86_f12341 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 804 59) = a (.wire 60 43) * a (.virt 11747) := by
  have c50148 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.1
  have c50149 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.1
  have c50150 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.1
  have e_804_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row804 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_804_14
  simp only [← c50148, ← c50149, ← c50150] at e_804_14
  have hr := e_804_14
  linear_combination hr

theorem publicBatchWrapper86_f12342 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 804 63) = a (.wire 60 43) * a (.virt 11748) := by
  have c50151 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.1
  have c50152 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.1
  have c50153 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.2.1
  have e_804_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row804 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_804_15
  simp only [← c50151, ← c50152, ← c50153] at e_804_15
  have hr := e_804_15
  linear_combination hr

theorem publicBatchWrapper86_f12343 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 804 67) = a (.wire 60 43) * a (.virt 11749) := by
  have c50154 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.2.2.1
  have c50155 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c50156 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_804_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row804 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_804_16
  simp only [← c50154, ← c50155, ← c50156] at e_804_16
  have hr := e_804_16
  linear_combination hr

theorem publicBatchWrapper86_f12344 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 804 71) = a (.wire 60 43) * a (.virt 11750) := by
  have c50157 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50158 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50159 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_804_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row804 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_804_17
  simp only [← c50157, ← c50158, ← c50159] at e_804_17
  have hr := e_804_17
  linear_combination hr

theorem publicBatchWrapper86_f12345 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 804 75) = a (.wire 60 43) * a (.virt 11751) := by
  have c50160 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50161 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50162 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_804_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row804 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_804_18
  simp only [← c50160, ← c50161, ← c50162] at e_804_18
  have hr := e_804_18
  linear_combination hr

theorem publicBatchWrapper86_f12346 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 804 79) = a (.wire 60 43) * a (.virt 11752) := by
  have c50163 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50164 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50165 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_804_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row804 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_804_19
  simp only [← c50163, ← c50164, ← c50165] at e_804_19
  have hr := e_804_19
  linear_combination hr

theorem publicBatchWrapper86_f12347 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 805 3) = a (.wire 60 43) * a (.virt 11753) := by
  have c50166 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50167 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50168 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_805_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row805 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_805_0
  simp only [← c50166, ← c50167, ← c50168] at e_805_0
  have hr := e_805_0
  linear_combination hr

theorem publicBatchWrapper86_f12348 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 805 7) = a (.wire 60 43) * a (.virt 11754) := by
  have c50169 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50170 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50171 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_805_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row805 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_805_1
  simp only [← c50169, ← c50170, ← c50171] at e_805_1
  have hr := e_805_1
  linear_combination hr

theorem publicBatchWrapper86_f12349 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 805 11) = a (.wire 60 43) * a (.virt 11755) := by
  have c50172 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50173 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50174 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_805_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row805 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_805_2
  simp only [← c50172, ← c50173, ← c50174] at e_805_2
  have hr := e_805_2
  linear_combination hr

theorem publicBatchWrapper86_f12350 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 805 15) = a (.wire 60 43) * a (.virt 11756) := by
  have c50175 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c50176 := (publicBatchWrapper86_copies1568 a h).1
  have c50177 := (publicBatchWrapper86_copies1568 a h).2.1
  have e_805_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row805 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_805_3
  simp only [← c50175, ← c50176, ← c50177] at e_805_3
  have hr := e_805_3
  linear_combination hr

theorem publicBatchWrapper86_f12351 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 805 19) = a (.wire 60 43) * a (.virt 11757) := by
  have c50178 := (publicBatchWrapper86_copies1568 a h).2.2.1
  have c50179 := (publicBatchWrapper86_copies1568 a h).2.2.2.1
  have c50180 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.1
  have e_805_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row805 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_805_4
  simp only [← c50178, ← c50179, ← c50180] at e_805_4
  have hr := e_805_4
  linear_combination hr

theorem publicBatchWrapper86_f12352 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 805 23) = a (.wire 60 43) * a (.virt 11758) := by
  have c50181 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.1
  have c50182 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.1
  have c50183 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.1
  have e_805_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row805 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_805_5
  simp only [← c50181, ← c50182, ← c50183] at e_805_5
  have hr := e_805_5
  linear_combination hr

theorem publicBatchWrapper86_f12353 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 805 27) = a (.wire 60 43) * a (.virt 11759) := by
  have c50184 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.1
  have c50185 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.2.1
  have c50186 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_805_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row805 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_805_6
  simp only [← c50184, ← c50185, ← c50186] at e_805_6
  have hr := e_805_6
  linear_combination hr

theorem publicBatchWrapper86_f12354 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 805 31) = a (.wire 60 43) * a (.virt 11760) := by
  have c50187 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c50188 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50189 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_805_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row805 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_805_7
  simp only [← c50187, ← c50188, ← c50189] at e_805_7
  have hr := e_805_7
  linear_combination hr

theorem publicBatchWrapper86_f12355 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 805 35) = a (.wire 60 43) * a (.virt 11761) := by
  have c50190 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50191 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50192 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_805_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row805 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_805_8
  simp only [← c50190, ← c50191, ← c50192] at e_805_8
  have hr := e_805_8
  linear_combination hr

theorem publicBatchWrapper86_f12356 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 805 39) = a (.wire 60 43) * a (.virt 11762) := by
  have c50193 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50194 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50195 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_805_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row805 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_805_9
  simp only [← c50193, ← c50194, ← c50195] at e_805_9
  have hr := e_805_9
  linear_combination hr

theorem publicBatchWrapper86_f12357 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 805 43) = a (.wire 60 43) * a (.virt 11763) := by
  have c50196 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50197 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50198 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_805_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row805 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_805_10
  simp only [← c50196, ← c50197, ← c50198] at e_805_10
  have hr := e_805_10
  linear_combination hr

theorem publicBatchWrapper86_f12358 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 805 47) = a (.wire 60 43) * a (.virt 11764) := by
  have c50199 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50200 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50201 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_805_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row805 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_805_11
  simp only [← c50199, ← c50200, ← c50201] at e_805_11
  have hr := e_805_11
  linear_combination hr

theorem publicBatchWrapper86_f12359 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 805 51) = a (.wire 60 43) * a (.virt 11765) := by
  have c50202 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50203 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50204 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_805_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row805 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_805_12
  simp only [← c50202, ← c50203, ← c50204] at e_805_12
  have hr := e_805_12
  linear_combination hr

theorem publicBatchWrapper86_f12360 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 805 55) = a (.wire 60 43) * a (.virt 11766) := by
  have c50205 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50206 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50207 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_805_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row805 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_805_13
  simp only [← c50205, ← c50206, ← c50207] at e_805_13
  have hr := e_805_13
  linear_combination hr

theorem publicBatchWrapper86_f12361 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 805 59) = a (.wire 60 43) * a (.virt 11767) := by
  have c50208 := (publicBatchWrapper86_copies1569 a h).1
  have c50209 := (publicBatchWrapper86_copies1569 a h).2.1
  have c50210 := (publicBatchWrapper86_copies1569 a h).2.2.1
  have e_805_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row805 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_805_14
  simp only [← c50208, ← c50209, ← c50210] at e_805_14
  have hr := e_805_14
  linear_combination hr

theorem publicBatchWrapper86_f12362 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 805 63) = a (.wire 60 43) * a (.virt 11768) := by
  have c50211 := (publicBatchWrapper86_copies1569 a h).2.2.2.1
  have c50212 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.1
  have c50213 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.1
  have e_805_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row805 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_805_15
  simp only [← c50211, ← c50212, ← c50213] at e_805_15
  have hr := e_805_15
  linear_combination hr

theorem publicBatchWrapper86_f12363 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 805 67) = a (.wire 60 43) * a (.virt 11769) := by
  have c50214 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.1
  have c50215 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.1
  have c50216 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.1
  have e_805_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row805 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_805_16
  simp only [← c50214, ← c50215, ← c50216] at e_805_16
  have hr := e_805_16
  linear_combination hr

theorem publicBatchWrapper86_f12364 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 805 71) = a (.wire 60 79) * a (.virt 11810) := by
  have c50217 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.2.1
  have c50218 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.2.2.1
  have c50219 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_805_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row805 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_805_17
  simp only [← c50217, ← c50218, ← c50219] at e_805_17
  have hr := e_805_17
  linear_combination hr

theorem publicBatchWrapper86_f12365 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 805 75) = a (.wire 60 79) * a (.virt 11811) := by
  have c50220 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50221 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50222 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_805_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row805 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_805_18
  simp only [← c50220, ← c50221, ← c50222] at e_805_18
  have hr := e_805_18
  linear_combination hr

theorem publicBatchWrapper86_f12366 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 805 79) = a (.wire 60 79) * a (.virt 11812) := by
  have c50223 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50224 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50225 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_805_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row805 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_805_19
  simp only [← c50223, ← c50224, ← c50225] at e_805_19
  have hr := e_805_19
  linear_combination hr

theorem publicBatchWrapper86_f12367 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 806 3) = a (.wire 60 79) * a (.virt 11813) := by
  have c50226 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50227 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50228 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_806_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row806 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_806_0
  simp only [← c50226, ← c50227, ← c50228] at e_806_0
  have hr := e_806_0
  linear_combination hr

theorem publicBatchWrapper86_f12368 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 806 7) = a (.wire 60 79) * a (.virt 11814) := by
  have c50229 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50230 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50231 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_806_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row806 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_806_1
  simp only [← c50229, ← c50230, ← c50231] at e_806_1
  have hr := e_806_1
  linear_combination hr

theorem publicBatchWrapper86_f12369 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 806 11) = a (.wire 60 79) * a (.virt 11815) := by
  have c50232 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50233 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50234 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_806_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row806 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_806_2
  simp only [← c50232, ← c50233, ← c50234] at e_806_2
  have hr := e_806_2
  linear_combination hr

theorem publicBatchWrapper86_f12370 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 806 15) = a (.wire 60 79) * a (.virt 11816) := by
  have c50235 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50236 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50237 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_806_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row806 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_806_3
  simp only [← c50235, ← c50236, ← c50237] at e_806_3
  have hr := e_806_3
  linear_combination hr

theorem publicBatchWrapper86_f12371 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 806 19) = a (.wire 60 79) * a (.virt 11817) := by
  have c50238 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50239 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c50240 := (publicBatchWrapper86_copies1570 a h).1
  have e_806_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row806 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_806_4
  simp only [← c50238, ← c50239, ← c50240] at e_806_4
  have hr := e_806_4
  linear_combination hr

theorem publicBatchWrapper86_f12372 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 806 23) = a (.wire 60 79) * a (.virt 11818) := by
  have c50241 := (publicBatchWrapper86_copies1570 a h).2.1
  have c50242 := (publicBatchWrapper86_copies1570 a h).2.2.1
  have c50243 := (publicBatchWrapper86_copies1570 a h).2.2.2.1
  have e_806_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row806 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_806_5
  simp only [← c50241, ← c50242, ← c50243] at e_806_5
  have hr := e_806_5
  linear_combination hr

theorem publicBatchWrapper86_f12373 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 806 27) = a (.wire 60 79) * a (.virt 11819) := by
  have c50244 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.1
  have c50245 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.1
  have c50246 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.1
  have e_806_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row806 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_806_6
  simp only [← c50244, ← c50245, ← c50246] at e_806_6
  have hr := e_806_6
  linear_combination hr

theorem publicBatchWrapper86_f12374 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 806 31) = a (.wire 60 79) * a (.virt 11820) := by
  have c50247 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.1
  have c50248 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.1
  have c50249 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.2.1
  have e_806_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row806 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_806_7
  simp only [← c50247, ← c50248, ← c50249] at e_806_7
  have hr := e_806_7
  linear_combination hr

theorem publicBatchWrapper86_f12375 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 806 35) = a (.wire 60 79) * a (.virt 11821) := by
  have c50250 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.2.2.1
  have c50251 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c50252 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_806_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row806 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_806_8
  simp only [← c50250, ← c50251, ← c50252] at e_806_8
  have hr := e_806_8
  linear_combination hr

theorem publicBatchWrapper86_f12376 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 806 39) = a (.wire 60 79) * a (.virt 11822) := by
  have c50253 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50254 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50255 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_806_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row806 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_806_9
  simp only [← c50253, ← c50254, ← c50255] at e_806_9
  have hr := e_806_9
  linear_combination hr

theorem publicBatchWrapper86_f12377 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 806 43) = a (.wire 60 79) * a (.virt 11823) := by
  have c50256 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50257 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50258 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_806_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row806 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_806_10
  simp only [← c50256, ← c50257, ← c50258] at e_806_10
  have hr := e_806_10
  linear_combination hr

theorem publicBatchWrapper86_f12378 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 806 47) = a (.wire 60 79) * a (.virt 11824) := by
  have c50259 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50260 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50261 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_806_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row806 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_806_11
  simp only [← c50259, ← c50260, ← c50261] at e_806_11
  have hr := e_806_11
  linear_combination hr

theorem publicBatchWrapper86_f12379 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 806 51) = a (.wire 60 79) * a (.virt 11825) := by
  have c50262 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50263 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50264 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_806_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row806 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_806_12
  simp only [← c50262, ← c50263, ← c50264] at e_806_12
  have hr := e_806_12
  linear_combination hr

theorem publicBatchWrapper86_f12380 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 806 55) = a (.wire 60 79) * a (.virt 11826) := by
  have c50265 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50266 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50267 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_806_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row806 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_806_13
  simp only [← c50265, ← c50266, ← c50267] at e_806_13
  have hr := e_806_13
  linear_combination hr

theorem publicBatchWrapper86_f12381 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 806 59) = a (.wire 60 79) * a (.virt 11827) := by
  have c50268 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50269 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50270 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_806_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row806 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_806_14
  simp only [← c50268, ← c50269, ← c50270] at e_806_14
  have hr := e_806_14
  linear_combination hr

theorem publicBatchWrapper86_f12382 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 806 63) = a (.wire 60 79) * a (.virt 11828) := by
  have c50271 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c50272 := (publicBatchWrapper86_copies1571 a h).1
  have c50273 := (publicBatchWrapper86_copies1571 a h).2.1
  have e_806_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row806 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_806_15
  simp only [← c50271, ← c50272, ← c50273] at e_806_15
  have hr := e_806_15
  linear_combination hr

theorem publicBatchWrapper86_f12383 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 806 67) = a (.wire 60 79) * a (.virt 11829) := by
  have c50274 := (publicBatchWrapper86_copies1571 a h).2.2.1
  have c50275 := (publicBatchWrapper86_copies1571 a h).2.2.2.1
  have c50276 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.1
  have e_806_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row806 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_806_16
  simp only [← c50274, ← c50275, ← c50276] at e_806_16
  have hr := e_806_16
  linear_combination hr

theorem publicBatchWrapper86_f12384 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 806 71) = a (.wire 60 79) * a (.virt 11830) := by
  have c50277 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.1
  have c50278 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.1
  have c50279 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.1
  have e_806_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row806 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_806_17
  simp only [← c50277, ← c50278, ← c50279] at e_806_17
  have hr := e_806_17
  linear_combination hr

theorem publicBatchWrapper86_f12385 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 806 75) = a (.wire 60 79) * a (.virt 11831) := by
  have c50280 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.1
  have c50281 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.2.1
  have c50282 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_806_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row806 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_806_18
  simp only [← c50280, ← c50281, ← c50282] at e_806_18
  have hr := e_806_18
  linear_combination hr

theorem publicBatchWrapper86_f12386 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 806 79) = a (.wire 60 79) * a (.virt 11832) := by
  have c50283 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c50284 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50285 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_806_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row806 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_806_19
  simp only [← c50283, ← c50284, ← c50285] at e_806_19
  have hr := e_806_19
  linear_combination hr

theorem publicBatchWrapper86_f12387 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 807 3) = a (.wire 60 79) * a (.virt 11833) := by
  have c50286 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50287 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50288 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_807_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row807 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_807_0
  simp only [← c50286, ← c50287, ← c50288] at e_807_0
  have hr := e_807_0
  linear_combination hr

theorem publicBatchWrapper86_f12388 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 807 7) = a (.wire 60 79) * a (.virt 11834) := by
  have c50289 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50290 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50291 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_807_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row807 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_807_1
  simp only [← c50289, ← c50290, ← c50291] at e_807_1
  have hr := e_807_1
  linear_combination hr

theorem publicBatchWrapper86_f12389 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 807 11) = a (.wire 60 79) * a (.virt 11835) := by
  have c50292 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50293 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50294 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_807_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row807 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_807_2
  simp only [← c50292, ← c50293, ← c50294] at e_807_2
  have hr := e_807_2
  linear_combination hr

theorem publicBatchWrapper86_f12390 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 807 15) = a (.wire 60 79) * a (.virt 11836) := by
  have c50295 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50296 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50297 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_807_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row807 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_807_3
  simp only [← c50295, ← c50296, ← c50297] at e_807_3
  have hr := e_807_3
  linear_combination hr

theorem publicBatchWrapper86_f12391 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 807 19) = a (.wire 60 79) * a (.virt 11837) := by
  have c50298 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50299 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50300 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_807_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row807 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_807_4
  simp only [← c50298, ← c50299, ← c50300] at e_807_4
  have hr := e_807_4
  linear_combination hr

theorem publicBatchWrapper86_f12392 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 807 23) = a (.wire 60 79) * a (.virt 11838) := by
  have c50301 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50302 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50303 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_807_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row807 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_807_5
  simp only [← c50301, ← c50302, ← c50303] at e_807_5
  have hr := e_807_5
  linear_combination hr

theorem publicBatchWrapper86_f12393 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 807 27) = a (.wire 60 79) * a (.virt 11839) := by
  have c50304 := (publicBatchWrapper86_copies1572 a h).1
  have c50305 := (publicBatchWrapper86_copies1572 a h).2.1
  have c50306 := (publicBatchWrapper86_copies1572 a h).2.2.1
  have e_807_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row807 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_807_6
  simp only [← c50304, ← c50305, ← c50306] at e_807_6
  have hr := e_807_6
  linear_combination hr

theorem publicBatchWrapper86_f12394 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 807 31) = a (.wire 60 79) * a (.virt 11840) := by
  have c50307 := (publicBatchWrapper86_copies1572 a h).2.2.2.1
  have c50308 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.1
  have c50309 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.1
  have e_807_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row807 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_807_7
  simp only [← c50307, ← c50308, ← c50309] at e_807_7
  have hr := e_807_7
  linear_combination hr

theorem publicBatchWrapper86_f12395 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 807 35) = a (.wire 60 79) * a (.virt 11841) := by
  have c50310 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.1
  have c50311 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.1
  have c50312 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.1
  have e_807_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row807 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_807_8
  simp only [← c50310, ← c50311, ← c50312] at e_807_8
  have hr := e_807_8
  linear_combination hr

theorem publicBatchWrapper86_f12396 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 807 39) = a (.wire 60 79) * a (.virt 11842) := by
  have c50313 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.2.1
  have c50314 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.2.2.1
  have c50315 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_807_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row807 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_807_9
  simp only [← c50313, ← c50314, ← c50315] at e_807_9
  have hr := e_807_9
  linear_combination hr

theorem publicBatchWrapper86_f12397 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 807 43) = a (.wire 60 79) * a (.virt 11843) := by
  have c50316 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50317 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50318 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_807_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row807 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_807_10
  simp only [← c50316, ← c50317, ← c50318] at e_807_10
  have hr := e_807_10
  linear_combination hr

theorem publicBatchWrapper86_f12398 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 807 47) = a (.wire 60 79) * a (.virt 11844) := by
  have c50319 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50320 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50321 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_807_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row807 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_807_11
  simp only [← c50319, ← c50320, ← c50321] at e_807_11
  have hr := e_807_11
  linear_combination hr

theorem publicBatchWrapper86_f12399 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 807 51) = a (.wire 60 79) * a (.virt 11845) := by
  have c50322 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50323 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50324 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_807_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row807 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_807_12
  simp only [← c50322, ← c50323, ← c50324] at e_807_12
  have hr := e_807_12
  linear_combination hr

theorem publicBatchWrapper86_f12400 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 807 55) = a (.wire 60 79) * a (.virt 11846) := by
  have c50325 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50326 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50327 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_807_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row807 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_807_13
  simp only [← c50325, ← c50326, ← c50327] at e_807_13
  have hr := e_807_13
  linear_combination hr

theorem publicBatchWrapper86_f12401 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 807 59) = a (.wire 60 79) * a (.virt 11847) := by
  have c50328 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50329 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50330 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_807_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row807 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_807_14
  simp only [← c50328, ← c50329, ← c50330] at e_807_14
  have hr := e_807_14
  linear_combination hr

theorem publicBatchWrapper86_f12402 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 807 63) = a (.wire 60 79) * a (.virt 11848) := by
  have c50331 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50332 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50333 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_807_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row807 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_807_15
  simp only [← c50331, ← c50332, ← c50333] at e_807_15
  have hr := e_807_15
  linear_combination hr

theorem publicBatchWrapper86_f12403 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 807 67) = a (.wire 60 79) * a (.virt 11849) := by
  have c50334 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50335 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c50336 := (publicBatchWrapper86_copies1573 a h).1
  have e_807_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row807 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_807_16
  simp only [← c50334, ← c50335, ← c50336] at e_807_16
  have hr := e_807_16
  linear_combination hr

theorem publicBatchWrapper86_f12404 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 807 71) = a (.wire 60 79) * a (.virt 11850) := by
  have c50337 := (publicBatchWrapper86_copies1573 a h).2.1
  have c50338 := (publicBatchWrapper86_copies1573 a h).2.2.1
  have c50339 := (publicBatchWrapper86_copies1573 a h).2.2.2.1
  have e_807_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row807 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_807_17
  simp only [← c50337, ← c50338, ← c50339] at e_807_17
  have hr := e_807_17
  linear_combination hr

theorem publicBatchWrapper86_f12405 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 807 75) = a (.wire 60 79) * a (.virt 11851) := by
  have c50340 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.1
  have c50341 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.1
  have c50342 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.1
  have e_807_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row807 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_807_18
  simp only [← c50340, ← c50341, ← c50342] at e_807_18
  have hr := e_807_18
  linear_combination hr

theorem publicBatchWrapper86_f12406 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 807 79) = a (.wire 60 79) * a (.virt 11852) := by
  have c50343 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.1
  have c50344 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.1
  have c50345 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.2.1
  have e_807_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row807 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_807_19
  simp only [← c50343, ← c50344, ← c50345] at e_807_19
  have hr := e_807_19
  linear_combination hr

theorem publicBatchWrapper86_f12407 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 808 3) = a (.wire 60 79) * a (.virt 11853) := by
  have c50346 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.2.2.1
  have c50347 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c50348 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_808_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row808 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_808_0
  simp only [← c50346, ← c50347, ← c50348] at e_808_0
  have hr := e_808_0
  linear_combination hr

theorem publicBatchWrapper86_f12408 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 808 7) = a (.wire 60 79) * a (.virt 11854) := by
  have c50349 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50350 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50351 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_808_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row808 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_808_1
  simp only [← c50349, ← c50350, ← c50351] at e_808_1
  have hr := e_808_1
  linear_combination hr

theorem publicBatchWrapper86_f12409 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 808 11) = a (.wire 60 79) * a (.virt 11855) := by
  have c50352 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50353 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50354 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_808_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row808 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_808_2
  simp only [← c50352, ← c50353, ← c50354] at e_808_2
  have hr := e_808_2
  linear_combination hr

theorem publicBatchWrapper86_f12410 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 808 15) = a (.wire 60 79) * a (.virt 11856) := by
  have c50355 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50356 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50357 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_808_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row808 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_808_3
  simp only [← c50355, ← c50356, ← c50357] at e_808_3
  have hr := e_808_3
  linear_combination hr

theorem publicBatchWrapper86_f12411 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 808 19) = a (.wire 60 79) * a (.virt 11857) := by
  have c50358 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50359 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50360 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_808_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row808 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_808_4
  simp only [← c50358, ← c50359, ← c50360] at e_808_4
  have hr := e_808_4
  linear_combination hr

theorem publicBatchWrapper86_f12412 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 808 23) = a (.wire 60 79) * a (.virt 11858) := by
  have c50361 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50362 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50363 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_808_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row808 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_808_5
  simp only [← c50361, ← c50362, ← c50363] at e_808_5
  have hr := e_808_5
  linear_combination hr

theorem publicBatchWrapper86_f12413 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 808 27) = a (.wire 60 79) * a (.virt 11859) := by
  have c50364 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50365 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50366 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_808_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row808 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_808_6
  simp only [← c50364, ← c50365, ← c50366] at e_808_6
  have hr := e_808_6
  linear_combination hr

theorem publicBatchWrapper86_f12414 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 808 31) = a (.wire 60 79) * a (.virt 11860) := by
  have c50367 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c50368 := (publicBatchWrapper86_copies1574 a h).1
  have c50369 := (publicBatchWrapper86_copies1574 a h).2.1
  have e_808_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row808 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_808_7
  simp only [← c50367, ← c50368, ← c50369] at e_808_7
  have hr := e_808_7
  linear_combination hr

theorem publicBatchWrapper86_f12415 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 808 35) = a (.wire 60 79) * a (.virt 11861) := by
  have c50370 := (publicBatchWrapper86_copies1574 a h).2.2.1
  have c50371 := (publicBatchWrapper86_copies1574 a h).2.2.2.1
  have c50372 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.1
  have e_808_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row808 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_808_8
  simp only [← c50370, ← c50371, ← c50372] at e_808_8
  have hr := e_808_8
  linear_combination hr

theorem publicBatchWrapper86_f12416 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 808 39) = a (.wire 60 79) * a (.virt 11862) := by
  have c50373 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.1
  have c50374 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.1
  have c50375 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.1
  have e_808_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row808 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_808_9
  simp only [← c50373, ← c50374, ← c50375] at e_808_9
  have hr := e_808_9
  linear_combination hr

theorem publicBatchWrapper86_f12417 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 808 43) = a (.wire 60 79) * a (.virt 11863) := by
  have c50376 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.1
  have c50377 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.2.1
  have c50378 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_808_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row808 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_808_10
  simp only [← c50376, ← c50377, ← c50378] at e_808_10
  have hr := e_808_10
  linear_combination hr

theorem publicBatchWrapper86_f12418 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 808 47) = a (.wire 60 79) * a (.virt 11864) := by
  have c50379 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c50380 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50381 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_808_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row808 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_808_11
  simp only [← c50379, ← c50380, ← c50381] at e_808_11
  have hr := e_808_11
  linear_combination hr

theorem publicBatchWrapper86_f12419 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 808 51) = a (.wire 60 79) * a (.virt 11865) := by
  have c50382 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50383 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50384 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_808_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row808 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_808_12
  simp only [← c50382, ← c50383, ← c50384] at e_808_12
  have hr := e_808_12
  linear_combination hr

theorem publicBatchWrapper86_f12420 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 808 55) = a (.wire 60 79) * a (.virt 11866) := by
  have c50385 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50386 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50387 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_808_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row808 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_808_13
  simp only [← c50385, ← c50386, ← c50387] at e_808_13
  have hr := e_808_13
  linear_combination hr

theorem publicBatchWrapper86_f12421 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 808 59) = a (.wire 60 79) * a (.virt 11867) := by
  have c50388 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50389 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50390 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_808_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row808 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_808_14
  simp only [← c50388, ← c50389, ← c50390] at e_808_14
  have hr := e_808_14
  linear_combination hr

theorem publicBatchWrapper86_f12422 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 808 63) = a (.wire 60 79) * a (.virt 11868) := by
  have c50391 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50392 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50393 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_808_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row808 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_808_15
  simp only [← c50391, ← c50392, ← c50393] at e_808_15
  have hr := e_808_15
  linear_combination hr

theorem publicBatchWrapper86_f12423 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 808 67) = a (.wire 60 79) * a (.virt 11869) := by
  have c50394 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50395 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50396 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_808_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row808 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_808_16
  simp only [← c50394, ← c50395, ← c50396] at e_808_16
  have hr := e_808_16
  linear_combination hr

theorem publicBatchWrapper86_f12424 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 808 71) = a (.wire 60 79) * a (.virt 11870) := by
  have c50397 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50398 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50399 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_808_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row808 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_808_17
  simp only [← c50397, ← c50398, ← c50399] at e_808_17
  have hr := e_808_17
  linear_combination hr

theorem publicBatchWrapper86_f12425 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 808 75) = a (.wire 60 79) * a (.virt 11871) := by
  have c50400 := (publicBatchWrapper86_copies1575 a h).1
  have c50401 := (publicBatchWrapper86_copies1575 a h).2.1
  have c50402 := (publicBatchWrapper86_copies1575 a h).2.2.1
  have e_808_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row808 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_808_18
  simp only [← c50400, ← c50401, ← c50402] at e_808_18
  have hr := e_808_18
  linear_combination hr

theorem publicBatchWrapper86_f12426 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 808 79) = a (.wire 60 79) * a (.virt 11872) := by
  have c50403 := (publicBatchWrapper86_copies1575 a h).2.2.2.1
  have c50404 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.1
  have c50405 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.1
  have e_808_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row808 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_808_19
  simp only [← c50403, ← c50404, ← c50405] at e_808_19
  have hr := e_808_19
  linear_combination hr

theorem publicBatchWrapper86_f12427 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 809 3) = a (.wire 60 79) * a (.virt 11873) := by
  have c50406 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.1
  have c50407 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.1
  have c50408 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.1
  have e_809_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row809 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_809_0
  simp only [← c50406, ← c50407, ← c50408] at e_809_0
  have hr := e_809_0
  linear_combination hr

theorem publicBatchWrapper86_f12428 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 809 7) = a (.wire 60 79) * a (.virt 11874) := by
  have c50409 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.2.1
  have c50410 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.2.2.1
  have c50411 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_809_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row809 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_809_1
  simp only [← c50409, ← c50410, ← c50411] at e_809_1
  have hr := e_809_1
  linear_combination hr

theorem publicBatchWrapper86_f12429 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 809 11) = a (.wire 60 79) * a (.virt 11875) := by
  have c50412 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50413 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50414 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_809_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row809 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_809_2
  simp only [← c50412, ← c50413, ← c50414] at e_809_2
  have hr := e_809_2
  linear_combination hr

theorem publicBatchWrapper86_f12430 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 809 15) = a (.wire 60 79) * a (.virt 11876) := by
  have c50415 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50416 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50417 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_809_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row809 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_809_3
  simp only [← c50415, ← c50416, ← c50417] at e_809_3
  have hr := e_809_3
  linear_combination hr

theorem publicBatchWrapper86_f12431 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 809 19) = a (.wire 60 79) * a (.virt 11877) := by
  have c50418 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50419 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50420 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_809_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row809 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_809_4
  simp only [← c50418, ← c50419, ← c50420] at e_809_4
  have hr := e_809_4
  linear_combination hr

theorem publicBatchWrapper86_f12432 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 809 23) = a (.wire 60 79) * a (.virt 11878) := by
  have c50421 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50422 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50423 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_809_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row809 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_809_5
  simp only [← c50421, ← c50422, ← c50423] at e_809_5
  have hr := e_809_5
  linear_combination hr

theorem publicBatchWrapper86_f12433 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 809 27) = a (.wire 60 79) * a (.virt 11879) := by
  have c50424 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50425 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50426 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_809_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row809 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_809_6
  simp only [← c50424, ← c50425, ← c50426] at e_809_6
  have hr := e_809_6
  linear_combination hr

theorem publicBatchWrapper86_f12434 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 809 31) = a (.wire 60 79) * a (.virt 11880) := by
  have c50427 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50428 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50429 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_809_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row809 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_809_7
  simp only [← c50427, ← c50428, ← c50429] at e_809_7
  have hr := e_809_7
  linear_combination hr

theorem publicBatchWrapper86_f12435 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 809 35) = a (.wire 60 79) * a (.virt 11881) := by
  have c50430 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50431 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c50432 := (publicBatchWrapper86_copies1576 a h).1
  have e_809_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row809 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_809_8
  simp only [← c50430, ← c50431, ← c50432] at e_809_8
  have hr := e_809_8
  linear_combination hr

theorem publicBatchWrapper86_f12436 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 809 39) = a (.wire 60 79) * a (.virt 11882) := by
  have c50433 := (publicBatchWrapper86_copies1576 a h).2.1
  have c50434 := (publicBatchWrapper86_copies1576 a h).2.2.1
  have c50435 := (publicBatchWrapper86_copies1576 a h).2.2.2.1
  have e_809_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row809 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_809_9
  simp only [← c50433, ← c50434, ← c50435] at e_809_9
  have hr := e_809_9
  linear_combination hr

theorem publicBatchWrapper86_f12437 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 809 43) = a (.wire 60 79) * a (.virt 11883) := by
  have c50436 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.1
  have c50437 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.1
  have c50438 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.1
  have e_809_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row809 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_809_10
  simp only [← c50436, ← c50437, ← c50438] at e_809_10
  have hr := e_809_10
  linear_combination hr

theorem publicBatchWrapper86_f12438 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 809 47) = a (.wire 60 79) * a (.virt 11884) := by
  have c50439 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.1
  have c50440 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.1
  have c50441 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.2.1
  have e_809_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row809 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_809_11
  simp only [← c50439, ← c50440, ← c50441] at e_809_11
  have hr := e_809_11
  linear_combination hr

theorem publicBatchWrapper86_f12439 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 809 51) = a (.wire 60 79) * a (.virt 11885) := by
  have c50442 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.2.2.1
  have c50443 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c50444 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_809_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row809 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_809_12
  simp only [← c50442, ← c50443, ← c50444] at e_809_12
  have hr := e_809_12
  linear_combination hr

theorem publicBatchWrapper86_f12440 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 809 55) = a (.wire 60 79) * a (.virt 11886) := by
  have c50445 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50446 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50447 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_809_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row809 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_809_13
  simp only [← c50445, ← c50446, ← c50447] at e_809_13
  have hr := e_809_13
  linear_combination hr

theorem publicBatchWrapper86_f12441 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 809 59) = a (.wire 60 79) * a (.virt 11887) := by
  have c50448 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50449 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50450 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_809_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row809 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_809_14
  simp only [← c50448, ← c50449, ← c50450] at e_809_14
  have hr := e_809_14
  linear_combination hr

theorem publicBatchWrapper86_f12442 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 809 63) = a (.wire 60 79) * a (.virt 11888) := by
  have c50451 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50452 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50453 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_809_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row809 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_809_15
  simp only [← c50451, ← c50452, ← c50453] at e_809_15
  have hr := e_809_15
  linear_combination hr

theorem publicBatchWrapper86_f12443 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 809 67) = a (.wire 60 79) * a (.virt 11889) := by
  have c50454 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50455 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50456 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_809_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row809 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_809_16
  simp only [← c50454, ← c50455, ← c50456] at e_809_16
  have hr := e_809_16
  linear_combination hr

theorem publicBatchWrapper86_f12444 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 809 71) = a (.wire 60 79) * a (.virt 11890) := by
  have c50457 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50458 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50459 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_809_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row809 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_809_17
  simp only [← c50457, ← c50458, ← c50459] at e_809_17
  have hr := e_809_17
  linear_combination hr

theorem publicBatchWrapper86_f12445 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 809 75) = a (.wire 60 79) * a (.virt 11891) := by
  have c50460 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50461 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50462 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_809_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row809 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_809_18
  simp only [← c50460, ← c50461, ← c50462] at e_809_18
  have hr := e_809_18
  linear_combination hr

theorem publicBatchWrapper86_f12446 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 809 79) = a (.wire 60 79) * a (.virt 11892) := by
  have c50463 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c50464 := (publicBatchWrapper86_copies1577 a h).1
  have c50465 := (publicBatchWrapper86_copies1577 a h).2.1
  have e_809_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row809 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_809_19
  simp only [← c50463, ← c50464, ← c50465] at e_809_19
  have hr := e_809_19
  linear_combination hr

theorem publicBatchWrapper86_f12447 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 810 3) = a (.wire 60 79) * a (.virt 11893) := by
  have c50466 := (publicBatchWrapper86_copies1577 a h).2.2.1
  have c50467 := (publicBatchWrapper86_copies1577 a h).2.2.2.1
  have c50468 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.1
  have e_810_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row810 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_810_0
  simp only [← c50466, ← c50467, ← c50468] at e_810_0
  have hr := e_810_0
  linear_combination hr

theorem publicBatchWrapper86_f12448 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 810 7) = a (.wire 60 79) * a (.virt 11894) := by
  have c50469 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.1
  have c50470 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.1
  have c50471 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.1
  have e_810_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row810 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_810_1
  simp only [← c50469, ← c50470, ← c50471] at e_810_1
  have hr := e_810_1
  linear_combination hr

theorem publicBatchWrapper86_f12449 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 810 11) = a (.wire 60 79) * a (.virt 11895) := by
  have c50472 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.1
  have c50473 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.2.1
  have c50474 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_810_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row810 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_810_2
  simp only [← c50472, ← c50473, ← c50474] at e_810_2
  have hr := e_810_2
  linear_combination hr

theorem publicBatchWrapper86_f12450 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 810 15) = a (.wire 60 79) * a (.virt 11896) := by
  have c50475 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c50476 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50477 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_810_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row810 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_810_3
  simp only [← c50475, ← c50476, ← c50477] at e_810_3
  have hr := e_810_3
  linear_combination hr

theorem publicBatchWrapper86_f12451 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 810 19) = a (.wire 60 79) * a (.virt 11897) := by
  have c50478 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50479 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50480 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_810_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row810 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_810_4
  simp only [← c50478, ← c50479, ← c50480] at e_810_4
  have hr := e_810_4
  linear_combination hr

theorem publicBatchWrapper86_f12452 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 810 23) = a (.wire 60 79) * a (.virt 11898) := by
  have c50481 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50482 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50483 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_810_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row810 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_810_5
  simp only [← c50481, ← c50482, ← c50483] at e_810_5
  have hr := e_810_5
  linear_combination hr

theorem publicBatchWrapper86_f12453 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 810 27) = a (.wire 60 79) * a (.virt 11899) := by
  have c50484 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50485 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50486 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_810_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row810 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_810_6
  simp only [← c50484, ← c50485, ← c50486] at e_810_6
  have hr := e_810_6
  linear_combination hr

theorem publicBatchWrapper86_f12454 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 810 31) = a (.wire 60 79) * a (.virt 11900) := by
  have c50487 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50488 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50489 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_810_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row810 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_810_7
  simp only [← c50487, ← c50488, ← c50489] at e_810_7
  have hr := e_810_7
  linear_combination hr

theorem publicBatchWrapper86_f12455 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 810 35) = a (.wire 60 79) * a (.virt 11901) := by
  have c50490 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50491 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50492 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_810_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row810 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_810_8
  simp only [← c50490, ← c50491, ← c50492] at e_810_8
  have hr := e_810_8
  linear_combination hr

theorem publicBatchWrapper86_f12456 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 810 39) = a (.wire 60 79) * a (.virt 11902) := by
  have c50493 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50494 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50495 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_810_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row810 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_810_9
  simp only [← c50493, ← c50494, ← c50495] at e_810_9
  have hr := e_810_9
  linear_combination hr

theorem publicBatchWrapper86_f12457 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 810 43) = a (.wire 60 79) * a (.virt 11903) := by
  have c50496 := (publicBatchWrapper86_copies1578 a h).1
  have c50497 := (publicBatchWrapper86_copies1578 a h).2.1
  have c50498 := (publicBatchWrapper86_copies1578 a h).2.2.1
  have e_810_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row810 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_810_10
  simp only [← c50496, ← c50497, ← c50498] at e_810_10
  have hr := e_810_10
  linear_combination hr

theorem publicBatchWrapper86_f12458 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 810 47) = a (.wire 60 79) * a (.virt 11904) := by
  have c50499 := (publicBatchWrapper86_copies1578 a h).2.2.2.1
  have c50500 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.1
  have c50501 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.1
  have e_810_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row810 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_810_11
  simp only [← c50499, ← c50500, ← c50501] at e_810_11
  have hr := e_810_11
  linear_combination hr

theorem publicBatchWrapper86_f12459 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 810 51) = a (.wire 60 79) * a (.virt 11905) := by
  have c50502 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.1
  have c50503 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.1
  have c50504 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.1
  have e_810_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row810 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_810_12
  simp only [← c50502, ← c50503, ← c50504] at e_810_12
  have hr := e_810_12
  linear_combination hr

theorem publicBatchWrapper86_f12460 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 810 55) = a (.wire 60 79) * a (.virt 11906) := by
  have c50505 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.2.1
  have c50506 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.2.2.1
  have c50507 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_810_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row810 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_810_13
  simp only [← c50505, ← c50506, ← c50507] at e_810_13
  have hr := e_810_13
  linear_combination hr

theorem publicBatchWrapper86_f12461 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 810 59) = a (.wire 60 79) * a (.virt 11907) := by
  have c50508 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50509 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50510 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_810_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row810 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_810_14
  simp only [← c50508, ← c50509, ← c50510] at e_810_14
  have hr := e_810_14
  linear_combination hr

theorem publicBatchWrapper86_f12462 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 810 63) = a (.wire 60 79) * a (.virt 11908) := by
  have c50511 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50512 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50513 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_810_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row810 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_810_15
  simp only [← c50511, ← c50512, ← c50513] at e_810_15
  have hr := e_810_15
  linear_combination hr

theorem publicBatchWrapper86_f12463 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 810 67) = a (.wire 60 79) * a (.virt 11909) := by
  have c50514 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50515 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50516 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_810_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row810 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_810_16
  simp only [← c50514, ← c50515, ← c50516] at e_810_16
  have hr := e_810_16
  linear_combination hr

theorem publicBatchWrapper86_f12464 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 810 71) = a (.wire 60 79) * a (.virt 11910) := by
  have c50517 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50518 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50519 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_810_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row810 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_810_17
  simp only [← c50517, ← c50518, ← c50519] at e_810_17
  have hr := e_810_17
  linear_combination hr

theorem publicBatchWrapper86_f12465 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 810 75) = a (.wire 60 79) * a (.virt 11911) := by
  have c50520 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50521 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50522 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_810_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row810 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_810_18
  simp only [← c50520, ← c50521, ← c50522] at e_810_18
  have hr := e_810_18
  linear_combination hr

theorem publicBatchWrapper86_f12466 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 810 79) = a (.wire 60 79) * a (.virt 11912) := by
  have c50523 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50524 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50525 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_810_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row810 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_810_19
  simp only [← c50523, ← c50524, ← c50525] at e_810_19
  have hr := e_810_19
  linear_combination hr

theorem publicBatchWrapper86_f12467 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 811 3) = a (.wire 60 79) * a (.virt 11913) := by
  have c50526 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50527 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c50528 := (publicBatchWrapper86_copies1579 a h).1
  have e_811_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row811 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_811_0
  simp only [← c50526, ← c50527, ← c50528] at e_811_0
  have hr := e_811_0
  linear_combination hr

theorem publicBatchWrapper86_f12468 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 811 7) = a (.wire 60 79) * a (.virt 11914) := by
  have c50529 := (publicBatchWrapper86_copies1579 a h).2.1
  have c50530 := (publicBatchWrapper86_copies1579 a h).2.2.1
  have c50531 := (publicBatchWrapper86_copies1579 a h).2.2.2.1
  have e_811_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row811 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_811_1
  simp only [← c50529, ← c50530, ← c50531] at e_811_1
  have hr := e_811_1
  linear_combination hr

theorem publicBatchWrapper86_f12469 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 811 11) = a (.wire 60 79) * a (.virt 11915) := by
  have c50532 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.1
  have c50533 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.1
  have c50534 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.1
  have e_811_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row811 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_811_2
  simp only [← c50532, ← c50533, ← c50534] at e_811_2
  have hr := e_811_2
  linear_combination hr

theorem publicBatchWrapper86_f12470 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 811 15) = a (.wire 60 79) * a (.virt 11916) := by
  have c50535 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.1
  have c50536 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.1
  have c50537 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.2.1
  have e_811_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row811 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_811_3
  simp only [← c50535, ← c50536, ← c50537] at e_811_3
  have hr := e_811_3
  linear_combination hr

theorem publicBatchWrapper86_f12471 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 811 19) = a (.wire 60 79) * a (.virt 11917) := by
  have c50538 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.2.2.1
  have c50539 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c50540 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_811_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row811 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_811_4
  simp only [← c50538, ← c50539, ← c50540] at e_811_4
  have hr := e_811_4
  linear_combination hr

theorem publicBatchWrapper86_f12472 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 811 23) = a (.wire 60 79) * a (.virt 11918) := by
  have c50541 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50542 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50543 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_811_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row811 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_811_5
  simp only [← c50541, ← c50542, ← c50543] at e_811_5
  have hr := e_811_5
  linear_combination hr

theorem publicBatchWrapper86_f12473 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 811 27) = a (.wire 60 79) * a (.virt 11919) := by
  have c50544 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50545 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50546 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_811_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row811 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_811_6
  simp only [← c50544, ← c50545, ← c50546] at e_811_6
  have hr := e_811_6
  linear_combination hr

theorem publicBatchWrapper86_f12474 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 811 31) = a (.wire 60 79) * a (.virt 11920) := by
  have c50547 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50548 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50549 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_811_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row811 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_811_7
  simp only [← c50547, ← c50548, ← c50549] at e_811_7
  have hr := e_811_7
  linear_combination hr

theorem publicBatchWrapper86_f12475 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 811 35) = a (.wire 60 79) * a (.virt 11921) := by
  have c50550 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50551 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50552 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_811_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row811 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_811_8
  simp only [← c50550, ← c50551, ← c50552] at e_811_8
  have hr := e_811_8
  linear_combination hr

theorem publicBatchWrapper86_f12476 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 811 39) = a (.wire 60 79) * a (.virt 11922) := by
  have c50553 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50554 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50555 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_811_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row811 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_811_9
  simp only [← c50553, ← c50554, ← c50555] at e_811_9
  have hr := e_811_9
  linear_combination hr

theorem publicBatchWrapper86_f12477 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 811 43) = a (.wire 60 79) * a (.virt 11923) := by
  have c50556 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50557 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50558 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_811_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row811 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_811_10
  simp only [← c50556, ← c50557, ← c50558] at e_811_10
  have hr := e_811_10
  linear_combination hr

theorem publicBatchWrapper86_f12478 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 811 47) = a (.wire 60 79) * a (.virt 11924) := by
  have c50559 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c50560 := (publicBatchWrapper86_copies1580 a h).1
  have c50561 := (publicBatchWrapper86_copies1580 a h).2.1
  have e_811_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row811 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_811_11
  simp only [← c50559, ← c50560, ← c50561] at e_811_11
  have hr := e_811_11
  linear_combination hr

theorem publicBatchWrapper86_f12479 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 811 51) = a (.wire 60 79) * a (.virt 11925) := by
  have c50562 := (publicBatchWrapper86_copies1580 a h).2.2.1
  have c50563 := (publicBatchWrapper86_copies1580 a h).2.2.2.1
  have c50564 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.1
  have e_811_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row811 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_811_12
  simp only [← c50562, ← c50563, ← c50564] at e_811_12
  have hr := e_811_12
  linear_combination hr

theorem publicBatchWrapper86_f12480 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 811 55) = a (.wire 60 79) * a (.virt 11926) := by
  have c50565 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.1
  have c50566 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.1
  have c50567 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.1
  have e_811_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row811 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_811_13
  simp only [← c50565, ← c50566, ← c50567] at e_811_13
  have hr := e_811_13
  linear_combination hr

theorem publicBatchWrapper86_f12481 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 811 59) = a (.wire 60 79) * a (.virt 11927) := by
  have c50568 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.1
  have c50569 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.2.1
  have c50570 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_811_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row811 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_811_14
  simp only [← c50568, ← c50569, ← c50570] at e_811_14
  have hr := e_811_14
  linear_combination hr

theorem publicBatchWrapper86_f12482 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 811 63) = a (.wire 60 79) * a (.virt 11928) := by
  have c50571 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c50572 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50573 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_811_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row811 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_811_15
  simp only [← c50571, ← c50572, ← c50573] at e_811_15
  have hr := e_811_15
  linear_combination hr

theorem publicBatchWrapper86_f12483 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 811 67) = a (.wire 60 79) * a (.virt 11929) := by
  have c50574 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50575 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50576 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_811_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row811 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_811_16
  simp only [← c50574, ← c50575, ← c50576] at e_811_16
  have hr := e_811_16
  linear_combination hr

theorem publicBatchWrapper86_f12484 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 811 71) = a (.wire 60 79) * a (.virt 11930) := by
  have c50577 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50578 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50579 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_811_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row811 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_811_17
  simp only [← c50577, ← c50578, ← c50579] at e_811_17
  have hr := e_811_17
  linear_combination hr

theorem publicBatchWrapper86_f12485 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 811 75) = a (.wire 60 79) * a (.virt 11931) := by
  have c50580 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50581 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50582 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_811_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row811 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_811_18
  simp only [← c50580, ← c50581, ← c50582] at e_811_18
  have hr := e_811_18
  linear_combination hr

theorem publicBatchWrapper86_f12486 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 811 79) = a (.wire 60 79) * a (.virt 11932) := by
  have c50583 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50584 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50585 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_811_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row811 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_811_19
  simp only [← c50583, ← c50584, ← c50585] at e_811_19
  have hr := e_811_19
  linear_combination hr

theorem publicBatchWrapper86_f12487 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 812 3) = a (.wire 60 79) * a (.virt 11933) := by
  have c50586 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50587 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50588 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_812_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row812 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_812_0
  simp only [← c50586, ← c50587, ← c50588] at e_812_0
  have hr := e_812_0
  linear_combination hr

theorem publicBatchWrapper86_f12488 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 812 7) = a (.wire 60 79) * a (.virt 11934) := by
  have c50589 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50590 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50591 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_812_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row812 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_812_1
  simp only [← c50589, ← c50590, ← c50591] at e_812_1
  have hr := e_812_1
  linear_combination hr

theorem publicBatchWrapper86_f12489 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 812 11) = a (.wire 60 79) * a (.virt 11935) := by
  have c50592 := (publicBatchWrapper86_copies1581 a h).1
  have c50593 := (publicBatchWrapper86_copies1581 a h).2.1
  have c50594 := (publicBatchWrapper86_copies1581 a h).2.2.1
  have e_812_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row812 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_812_2
  simp only [← c50592, ← c50593, ← c50594] at e_812_2
  have hr := e_812_2
  linear_combination hr

theorem publicBatchWrapper86_f12490 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 812 15) = a (.wire 60 79) * a (.virt 11936) := by
  have c50595 := (publicBatchWrapper86_copies1581 a h).2.2.2.1
  have c50596 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.1
  have c50597 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.1
  have e_812_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row812 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_812_3
  simp only [← c50595, ← c50596, ← c50597] at e_812_3
  have hr := e_812_3
  linear_combination hr

theorem publicBatchWrapper86_f12491 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 812 19) = a (.wire 60 79) * a (.virt 11937) := by
  have c50598 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.1
  have c50599 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.1
  have c50600 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.1
  have e_812_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row812 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_812_4
  simp only [← c50598, ← c50599, ← c50600] at e_812_4
  have hr := e_812_4
  linear_combination hr

theorem publicBatchWrapper86_f12492 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 812 23) = a (.wire 60 79) * a (.virt 11938) := by
  have c50601 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.2.1
  have c50602 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.2.2.1
  have c50603 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_812_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row812 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_812_5
  simp only [← c50601, ← c50602, ← c50603] at e_812_5
  have hr := e_812_5
  linear_combination hr

theorem publicBatchWrapper86_f12493 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 812 27) = a (.wire 60 79) * a (.virt 11939) := by
  have c50604 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50605 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50606 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_812_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row812 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_812_6
  simp only [← c50604, ← c50605, ← c50606] at e_812_6
  have hr := e_812_6
  linear_combination hr

theorem publicBatchWrapper86_f12494 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 812 31) = a (.wire 60 79) * a (.virt 11940) := by
  have c50607 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50608 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50609 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_812_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row812 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_812_7
  simp only [← c50607, ← c50608, ← c50609] at e_812_7
  have hr := e_812_7
  linear_combination hr

theorem publicBatchWrapper86_f12495 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 812 35) = a (.wire 60 79) * a (.virt 11941) := by
  have c50610 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50611 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50612 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_812_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row812 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_812_8
  simp only [← c50610, ← c50611, ← c50612] at e_812_8
  have hr := e_812_8
  linear_combination hr

theorem publicBatchWrapper86_f12496 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 812 39) = a (.wire 60 79) * a (.virt 11942) := by
  have c50613 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50614 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50615 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_812_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row812 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_812_9
  simp only [← c50613, ← c50614, ← c50615] at e_812_9
  have hr := e_812_9
  linear_combination hr

theorem publicBatchWrapper86_f12497 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 812 43) = a (.wire 60 79) * a (.virt 11943) := by
  have c50616 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50617 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50618 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_812_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row812 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_812_10
  simp only [← c50616, ← c50617, ← c50618] at e_812_10
  have hr := e_812_10
  linear_combination hr

theorem publicBatchWrapper86_f12498 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 812 47) = a (.wire 60 79) * a (.virt 11944) := by
  have c50619 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50620 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50621 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_812_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row812 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_812_11
  simp only [← c50619, ← c50620, ← c50621] at e_812_11
  have hr := e_812_11
  linear_combination hr

theorem publicBatchWrapper86_f12499 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 812 51) = a (.wire 60 79) * a (.virt 11945) := by
  have c50622 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50623 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c50624 := (publicBatchWrapper86_copies1582 a h).1
  have e_812_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row812 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_812_12
  simp only [← c50622, ← c50623, ← c50624] at e_812_12
  have hr := e_812_12
  linear_combination hr

theorem publicBatchWrapper86_f12500 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 812 55) = a (.wire 60 79) * a (.virt 11946) := by
  have c50625 := (publicBatchWrapper86_copies1582 a h).2.1
  have c50626 := (publicBatchWrapper86_copies1582 a h).2.2.1
  have c50627 := (publicBatchWrapper86_copies1582 a h).2.2.2.1
  have e_812_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row812 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_812_13
  simp only [← c50625, ← c50626, ← c50627] at e_812_13
  have hr := e_812_13
  linear_combination hr

theorem publicBatchWrapper86_f12501 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 812 59) = a (.wire 60 79) * a (.virt 11947) := by
  have c50628 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.1
  have c50629 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.1
  have c50630 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.1
  have e_812_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row812 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_812_14
  simp only [← c50628, ← c50629, ← c50630] at e_812_14
  have hr := e_812_14
  linear_combination hr

theorem publicBatchWrapper86_f12502 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 812 63) = a (.wire 60 79) * a (.virt 11948) := by
  have c50631 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.1
  have c50632 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.1
  have c50633 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.2.1
  have e_812_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row812 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_812_15
  simp only [← c50631, ← c50632, ← c50633] at e_812_15
  have hr := e_812_15
  linear_combination hr

theorem publicBatchWrapper86_f12503 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 812 67) = a (.wire 60 79) * a (.virt 11949) := by
  have c50634 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.2.2.1
  have c50635 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c50636 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_812_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row812 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_812_16
  simp only [← c50634, ← c50635, ← c50636] at e_812_16
  have hr := e_812_16
  linear_combination hr

theorem publicBatchWrapper86_f12504 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 812 71) = a (.wire 60 79) * a (.virt 11950) := by
  have c50637 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50638 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50639 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_812_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row812 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_812_17
  simp only [← c50637, ← c50638, ← c50639] at e_812_17
  have hr := e_812_17
  linear_combination hr

theorem publicBatchWrapper86_f12505 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 812 75) = a (.wire 60 79) * a (.virt 11951) := by
  have c50640 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50641 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50642 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_812_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row812 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_812_18
  simp only [← c50640, ← c50641, ← c50642] at e_812_18
  have hr := e_812_18
  linear_combination hr

theorem publicBatchWrapper86_f12506 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 812 79) = a (.wire 60 79) * a (.virt 11952) := by
  have c50643 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50644 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50645 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_812_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row812 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_812_19
  simp only [← c50643, ← c50644, ← c50645] at e_812_19
  have hr := e_812_19
  linear_combination hr

theorem publicBatchWrapper86_f12507 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 813 3) = a (.wire 60 79) * a (.virt 11953) := by
  have c50646 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50647 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50648 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_813_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row813 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_813_0
  simp only [← c50646, ← c50647, ← c50648] at e_813_0
  have hr := e_813_0
  linear_combination hr

theorem publicBatchWrapper86_f12508 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 813 7) = a (.wire 60 79) * a (.virt 11954) := by
  have c50649 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50650 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50651 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_813_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row813 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_813_1
  simp only [← c50649, ← c50650, ← c50651] at e_813_1
  have hr := e_813_1
  linear_combination hr

theorem publicBatchWrapper86_f12509 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 813 11) = a (.wire 60 79) * a (.virt 11955) := by
  have c50652 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50653 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50654 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_813_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row813 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_813_2
  simp only [← c50652, ← c50653, ← c50654] at e_813_2
  have hr := e_813_2
  linear_combination hr

theorem publicBatchWrapper86_f12510 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 813 15) = a (.wire 60 79) * a (.virt 11956) := by
  have c50655 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c50656 := (publicBatchWrapper86_copies1583 a h).1
  have c50657 := (publicBatchWrapper86_copies1583 a h).2.1
  have e_813_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row813 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_813_3
  simp only [← c50655, ← c50656, ← c50657] at e_813_3
  have hr := e_813_3
  linear_combination hr

theorem publicBatchWrapper86_f12511 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 813 19) = a (.wire 60 79) * a (.virt 11957) := by
  have c50658 := (publicBatchWrapper86_copies1583 a h).2.2.1
  have c50659 := (publicBatchWrapper86_copies1583 a h).2.2.2.1
  have c50660 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.1
  have e_813_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row813 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_813_4
  simp only [← c50658, ← c50659, ← c50660] at e_813_4
  have hr := e_813_4
  linear_combination hr

theorem publicBatchWrapper86_f12512 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 813 23) = a (.wire 60 79) * a (.virt 11958) := by
  have c50661 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.1
  have c50662 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.1
  have c50663 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.1
  have e_813_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row813 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_813_5
  simp only [← c50661, ← c50662, ← c50663] at e_813_5
  have hr := e_813_5
  linear_combination hr

theorem publicBatchWrapper86_f12513 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 813 27) = a (.wire 60 79) * a (.virt 11959) := by
  have c50664 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.1
  have c50665 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.2.1
  have c50666 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_813_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row813 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_813_6
  simp only [← c50664, ← c50665, ← c50666] at e_813_6
  have hr := e_813_6
  linear_combination hr

theorem publicBatchWrapper86_f12514 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 813 31) = a (.wire 60 79) * a (.virt 11960) := by
  have c50667 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c50668 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50669 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_813_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row813 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_813_7
  simp only [← c50667, ← c50668, ← c50669] at e_813_7
  have hr := e_813_7
  linear_combination hr

theorem publicBatchWrapper86_f12515 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 813 35) = a (.wire 60 79) * a (.virt 11961) := by
  have c50670 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50671 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50672 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_813_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row813 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_813_8
  simp only [← c50670, ← c50671, ← c50672] at e_813_8
  have hr := e_813_8
  linear_combination hr

theorem publicBatchWrapper86_f12516 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 813 39) = a (.wire 60 79) * a (.virt 11962) := by
  have c50673 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50674 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50675 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_813_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row813 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_813_9
  simp only [← c50673, ← c50674, ← c50675] at e_813_9
  have hr := e_813_9
  linear_combination hr

theorem publicBatchWrapper86_f12517 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 813 43) = a (.wire 60 79) * a (.virt 11963) := by
  have c50676 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50677 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50678 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_813_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row813 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_813_10
  simp only [← c50676, ← c50677, ← c50678] at e_813_10
  have hr := e_813_10
  linear_combination hr

theorem publicBatchWrapper86_f12518 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 813 47) = a (.wire 60 79) * a (.virt 11964) := by
  have c50679 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50680 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50681 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_813_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row813 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_813_11
  simp only [← c50679, ← c50680, ← c50681] at e_813_11
  have hr := e_813_11
  linear_combination hr

theorem publicBatchWrapper86_f12519 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 813 51) = a (.wire 60 79) * a (.virt 11965) := by
  have c50682 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50683 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50684 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_813_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row813 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_813_12
  simp only [← c50682, ← c50683, ← c50684] at e_813_12
  have hr := e_813_12
  linear_combination hr

theorem publicBatchWrapper86_f12520 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 813 55) = a (.wire 60 79) * a (.virt 11966) := by
  have c50685 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50686 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50687 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_813_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row813 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_813_13
  simp only [← c50685, ← c50686, ← c50687] at e_813_13
  have hr := e_813_13
  linear_combination hr

theorem publicBatchWrapper86_f12521 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 813 59) = a (.wire 60 79) * a (.virt 11967) := by
  have c50688 := (publicBatchWrapper86_copies1584 a h).1
  have c50689 := (publicBatchWrapper86_copies1584 a h).2.1
  have c50690 := (publicBatchWrapper86_copies1584 a h).2.2.1
  have e_813_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row813 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_813_14
  simp only [← c50688, ← c50689, ← c50690] at e_813_14
  have hr := e_813_14
  linear_combination hr

theorem publicBatchWrapper86_f12522 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 813 63) = a (.wire 60 79) * a (.virt 11968) := by
  have c50691 := (publicBatchWrapper86_copies1584 a h).2.2.2.1
  have c50692 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.1
  have c50693 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.1
  have e_813_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row813 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_813_15
  simp only [← c50691, ← c50692, ← c50693] at e_813_15
  have hr := e_813_15
  linear_combination hr

theorem publicBatchWrapper86_f12523 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 813 67) = a (.wire 60 79) * a (.virt 11969) := by
  have c50694 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.1
  have c50695 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.1
  have c50696 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.1
  have e_813_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row813 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_813_16
  simp only [← c50694, ← c50695, ← c50696] at e_813_16
  have hr := e_813_16
  linear_combination hr

theorem publicBatchWrapper86_f12524 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 813 71) = a (.wire 62 35) * a (.virt 12010) := by
  have c50697 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.2.1
  have c50698 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.2.2.1
  have c50699 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_813_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row813 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_813_17
  simp only [← c50697, ← c50698, ← c50699] at e_813_17
  have hr := e_813_17
  linear_combination hr

theorem publicBatchWrapper86_f12525 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 813 75) = a (.wire 62 35) * a (.virt 12011) := by
  have c50700 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50701 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50702 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_813_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row813 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_813_18
  simp only [← c50700, ← c50701, ← c50702] at e_813_18
  have hr := e_813_18
  linear_combination hr

theorem publicBatchWrapper86_f12526 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 813 79) = a (.wire 62 35) * a (.virt 12012) := by
  have c50703 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50704 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50705 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_813_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row813 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_813_19
  simp only [← c50703, ← c50704, ← c50705] at e_813_19
  have hr := e_813_19
  linear_combination hr

theorem publicBatchWrapper86_f12527 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 814 3) = a (.wire 62 35) * a (.virt 12013) := by
  have c50706 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50707 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50708 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_814_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row814 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_814_0
  simp only [← c50706, ← c50707, ← c50708] at e_814_0
  have hr := e_814_0
  linear_combination hr

theorem publicBatchWrapper86_f12528 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 814 7) = a (.wire 62 35) * a (.virt 12014) := by
  have c50709 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50710 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50711 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_814_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row814 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_814_1
  simp only [← c50709, ← c50710, ← c50711] at e_814_1
  have hr := e_814_1
  linear_combination hr

theorem publicBatchWrapper86_f12529 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 814 11) = a (.wire 62 35) * a (.virt 12015) := by
  have c50712 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50713 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50714 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_814_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row814 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_814_2
  simp only [← c50712, ← c50713, ← c50714] at e_814_2
  have hr := e_814_2
  linear_combination hr

theorem publicBatchWrapper86_f12530 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 814 15) = a (.wire 62 35) * a (.virt 12016) := by
  have c50715 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50716 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50717 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_814_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row814 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_814_3
  simp only [← c50715, ← c50716, ← c50717] at e_814_3
  have hr := e_814_3
  linear_combination hr

theorem publicBatchWrapper86_f12531 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 814 19) = a (.wire 62 35) * a (.virt 12017) := by
  have c50718 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50719 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c50720 := (publicBatchWrapper86_copies1585 a h).1
  have e_814_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row814 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_814_4
  simp only [← c50718, ← c50719, ← c50720] at e_814_4
  have hr := e_814_4
  linear_combination hr

theorem publicBatchWrapper86_f12532 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 814 23) = a (.wire 62 35) * a (.virt 12018) := by
  have c50721 := (publicBatchWrapper86_copies1585 a h).2.1
  have c50722 := (publicBatchWrapper86_copies1585 a h).2.2.1
  have c50723 := (publicBatchWrapper86_copies1585 a h).2.2.2.1
  have e_814_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row814 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_814_5
  simp only [← c50721, ← c50722, ← c50723] at e_814_5
  have hr := e_814_5
  linear_combination hr

theorem publicBatchWrapper86_f12533 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 814 27) = a (.wire 62 35) * a (.virt 12019) := by
  have c50724 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.1
  have c50725 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.1
  have c50726 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.1
  have e_814_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row814 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_814_6
  simp only [← c50724, ← c50725, ← c50726] at e_814_6
  have hr := e_814_6
  linear_combination hr

theorem publicBatchWrapper86_f12534 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 814 31) = a (.wire 62 35) * a (.virt 12020) := by
  have c50727 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.1
  have c50728 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.1
  have c50729 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.2.1
  have e_814_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row814 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_814_7
  simp only [← c50727, ← c50728, ← c50729] at e_814_7
  have hr := e_814_7
  linear_combination hr

theorem publicBatchWrapper86_f12535 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 814 35) = a (.wire 62 35) * a (.virt 12021) := by
  have c50730 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.2.2.1
  have c50731 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c50732 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_814_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row814 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_814_8
  simp only [← c50730, ← c50731, ← c50732] at e_814_8
  have hr := e_814_8
  linear_combination hr

theorem publicBatchWrapper86_f12536 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 814 39) = a (.wire 62 35) * a (.virt 12022) := by
  have c50733 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50734 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50735 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_814_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row814 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_814_9
  simp only [← c50733, ← c50734, ← c50735] at e_814_9
  have hr := e_814_9
  linear_combination hr

theorem publicBatchWrapper86_f12537 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 814 43) = a (.wire 62 35) * a (.virt 12023) := by
  have c50736 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50737 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50738 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_814_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row814 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_814_10
  simp only [← c50736, ← c50737, ← c50738] at e_814_10
  have hr := e_814_10
  linear_combination hr

theorem publicBatchWrapper86_f12538 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 814 47) = a (.wire 62 35) * a (.virt 12024) := by
  have c50739 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50740 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50741 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_814_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row814 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_814_11
  simp only [← c50739, ← c50740, ← c50741] at e_814_11
  have hr := e_814_11
  linear_combination hr

theorem publicBatchWrapper86_f12539 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 814 51) = a (.wire 62 35) * a (.virt 12025) := by
  have c50742 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50743 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50744 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_814_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row814 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_814_12
  simp only [← c50742, ← c50743, ← c50744] at e_814_12
  have hr := e_814_12
  linear_combination hr

theorem publicBatchWrapper86_f12540 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 814 55) = a (.wire 62 35) * a (.virt 12026) := by
  have c50745 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50746 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50747 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_814_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row814 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_814_13
  simp only [← c50745, ← c50746, ← c50747] at e_814_13
  have hr := e_814_13
  linear_combination hr

theorem publicBatchWrapper86_f12541 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 814 59) = a (.wire 62 35) * a (.virt 12027) := by
  have c50748 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50749 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50750 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_814_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row814 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_814_14
  simp only [← c50748, ← c50749, ← c50750] at e_814_14
  have hr := e_814_14
  linear_combination hr

theorem publicBatchWrapper86_f12542 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 814 63) = a (.wire 62 35) * a (.virt 12028) := by
  have c50751 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c50752 := (publicBatchWrapper86_copies1586 a h).1
  have c50753 := (publicBatchWrapper86_copies1586 a h).2.1
  have e_814_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row814 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_814_15
  simp only [← c50751, ← c50752, ← c50753] at e_814_15
  have hr := e_814_15
  linear_combination hr

theorem publicBatchWrapper86_f12543 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 814 67) = a (.wire 62 35) * a (.virt 12029) := by
  have c50754 := (publicBatchWrapper86_copies1586 a h).2.2.1
  have c50755 := (publicBatchWrapper86_copies1586 a h).2.2.2.1
  have c50756 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.1
  have e_814_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row814 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_814_16
  simp only [← c50754, ← c50755, ← c50756] at e_814_16
  have hr := e_814_16
  linear_combination hr

theorem publicBatchWrapper86_f12544 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 814 71) = a (.wire 62 35) * a (.virt 12030) := by
  have c50757 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.1
  have c50758 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.1
  have c50759 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.1
  have e_814_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row814 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_814_17
  simp only [← c50757, ← c50758, ← c50759] at e_814_17
  have hr := e_814_17
  linear_combination hr

theorem publicBatchWrapper86_f12545 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 814 75) = a (.wire 62 35) * a (.virt 12031) := by
  have c50760 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.1
  have c50761 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.2.1
  have c50762 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_814_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row814 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_814_18
  simp only [← c50760, ← c50761, ← c50762] at e_814_18
  have hr := e_814_18
  linear_combination hr

theorem publicBatchWrapper86_f12546 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 814 79) = a (.wire 62 35) * a (.virt 12032) := by
  have c50763 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c50764 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50765 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_814_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row814 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_814_19
  simp only [← c50763, ← c50764, ← c50765] at e_814_19
  have hr := e_814_19
  linear_combination hr

theorem publicBatchWrapper86_f12547 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 815 3) = a (.wire 62 35) * a (.virt 12033) := by
  have c50766 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50767 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50768 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_815_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row815 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_815_0
  simp only [← c50766, ← c50767, ← c50768] at e_815_0
  have hr := e_815_0
  linear_combination hr

theorem publicBatchWrapper86_f12548 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 815 7) = a (.wire 62 35) * a (.virt 12034) := by
  have c50769 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50770 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50771 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_815_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row815 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_815_1
  simp only [← c50769, ← c50770, ← c50771] at e_815_1
  have hr := e_815_1
  linear_combination hr

theorem publicBatchWrapper86_f12549 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 815 11) = a (.wire 62 35) * a (.virt 12035) := by
  have c50772 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50773 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50774 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_815_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row815 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_815_2
  simp only [← c50772, ← c50773, ← c50774] at e_815_2
  have hr := e_815_2
  linear_combination hr

theorem publicBatchWrapper86_f12550 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 815 15) = a (.wire 62 35) * a (.virt 12036) := by
  have c50775 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50776 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50777 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_815_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row815 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_815_3
  simp only [← c50775, ← c50776, ← c50777] at e_815_3
  have hr := e_815_3
  linear_combination hr

theorem publicBatchWrapper86_f12551 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 815 19) = a (.wire 62 35) * a (.virt 12037) := by
  have c50778 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50779 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50780 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_815_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row815 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_815_4
  simp only [← c50778, ← c50779, ← c50780] at e_815_4
  have hr := e_815_4
  linear_combination hr

theorem publicBatchWrapper86_f12552 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 815 23) = a (.wire 62 35) * a (.virt 12038) := by
  have c50781 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50782 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50783 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_815_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row815 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_815_5
  simp only [← c50781, ← c50782, ← c50783] at e_815_5
  have hr := e_815_5
  linear_combination hr

theorem publicBatchWrapper86_f12553 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 815 27) = a (.wire 62 35) * a (.virt 12039) := by
  have c50784 := (publicBatchWrapper86_copies1587 a h).1
  have c50785 := (publicBatchWrapper86_copies1587 a h).2.1
  have c50786 := (publicBatchWrapper86_copies1587 a h).2.2.1
  have e_815_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row815 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_815_6
  simp only [← c50784, ← c50785, ← c50786] at e_815_6
  have hr := e_815_6
  linear_combination hr

theorem publicBatchWrapper86_f12554 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 815 31) = a (.wire 62 35) * a (.virt 12040) := by
  have c50787 := (publicBatchWrapper86_copies1587 a h).2.2.2.1
  have c50788 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.1
  have c50789 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.1
  have e_815_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row815 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_815_7
  simp only [← c50787, ← c50788, ← c50789] at e_815_7
  have hr := e_815_7
  linear_combination hr

theorem publicBatchWrapper86_f12555 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 815 35) = a (.wire 62 35) * a (.virt 12041) := by
  have c50790 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.1
  have c50791 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.1
  have c50792 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.1
  have e_815_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row815 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_815_8
  simp only [← c50790, ← c50791, ← c50792] at e_815_8
  have hr := e_815_8
  linear_combination hr

theorem publicBatchWrapper86_f12556 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 815 39) = a (.wire 62 35) * a (.virt 12042) := by
  have c50793 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.2.1
  have c50794 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.2.2.1
  have c50795 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_815_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row815 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_815_9
  simp only [← c50793, ← c50794, ← c50795] at e_815_9
  have hr := e_815_9
  linear_combination hr

theorem publicBatchWrapper86_f12557 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 815 43) = a (.wire 62 35) * a (.virt 12043) := by
  have c50796 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50797 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50798 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_815_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row815 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_815_10
  simp only [← c50796, ← c50797, ← c50798] at e_815_10
  have hr := e_815_10
  linear_combination hr

theorem publicBatchWrapper86_f12558 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 815 47) = a (.wire 62 35) * a (.virt 12044) := by
  have c50799 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50800 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50801 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_815_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row815 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_815_11
  simp only [← c50799, ← c50800, ← c50801] at e_815_11
  have hr := e_815_11
  linear_combination hr

theorem publicBatchWrapper86_f12559 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 815 51) = a (.wire 62 35) * a (.virt 12045) := by
  have c50802 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50803 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50804 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_815_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row815 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_815_12
  simp only [← c50802, ← c50803, ← c50804] at e_815_12
  have hr := e_815_12
  linear_combination hr

theorem publicBatchWrapper86_f12560 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 815 55) = a (.wire 62 35) * a (.virt 12046) := by
  have c50805 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50806 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50807 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_815_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row815 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_815_13
  simp only [← c50805, ← c50806, ← c50807] at e_815_13
  have hr := e_815_13
  linear_combination hr

theorem publicBatchWrapper86_f12561 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 815 59) = a (.wire 62 35) * a (.virt 12047) := by
  have c50808 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50809 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50810 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_815_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row815 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_815_14
  simp only [← c50808, ← c50809, ← c50810] at e_815_14
  have hr := e_815_14
  linear_combination hr

theorem publicBatchWrapper86_f12562 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 815 63) = a (.wire 62 35) * a (.virt 12048) := by
  have c50811 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50812 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50813 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_815_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row815 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_815_15
  simp only [← c50811, ← c50812, ← c50813] at e_815_15
  have hr := e_815_15
  linear_combination hr

theorem publicBatchWrapper86_f12563 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 815 67) = a (.wire 62 35) * a (.virt 12049) := by
  have c50814 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50815 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c50816 := (publicBatchWrapper86_copies1588 a h).1
  have e_815_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row815 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_815_16
  simp only [← c50814, ← c50815, ← c50816] at e_815_16
  have hr := e_815_16
  linear_combination hr

theorem publicBatchWrapper86_f12564 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 815 71) = a (.wire 62 35) * a (.virt 12050) := by
  have c50817 := (publicBatchWrapper86_copies1588 a h).2.1
  have c50818 := (publicBatchWrapper86_copies1588 a h).2.2.1
  have c50819 := (publicBatchWrapper86_copies1588 a h).2.2.2.1
  have e_815_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row815 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_815_17
  simp only [← c50817, ← c50818, ← c50819] at e_815_17
  have hr := e_815_17
  linear_combination hr

theorem publicBatchWrapper86_f12565 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 815 75) = a (.wire 62 35) * a (.virt 12051) := by
  have c50820 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.1
  have c50821 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.1
  have c50822 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.1
  have e_815_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row815 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_815_18
  simp only [← c50820, ← c50821, ← c50822] at e_815_18
  have hr := e_815_18
  linear_combination hr

theorem publicBatchWrapper86_f12566 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 815 79) = a (.wire 62 35) * a (.virt 12052) := by
  have c50823 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.1
  have c50824 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.1
  have c50825 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.2.1
  have e_815_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row815 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_815_19
  simp only [← c50823, ← c50824, ← c50825] at e_815_19
  have hr := e_815_19
  linear_combination hr

theorem publicBatchWrapper86_f12567 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 816 3) = a (.wire 62 35) * a (.virt 12053) := by
  have c50826 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.2.2.1
  have c50827 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c50828 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_816_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row816 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_816_0
  simp only [← c50826, ← c50827, ← c50828] at e_816_0
  have hr := e_816_0
  linear_combination hr

theorem publicBatchWrapper86_f12568 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 816 7) = a (.wire 62 35) * a (.virt 12054) := by
  have c50829 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50830 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50831 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_816_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row816 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_816_1
  simp only [← c50829, ← c50830, ← c50831] at e_816_1
  have hr := e_816_1
  linear_combination hr

theorem publicBatchWrapper86_f12569 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 816 11) = a (.wire 62 35) * a (.virt 12055) := by
  have c50832 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50833 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50834 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_816_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row816 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_816_2
  simp only [← c50832, ← c50833, ← c50834] at e_816_2
  have hr := e_816_2
  linear_combination hr

theorem publicBatchWrapper86_f12570 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 816 15) = a (.wire 62 35) * a (.virt 12056) := by
  have c50835 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50836 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50837 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_816_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row816 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_816_3
  simp only [← c50835, ← c50836, ← c50837] at e_816_3
  have hr := e_816_3
  linear_combination hr

theorem publicBatchWrapper86_f12571 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 816 19) = a (.wire 62 35) * a (.virt 12057) := by
  have c50838 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50839 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50840 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_816_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row816 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_816_4
  simp only [← c50838, ← c50839, ← c50840] at e_816_4
  have hr := e_816_4
  linear_combination hr

theorem publicBatchWrapper86_f12572 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 816 23) = a (.wire 62 35) * a (.virt 12058) := by
  have c50841 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50842 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50843 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_816_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row816 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_816_5
  simp only [← c50841, ← c50842, ← c50843] at e_816_5
  have hr := e_816_5
  linear_combination hr

theorem publicBatchWrapper86_f12573 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 816 27) = a (.wire 62 35) * a (.virt 12059) := by
  have c50844 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50845 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50846 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_816_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row816 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_816_6
  simp only [← c50844, ← c50845, ← c50846] at e_816_6
  have hr := e_816_6
  linear_combination hr

theorem publicBatchWrapper86_f12574 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 816 31) = a (.wire 62 35) * a (.virt 12060) := by
  have c50847 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c50848 := (publicBatchWrapper86_copies1589 a h).1
  have c50849 := (publicBatchWrapper86_copies1589 a h).2.1
  have e_816_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row816 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_816_7
  simp only [← c50847, ← c50848, ← c50849] at e_816_7
  have hr := e_816_7
  linear_combination hr

theorem publicBatchWrapper86_f12575 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 816 35) = a (.wire 62 35) * a (.virt 12061) := by
  have c50850 := (publicBatchWrapper86_copies1589 a h).2.2.1
  have c50851 := (publicBatchWrapper86_copies1589 a h).2.2.2.1
  have c50852 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.1
  have e_816_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row816 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_816_8
  simp only [← c50850, ← c50851, ← c50852] at e_816_8
  have hr := e_816_8
  linear_combination hr

theorem publicBatchWrapper86_f12576 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 816 39) = a (.wire 62 35) * a (.virt 12062) := by
  have c50853 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.1
  have c50854 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.1
  have c50855 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.1
  have e_816_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row816 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_816_9
  simp only [← c50853, ← c50854, ← c50855] at e_816_9
  have hr := e_816_9
  linear_combination hr

theorem publicBatchWrapper86_f12577 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 816 43) = a (.wire 62 35) * a (.virt 12063) := by
  have c50856 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.1
  have c50857 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.2.1
  have c50858 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_816_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row816 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_816_10
  simp only [← c50856, ← c50857, ← c50858] at e_816_10
  have hr := e_816_10
  linear_combination hr

theorem publicBatchWrapper86_f12578 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 816 47) = a (.wire 62 35) * a (.virt 12064) := by
  have c50859 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c50860 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50861 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_816_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row816 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_816_11
  simp only [← c50859, ← c50860, ← c50861] at e_816_11
  have hr := e_816_11
  linear_combination hr

theorem publicBatchWrapper86_f12579 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 816 51) = a (.wire 62 35) * a (.virt 12065) := by
  have c50862 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50863 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50864 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_816_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row816 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_816_12
  simp only [← c50862, ← c50863, ← c50864] at e_816_12
  have hr := e_816_12
  linear_combination hr

theorem publicBatchWrapper86_f12580 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 816 55) = a (.wire 62 35) * a (.virt 12066) := by
  have c50865 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50866 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50867 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_816_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row816 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_816_13
  simp only [← c50865, ← c50866, ← c50867] at e_816_13
  have hr := e_816_13
  linear_combination hr

theorem publicBatchWrapper86_f12581 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 816 59) = a (.wire 62 35) * a (.virt 12067) := by
  have c50868 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50869 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50870 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_816_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row816 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_816_14
  simp only [← c50868, ← c50869, ← c50870] at e_816_14
  have hr := e_816_14
  linear_combination hr

theorem publicBatchWrapper86_f12582 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 816 63) = a (.wire 62 35) * a (.virt 12068) := by
  have c50871 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50872 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50873 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_816_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row816 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_816_15
  simp only [← c50871, ← c50872, ← c50873] at e_816_15
  have hr := e_816_15
  linear_combination hr

theorem publicBatchWrapper86_f12583 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 816 67) = a (.wire 62 35) * a (.virt 12069) := by
  have c50874 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50875 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50876 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_816_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row816 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_816_16
  simp only [← c50874, ← c50875, ← c50876] at e_816_16
  have hr := e_816_16
  linear_combination hr

theorem publicBatchWrapper86_f12584 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 816 71) = a (.wire 62 35) * a (.virt 12070) := by
  have c50877 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50878 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50879 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_816_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row816 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_816_17
  simp only [← c50877, ← c50878, ← c50879] at e_816_17
  have hr := e_816_17
  linear_combination hr

theorem publicBatchWrapper86_f12585 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 816 75) = a (.wire 62 35) * a (.virt 12071) := by
  have c50880 := (publicBatchWrapper86_copies1590 a h).1
  have c50881 := (publicBatchWrapper86_copies1590 a h).2.1
  have c50882 := (publicBatchWrapper86_copies1590 a h).2.2.1
  have e_816_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row816 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_816_18
  simp only [← c50880, ← c50881, ← c50882] at e_816_18
  have hr := e_816_18
  linear_combination hr

theorem publicBatchWrapper86_f12586 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 816 79) = a (.wire 62 35) * a (.virt 12072) := by
  have c50883 := (publicBatchWrapper86_copies1590 a h).2.2.2.1
  have c50884 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.1
  have c50885 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.1
  have e_816_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row816 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_816_19
  simp only [← c50883, ← c50884, ← c50885] at e_816_19
  have hr := e_816_19
  linear_combination hr

theorem publicBatchWrapper86_f12587 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 817 3) = a (.wire 62 35) * a (.virt 12073) := by
  have c50886 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.1
  have c50887 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.1
  have c50888 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.1
  have e_817_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row817 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_817_0
  simp only [← c50886, ← c50887, ← c50888] at e_817_0
  have hr := e_817_0
  linear_combination hr

theorem publicBatchWrapper86_f12588 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 817 7) = a (.wire 62 35) * a (.virt 12074) := by
  have c50889 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.2.1
  have c50890 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.2.2.1
  have c50891 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_817_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row817 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_817_1
  simp only [← c50889, ← c50890, ← c50891] at e_817_1
  have hr := e_817_1
  linear_combination hr

theorem publicBatchWrapper86_f12589 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 817 11) = a (.wire 62 35) * a (.virt 12075) := by
  have c50892 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50893 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50894 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_817_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row817 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_817_2
  simp only [← c50892, ← c50893, ← c50894] at e_817_2
  have hr := e_817_2
  linear_combination hr

theorem publicBatchWrapper86_f12590 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 817 15) = a (.wire 62 35) * a (.virt 12076) := by
  have c50895 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50896 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50897 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_817_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row817 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_817_3
  simp only [← c50895, ← c50896, ← c50897] at e_817_3
  have hr := e_817_3
  linear_combination hr

theorem publicBatchWrapper86_f12591 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 817 19) = a (.wire 62 35) * a (.virt 12077) := by
  have c50898 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50899 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50900 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_817_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row817 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_817_4
  simp only [← c50898, ← c50899, ← c50900] at e_817_4
  have hr := e_817_4
  linear_combination hr

theorem publicBatchWrapper86_f12592 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 817 23) = a (.wire 62 35) * a (.virt 12078) := by
  have c50901 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50902 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50903 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_817_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row817 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_817_5
  simp only [← c50901, ← c50902, ← c50903] at e_817_5
  have hr := e_817_5
  linear_combination hr

theorem publicBatchWrapper86_f12593 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 817 27) = a (.wire 62 35) * a (.virt 12079) := by
  have c50904 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50905 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50906 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_817_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row817 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_817_6
  simp only [← c50904, ← c50905, ← c50906] at e_817_6
  have hr := e_817_6
  linear_combination hr

theorem publicBatchWrapper86_f12594 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 817 31) = a (.wire 62 35) * a (.virt 12080) := by
  have c50907 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50908 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50909 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_817_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row817 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_817_7
  simp only [← c50907, ← c50908, ← c50909] at e_817_7
  have hr := e_817_7
  linear_combination hr

theorem publicBatchWrapper86_f12595 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 817 35) = a (.wire 62 35) * a (.virt 12081) := by
  have c50910 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50911 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c50912 := (publicBatchWrapper86_copies1591 a h).1
  have e_817_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row817 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_817_8
  simp only [← c50910, ← c50911, ← c50912] at e_817_8
  have hr := e_817_8
  linear_combination hr

theorem publicBatchWrapper86_f12596 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 817 39) = a (.wire 62 35) * a (.virt 12082) := by
  have c50913 := (publicBatchWrapper86_copies1591 a h).2.1
  have c50914 := (publicBatchWrapper86_copies1591 a h).2.2.1
  have c50915 := (publicBatchWrapper86_copies1591 a h).2.2.2.1
  have e_817_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row817 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_817_9
  simp only [← c50913, ← c50914, ← c50915] at e_817_9
  have hr := e_817_9
  linear_combination hr

theorem publicBatchWrapper86_f12597 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 817 43) = a (.wire 62 35) * a (.virt 12083) := by
  have c50916 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.1
  have c50917 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.1
  have c50918 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.1
  have e_817_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row817 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_817_10
  simp only [← c50916, ← c50917, ← c50918] at e_817_10
  have hr := e_817_10
  linear_combination hr

theorem publicBatchWrapper86_f12598 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 817 47) = a (.wire 62 35) * a (.virt 12084) := by
  have c50919 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.1
  have c50920 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.1
  have c50921 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.2.1
  have e_817_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row817 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_817_11
  simp only [← c50919, ← c50920, ← c50921] at e_817_11
  have hr := e_817_11
  linear_combination hr

theorem publicBatchWrapper86_f12599 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 817 51) = a (.wire 62 35) * a (.virt 12085) := by
  have c50922 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.2.2.1
  have c50923 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c50924 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_817_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row817 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_817_12
  simp only [← c50922, ← c50923, ← c50924] at e_817_12
  have hr := e_817_12
  linear_combination hr

theorem publicBatchWrapper86_f12600 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 817 55) = a (.wire 62 35) * a (.virt 12086) := by
  have c50925 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50926 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50927 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_817_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row817 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_817_13
  simp only [← c50925, ← c50926, ← c50927] at e_817_13
  have hr := e_817_13
  linear_combination hr

theorem publicBatchWrapper86_f12601 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 817 59) = a (.wire 62 35) * a (.virt 12087) := by
  have c50928 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50929 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50930 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_817_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row817 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_817_14
  simp only [← c50928, ← c50929, ← c50930] at e_817_14
  have hr := e_817_14
  linear_combination hr

theorem publicBatchWrapper86_f12602 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 817 63) = a (.wire 62 35) * a (.virt 12088) := by
  have c50931 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50932 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50933 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_817_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row817 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_817_15
  simp only [← c50931, ← c50932, ← c50933] at e_817_15
  have hr := e_817_15
  linear_combination hr

theorem publicBatchWrapper86_f12603 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 817 67) = a (.wire 62 35) * a (.virt 12089) := by
  have c50934 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50935 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50936 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_817_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row817 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_817_16
  simp only [← c50934, ← c50935, ← c50936] at e_817_16
  have hr := e_817_16
  linear_combination hr

theorem publicBatchWrapper86_f12604 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 817 71) = a (.wire 62 35) * a (.virt 12090) := by
  have c50937 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50938 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50939 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_817_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row817 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_817_17
  simp only [← c50937, ← c50938, ← c50939] at e_817_17
  have hr := e_817_17
  linear_combination hr

theorem publicBatchWrapper86_f12605 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 817 75) = a (.wire 62 35) * a (.virt 12091) := by
  have c50940 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50941 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50942 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_817_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row817 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_817_18
  simp only [← c50940, ← c50941, ← c50942] at e_817_18
  have hr := e_817_18
  linear_combination hr

theorem publicBatchWrapper86_f12606 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 817 79) = a (.wire 62 35) * a (.virt 12092) := by
  have c50943 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c50944 := (publicBatchWrapper86_copies1592 a h).1
  have c50945 := (publicBatchWrapper86_copies1592 a h).2.1
  have e_817_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row817 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_817_19
  simp only [← c50943, ← c50944, ← c50945] at e_817_19
  have hr := e_817_19
  linear_combination hr

theorem publicBatchWrapper86_f12607 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 818 3) = a (.wire 62 35) * a (.virt 12093) := by
  have c50946 := (publicBatchWrapper86_copies1592 a h).2.2.1
  have c50947 := (publicBatchWrapper86_copies1592 a h).2.2.2.1
  have c50948 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.1
  have e_818_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row818 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_818_0
  simp only [← c50946, ← c50947, ← c50948] at e_818_0
  have hr := e_818_0
  linear_combination hr

theorem publicBatchWrapper86_f12608 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 818 7) = a (.wire 62 35) * a (.virt 12094) := by
  have c50949 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.1
  have c50950 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.1
  have c50951 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.1
  have e_818_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row818 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_818_1
  simp only [← c50949, ← c50950, ← c50951] at e_818_1
  have hr := e_818_1
  linear_combination hr

theorem publicBatchWrapper86_f12609 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 818 11) = a (.wire 62 35) * a (.virt 12095) := by
  have c50952 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.1
  have c50953 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.2.1
  have c50954 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_818_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row818 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_818_2
  simp only [← c50952, ← c50953, ← c50954] at e_818_2
  have hr := e_818_2
  linear_combination hr

theorem publicBatchWrapper86_f12610 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 818 15) = a (.wire 62 35) * a (.virt 12096) := by
  have c50955 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c50956 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50957 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_818_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row818 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_818_3
  simp only [← c50955, ← c50956, ← c50957] at e_818_3
  have hr := e_818_3
  linear_combination hr

theorem publicBatchWrapper86_f12611 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 818 19) = a (.wire 62 35) * a (.virt 12097) := by
  have c50958 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50959 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50960 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_818_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row818 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_818_4
  simp only [← c50958, ← c50959, ← c50960] at e_818_4
  have hr := e_818_4
  linear_combination hr

theorem publicBatchWrapper86_f12612 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 818 23) = a (.wire 62 35) * a (.virt 12098) := by
  have c50961 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50962 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50963 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_818_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row818 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_818_5
  simp only [← c50961, ← c50962, ← c50963] at e_818_5
  have hr := e_818_5
  linear_combination hr

theorem publicBatchWrapper86_f12613 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 818 27) = a (.wire 62 35) * a (.virt 12099) := by
  have c50964 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50965 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50966 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_818_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row818 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_818_6
  simp only [← c50964, ← c50965, ← c50966] at e_818_6
  have hr := e_818_6
  linear_combination hr

theorem publicBatchWrapper86_f12614 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 818 31) = a (.wire 62 35) * a (.virt 12100) := by
  have c50967 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50968 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50969 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_818_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row818 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_818_7
  simp only [← c50967, ← c50968, ← c50969] at e_818_7
  have hr := e_818_7
  linear_combination hr

theorem publicBatchWrapper86_f12615 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 818 35) = a (.wire 62 35) * a (.virt 12101) := by
  have c50970 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50971 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50972 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_818_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row818 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_818_8
  simp only [← c50970, ← c50971, ← c50972] at e_818_8
  have hr := e_818_8
  linear_combination hr

theorem publicBatchWrapper86_f12616 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 818 39) = a (.wire 62 35) * a (.virt 12102) := by
  have c50973 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50974 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50975 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_818_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row818 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_818_9
  simp only [← c50973, ← c50974, ← c50975] at e_818_9
  have hr := e_818_9
  linear_combination hr

theorem publicBatchWrapper86_f12617 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 818 43) = a (.wire 62 35) * a (.virt 12103) := by
  have c50976 := (publicBatchWrapper86_copies1593 a h).1
  have c50977 := (publicBatchWrapper86_copies1593 a h).2.1
  have c50978 := (publicBatchWrapper86_copies1593 a h).2.2.1
  have e_818_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row818 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_818_10
  simp only [← c50976, ← c50977, ← c50978] at e_818_10
  have hr := e_818_10
  linear_combination hr

theorem publicBatchWrapper86_f12618 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 818 47) = a (.wire 62 35) * a (.virt 12104) := by
  have c50979 := (publicBatchWrapper86_copies1593 a h).2.2.2.1
  have c50980 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.1
  have c50981 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.1
  have e_818_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row818 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_818_11
  simp only [← c50979, ← c50980, ← c50981] at e_818_11
  have hr := e_818_11
  linear_combination hr

theorem publicBatchWrapper86_f12619 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 818 51) = a (.wire 62 35) * a (.virt 12105) := by
  have c50982 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.1
  have c50983 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.1
  have c50984 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.1
  have e_818_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row818 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_818_12
  simp only [← c50982, ← c50983, ← c50984] at e_818_12
  have hr := e_818_12
  linear_combination hr

theorem publicBatchWrapper86_f12620 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 818 55) = a (.wire 62 35) * a (.virt 12106) := by
  have c50985 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.2.1
  have c50986 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.2.2.1
  have c50987 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_818_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row818 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_818_13
  simp only [← c50985, ← c50986, ← c50987] at e_818_13
  have hr := e_818_13
  linear_combination hr

theorem publicBatchWrapper86_f12621 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 818 59) = a (.wire 62 35) * a (.virt 12107) := by
  have c50988 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50989 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50990 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_818_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row818 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_818_14
  simp only [← c50988, ← c50989, ← c50990] at e_818_14
  have hr := e_818_14
  linear_combination hr

theorem publicBatchWrapper86_f12622 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 818 63) = a (.wire 62 35) * a (.virt 12108) := by
  have c50991 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50992 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50993 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_818_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row818 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_818_15
  simp only [← c50991, ← c50992, ← c50993] at e_818_15
  have hr := e_818_15
  linear_combination hr

theorem publicBatchWrapper86_f12623 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 818 67) = a (.wire 62 35) * a (.virt 12109) := by
  have c50994 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50995 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50996 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_818_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row818 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_818_16
  simp only [← c50994, ← c50995, ← c50996] at e_818_16
  have hr := e_818_16
  linear_combination hr

theorem publicBatchWrapper86_f12624 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 818 71) = a (.wire 62 35) * a (.virt 12110) := by
  have c50997 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50998 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50999 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_818_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row818 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_818_17
  simp only [← c50997, ← c50998, ← c50999] at e_818_17
  have hr := e_818_17
  linear_combination hr

theorem publicBatchWrapper86_f12625 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 818 75) = a (.wire 62 35) * a (.virt 12111) := by
  have c51000 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51001 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51002 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_818_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row818 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_818_18
  simp only [← c51000, ← c51001, ← c51002] at e_818_18
  have hr := e_818_18
  linear_combination hr

theorem publicBatchWrapper86_f12626 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 818 79) = a (.wire 62 35) * a (.virt 12112) := by
  have c51003 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51004 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51005 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_818_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row818 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_818_19
  simp only [← c51003, ← c51004, ← c51005] at e_818_19
  have hr := e_818_19
  linear_combination hr

theorem publicBatchWrapper86_f12627 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 819 3) = a (.wire 62 35) * a (.virt 12113) := by
  have c51006 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51007 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c51008 := (publicBatchWrapper86_copies1594 a h).1
  have e_819_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row819 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_819_0
  simp only [← c51006, ← c51007, ← c51008] at e_819_0
  have hr := e_819_0
  linear_combination hr

theorem publicBatchWrapper86_f12628 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 819 7) = a (.wire 62 35) * a (.virt 12114) := by
  have c51009 := (publicBatchWrapper86_copies1594 a h).2.1
  have c51010 := (publicBatchWrapper86_copies1594 a h).2.2.1
  have c51011 := (publicBatchWrapper86_copies1594 a h).2.2.2.1
  have e_819_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row819 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_819_1
  simp only [← c51009, ← c51010, ← c51011] at e_819_1
  have hr := e_819_1
  linear_combination hr

theorem publicBatchWrapper86_f12629 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 819 11) = a (.wire 62 35) * a (.virt 12115) := by
  have c51012 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.1
  have c51013 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.1
  have c51014 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.1
  have e_819_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row819 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_819_2
  simp only [← c51012, ← c51013, ← c51014] at e_819_2
  have hr := e_819_2
  linear_combination hr

theorem publicBatchWrapper86_f12630 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 819 15) = a (.wire 62 35) * a (.virt 12116) := by
  have c51015 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.1
  have c51016 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.1
  have c51017 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.2.1
  have e_819_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row819 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_819_3
  simp only [← c51015, ← c51016, ← c51017] at e_819_3
  have hr := e_819_3
  linear_combination hr

theorem publicBatchWrapper86_f12631 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 819 19) = a (.wire 62 35) * a (.virt 12117) := by
  have c51018 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.2.2.1
  have c51019 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c51020 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_819_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row819 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_819_4
  simp only [← c51018, ← c51019, ← c51020] at e_819_4
  have hr := e_819_4
  linear_combination hr

theorem publicBatchWrapper86_f12632 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 819 23) = a (.wire 62 35) * a (.virt 12118) := by
  have c51021 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51022 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51023 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_819_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row819 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_819_5
  simp only [← c51021, ← c51022, ← c51023] at e_819_5
  have hr := e_819_5
  linear_combination hr

theorem publicBatchWrapper86_f12633 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 819 27) = a (.wire 62 35) * a (.virt 12119) := by
  have c51024 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51025 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51026 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_819_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row819 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_819_6
  simp only [← c51024, ← c51025, ← c51026] at e_819_6
  have hr := e_819_6
  linear_combination hr

theorem publicBatchWrapper86_f12634 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 819 31) = a (.wire 62 35) * a (.virt 12120) := by
  have c51027 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51028 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51029 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_819_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row819 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_819_7
  simp only [← c51027, ← c51028, ← c51029] at e_819_7
  have hr := e_819_7
  linear_combination hr

theorem publicBatchWrapper86_f12635 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 819 35) = a (.wire 62 35) * a (.virt 12121) := by
  have c51030 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51031 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51032 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_819_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row819 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_819_8
  simp only [← c51030, ← c51031, ← c51032] at e_819_8
  have hr := e_819_8
  linear_combination hr

theorem publicBatchWrapper86_f12636 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 819 39) = a (.wire 62 35) * a (.virt 12122) := by
  have c51033 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51034 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51035 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_819_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row819 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_819_9
  simp only [← c51033, ← c51034, ← c51035] at e_819_9
  have hr := e_819_9
  linear_combination hr

theorem publicBatchWrapper86_f12637 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 819 43) = a (.wire 62 35) * a (.virt 12123) := by
  have c51036 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51037 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51038 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_819_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row819 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_819_10
  simp only [← c51036, ← c51037, ← c51038] at e_819_10
  have hr := e_819_10
  linear_combination hr

theorem publicBatchWrapper86_f12638 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 819 47) = a (.wire 62 35) * a (.virt 12124) := by
  have c51039 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c51040 := (publicBatchWrapper86_copies1595 a h).1
  have c51041 := (publicBatchWrapper86_copies1595 a h).2.1
  have e_819_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row819 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_819_11
  simp only [← c51039, ← c51040, ← c51041] at e_819_11
  have hr := e_819_11
  linear_combination hr

theorem publicBatchWrapper86_f12639 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 819 51) = a (.wire 62 35) * a (.virt 12125) := by
  have c51042 := (publicBatchWrapper86_copies1595 a h).2.2.1
  have c51043 := (publicBatchWrapper86_copies1595 a h).2.2.2.1
  have c51044 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.1
  have e_819_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row819 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_819_12
  simp only [← c51042, ← c51043, ← c51044] at e_819_12
  have hr := e_819_12
  linear_combination hr

theorem publicBatchWrapper86_f12640 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 819 55) = a (.wire 62 35) * a (.virt 12126) := by
  have c51045 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.1
  have c51046 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.1
  have c51047 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.1
  have e_819_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row819 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_819_13
  simp only [← c51045, ← c51046, ← c51047] at e_819_13
  have hr := e_819_13
  linear_combination hr

theorem publicBatchWrapper86_f12641 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 819 59) = a (.wire 62 35) * a (.virt 12127) := by
  have c51048 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.1
  have c51049 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.2.1
  have c51050 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_819_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row819 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_819_14
  simp only [← c51048, ← c51049, ← c51050] at e_819_14
  have hr := e_819_14
  linear_combination hr

theorem publicBatchWrapper86_f12642 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 819 63) = a (.wire 62 35) * a (.virt 12128) := by
  have c51051 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c51052 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51053 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_819_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row819 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_819_15
  simp only [← c51051, ← c51052, ← c51053] at e_819_15
  have hr := e_819_15
  linear_combination hr

theorem publicBatchWrapper86_f12643 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 819 67) = a (.wire 62 35) * a (.virt 12129) := by
  have c51054 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51055 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51056 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_819_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row819 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_819_16
  simp only [← c51054, ← c51055, ← c51056] at e_819_16
  have hr := e_819_16
  linear_combination hr

theorem publicBatchWrapper86_f12644 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 819 71) = a (.wire 62 35) * a (.virt 12130) := by
  have c51057 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51058 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51059 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_819_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row819 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_819_17
  simp only [← c51057, ← c51058, ← c51059] at e_819_17
  have hr := e_819_17
  linear_combination hr

theorem publicBatchWrapper86_f12645 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 819 75) = a (.wire 62 35) * a (.virt 12131) := by
  have c51060 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51061 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51062 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_819_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row819 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_819_18
  simp only [← c51060, ← c51061, ← c51062] at e_819_18
  have hr := e_819_18
  linear_combination hr

theorem publicBatchWrapper86_f12646 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 819 79) = a (.wire 62 35) * a (.virt 12132) := by
  have c51063 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51064 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51065 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_819_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row819 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_819_19
  simp only [← c51063, ← c51064, ← c51065] at e_819_19
  have hr := e_819_19
  linear_combination hr

theorem publicBatchWrapper86_f12647 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 820 3) = a (.wire 62 35) * a (.virt 12133) := by
  have c51066 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51067 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51068 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_820_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row820 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_820_0
  simp only [← c51066, ← c51067, ← c51068] at e_820_0
  have hr := e_820_0
  linear_combination hr

theorem publicBatchWrapper86_f12648 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 820 7) = a (.wire 62 35) * a (.virt 12134) := by
  have c51069 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51070 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51071 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_820_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row820 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_820_1
  simp only [← c51069, ← c51070, ← c51071] at e_820_1
  have hr := e_820_1
  linear_combination hr

theorem publicBatchWrapper86_f12649 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 820 11) = a (.wire 62 35) * a (.virt 12135) := by
  have c51072 := (publicBatchWrapper86_copies1596 a h).1
  have c51073 := (publicBatchWrapper86_copies1596 a h).2.1
  have c51074 := (publicBatchWrapper86_copies1596 a h).2.2.1
  have e_820_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row820 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_820_2
  simp only [← c51072, ← c51073, ← c51074] at e_820_2
  have hr := e_820_2
  linear_combination hr

theorem publicBatchWrapper86_f12650 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 820 15) = a (.wire 62 35) * a (.virt 12136) := by
  have c51075 := (publicBatchWrapper86_copies1596 a h).2.2.2.1
  have c51076 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.1
  have c51077 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.1
  have e_820_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row820 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_820_3
  simp only [← c51075, ← c51076, ← c51077] at e_820_3
  have hr := e_820_3
  linear_combination hr

theorem publicBatchWrapper86_f12651 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 820 19) = a (.wire 62 35) * a (.virt 12137) := by
  have c51078 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.1
  have c51079 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.1
  have c51080 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.1
  have e_820_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row820 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_820_4
  simp only [← c51078, ← c51079, ← c51080] at e_820_4
  have hr := e_820_4
  linear_combination hr

theorem publicBatchWrapper86_f12652 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 820 23) = a (.wire 62 35) * a (.virt 12138) := by
  have c51081 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.2.1
  have c51082 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.2.2.1
  have c51083 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_820_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row820 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_820_5
  simp only [← c51081, ← c51082, ← c51083] at e_820_5
  have hr := e_820_5
  linear_combination hr

theorem publicBatchWrapper86_f12653 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 820 27) = a (.wire 62 35) * a (.virt 12139) := by
  have c51084 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51085 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51086 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_820_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row820 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_820_6
  simp only [← c51084, ← c51085, ← c51086] at e_820_6
  have hr := e_820_6
  linear_combination hr

theorem publicBatchWrapper86_f12654 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 820 31) = a (.wire 62 35) * a (.virt 12140) := by
  have c51087 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51088 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51089 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_820_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row820 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_820_7
  simp only [← c51087, ← c51088, ← c51089] at e_820_7
  have hr := e_820_7
  linear_combination hr

theorem publicBatchWrapper86_f12655 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 820 35) = a (.wire 62 35) * a (.virt 12141) := by
  have c51090 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51091 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51092 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_820_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row820 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_820_8
  simp only [← c51090, ← c51091, ← c51092] at e_820_8
  have hr := e_820_8
  linear_combination hr

theorem publicBatchWrapper86_f12656 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 820 39) = a (.wire 62 35) * a (.virt 12142) := by
  have c51093 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51094 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51095 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_820_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row820 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_820_9
  simp only [← c51093, ← c51094, ← c51095] at e_820_9
  have hr := e_820_9
  linear_combination hr

theorem publicBatchWrapper86_f12657 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 820 43) = a (.wire 62 35) * a (.virt 12143) := by
  have c51096 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51097 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51098 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_820_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row820 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_820_10
  simp only [← c51096, ← c51097, ← c51098] at e_820_10
  have hr := e_820_10
  linear_combination hr

theorem publicBatchWrapper86_f12658 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 820 47) = a (.wire 62 35) * a (.virt 12144) := by
  have c51099 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51100 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51101 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_820_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row820 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_820_11
  simp only [← c51099, ← c51100, ← c51101] at e_820_11
  have hr := e_820_11
  linear_combination hr

theorem publicBatchWrapper86_f12659 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 820 51) = a (.wire 62 35) * a (.virt 12145) := by
  have c51102 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51103 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c51104 := (publicBatchWrapper86_copies1597 a h).1
  have e_820_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row820 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_820_12
  simp only [← c51102, ← c51103, ← c51104] at e_820_12
  have hr := e_820_12
  linear_combination hr

theorem publicBatchWrapper86_f12660 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 820 55) = a (.wire 62 35) * a (.virt 12146) := by
  have c51105 := (publicBatchWrapper86_copies1597 a h).2.1
  have c51106 := (publicBatchWrapper86_copies1597 a h).2.2.1
  have c51107 := (publicBatchWrapper86_copies1597 a h).2.2.2.1
  have e_820_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row820 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_820_13
  simp only [← c51105, ← c51106, ← c51107] at e_820_13
  have hr := e_820_13
  linear_combination hr

theorem publicBatchWrapper86_f12661 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 820 59) = a (.wire 62 35) * a (.virt 12147) := by
  have c51108 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.1
  have c51109 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.1
  have c51110 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.1
  have e_820_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row820 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_820_14
  simp only [← c51108, ← c51109, ← c51110] at e_820_14
  have hr := e_820_14
  linear_combination hr

theorem publicBatchWrapper86_f12662 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 820 63) = a (.wire 62 35) * a (.virt 12148) := by
  have c51111 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.1
  have c51112 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.1
  have c51113 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.2.1
  have e_820_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row820 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_820_15
  simp only [← c51111, ← c51112, ← c51113] at e_820_15
  have hr := e_820_15
  linear_combination hr

theorem publicBatchWrapper86_f12663 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 820 67) = a (.wire 62 35) * a (.virt 12149) := by
  have c51114 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.2.2.1
  have c51115 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c51116 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_820_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row820 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_820_16
  simp only [← c51114, ← c51115, ← c51116] at e_820_16
  have hr := e_820_16
  linear_combination hr

theorem publicBatchWrapper86_f12664 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 820 71) = a (.wire 62 35) * a (.virt 12150) := by
  have c51117 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51118 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51119 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_820_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row820 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_820_17
  simp only [← c51117, ← c51118, ← c51119] at e_820_17
  have hr := e_820_17
  linear_combination hr

theorem publicBatchWrapper86_f12665 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 820 75) = a (.wire 62 35) * a (.virt 12151) := by
  have c51120 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51121 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51122 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_820_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row820 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_820_18
  simp only [← c51120, ← c51121, ← c51122] at e_820_18
  have hr := e_820_18
  linear_combination hr

theorem publicBatchWrapper86_f12666 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 820 79) = a (.wire 62 35) * a (.virt 12152) := by
  have c51123 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51124 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51125 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_820_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row820 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_820_19
  simp only [← c51123, ← c51124, ← c51125] at e_820_19
  have hr := e_820_19
  linear_combination hr

theorem publicBatchWrapper86_f12667 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 821 3) = a (.wire 62 35) * a (.virt 12153) := by
  have c51126 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51127 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51128 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_821_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row821 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_821_0
  simp only [← c51126, ← c51127, ← c51128] at e_821_0
  have hr := e_821_0
  linear_combination hr

theorem publicBatchWrapper86_f12668 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 821 7) = a (.wire 62 35) * a (.virt 12154) := by
  have c51129 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51130 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51131 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_821_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row821 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_821_1
  simp only [← c51129, ← c51130, ← c51131] at e_821_1
  have hr := e_821_1
  linear_combination hr

theorem publicBatchWrapper86_f12669 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 821 11) = a (.wire 62 35) * a (.virt 12155) := by
  have c51132 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51133 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51134 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_821_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row821 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_821_2
  simp only [← c51132, ← c51133, ← c51134] at e_821_2
  have hr := e_821_2
  linear_combination hr

theorem publicBatchWrapper86_f12670 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 821 15) = a (.wire 62 35) * a (.virt 12156) := by
  have c51135 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c51136 := (publicBatchWrapper86_copies1598 a h).1
  have c51137 := (publicBatchWrapper86_copies1598 a h).2.1
  have e_821_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row821 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_821_3
  simp only [← c51135, ← c51136, ← c51137] at e_821_3
  have hr := e_821_3
  linear_combination hr

theorem publicBatchWrapper86_f12671 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 821 19) = a (.wire 62 35) * a (.virt 12157) := by
  have c51138 := (publicBatchWrapper86_copies1598 a h).2.2.1
  have c51139 := (publicBatchWrapper86_copies1598 a h).2.2.2.1
  have c51140 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.1
  have e_821_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row821 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_821_4
  simp only [← c51138, ← c51139, ← c51140] at e_821_4
  have hr := e_821_4
  linear_combination hr

theorem publicBatchWrapper86_f12672 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 821 23) = a (.wire 62 35) * a (.virt 12158) := by
  have c51141 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.1
  have c51142 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.1
  have c51143 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.1
  have e_821_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row821 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_821_5
  simp only [← c51141, ← c51142, ← c51143] at e_821_5
  have hr := e_821_5
  linear_combination hr

theorem publicBatchWrapper86_f12673 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 821 27) = a (.wire 62 35) * a (.virt 12159) := by
  have c51144 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.1
  have c51145 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.2.1
  have c51146 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_821_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row821 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_821_6
  simp only [← c51144, ← c51145, ← c51146] at e_821_6
  have hr := e_821_6
  linear_combination hr

theorem publicBatchWrapper86_f12674 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 821 31) = a (.wire 62 35) * a (.virt 12160) := by
  have c51147 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c51148 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51149 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_821_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row821 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_821_7
  simp only [← c51147, ← c51148, ← c51149] at e_821_7
  have hr := e_821_7
  linear_combination hr

theorem publicBatchWrapper86_f12675 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 821 35) = a (.wire 62 35) * a (.virt 12161) := by
  have c51150 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51151 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51152 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_821_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row821 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_821_8
  simp only [← c51150, ← c51151, ← c51152] at e_821_8
  have hr := e_821_8
  linear_combination hr

theorem publicBatchWrapper86_f12676 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 821 39) = a (.wire 62 35) * a (.virt 12162) := by
  have c51153 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51154 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51155 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_821_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row821 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_821_9
  simp only [← c51153, ← c51154, ← c51155] at e_821_9
  have hr := e_821_9
  linear_combination hr

theorem publicBatchWrapper86_f12677 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 821 43) = a (.wire 62 35) * a (.virt 12163) := by
  have c51156 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51157 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51158 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_821_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row821 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_821_10
  simp only [← c51156, ← c51157, ← c51158] at e_821_10
  have hr := e_821_10
  linear_combination hr

theorem publicBatchWrapper86_f12678 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 821 47) = a (.wire 62 35) * a (.virt 12164) := by
  have c51159 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51160 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51161 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_821_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row821 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_821_11
  simp only [← c51159, ← c51160, ← c51161] at e_821_11
  have hr := e_821_11
  linear_combination hr

theorem publicBatchWrapper86_f12679 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 821 51) = a (.wire 62 35) * a (.virt 12165) := by
  have c51162 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51163 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51164 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_821_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row821 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_821_12
  simp only [← c51162, ← c51163, ← c51164] at e_821_12
  have hr := e_821_12
  linear_combination hr

theorem publicBatchWrapper86_f12680 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 821 55) = a (.wire 62 35) * a (.virt 12166) := by
  have c51165 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51166 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51167 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_821_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row821 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_821_13
  simp only [← c51165, ← c51166, ← c51167] at e_821_13
  have hr := e_821_13
  linear_combination hr

theorem publicBatchWrapper86_f12681 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 821 59) = a (.wire 62 35) * a (.virt 12167) := by
  have c51168 := (publicBatchWrapper86_copies1599 a h).1
  have c51169 := (publicBatchWrapper86_copies1599 a h).2.1
  have c51170 := (publicBatchWrapper86_copies1599 a h).2.2.1
  have e_821_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row821 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_821_14
  simp only [← c51168, ← c51169, ← c51170] at e_821_14
  have hr := e_821_14
  linear_combination hr

theorem publicBatchWrapper86_f12682 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 821 63) = a (.wire 62 35) * a (.virt 12168) := by
  have c51171 := (publicBatchWrapper86_copies1599 a h).2.2.2.1
  have c51172 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.1
  have c51173 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.1
  have e_821_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row821 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_821_15
  simp only [← c51171, ← c51172, ← c51173] at e_821_15
  have hr := e_821_15
  linear_combination hr

theorem publicBatchWrapper86_f12683 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 821 67) = a (.wire 62 35) * a (.virt 12169) := by
  have c51174 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.1
  have c51175 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.1
  have c51176 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.1
  have e_821_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row821 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_821_16
  simp only [← c51174, ← c51175, ← c51176] at e_821_16
  have hr := e_821_16
  linear_combination hr

theorem publicBatchWrapper86_f12684 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 821 71) = a (.wire 62 71) * a (.virt 12210) := by
  have c51177 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.2.1
  have c51178 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.2.2.1
  have c51179 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_821_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row821 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_821_17
  simp only [← c51177, ← c51178, ← c51179] at e_821_17
  have hr := e_821_17
  linear_combination hr

theorem publicBatchWrapper86_f12685 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 821 75) = a (.wire 62 71) * a (.virt 12211) := by
  have c51180 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51181 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51182 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_821_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row821 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_821_18
  simp only [← c51180, ← c51181, ← c51182] at e_821_18
  have hr := e_821_18
  linear_combination hr

theorem publicBatchWrapper86_f12686 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 821 79) = a (.wire 62 71) * a (.virt 12212) := by
  have c51183 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51184 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51185 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_821_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row821 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_821_19
  simp only [← c51183, ← c51184, ← c51185] at e_821_19
  have hr := e_821_19
  linear_combination hr

theorem publicBatchWrapper86_f12687 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 822 3) = a (.wire 62 71) * a (.virt 12213) := by
  have c51186 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51187 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51188 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_822_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row822 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_822_0
  simp only [← c51186, ← c51187, ← c51188] at e_822_0
  have hr := e_822_0
  linear_combination hr

theorem publicBatchWrapper86_f12688 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 822 7) = a (.wire 62 71) * a (.virt 12214) := by
  have c51189 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51190 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51191 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_822_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row822 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_822_1
  simp only [← c51189, ← c51190, ← c51191] at e_822_1
  have hr := e_822_1
  linear_combination hr

theorem publicBatchWrapper86_f12689 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 822 11) = a (.wire 62 71) * a (.virt 12215) := by
  have c51192 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51193 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51194 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_822_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row822 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_822_2
  simp only [← c51192, ← c51193, ← c51194] at e_822_2
  have hr := e_822_2
  linear_combination hr

theorem publicBatchWrapper86_f12690 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 822 15) = a (.wire 62 71) * a (.virt 12216) := by
  have c51195 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51196 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51197 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_822_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row822 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_822_3
  simp only [← c51195, ← c51196, ← c51197] at e_822_3
  have hr := e_822_3
  linear_combination hr

theorem publicBatchWrapper86_f12691 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 822 19) = a (.wire 62 71) * a (.virt 12217) := by
  have c51198 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51199 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c51200 := (publicBatchWrapper86_copies1600 a h).1
  have e_822_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row822 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_822_4
  simp only [← c51198, ← c51199, ← c51200] at e_822_4
  have hr := e_822_4
  linear_combination hr

theorem publicBatchWrapper86_f12692 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 822 23) = a (.wire 62 71) * a (.virt 12218) := by
  have c51201 := (publicBatchWrapper86_copies1600 a h).2.1
  have c51202 := (publicBatchWrapper86_copies1600 a h).2.2.1
  have c51203 := (publicBatchWrapper86_copies1600 a h).2.2.2.1
  have e_822_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row822 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_822_5
  simp only [← c51201, ← c51202, ← c51203] at e_822_5
  have hr := e_822_5
  linear_combination hr

theorem publicBatchWrapper86_f12693 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 822 27) = a (.wire 62 71) * a (.virt 12219) := by
  have c51204 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.1
  have c51205 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.1
  have c51206 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.1
  have e_822_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row822 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_822_6
  simp only [← c51204, ← c51205, ← c51206] at e_822_6
  have hr := e_822_6
  linear_combination hr

theorem publicBatchWrapper86_f12694 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 822 31) = a (.wire 62 71) * a (.virt 12220) := by
  have c51207 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.1
  have c51208 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.1
  have c51209 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.2.1
  have e_822_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row822 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_822_7
  simp only [← c51207, ← c51208, ← c51209] at e_822_7
  have hr := e_822_7
  linear_combination hr

theorem publicBatchWrapper86_f12695 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 822 35) = a (.wire 62 71) * a (.virt 12221) := by
  have c51210 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.2.2.1
  have c51211 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c51212 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_822_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row822 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_822_8
  simp only [← c51210, ← c51211, ← c51212] at e_822_8
  have hr := e_822_8
  linear_combination hr

theorem publicBatchWrapper86_f12696 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 822 39) = a (.wire 62 71) * a (.virt 12222) := by
  have c51213 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51214 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51215 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_822_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row822 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_822_9
  simp only [← c51213, ← c51214, ← c51215] at e_822_9
  have hr := e_822_9
  linear_combination hr

theorem publicBatchWrapper86_f12697 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 822 43) = a (.wire 62 71) * a (.virt 12223) := by
  have c51216 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51217 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51218 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_822_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row822 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_822_10
  simp only [← c51216, ← c51217, ← c51218] at e_822_10
  have hr := e_822_10
  linear_combination hr

theorem publicBatchWrapper86_f12698 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 822 47) = a (.wire 62 71) * a (.virt 12224) := by
  have c51219 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51220 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51221 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_822_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row822 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_822_11
  simp only [← c51219, ← c51220, ← c51221] at e_822_11
  have hr := e_822_11
  linear_combination hr

theorem publicBatchWrapper86_f12699 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 822 51) = a (.wire 62 71) * a (.virt 12225) := by
  have c51222 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51223 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51224 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_822_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row822 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_822_12
  simp only [← c51222, ← c51223, ← c51224] at e_822_12
  have hr := e_822_12
  linear_combination hr

theorem publicBatchWrapper86_f12700 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 822 55) = a (.wire 62 71) * a (.virt 12226) := by
  have c51225 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51226 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51227 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_822_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row822 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_822_13
  simp only [← c51225, ← c51226, ← c51227] at e_822_13
  have hr := e_822_13
  linear_combination hr

theorem publicBatchWrapper86_f12701 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 822 59) = a (.wire 62 71) * a (.virt 12227) := by
  have c51228 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51229 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51230 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_822_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row822 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_822_14
  simp only [← c51228, ← c51229, ← c51230] at e_822_14
  have hr := e_822_14
  linear_combination hr

theorem publicBatchWrapper86_f12702 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 822 63) = a (.wire 62 71) * a (.virt 12228) := by
  have c51231 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c51232 := (publicBatchWrapper86_copies1601 a h).1
  have c51233 := (publicBatchWrapper86_copies1601 a h).2.1
  have e_822_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row822 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_822_15
  simp only [← c51231, ← c51232, ← c51233] at e_822_15
  have hr := e_822_15
  linear_combination hr

theorem publicBatchWrapper86_f12703 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 822 67) = a (.wire 62 71) * a (.virt 12229) := by
  have c51234 := (publicBatchWrapper86_copies1601 a h).2.2.1
  have c51235 := (publicBatchWrapper86_copies1601 a h).2.2.2.1
  have c51236 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.1
  have e_822_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row822 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_822_16
  simp only [← c51234, ← c51235, ← c51236] at e_822_16
  have hr := e_822_16
  linear_combination hr

theorem publicBatchWrapper86_f12704 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 822 71) = a (.wire 62 71) * a (.virt 12230) := by
  have c51237 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.1
  have c51238 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.1
  have c51239 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.1
  have e_822_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row822 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_822_17
  simp only [← c51237, ← c51238, ← c51239] at e_822_17
  have hr := e_822_17
  linear_combination hr

theorem publicBatchWrapper86_f12705 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 822 75) = a (.wire 62 71) * a (.virt 12231) := by
  have c51240 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.1
  have c51241 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.2.1
  have c51242 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_822_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row822 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_822_18
  simp only [← c51240, ← c51241, ← c51242] at e_822_18
  have hr := e_822_18
  linear_combination hr

theorem publicBatchWrapper86_f12706 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 822 79) = a (.wire 62 71) * a (.virt 12232) := by
  have c51243 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c51244 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51245 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_822_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row822 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_822_19
  simp only [← c51243, ← c51244, ← c51245] at e_822_19
  have hr := e_822_19
  linear_combination hr

theorem publicBatchWrapper86_f12707 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 823 3) = a (.wire 62 71) * a (.virt 12233) := by
  have c51246 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51247 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51248 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_823_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row823 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_823_0
  simp only [← c51246, ← c51247, ← c51248] at e_823_0
  have hr := e_823_0
  linear_combination hr

theorem publicBatchWrapper86_f12708 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 823 7) = a (.wire 62 71) * a (.virt 12234) := by
  have c51249 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51250 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51251 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_823_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row823 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_823_1
  simp only [← c51249, ← c51250, ← c51251] at e_823_1
  have hr := e_823_1
  linear_combination hr

theorem publicBatchWrapper86_f12709 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 823 11) = a (.wire 62 71) * a (.virt 12235) := by
  have c51252 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51253 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51254 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_823_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row823 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_823_2
  simp only [← c51252, ← c51253, ← c51254] at e_823_2
  have hr := e_823_2
  linear_combination hr

theorem publicBatchWrapper86_f12710 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 823 15) = a (.wire 62 71) * a (.virt 12236) := by
  have c51255 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51256 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51257 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_823_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row823 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_823_3
  simp only [← c51255, ← c51256, ← c51257] at e_823_3
  have hr := e_823_3
  linear_combination hr

theorem publicBatchWrapper86_f12711 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 823 19) = a (.wire 62 71) * a (.virt 12237) := by
  have c51258 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51259 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51260 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_823_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row823 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_823_4
  simp only [← c51258, ← c51259, ← c51260] at e_823_4
  have hr := e_823_4
  linear_combination hr

theorem publicBatchWrapper86_f12712 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 823 23) = a (.wire 62 71) * a (.virt 12238) := by
  have c51261 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51262 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51263 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_823_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row823 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_823_5
  simp only [← c51261, ← c51262, ← c51263] at e_823_5
  have hr := e_823_5
  linear_combination hr

theorem publicBatchWrapper86_f12713 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 823 27) = a (.wire 62 71) * a (.virt 12239) := by
  have c51264 := (publicBatchWrapper86_copies1602 a h).1
  have c51265 := (publicBatchWrapper86_copies1602 a h).2.1
  have c51266 := (publicBatchWrapper86_copies1602 a h).2.2.1
  have e_823_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row823 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_823_6
  simp only [← c51264, ← c51265, ← c51266] at e_823_6
  have hr := e_823_6
  linear_combination hr

theorem publicBatchWrapper86_f12714 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 823 31) = a (.wire 62 71) * a (.virt 12240) := by
  have c51267 := (publicBatchWrapper86_copies1602 a h).2.2.2.1
  have c51268 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.1
  have c51269 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.1
  have e_823_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row823 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_823_7
  simp only [← c51267, ← c51268, ← c51269] at e_823_7
  have hr := e_823_7
  linear_combination hr

theorem publicBatchWrapper86_f12715 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 823 35) = a (.wire 62 71) * a (.virt 12241) := by
  have c51270 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.1
  have c51271 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.1
  have c51272 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.1
  have e_823_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row823 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_823_8
  simp only [← c51270, ← c51271, ← c51272] at e_823_8
  have hr := e_823_8
  linear_combination hr

theorem publicBatchWrapper86_f12716 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 823 39) = a (.wire 62 71) * a (.virt 12242) := by
  have c51273 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.2.1
  have c51274 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.2.2.1
  have c51275 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_823_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row823 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_823_9
  simp only [← c51273, ← c51274, ← c51275] at e_823_9
  have hr := e_823_9
  linear_combination hr

theorem publicBatchWrapper86_f12717 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 823 43) = a (.wire 62 71) * a (.virt 12243) := by
  have c51276 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51277 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51278 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_823_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row823 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_823_10
  simp only [← c51276, ← c51277, ← c51278] at e_823_10
  have hr := e_823_10
  linear_combination hr

theorem publicBatchWrapper86_f12718 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 823 47) = a (.wire 62 71) * a (.virt 12244) := by
  have c51279 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51280 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51281 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_823_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row823 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_823_11
  simp only [← c51279, ← c51280, ← c51281] at e_823_11
  have hr := e_823_11
  linear_combination hr

theorem publicBatchWrapper86_f12719 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 823 51) = a (.wire 62 71) * a (.virt 12245) := by
  have c51282 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51283 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51284 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_823_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row823 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_823_12
  simp only [← c51282, ← c51283, ← c51284] at e_823_12
  have hr := e_823_12
  linear_combination hr

theorem publicBatchWrapper86_f12720 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 823 55) = a (.wire 62 71) * a (.virt 12246) := by
  have c51285 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51286 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51287 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_823_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row823 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_823_13
  simp only [← c51285, ← c51286, ← c51287] at e_823_13
  have hr := e_823_13
  linear_combination hr

theorem publicBatchWrapper86_f12721 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 823 59) = a (.wire 62 71) * a (.virt 12247) := by
  have c51288 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51289 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51290 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_823_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row823 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_823_14
  simp only [← c51288, ← c51289, ← c51290] at e_823_14
  have hr := e_823_14
  linear_combination hr

theorem publicBatchWrapper86_f12722 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 823 63) = a (.wire 62 71) * a (.virt 12248) := by
  have c51291 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51292 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51293 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_823_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row823 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_823_15
  simp only [← c51291, ← c51292, ← c51293] at e_823_15
  have hr := e_823_15
  linear_combination hr

theorem publicBatchWrapper86_f12723 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 823 67) = a (.wire 62 71) * a (.virt 12249) := by
  have c51294 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51295 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c51296 := (publicBatchWrapper86_copies1603 a h).1
  have e_823_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row823 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_823_16
  simp only [← c51294, ← c51295, ← c51296] at e_823_16
  have hr := e_823_16
  linear_combination hr

theorem publicBatchWrapper86_f12724 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 823 71) = a (.wire 62 71) * a (.virt 12250) := by
  have c51297 := (publicBatchWrapper86_copies1603 a h).2.1
  have c51298 := (publicBatchWrapper86_copies1603 a h).2.2.1
  have c51299 := (publicBatchWrapper86_copies1603 a h).2.2.2.1
  have e_823_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row823 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_823_17
  simp only [← c51297, ← c51298, ← c51299] at e_823_17
  have hr := e_823_17
  linear_combination hr

theorem publicBatchWrapper86_f12725 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 823 75) = a (.wire 62 71) * a (.virt 12251) := by
  have c51300 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.1
  have c51301 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.1
  have c51302 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.1
  have e_823_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row823 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_823_18
  simp only [← c51300, ← c51301, ← c51302] at e_823_18
  have hr := e_823_18
  linear_combination hr

theorem publicBatchWrapper86_f12726 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 823 79) = a (.wire 62 71) * a (.virt 12252) := by
  have c51303 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.1
  have c51304 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.1
  have c51305 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.2.1
  have e_823_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row823 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_823_19
  simp only [← c51303, ← c51304, ← c51305] at e_823_19
  have hr := e_823_19
  linear_combination hr

theorem publicBatchWrapper86_f12727 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 824 3) = a (.wire 62 71) * a (.virt 12253) := by
  have c51306 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.2.2.1
  have c51307 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c51308 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_824_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row824 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_824_0
  simp only [← c51306, ← c51307, ← c51308] at e_824_0
  have hr := e_824_0
  linear_combination hr

theorem publicBatchWrapper86_f12728 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 824 7) = a (.wire 62 71) * a (.virt 12254) := by
  have c51309 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51310 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51311 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_824_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row824 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_824_1
  simp only [← c51309, ← c51310, ← c51311] at e_824_1
  have hr := e_824_1
  linear_combination hr

theorem publicBatchWrapper86_f12729 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 824 11) = a (.wire 62 71) * a (.virt 12255) := by
  have c51312 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51313 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51314 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_824_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row824 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_824_2
  simp only [← c51312, ← c51313, ← c51314] at e_824_2
  have hr := e_824_2
  linear_combination hr

theorem publicBatchWrapper86_f12730 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 824 15) = a (.wire 62 71) * a (.virt 12256) := by
  have c51315 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51316 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51317 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_824_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row824 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_824_3
  simp only [← c51315, ← c51316, ← c51317] at e_824_3
  have hr := e_824_3
  linear_combination hr

theorem publicBatchWrapper86_f12731 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 824 19) = a (.wire 62 71) * a (.virt 12257) := by
  have c51318 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51319 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51320 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_824_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row824 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_824_4
  simp only [← c51318, ← c51319, ← c51320] at e_824_4
  have hr := e_824_4
  linear_combination hr

theorem publicBatchWrapper86_f12732 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 824 23) = a (.wire 62 71) * a (.virt 12258) := by
  have c51321 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51322 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51323 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_824_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row824 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_824_5
  simp only [← c51321, ← c51322, ← c51323] at e_824_5
  have hr := e_824_5
  linear_combination hr

theorem publicBatchWrapper86_f12733 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 824 27) = a (.wire 62 71) * a (.virt 12259) := by
  have c51324 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51325 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51326 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_824_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row824 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_824_6
  simp only [← c51324, ← c51325, ← c51326] at e_824_6
  have hr := e_824_6
  linear_combination hr

theorem publicBatchWrapper86_f12734 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 824 31) = a (.wire 62 71) * a (.virt 12260) := by
  have c51327 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c51328 := (publicBatchWrapper86_copies1604 a h).1
  have c51329 := (publicBatchWrapper86_copies1604 a h).2.1
  have e_824_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row824 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_824_7
  simp only [← c51327, ← c51328, ← c51329] at e_824_7
  have hr := e_824_7
  linear_combination hr

theorem publicBatchWrapper86_f12735 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 824 35) = a (.wire 62 71) * a (.virt 12261) := by
  have c51330 := (publicBatchWrapper86_copies1604 a h).2.2.1
  have c51331 := (publicBatchWrapper86_copies1604 a h).2.2.2.1
  have c51332 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.1
  have e_824_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row824 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_824_8
  simp only [← c51330, ← c51331, ← c51332] at e_824_8
  have hr := e_824_8
  linear_combination hr

theorem publicBatchWrapper86_f12736 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 824 39) = a (.wire 62 71) * a (.virt 12262) := by
  have c51333 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.1
  have c51334 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.1
  have c51335 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.1
  have e_824_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row824 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_824_9
  simp only [← c51333, ← c51334, ← c51335] at e_824_9
  have hr := e_824_9
  linear_combination hr

theorem publicBatchWrapper86_f12737 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 824 43) = a (.wire 62 71) * a (.virt 12263) := by
  have c51336 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.1
  have c51337 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.2.1
  have c51338 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_824_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row824 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_824_10
  simp only [← c51336, ← c51337, ← c51338] at e_824_10
  have hr := e_824_10
  linear_combination hr

theorem publicBatchWrapper86_f12738 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 824 47) = a (.wire 62 71) * a (.virt 12264) := by
  have c51339 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c51340 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51341 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_824_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row824 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_824_11
  simp only [← c51339, ← c51340, ← c51341] at e_824_11
  have hr := e_824_11
  linear_combination hr

theorem publicBatchWrapper86_f12739 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 824 51) = a (.wire 62 71) * a (.virt 12265) := by
  have c51342 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51343 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51344 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_824_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row824 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_824_12
  simp only [← c51342, ← c51343, ← c51344] at e_824_12
  have hr := e_824_12
  linear_combination hr

theorem publicBatchWrapper86_f12740 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 824 55) = a (.wire 62 71) * a (.virt 12266) := by
  have c51345 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51346 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51347 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_824_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row824 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_824_13
  simp only [← c51345, ← c51346, ← c51347] at e_824_13
  have hr := e_824_13
  linear_combination hr

theorem publicBatchWrapper86_f12741 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 824 59) = a (.wire 62 71) * a (.virt 12267) := by
  have c51348 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51349 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51350 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_824_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row824 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_824_14
  simp only [← c51348, ← c51349, ← c51350] at e_824_14
  have hr := e_824_14
  linear_combination hr

theorem publicBatchWrapper86_f12742 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 824 63) = a (.wire 62 71) * a (.virt 12268) := by
  have c51351 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51352 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51353 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_824_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row824 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_824_15
  simp only [← c51351, ← c51352, ← c51353] at e_824_15
  have hr := e_824_15
  linear_combination hr

theorem publicBatchWrapper86_f12743 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 824 67) = a (.wire 62 71) * a (.virt 12269) := by
  have c51354 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51355 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51356 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_824_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row824 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_824_16
  simp only [← c51354, ← c51355, ← c51356] at e_824_16
  have hr := e_824_16
  linear_combination hr

theorem publicBatchWrapper86_f12744 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 824 71) = a (.wire 62 71) * a (.virt 12270) := by
  have c51357 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51358 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51359 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_824_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row824 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_824_17
  simp only [← c51357, ← c51358, ← c51359] at e_824_17
  have hr := e_824_17
  linear_combination hr

theorem publicBatchWrapper86_f12745 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 824 75) = a (.wire 62 71) * a (.virt 12271) := by
  have c51360 := (publicBatchWrapper86_copies1605 a h).1
  have c51361 := (publicBatchWrapper86_copies1605 a h).2.1
  have c51362 := (publicBatchWrapper86_copies1605 a h).2.2.1
  have e_824_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row824 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_824_18
  simp only [← c51360, ← c51361, ← c51362] at e_824_18
  have hr := e_824_18
  linear_combination hr

theorem publicBatchWrapper86_f12746 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 824 79) = a (.wire 62 71) * a (.virt 12272) := by
  have c51363 := (publicBatchWrapper86_copies1605 a h).2.2.2.1
  have c51364 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.1
  have c51365 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.1
  have e_824_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row824 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_824_19
  simp only [← c51363, ← c51364, ← c51365] at e_824_19
  have hr := e_824_19
  linear_combination hr

theorem publicBatchWrapper86_f12747 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 825 3) = a (.wire 62 71) * a (.virt 12273) := by
  have c51366 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.1
  have c51367 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.1
  have c51368 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.1
  have e_825_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row825 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_825_0
  simp only [← c51366, ← c51367, ← c51368] at e_825_0
  have hr := e_825_0
  linear_combination hr

theorem publicBatchWrapper86_f12748 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 825 7) = a (.wire 62 71) * a (.virt 12274) := by
  have c51369 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.2.1
  have c51370 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.2.2.1
  have c51371 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_825_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row825 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_825_1
  simp only [← c51369, ← c51370, ← c51371] at e_825_1
  have hr := e_825_1
  linear_combination hr

theorem publicBatchWrapper86_f12749 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 825 11) = a (.wire 62 71) * a (.virt 12275) := by
  have c51372 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51373 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51374 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_825_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row825 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_825_2
  simp only [← c51372, ← c51373, ← c51374] at e_825_2
  have hr := e_825_2
  linear_combination hr

theorem publicBatchWrapper86_f12750 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 825 15) = a (.wire 62 71) * a (.virt 12276) := by
  have c51375 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51376 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51377 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_825_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row825 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_825_3
  simp only [← c51375, ← c51376, ← c51377] at e_825_3
  have hr := e_825_3
  linear_combination hr

theorem publicBatchWrapper86_f12751 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 825 19) = a (.wire 62 71) * a (.virt 12277) := by
  have c51378 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51379 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51380 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_825_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row825 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_825_4
  simp only [← c51378, ← c51379, ← c51380] at e_825_4
  have hr := e_825_4
  linear_combination hr

theorem publicBatchWrapper86_f12752 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 825 23) = a (.wire 62 71) * a (.virt 12278) := by
  have c51381 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51382 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51383 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_825_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row825 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_825_5
  simp only [← c51381, ← c51382, ← c51383] at e_825_5
  have hr := e_825_5
  linear_combination hr

theorem publicBatchWrapper86_f12753 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 825 27) = a (.wire 62 71) * a (.virt 12279) := by
  have c51384 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51385 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51386 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_825_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row825 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_825_6
  simp only [← c51384, ← c51385, ← c51386] at e_825_6
  have hr := e_825_6
  linear_combination hr

theorem publicBatchWrapper86_f12754 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 825 31) = a (.wire 62 71) * a (.virt 12280) := by
  have c51387 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51388 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51389 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_825_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row825 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_825_7
  simp only [← c51387, ← c51388, ← c51389] at e_825_7
  have hr := e_825_7
  linear_combination hr

theorem publicBatchWrapper86_f12755 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 825 35) = a (.wire 62 71) * a (.virt 12281) := by
  have c51390 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51391 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c51392 := (publicBatchWrapper86_copies1606 a h).1
  have e_825_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row825 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_825_8
  simp only [← c51390, ← c51391, ← c51392] at e_825_8
  have hr := e_825_8
  linear_combination hr

theorem publicBatchWrapper86_f12756 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 825 39) = a (.wire 62 71) * a (.virt 12282) := by
  have c51393 := (publicBatchWrapper86_copies1606 a h).2.1
  have c51394 := (publicBatchWrapper86_copies1606 a h).2.2.1
  have c51395 := (publicBatchWrapper86_copies1606 a h).2.2.2.1
  have e_825_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row825 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_825_9
  simp only [← c51393, ← c51394, ← c51395] at e_825_9
  have hr := e_825_9
  linear_combination hr

theorem publicBatchWrapper86_f12757 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 825 43) = a (.wire 62 71) * a (.virt 12283) := by
  have c51396 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.1
  have c51397 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.1
  have c51398 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.1
  have e_825_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row825 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_825_10
  simp only [← c51396, ← c51397, ← c51398] at e_825_10
  have hr := e_825_10
  linear_combination hr

theorem publicBatchWrapper86_f12758 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 825 47) = a (.wire 62 71) * a (.virt 12284) := by
  have c51399 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.1
  have c51400 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.1
  have c51401 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.2.1
  have e_825_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row825 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_825_11
  simp only [← c51399, ← c51400, ← c51401] at e_825_11
  have hr := e_825_11
  linear_combination hr

theorem publicBatchWrapper86_f12759 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 825 51) = a (.wire 62 71) * a (.virt 12285) := by
  have c51402 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.2.2.1
  have c51403 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c51404 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_825_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row825 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_825_12
  simp only [← c51402, ← c51403, ← c51404] at e_825_12
  have hr := e_825_12
  linear_combination hr

theorem publicBatchWrapper86_f12760 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 825 55) = a (.wire 62 71) * a (.virt 12286) := by
  have c51405 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51406 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51407 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_825_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row825 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_825_13
  simp only [← c51405, ← c51406, ← c51407] at e_825_13
  have hr := e_825_13
  linear_combination hr

theorem publicBatchWrapper86_f12761 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 825 59) = a (.wire 62 71) * a (.virt 12287) := by
  have c51408 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51409 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51410 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_825_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row825 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_825_14
  simp only [← c51408, ← c51409, ← c51410] at e_825_14
  have hr := e_825_14
  linear_combination hr

theorem publicBatchWrapper86_f12762 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 825 63) = a (.wire 62 71) * a (.virt 12288) := by
  have c51411 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51412 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51413 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_825_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row825 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_825_15
  simp only [← c51411, ← c51412, ← c51413] at e_825_15
  have hr := e_825_15
  linear_combination hr

theorem publicBatchWrapper86_f12763 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 825 67) = a (.wire 62 71) * a (.virt 12289) := by
  have c51414 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51415 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51416 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_825_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row825 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_825_16
  simp only [← c51414, ← c51415, ← c51416] at e_825_16
  have hr := e_825_16
  linear_combination hr

theorem publicBatchWrapper86_f12764 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 825 71) = a (.wire 62 71) * a (.virt 12290) := by
  have c51417 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51418 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51419 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_825_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row825 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_825_17
  simp only [← c51417, ← c51418, ← c51419] at e_825_17
  have hr := e_825_17
  linear_combination hr

theorem publicBatchWrapper86_f12765 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 825 75) = a (.wire 62 71) * a (.virt 12291) := by
  have c51420 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51421 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51422 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_825_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row825 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_825_18
  simp only [← c51420, ← c51421, ← c51422] at e_825_18
  have hr := e_825_18
  linear_combination hr

theorem publicBatchWrapper86_f12766 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 825 79) = a (.wire 62 71) * a (.virt 12292) := by
  have c51423 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c51424 := (publicBatchWrapper86_copies1607 a h).1
  have c51425 := (publicBatchWrapper86_copies1607 a h).2.1
  have e_825_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row825 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_825_19
  simp only [← c51423, ← c51424, ← c51425] at e_825_19
  have hr := e_825_19
  linear_combination hr

theorem publicBatchWrapper86_f12767 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 826 3) = a (.wire 62 71) * a (.virt 12293) := by
  have c51426 := (publicBatchWrapper86_copies1607 a h).2.2.1
  have c51427 := (publicBatchWrapper86_copies1607 a h).2.2.2.1
  have c51428 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.1
  have e_826_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row826 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_826_0
  simp only [← c51426, ← c51427, ← c51428] at e_826_0
  have hr := e_826_0
  linear_combination hr

theorem publicBatchWrapper86_f12768 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 826 7) = a (.wire 62 71) * a (.virt 12294) := by
  have c51429 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.1
  have c51430 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.1
  have c51431 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.1
  have e_826_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row826 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_826_1
  simp only [← c51429, ← c51430, ← c51431] at e_826_1
  have hr := e_826_1
  linear_combination hr

theorem publicBatchWrapper86_f12769 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 826 11) = a (.wire 62 71) * a (.virt 12295) := by
  have c51432 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.1
  have c51433 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.2.1
  have c51434 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_826_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row826 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_826_2
  simp only [← c51432, ← c51433, ← c51434] at e_826_2
  have hr := e_826_2
  linear_combination hr

theorem publicBatchWrapper86_f12770 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 826 15) = a (.wire 62 71) * a (.virt 12296) := by
  have c51435 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c51436 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51437 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_826_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row826 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_826_3
  simp only [← c51435, ← c51436, ← c51437] at e_826_3
  have hr := e_826_3
  linear_combination hr

theorem publicBatchWrapper86_f12771 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 826 19) = a (.wire 62 71) * a (.virt 12297) := by
  have c51438 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51439 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51440 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_826_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row826 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_826_4
  simp only [← c51438, ← c51439, ← c51440] at e_826_4
  have hr := e_826_4
  linear_combination hr

theorem publicBatchWrapper86_f12772 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 826 23) = a (.wire 62 71) * a (.virt 12298) := by
  have c51441 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51442 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51443 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_826_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row826 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_826_5
  simp only [← c51441, ← c51442, ← c51443] at e_826_5
  have hr := e_826_5
  linear_combination hr

theorem publicBatchWrapper86_f12773 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 826 27) = a (.wire 62 71) * a (.virt 12299) := by
  have c51444 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51445 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51446 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_826_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row826 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_826_6
  simp only [← c51444, ← c51445, ← c51446] at e_826_6
  have hr := e_826_6
  linear_combination hr

theorem publicBatchWrapper86_f12774 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 826 31) = a (.wire 62 71) * a (.virt 12300) := by
  have c51447 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51448 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51449 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_826_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row826 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_826_7
  simp only [← c51447, ← c51448, ← c51449] at e_826_7
  have hr := e_826_7
  linear_combination hr

theorem publicBatchWrapper86_f12775 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 826 35) = a (.wire 62 71) * a (.virt 12301) := by
  have c51450 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51451 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51452 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_826_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row826 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_826_8
  simp only [← c51450, ← c51451, ← c51452] at e_826_8
  have hr := e_826_8
  linear_combination hr

theorem publicBatchWrapper86_f12776 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 826 39) = a (.wire 62 71) * a (.virt 12302) := by
  have c51453 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51454 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51455 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_826_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row826 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_826_9
  simp only [← c51453, ← c51454, ← c51455] at e_826_9
  have hr := e_826_9
  linear_combination hr

theorem publicBatchWrapper86_f12777 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 826 43) = a (.wire 62 71) * a (.virt 12303) := by
  have c51456 := (publicBatchWrapper86_copies1608 a h).1
  have c51457 := (publicBatchWrapper86_copies1608 a h).2.1
  have c51458 := (publicBatchWrapper86_copies1608 a h).2.2.1
  have e_826_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row826 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_826_10
  simp only [← c51456, ← c51457, ← c51458] at e_826_10
  have hr := e_826_10
  linear_combination hr

theorem publicBatchWrapper86_f12778 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 826 47) = a (.wire 62 71) * a (.virt 12304) := by
  have c51459 := (publicBatchWrapper86_copies1608 a h).2.2.2.1
  have c51460 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.1
  have c51461 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.1
  have e_826_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row826 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_826_11
  simp only [← c51459, ← c51460, ← c51461] at e_826_11
  have hr := e_826_11
  linear_combination hr

theorem publicBatchWrapper86_f12779 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 826 51) = a (.wire 62 71) * a (.virt 12305) := by
  have c51462 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.1
  have c51463 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.1
  have c51464 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.1
  have e_826_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row826 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_826_12
  simp only [← c51462, ← c51463, ← c51464] at e_826_12
  have hr := e_826_12
  linear_combination hr

theorem publicBatchWrapper86_f12780 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 826 55) = a (.wire 62 71) * a (.virt 12306) := by
  have c51465 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.2.1
  have c51466 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.2.2.1
  have c51467 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_826_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row826 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_826_13
  simp only [← c51465, ← c51466, ← c51467] at e_826_13
  have hr := e_826_13
  linear_combination hr

theorem publicBatchWrapper86_f12781 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 826 59) = a (.wire 62 71) * a (.virt 12307) := by
  have c51468 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51469 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51470 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_826_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row826 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_826_14
  simp only [← c51468, ← c51469, ← c51470] at e_826_14
  have hr := e_826_14
  linear_combination hr

theorem publicBatchWrapper86_f12782 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 826 63) = a (.wire 62 71) * a (.virt 12308) := by
  have c51471 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51472 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51473 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_826_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row826 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_826_15
  simp only [← c51471, ← c51472, ← c51473] at e_826_15
  have hr := e_826_15
  linear_combination hr

theorem publicBatchWrapper86_f12783 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 826 67) = a (.wire 62 71) * a (.virt 12309) := by
  have c51474 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51475 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51476 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_826_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row826 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_826_16
  simp only [← c51474, ← c51475, ← c51476] at e_826_16
  have hr := e_826_16
  linear_combination hr

theorem publicBatchWrapper86_f12784 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 826 71) = a (.wire 62 71) * a (.virt 12310) := by
  have c51477 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51478 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51479 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_826_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row826 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_826_17
  simp only [← c51477, ← c51478, ← c51479] at e_826_17
  have hr := e_826_17
  linear_combination hr

theorem publicBatchWrapper86_f12785 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 826 75) = a (.wire 62 71) * a (.virt 12311) := by
  have c51480 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51481 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51482 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_826_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row826 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_826_18
  simp only [← c51480, ← c51481, ← c51482] at e_826_18
  have hr := e_826_18
  linear_combination hr

theorem publicBatchWrapper86_f12786 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 826 79) = a (.wire 62 71) * a (.virt 12312) := by
  have c51483 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51484 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51485 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_826_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row826 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_826_19
  simp only [← c51483, ← c51484, ← c51485] at e_826_19
  have hr := e_826_19
  linear_combination hr

theorem publicBatchWrapper86_f12787 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 827 3) = a (.wire 62 71) * a (.virt 12313) := by
  have c51486 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51487 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c51488 := (publicBatchWrapper86_copies1609 a h).1
  have e_827_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row827 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_827_0
  simp only [← c51486, ← c51487, ← c51488] at e_827_0
  have hr := e_827_0
  linear_combination hr

theorem publicBatchWrapper86_f12788 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 827 7) = a (.wire 62 71) * a (.virt 12314) := by
  have c51489 := (publicBatchWrapper86_copies1609 a h).2.1
  have c51490 := (publicBatchWrapper86_copies1609 a h).2.2.1
  have c51491 := (publicBatchWrapper86_copies1609 a h).2.2.2.1
  have e_827_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row827 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_827_1
  simp only [← c51489, ← c51490, ← c51491] at e_827_1
  have hr := e_827_1
  linear_combination hr

theorem publicBatchWrapper86_f12789 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 827 11) = a (.wire 62 71) * a (.virt 12315) := by
  have c51492 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.1
  have c51493 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.1
  have c51494 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.1
  have e_827_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row827 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_827_2
  simp only [← c51492, ← c51493, ← c51494] at e_827_2
  have hr := e_827_2
  linear_combination hr

theorem publicBatchWrapper86_f12790 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 827 15) = a (.wire 62 71) * a (.virt 12316) := by
  have c51495 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.1
  have c51496 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.1
  have c51497 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.2.1
  have e_827_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row827 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_827_3
  simp only [← c51495, ← c51496, ← c51497] at e_827_3
  have hr := e_827_3
  linear_combination hr

theorem publicBatchWrapper86_f12791 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 827 19) = a (.wire 62 71) * a (.virt 12317) := by
  have c51498 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.2.2.1
  have c51499 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c51500 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_827_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row827 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_827_4
  simp only [← c51498, ← c51499, ← c51500] at e_827_4
  have hr := e_827_4
  linear_combination hr

theorem publicBatchWrapper86_f12792 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 827 23) = a (.wire 62 71) * a (.virt 12318) := by
  have c51501 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51502 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51503 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_827_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row827 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_827_5
  simp only [← c51501, ← c51502, ← c51503] at e_827_5
  have hr := e_827_5
  linear_combination hr

theorem publicBatchWrapper86_f12793 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 827 27) = a (.wire 62 71) * a (.virt 12319) := by
  have c51504 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51505 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51506 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_827_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row827 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_827_6
  simp only [← c51504, ← c51505, ← c51506] at e_827_6
  have hr := e_827_6
  linear_combination hr

theorem publicBatchWrapper86_f12794 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 827 31) = a (.wire 62 71) * a (.virt 12320) := by
  have c51507 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51508 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51509 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_827_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row827 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_827_7
  simp only [← c51507, ← c51508, ← c51509] at e_827_7
  have hr := e_827_7
  linear_combination hr

theorem publicBatchWrapper86_f12795 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 827 35) = a (.wire 62 71) * a (.virt 12321) := by
  have c51510 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51511 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51512 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_827_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row827 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_827_8
  simp only [← c51510, ← c51511, ← c51512] at e_827_8
  have hr := e_827_8
  linear_combination hr

theorem publicBatchWrapper86_f12796 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 827 39) = a (.wire 62 71) * a (.virt 12322) := by
  have c51513 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51514 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51515 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_827_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row827 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_827_9
  simp only [← c51513, ← c51514, ← c51515] at e_827_9
  have hr := e_827_9
  linear_combination hr

theorem publicBatchWrapper86_f12797 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 827 43) = a (.wire 62 71) * a (.virt 12323) := by
  have c51516 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51517 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51518 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_827_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row827 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_827_10
  simp only [← c51516, ← c51517, ← c51518] at e_827_10
  have hr := e_827_10
  linear_combination hr

theorem publicBatchWrapper86_f12798 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 827 47) = a (.wire 62 71) * a (.virt 12324) := by
  have c51519 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c51520 := (publicBatchWrapper86_copies1610 a h).1
  have c51521 := (publicBatchWrapper86_copies1610 a h).2.1
  have e_827_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row827 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_827_11
  simp only [← c51519, ← c51520, ← c51521] at e_827_11
  have hr := e_827_11
  linear_combination hr

theorem publicBatchWrapper86_f12799 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 827 51) = a (.wire 62 71) * a (.virt 12325) := by
  have c51522 := (publicBatchWrapper86_copies1610 a h).2.2.1
  have c51523 := (publicBatchWrapper86_copies1610 a h).2.2.2.1
  have c51524 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.1
  have e_827_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row827 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_827_12
  simp only [← c51522, ← c51523, ← c51524] at e_827_12
  have hr := e_827_12
  linear_combination hr

theorem publicBatchWrapper86_f12800 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 827 55) = a (.wire 62 71) * a (.virt 12326) := by
  have c51525 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.1
  have c51526 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.1
  have c51527 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.1
  have e_827_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row827 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_827_13
  simp only [← c51525, ← c51526, ← c51527] at e_827_13
  have hr := e_827_13
  linear_combination hr

theorem publicBatchWrapper86_f12801 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 827 59) = a (.wire 62 71) * a (.virt 12327) := by
  have c51528 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.1
  have c51529 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.2.1
  have c51530 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_827_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row827 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_827_14
  simp only [← c51528, ← c51529, ← c51530] at e_827_14
  have hr := e_827_14
  linear_combination hr

theorem publicBatchWrapper86_f12802 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 827 63) = a (.wire 62 71) * a (.virt 12328) := by
  have c51531 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c51532 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51533 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_827_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row827 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_827_15
  simp only [← c51531, ← c51532, ← c51533] at e_827_15
  have hr := e_827_15
  linear_combination hr

theorem publicBatchWrapper86_f12803 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 827 67) = a (.wire 62 71) * a (.virt 12329) := by
  have c51534 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51535 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51536 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_827_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row827 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_827_16
  simp only [← c51534, ← c51535, ← c51536] at e_827_16
  have hr := e_827_16
  linear_combination hr

theorem publicBatchWrapper86_f12804 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 827 71) = a (.wire 62 71) * a (.virt 12330) := by
  have c51537 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51538 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51539 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_827_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row827 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_827_17
  simp only [← c51537, ← c51538, ← c51539] at e_827_17
  have hr := e_827_17
  linear_combination hr

theorem publicBatchWrapper86_f12805 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 827 75) = a (.wire 62 71) * a (.virt 12331) := by
  have c51540 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51541 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51542 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_827_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row827 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_827_18
  simp only [← c51540, ← c51541, ← c51542] at e_827_18
  have hr := e_827_18
  linear_combination hr

theorem publicBatchWrapper86_f12806 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 827 79) = a (.wire 62 71) * a (.virt 12332) := by
  have c51543 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51544 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51545 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_827_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row827 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_827_19
  simp only [← c51543, ← c51544, ← c51545] at e_827_19
  have hr := e_827_19
  linear_combination hr

theorem publicBatchWrapper86_f12807 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 828 3) = a (.wire 62 71) * a (.virt 12333) := by
  have c51546 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51547 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51548 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_828_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row828 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_828_0
  simp only [← c51546, ← c51547, ← c51548] at e_828_0
  have hr := e_828_0
  linear_combination hr

theorem publicBatchWrapper86_f12808 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 828 7) = a (.wire 62 71) * a (.virt 12334) := by
  have c51549 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51550 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51551 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_828_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row828 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_828_1
  simp only [← c51549, ← c51550, ← c51551] at e_828_1
  have hr := e_828_1
  linear_combination hr

theorem publicBatchWrapper86_f12809 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 828 11) = a (.wire 62 71) * a (.virt 12335) := by
  have c51552 := (publicBatchWrapper86_copies1611 a h).1
  have c51553 := (publicBatchWrapper86_copies1611 a h).2.1
  have c51554 := (publicBatchWrapper86_copies1611 a h).2.2.1
  have e_828_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row828 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_828_2
  simp only [← c51552, ← c51553, ← c51554] at e_828_2
  have hr := e_828_2
  linear_combination hr

theorem publicBatchWrapper86_f12810 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 828 15) = a (.wire 62 71) * a (.virt 12336) := by
  have c51555 := (publicBatchWrapper86_copies1611 a h).2.2.2.1
  have c51556 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.1
  have c51557 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.1
  have e_828_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row828 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_828_3
  simp only [← c51555, ← c51556, ← c51557] at e_828_3
  have hr := e_828_3
  linear_combination hr

theorem publicBatchWrapper86_f12811 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 828 19) = a (.wire 62 71) * a (.virt 12337) := by
  have c51558 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.1
  have c51559 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.1
  have c51560 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.1
  have e_828_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row828 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_828_4
  simp only [← c51558, ← c51559, ← c51560] at e_828_4
  have hr := e_828_4
  linear_combination hr

theorem publicBatchWrapper86_f12812 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 828 23) = a (.wire 62 71) * a (.virt 12338) := by
  have c51561 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.2.1
  have c51562 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.2.2.1
  have c51563 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_828_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row828 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_828_5
  simp only [← c51561, ← c51562, ← c51563] at e_828_5
  have hr := e_828_5
  linear_combination hr

theorem publicBatchWrapper86_f12813 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 828 27) = a (.wire 62 71) * a (.virt 12339) := by
  have c51564 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51565 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51566 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_828_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row828 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_828_6
  simp only [← c51564, ← c51565, ← c51566] at e_828_6
  have hr := e_828_6
  linear_combination hr

theorem publicBatchWrapper86_f12814 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 828 31) = a (.wire 62 71) * a (.virt 12340) := by
  have c51567 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51568 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51569 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_828_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row828 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_828_7
  simp only [← c51567, ← c51568, ← c51569] at e_828_7
  have hr := e_828_7
  linear_combination hr

theorem publicBatchWrapper86_f12815 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 828 35) = a (.wire 62 71) * a (.virt 12341) := by
  have c51570 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51571 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51572 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_828_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row828 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_828_8
  simp only [← c51570, ← c51571, ← c51572] at e_828_8
  have hr := e_828_8
  linear_combination hr

theorem publicBatchWrapper86_f12816 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 828 39) = a (.wire 62 71) * a (.virt 12342) := by
  have c51573 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51574 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51575 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_828_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row828 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_828_9
  simp only [← c51573, ← c51574, ← c51575] at e_828_9
  have hr := e_828_9
  linear_combination hr

theorem publicBatchWrapper86_f12817 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 828 43) = a (.wire 62 71) * a (.virt 12343) := by
  have c51576 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51577 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51578 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_828_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row828 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_828_10
  simp only [← c51576, ← c51577, ← c51578] at e_828_10
  have hr := e_828_10
  linear_combination hr

theorem publicBatchWrapper86_f12818 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 828 47) = a (.wire 62 71) * a (.virt 12344) := by
  have c51579 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51580 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51581 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_828_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row828 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_828_11
  simp only [← c51579, ← c51580, ← c51581] at e_828_11
  have hr := e_828_11
  linear_combination hr

theorem publicBatchWrapper86_f12819 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 828 51) = a (.wire 62 71) * a (.virt 12345) := by
  have c51582 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51583 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c51584 := (publicBatchWrapper86_copies1612 a h).1
  have e_828_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row828 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_828_12
  simp only [← c51582, ← c51583, ← c51584] at e_828_12
  have hr := e_828_12
  linear_combination hr

theorem publicBatchWrapper86_f12820 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 828 55) = a (.wire 62 71) * a (.virt 12346) := by
  have c51585 := (publicBatchWrapper86_copies1612 a h).2.1
  have c51586 := (publicBatchWrapper86_copies1612 a h).2.2.1
  have c51587 := (publicBatchWrapper86_copies1612 a h).2.2.2.1
  have e_828_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row828 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_828_13
  simp only [← c51585, ← c51586, ← c51587] at e_828_13
  have hr := e_828_13
  linear_combination hr

theorem publicBatchWrapper86_f12821 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 828 59) = a (.wire 62 71) * a (.virt 12347) := by
  have c51588 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.1
  have c51589 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.1
  have c51590 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.1
  have e_828_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row828 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_828_14
  simp only [← c51588, ← c51589, ← c51590] at e_828_14
  have hr := e_828_14
  linear_combination hr

theorem publicBatchWrapper86_f12822 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 828 63) = a (.wire 62 71) * a (.virt 12348) := by
  have c51591 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.1
  have c51592 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.1
  have c51593 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.2.1
  have e_828_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row828 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_828_15
  simp only [← c51591, ← c51592, ← c51593] at e_828_15
  have hr := e_828_15
  linear_combination hr

theorem publicBatchWrapper86_f12823 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 828 67) = a (.wire 62 71) * a (.virt 12349) := by
  have c51594 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.2.2.1
  have c51595 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c51596 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_828_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row828 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_828_16
  simp only [← c51594, ← c51595, ← c51596] at e_828_16
  have hr := e_828_16
  linear_combination hr

theorem publicBatchWrapper86_f12824 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 828 71) = a (.wire 62 71) * a (.virt 12350) := by
  have c51597 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51598 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51599 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_828_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row828 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_828_17
  simp only [← c51597, ← c51598, ← c51599] at e_828_17
  have hr := e_828_17
  linear_combination hr

theorem publicBatchWrapper86_f12825 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 828 75) = a (.wire 62 71) * a (.virt 12351) := by
  have c51600 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51601 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51602 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_828_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row828 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_828_18
  simp only [← c51600, ← c51601, ← c51602] at e_828_18
  have hr := e_828_18
  linear_combination hr

end Plonky2Spec.Generated
