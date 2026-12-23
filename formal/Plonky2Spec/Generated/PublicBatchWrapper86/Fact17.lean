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

theorem publicBatchWrapper86_f16711 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 853 35) = a (.wire 10 3) * a (.virt 1786) := by
  have c52527 := (publicBatchWrapper86_copies1641 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52528 := (publicBatchWrapper86_copies1641 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52529 := (publicBatchWrapper86_copies1641 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_853_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row853 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_853_8
  simp only [← c52527, ← c52528, ← c52529] at e_853_8
  have hr := e_853_8
  linear_combination hr

theorem publicBatchWrapper86_f16712 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 853 39) = a (.wire 10 3) * a (.virt 1787) := by
  have c52530 := (publicBatchWrapper86_copies1641 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52531 := (publicBatchWrapper86_copies1641 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52532 := (publicBatchWrapper86_copies1641 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_853_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row853 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_853_9
  simp only [← c52530, ← c52531, ← c52532] at e_853_9
  have hr := e_853_9
  linear_combination hr

theorem publicBatchWrapper86_f16713 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 853 43) = a (.wire 10 3) * a (.virt 1788) := by
  have c52533 := (publicBatchWrapper86_copies1641 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52534 := (publicBatchWrapper86_copies1641 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52535 := (publicBatchWrapper86_copies1641 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_853_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row853 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_853_10
  simp only [← c52533, ← c52534, ← c52535] at e_853_10
  have hr := e_853_10
  linear_combination hr

theorem publicBatchWrapper86_f16714 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 853 47) = a (.wire 10 3) * a (.virt 1789) := by
  have c52536 := (publicBatchWrapper86_copies1641 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52537 := (publicBatchWrapper86_copies1641 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52538 := (publicBatchWrapper86_copies1641 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_853_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row853 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_853_11
  simp only [← c52536, ← c52537, ← c52538] at e_853_11
  have hr := e_853_11
  linear_combination hr

theorem publicBatchWrapper86_f16715 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 853 51) = a (.wire 10 3) * a (.virt 1790) := by
  have c52539 := (publicBatchWrapper86_copies1641 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52540 := (publicBatchWrapper86_copies1641 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52541 := (publicBatchWrapper86_copies1641 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_853_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row853 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_853_12
  simp only [← c52539, ← c52540, ← c52541] at e_853_12
  have hr := e_853_12
  linear_combination hr

theorem publicBatchWrapper86_f16716 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 853 55) = a (.wire 10 3) * a (.virt 1791) := by
  have c52542 := (publicBatchWrapper86_copies1641 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52543 := (publicBatchWrapper86_copies1641 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c52544 := (publicBatchWrapper86_copies1642 a h).1
  have e_853_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row853 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_853_13
  simp only [← c52542, ← c52543, ← c52544] at e_853_13
  have hr := e_853_13
  linear_combination hr

theorem publicBatchWrapper86_f16717 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 853 59) = a (.wire 10 3) * a (.virt 1792) := by
  have c52545 := (publicBatchWrapper86_copies1642 a h).2.1
  have c52546 := (publicBatchWrapper86_copies1642 a h).2.2.1
  have c52547 := (publicBatchWrapper86_copies1642 a h).2.2.2.1
  have e_853_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row853 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_853_14
  simp only [← c52545, ← c52546, ← c52547] at e_853_14
  have hr := e_853_14
  linear_combination hr

theorem publicBatchWrapper86_f16718 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 853 63) = a (.wire 10 3) * a (.virt 1793) := by
  have c52548 := (publicBatchWrapper86_copies1642 a h).2.2.2.2.1
  have c52549 := (publicBatchWrapper86_copies1642 a h).2.2.2.2.2.1
  have c52550 := (publicBatchWrapper86_copies1642 a h).2.2.2.2.2.2.1
  have e_853_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row853 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_853_15
  simp only [← c52548, ← c52549, ← c52550] at e_853_15
  have hr := e_853_15
  linear_combination hr

theorem publicBatchWrapper86_f16719 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 853 67) = a (.wire 10 3) * a (.virt 1794) := by
  have c52551 := (publicBatchWrapper86_copies1642 a h).2.2.2.2.2.2.2.1
  have c52552 := (publicBatchWrapper86_copies1642 a h).2.2.2.2.2.2.2.2.1
  have c52553 := (publicBatchWrapper86_copies1642 a h).2.2.2.2.2.2.2.2.2.1
  have e_853_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row853 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_853_16
  simp only [← c52551, ← c52552, ← c52553] at e_853_16
  have hr := e_853_16
  linear_combination hr

theorem publicBatchWrapper86_f16720 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 853 71) = a (.wire 10 3) * a (.virt 1795) := by
  have c52554 := (publicBatchWrapper86_copies1642 a h).2.2.2.2.2.2.2.2.2.2.1
  have c52555 := (publicBatchWrapper86_copies1642 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c52556 := (publicBatchWrapper86_copies1642 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_853_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row853 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_853_17
  simp only [← c52554, ← c52555, ← c52556] at e_853_17
  have hr := e_853_17
  linear_combination hr

theorem publicBatchWrapper86_f16721 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 853 75) = a (.wire 10 3) * a (.virt 1796) := by
  have c52557 := (publicBatchWrapper86_copies1642 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52558 := (publicBatchWrapper86_copies1642 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52559 := (publicBatchWrapper86_copies1642 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_853_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row853 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_853_18
  simp only [← c52557, ← c52558, ← c52559] at e_853_18
  have hr := e_853_18
  linear_combination hr

theorem publicBatchWrapper86_f16722 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 853 79) = a (.wire 10 3) * a (.virt 1797) := by
  have c52560 := (publicBatchWrapper86_copies1642 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52561 := (publicBatchWrapper86_copies1642 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52562 := (publicBatchWrapper86_copies1642 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_853_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row853 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_853_19
  simp only [← c52560, ← c52561, ← c52562] at e_853_19
  have hr := e_853_19
  linear_combination hr

theorem publicBatchWrapper86_f16723 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 854 3) = a (.wire 10 3) * a (.virt 1798) := by
  have c52563 := (publicBatchWrapper86_copies1642 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52564 := (publicBatchWrapper86_copies1642 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52565 := (publicBatchWrapper86_copies1642 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_854_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row854 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_854_0
  simp only [← c52563, ← c52564, ← c52565] at e_854_0
  have hr := e_854_0
  linear_combination hr

theorem publicBatchWrapper86_f16724 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 854 7) = a (.wire 10 3) * a (.virt 1799) := by
  have c52566 := (publicBatchWrapper86_copies1642 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52567 := (publicBatchWrapper86_copies1642 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52568 := (publicBatchWrapper86_copies1642 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_854_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row854 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_854_1
  simp only [← c52566, ← c52567, ← c52568] at e_854_1
  have hr := e_854_1
  linear_combination hr

theorem publicBatchWrapper86_f16725 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 854 11) = a (.wire 10 3) * a (.virt 1800) := by
  have c52569 := (publicBatchWrapper86_copies1642 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52570 := (publicBatchWrapper86_copies1642 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52571 := (publicBatchWrapper86_copies1642 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_854_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row854 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_854_2
  simp only [← c52569, ← c52570, ← c52571] at e_854_2
  have hr := e_854_2
  linear_combination hr

theorem publicBatchWrapper86_f16726 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 854 15) = a (.wire 10 3) * a (.virt 1801) := by
  have c52572 := (publicBatchWrapper86_copies1642 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52573 := (publicBatchWrapper86_copies1642 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52574 := (publicBatchWrapper86_copies1642 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_854_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row854 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_854_3
  simp only [← c52572, ← c52573, ← c52574] at e_854_3
  have hr := e_854_3
  linear_combination hr

theorem publicBatchWrapper86_f16727 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 854 19) = a (.wire 10 39) * a (.virt 1970) := by
  have c52575 := (publicBatchWrapper86_copies1642 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c52576 := (publicBatchWrapper86_copies1643 a h).1
  have c52577 := (publicBatchWrapper86_copies1643 a h).2.1
  have e_854_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row854 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_854_4
  simp only [← c52575, ← c52576, ← c52577] at e_854_4
  have hr := e_854_4
  linear_combination hr

theorem publicBatchWrapper86_f16728 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 854 23) = a (.wire 10 39) * a (.virt 1971) := by
  have c52578 := (publicBatchWrapper86_copies1643 a h).2.2.1
  have c52579 := (publicBatchWrapper86_copies1643 a h).2.2.2.1
  have c52580 := (publicBatchWrapper86_copies1643 a h).2.2.2.2.1
  have e_854_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row854 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_854_5
  simp only [← c52578, ← c52579, ← c52580] at e_854_5
  have hr := e_854_5
  linear_combination hr

theorem publicBatchWrapper86_f16729 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 854 27) = a (.wire 10 39) * a (.virt 1972) := by
  have c52581 := (publicBatchWrapper86_copies1643 a h).2.2.2.2.2.1
  have c52582 := (publicBatchWrapper86_copies1643 a h).2.2.2.2.2.2.1
  have c52583 := (publicBatchWrapper86_copies1643 a h).2.2.2.2.2.2.2.1
  have e_854_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row854 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_854_6
  simp only [← c52581, ← c52582, ← c52583] at e_854_6
  have hr := e_854_6
  linear_combination hr

theorem publicBatchWrapper86_f16730 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 854 31) = a (.wire 10 39) * a (.virt 1973) := by
  have c52584 := (publicBatchWrapper86_copies1643 a h).2.2.2.2.2.2.2.2.1
  have c52585 := (publicBatchWrapper86_copies1643 a h).2.2.2.2.2.2.2.2.2.1
  have c52586 := (publicBatchWrapper86_copies1643 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_854_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row854 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_854_7
  simp only [← c52584, ← c52585, ← c52586] at e_854_7
  have hr := e_854_7
  linear_combination hr

theorem publicBatchWrapper86_f16731 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 854 35) = a (.wire 10 39) * a (.virt 1974) := by
  have c52587 := (publicBatchWrapper86_copies1643 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c52588 := (publicBatchWrapper86_copies1643 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52589 := (publicBatchWrapper86_copies1643 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_854_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row854 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_854_8
  simp only [← c52587, ← c52588, ← c52589] at e_854_8
  have hr := e_854_8
  linear_combination hr

theorem publicBatchWrapper86_f16732 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 854 39) = a (.wire 10 39) * a (.virt 1975) := by
  have c52590 := (publicBatchWrapper86_copies1643 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52591 := (publicBatchWrapper86_copies1643 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52592 := (publicBatchWrapper86_copies1643 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_854_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row854 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_854_9
  simp only [← c52590, ← c52591, ← c52592] at e_854_9
  have hr := e_854_9
  linear_combination hr

theorem publicBatchWrapper86_f16733 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 854 43) = a (.wire 10 39) * a (.virt 1976) := by
  have c52593 := (publicBatchWrapper86_copies1643 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52594 := (publicBatchWrapper86_copies1643 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52595 := (publicBatchWrapper86_copies1643 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_854_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row854 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_854_10
  simp only [← c52593, ← c52594, ← c52595] at e_854_10
  have hr := e_854_10
  linear_combination hr

theorem publicBatchWrapper86_f16734 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 854 47) = a (.wire 10 39) * a (.virt 1977) := by
  have c52596 := (publicBatchWrapper86_copies1643 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52597 := (publicBatchWrapper86_copies1643 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52598 := (publicBatchWrapper86_copies1643 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_854_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row854 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_854_11
  simp only [← c52596, ← c52597, ← c52598] at e_854_11
  have hr := e_854_11
  linear_combination hr

theorem publicBatchWrapper86_f16735 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 854 51) = a (.wire 10 39) * a (.virt 1978) := by
  have c52599 := (publicBatchWrapper86_copies1643 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52600 := (publicBatchWrapper86_copies1643 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52601 := (publicBatchWrapper86_copies1643 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_854_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row854 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_854_12
  simp only [← c52599, ← c52600, ← c52601] at e_854_12
  have hr := e_854_12
  linear_combination hr

theorem publicBatchWrapper86_f16736 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 854 55) = a (.wire 10 39) * a (.virt 1979) := by
  have c52602 := (publicBatchWrapper86_copies1643 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52603 := (publicBatchWrapper86_copies1643 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52604 := (publicBatchWrapper86_copies1643 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_854_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row854 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_854_13
  simp only [← c52602, ← c52603, ← c52604] at e_854_13
  have hr := e_854_13
  linear_combination hr

theorem publicBatchWrapper86_f16737 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 854 59) = a (.wire 10 39) * a (.virt 1980) := by
  have c52605 := (publicBatchWrapper86_copies1643 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52606 := (publicBatchWrapper86_copies1643 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52607 := (publicBatchWrapper86_copies1643 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_854_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row854 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_854_14
  simp only [← c52605, ← c52606, ← c52607] at e_854_14
  have hr := e_854_14
  linear_combination hr

theorem publicBatchWrapper86_f16738 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 854 63) = a (.wire 10 39) * a (.virt 1981) := by
  have c52608 := (publicBatchWrapper86_copies1644 a h).1
  have c52609 := (publicBatchWrapper86_copies1644 a h).2.1
  have c52610 := (publicBatchWrapper86_copies1644 a h).2.2.1
  have e_854_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row854 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_854_15
  simp only [← c52608, ← c52609, ← c52610] at e_854_15
  have hr := e_854_15
  linear_combination hr

theorem publicBatchWrapper86_f16739 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 854 67) = a (.wire 10 39) * a (.virt 1982) := by
  have c52611 := (publicBatchWrapper86_copies1644 a h).2.2.2.1
  have c52612 := (publicBatchWrapper86_copies1644 a h).2.2.2.2.1
  have c52613 := (publicBatchWrapper86_copies1644 a h).2.2.2.2.2.1
  have e_854_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row854 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_854_16
  simp only [← c52611, ← c52612, ← c52613] at e_854_16
  have hr := e_854_16
  linear_combination hr

theorem publicBatchWrapper86_f16740 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 854 71) = a (.wire 10 39) * a (.virt 1983) := by
  have c52614 := (publicBatchWrapper86_copies1644 a h).2.2.2.2.2.2.1
  have c52615 := (publicBatchWrapper86_copies1644 a h).2.2.2.2.2.2.2.1
  have c52616 := (publicBatchWrapper86_copies1644 a h).2.2.2.2.2.2.2.2.1
  have e_854_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row854 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_854_17
  simp only [← c52614, ← c52615, ← c52616] at e_854_17
  have hr := e_854_17
  linear_combination hr

theorem publicBatchWrapper86_f16741 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 854 75) = a (.wire 10 39) * a (.virt 1984) := by
  have c52617 := (publicBatchWrapper86_copies1644 a h).2.2.2.2.2.2.2.2.2.1
  have c52618 := (publicBatchWrapper86_copies1644 a h).2.2.2.2.2.2.2.2.2.2.1
  have c52619 := (publicBatchWrapper86_copies1644 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_854_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row854 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_854_18
  simp only [← c52617, ← c52618, ← c52619] at e_854_18
  have hr := e_854_18
  linear_combination hr

theorem publicBatchWrapper86_f16742 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 854 79) = a (.wire 10 39) * a (.virt 1985) := by
  have c52620 := (publicBatchWrapper86_copies1644 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52621 := (publicBatchWrapper86_copies1644 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52622 := (publicBatchWrapper86_copies1644 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_854_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row854 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_854_19
  simp only [← c52620, ← c52621, ← c52622] at e_854_19
  have hr := e_854_19
  linear_combination hr

theorem publicBatchWrapper86_f16743 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 855 3) = a (.wire 10 39) * a (.virt 1986) := by
  have c52623 := (publicBatchWrapper86_copies1644 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52624 := (publicBatchWrapper86_copies1644 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52625 := (publicBatchWrapper86_copies1644 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_855_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row855 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_855_0
  simp only [← c52623, ← c52624, ← c52625] at e_855_0
  have hr := e_855_0
  linear_combination hr

theorem publicBatchWrapper86_f16744 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 855 7) = a (.wire 10 39) * a (.virt 1987) := by
  have c52626 := (publicBatchWrapper86_copies1644 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52627 := (publicBatchWrapper86_copies1644 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52628 := (publicBatchWrapper86_copies1644 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_855_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row855 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_855_1
  simp only [← c52626, ← c52627, ← c52628] at e_855_1
  have hr := e_855_1
  linear_combination hr

theorem publicBatchWrapper86_f16745 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 855 11) = a (.wire 10 39) * a (.virt 1988) := by
  have c52629 := (publicBatchWrapper86_copies1644 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52630 := (publicBatchWrapper86_copies1644 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52631 := (publicBatchWrapper86_copies1644 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_855_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row855 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_855_2
  simp only [← c52629, ← c52630, ← c52631] at e_855_2
  have hr := e_855_2
  linear_combination hr

theorem publicBatchWrapper86_f16746 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 855 15) = a (.wire 10 39) * a (.virt 1989) := by
  have c52632 := (publicBatchWrapper86_copies1644 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52633 := (publicBatchWrapper86_copies1644 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52634 := (publicBatchWrapper86_copies1644 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_855_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row855 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_855_3
  simp only [← c52632, ← c52633, ← c52634] at e_855_3
  have hr := e_855_3
  linear_combination hr

theorem publicBatchWrapper86_f16747 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 855 19) = a (.wire 10 39) * a (.virt 1990) := by
  have c52635 := (publicBatchWrapper86_copies1644 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52636 := (publicBatchWrapper86_copies1644 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52637 := (publicBatchWrapper86_copies1644 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_855_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row855 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_855_4
  simp only [← c52635, ← c52636, ← c52637] at e_855_4
  have hr := e_855_4
  linear_combination hr

theorem publicBatchWrapper86_f16748 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 855 23) = a (.wire 10 39) * a (.virt 1991) := by
  have c52638 := (publicBatchWrapper86_copies1644 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52639 := (publicBatchWrapper86_copies1644 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c52640 := (publicBatchWrapper86_copies1645 a h).1
  have e_855_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row855 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_855_5
  simp only [← c52638, ← c52639, ← c52640] at e_855_5
  have hr := e_855_5
  linear_combination hr

theorem publicBatchWrapper86_f16749 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 855 27) = a (.wire 10 39) * a (.virt 1992) := by
  have c52641 := (publicBatchWrapper86_copies1645 a h).2.1
  have c52642 := (publicBatchWrapper86_copies1645 a h).2.2.1
  have c52643 := (publicBatchWrapper86_copies1645 a h).2.2.2.1
  have e_855_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row855 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_855_6
  simp only [← c52641, ← c52642, ← c52643] at e_855_6
  have hr := e_855_6
  linear_combination hr

theorem publicBatchWrapper86_f16750 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 855 31) = a (.wire 10 39) * a (.virt 1993) := by
  have c52644 := (publicBatchWrapper86_copies1645 a h).2.2.2.2.1
  have c52645 := (publicBatchWrapper86_copies1645 a h).2.2.2.2.2.1
  have c52646 := (publicBatchWrapper86_copies1645 a h).2.2.2.2.2.2.1
  have e_855_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row855 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_855_7
  simp only [← c52644, ← c52645, ← c52646] at e_855_7
  have hr := e_855_7
  linear_combination hr

theorem publicBatchWrapper86_f16751 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 855 35) = a (.wire 10 39) * a (.virt 1994) := by
  have c52647 := (publicBatchWrapper86_copies1645 a h).2.2.2.2.2.2.2.1
  have c52648 := (publicBatchWrapper86_copies1645 a h).2.2.2.2.2.2.2.2.1
  have c52649 := (publicBatchWrapper86_copies1645 a h).2.2.2.2.2.2.2.2.2.1
  have e_855_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row855 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_855_8
  simp only [← c52647, ← c52648, ← c52649] at e_855_8
  have hr := e_855_8
  linear_combination hr

theorem publicBatchWrapper86_f16752 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 855 39) = a (.wire 10 39) * a (.virt 1995) := by
  have c52650 := (publicBatchWrapper86_copies1645 a h).2.2.2.2.2.2.2.2.2.2.1
  have c52651 := (publicBatchWrapper86_copies1645 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c52652 := (publicBatchWrapper86_copies1645 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_855_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row855 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_855_9
  simp only [← c52650, ← c52651, ← c52652] at e_855_9
  have hr := e_855_9
  linear_combination hr

theorem publicBatchWrapper86_f16753 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 855 43) = a (.wire 10 39) * a (.virt 1996) := by
  have c52653 := (publicBatchWrapper86_copies1645 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52654 := (publicBatchWrapper86_copies1645 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52655 := (publicBatchWrapper86_copies1645 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_855_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row855 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_855_10
  simp only [← c52653, ← c52654, ← c52655] at e_855_10
  have hr := e_855_10
  linear_combination hr

theorem publicBatchWrapper86_f16754 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 855 47) = a (.wire 10 39) * a (.virt 1997) := by
  have c52656 := (publicBatchWrapper86_copies1645 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52657 := (publicBatchWrapper86_copies1645 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52658 := (publicBatchWrapper86_copies1645 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_855_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row855 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_855_11
  simp only [← c52656, ← c52657, ← c52658] at e_855_11
  have hr := e_855_11
  linear_combination hr

theorem publicBatchWrapper86_f16755 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 855 51) = a (.wire 10 39) * a (.virt 1998) := by
  have c52659 := (publicBatchWrapper86_copies1645 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52660 := (publicBatchWrapper86_copies1645 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52661 := (publicBatchWrapper86_copies1645 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_855_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row855 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_855_12
  simp only [← c52659, ← c52660, ← c52661] at e_855_12
  have hr := e_855_12
  linear_combination hr

theorem publicBatchWrapper86_f16756 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 855 55) = a (.wire 10 39) * a (.virt 1999) := by
  have c52662 := (publicBatchWrapper86_copies1645 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52663 := (publicBatchWrapper86_copies1645 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52664 := (publicBatchWrapper86_copies1645 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_855_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row855 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_855_13
  simp only [← c52662, ← c52663, ← c52664] at e_855_13
  have hr := e_855_13
  linear_combination hr

theorem publicBatchWrapper86_f16757 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 855 59) = a (.wire 10 39) * a (.virt 2000) := by
  have c52665 := (publicBatchWrapper86_copies1645 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52666 := (publicBatchWrapper86_copies1645 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52667 := (publicBatchWrapper86_copies1645 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_855_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row855 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_855_14
  simp only [← c52665, ← c52666, ← c52667] at e_855_14
  have hr := e_855_14
  linear_combination hr

theorem publicBatchWrapper86_f16758 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 855 63) = a (.wire 10 39) * a (.virt 2001) := by
  have c52668 := (publicBatchWrapper86_copies1645 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52669 := (publicBatchWrapper86_copies1645 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52670 := (publicBatchWrapper86_copies1645 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_855_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row855 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_855_15
  simp only [← c52668, ← c52669, ← c52670] at e_855_15
  have hr := e_855_15
  linear_combination hr

theorem publicBatchWrapper86_f16759 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 855 67) = a (.wire 10 75) * a (.virt 2170) := by
  have c52671 := (publicBatchWrapper86_copies1645 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c52672 := (publicBatchWrapper86_copies1646 a h).1
  have c52673 := (publicBatchWrapper86_copies1646 a h).2.1
  have e_855_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row855 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_855_16
  simp only [← c52671, ← c52672, ← c52673] at e_855_16
  have hr := e_855_16
  linear_combination hr

theorem publicBatchWrapper86_f16760 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 855 71) = a (.wire 10 75) * a (.virt 2171) := by
  have c52674 := (publicBatchWrapper86_copies1646 a h).2.2.1
  have c52675 := (publicBatchWrapper86_copies1646 a h).2.2.2.1
  have c52676 := (publicBatchWrapper86_copies1646 a h).2.2.2.2.1
  have e_855_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row855 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_855_17
  simp only [← c52674, ← c52675, ← c52676] at e_855_17
  have hr := e_855_17
  linear_combination hr

theorem publicBatchWrapper86_f16761 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 855 75) = a (.wire 10 75) * a (.virt 2172) := by
  have c52677 := (publicBatchWrapper86_copies1646 a h).2.2.2.2.2.1
  have c52678 := (publicBatchWrapper86_copies1646 a h).2.2.2.2.2.2.1
  have c52679 := (publicBatchWrapper86_copies1646 a h).2.2.2.2.2.2.2.1
  have e_855_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row855 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_855_18
  simp only [← c52677, ← c52678, ← c52679] at e_855_18
  have hr := e_855_18
  linear_combination hr

theorem publicBatchWrapper86_f16762 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 855 79) = a (.wire 10 75) * a (.virt 2173) := by
  have c52680 := (publicBatchWrapper86_copies1646 a h).2.2.2.2.2.2.2.2.1
  have c52681 := (publicBatchWrapper86_copies1646 a h).2.2.2.2.2.2.2.2.2.1
  have c52682 := (publicBatchWrapper86_copies1646 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_855_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row855 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_855_19
  simp only [← c52680, ← c52681, ← c52682] at e_855_19
  have hr := e_855_19
  linear_combination hr

theorem publicBatchWrapper86_f16763 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 856 3) = a (.wire 10 75) * a (.virt 2174) := by
  have c52683 := (publicBatchWrapper86_copies1646 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c52684 := (publicBatchWrapper86_copies1646 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52685 := (publicBatchWrapper86_copies1646 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_856_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row856 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_856_0
  simp only [← c52683, ← c52684, ← c52685] at e_856_0
  have hr := e_856_0
  linear_combination hr

theorem publicBatchWrapper86_f16764 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 856 7) = a (.wire 10 75) * a (.virt 2175) := by
  have c52686 := (publicBatchWrapper86_copies1646 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52687 := (publicBatchWrapper86_copies1646 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52688 := (publicBatchWrapper86_copies1646 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_856_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row856 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_856_1
  simp only [← c52686, ← c52687, ← c52688] at e_856_1
  have hr := e_856_1
  linear_combination hr

theorem publicBatchWrapper86_f16765 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 856 11) = a (.wire 10 75) * a (.virt 2176) := by
  have c52689 := (publicBatchWrapper86_copies1646 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52690 := (publicBatchWrapper86_copies1646 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52691 := (publicBatchWrapper86_copies1646 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_856_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row856 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_856_2
  simp only [← c52689, ← c52690, ← c52691] at e_856_2
  have hr := e_856_2
  linear_combination hr

theorem publicBatchWrapper86_f16766 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 856 15) = a (.wire 10 75) * a (.virt 2177) := by
  have c52692 := (publicBatchWrapper86_copies1646 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52693 := (publicBatchWrapper86_copies1646 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52694 := (publicBatchWrapper86_copies1646 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_856_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row856 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_856_3
  simp only [← c52692, ← c52693, ← c52694] at e_856_3
  have hr := e_856_3
  linear_combination hr

theorem publicBatchWrapper86_f16767 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 856 19) = a (.wire 10 75) * a (.virt 2178) := by
  have c52695 := (publicBatchWrapper86_copies1646 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52696 := (publicBatchWrapper86_copies1646 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52697 := (publicBatchWrapper86_copies1646 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_856_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row856 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_856_4
  simp only [← c52695, ← c52696, ← c52697] at e_856_4
  have hr := e_856_4
  linear_combination hr

theorem publicBatchWrapper86_f16768 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 856 23) = a (.wire 10 75) * a (.virt 2179) := by
  have c52698 := (publicBatchWrapper86_copies1646 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52699 := (publicBatchWrapper86_copies1646 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52700 := (publicBatchWrapper86_copies1646 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_856_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row856 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_856_5
  simp only [← c52698, ← c52699, ← c52700] at e_856_5
  have hr := e_856_5
  linear_combination hr

theorem publicBatchWrapper86_f16769 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 856 27) = a (.wire 10 75) * a (.virt 2180) := by
  have c52701 := (publicBatchWrapper86_copies1646 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52702 := (publicBatchWrapper86_copies1646 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52703 := (publicBatchWrapper86_copies1646 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_856_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row856 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_856_6
  simp only [← c52701, ← c52702, ← c52703] at e_856_6
  have hr := e_856_6
  linear_combination hr

theorem publicBatchWrapper86_f16770 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 856 31) = a (.wire 10 75) * a (.virt 2181) := by
  have c52704 := (publicBatchWrapper86_copies1647 a h).1
  have c52705 := (publicBatchWrapper86_copies1647 a h).2.1
  have c52706 := (publicBatchWrapper86_copies1647 a h).2.2.1
  have e_856_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row856 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_856_7
  simp only [← c52704, ← c52705, ← c52706] at e_856_7
  have hr := e_856_7
  linear_combination hr

theorem publicBatchWrapper86_f16771 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 856 35) = a (.wire 10 75) * a (.virt 2182) := by
  have c52707 := (publicBatchWrapper86_copies1647 a h).2.2.2.1
  have c52708 := (publicBatchWrapper86_copies1647 a h).2.2.2.2.1
  have c52709 := (publicBatchWrapper86_copies1647 a h).2.2.2.2.2.1
  have e_856_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row856 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_856_8
  simp only [← c52707, ← c52708, ← c52709] at e_856_8
  have hr := e_856_8
  linear_combination hr

theorem publicBatchWrapper86_f16772 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 856 39) = a (.wire 10 75) * a (.virt 2183) := by
  have c52710 := (publicBatchWrapper86_copies1647 a h).2.2.2.2.2.2.1
  have c52711 := (publicBatchWrapper86_copies1647 a h).2.2.2.2.2.2.2.1
  have c52712 := (publicBatchWrapper86_copies1647 a h).2.2.2.2.2.2.2.2.1
  have e_856_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row856 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_856_9
  simp only [← c52710, ← c52711, ← c52712] at e_856_9
  have hr := e_856_9
  linear_combination hr

theorem publicBatchWrapper86_f16773 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 856 43) = a (.wire 10 75) * a (.virt 2184) := by
  have c52713 := (publicBatchWrapper86_copies1647 a h).2.2.2.2.2.2.2.2.2.1
  have c52714 := (publicBatchWrapper86_copies1647 a h).2.2.2.2.2.2.2.2.2.2.1
  have c52715 := (publicBatchWrapper86_copies1647 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_856_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row856 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_856_10
  simp only [← c52713, ← c52714, ← c52715] at e_856_10
  have hr := e_856_10
  linear_combination hr

theorem publicBatchWrapper86_f16774 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 856 47) = a (.wire 10 75) * a (.virt 2185) := by
  have c52716 := (publicBatchWrapper86_copies1647 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52717 := (publicBatchWrapper86_copies1647 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52718 := (publicBatchWrapper86_copies1647 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_856_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row856 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_856_11
  simp only [← c52716, ← c52717, ← c52718] at e_856_11
  have hr := e_856_11
  linear_combination hr

theorem publicBatchWrapper86_f16775 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 856 51) = a (.wire 10 75) * a (.virt 2186) := by
  have c52719 := (publicBatchWrapper86_copies1647 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52720 := (publicBatchWrapper86_copies1647 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52721 := (publicBatchWrapper86_copies1647 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_856_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row856 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_856_12
  simp only [← c52719, ← c52720, ← c52721] at e_856_12
  have hr := e_856_12
  linear_combination hr

theorem publicBatchWrapper86_f16776 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 856 55) = a (.wire 10 75) * a (.virt 2187) := by
  have c52722 := (publicBatchWrapper86_copies1647 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52723 := (publicBatchWrapper86_copies1647 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52724 := (publicBatchWrapper86_copies1647 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_856_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row856 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_856_13
  simp only [← c52722, ← c52723, ← c52724] at e_856_13
  have hr := e_856_13
  linear_combination hr

theorem publicBatchWrapper86_f16777 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 856 59) = a (.wire 10 75) * a (.virt 2188) := by
  have c52725 := (publicBatchWrapper86_copies1647 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52726 := (publicBatchWrapper86_copies1647 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52727 := (publicBatchWrapper86_copies1647 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_856_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row856 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_856_14
  simp only [← c52725, ← c52726, ← c52727] at e_856_14
  have hr := e_856_14
  linear_combination hr

theorem publicBatchWrapper86_f16778 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 856 63) = a (.wire 10 75) * a (.virt 2189) := by
  have c52728 := (publicBatchWrapper86_copies1647 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52729 := (publicBatchWrapper86_copies1647 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52730 := (publicBatchWrapper86_copies1647 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_856_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row856 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_856_15
  simp only [← c52728, ← c52729, ← c52730] at e_856_15
  have hr := e_856_15
  linear_combination hr

theorem publicBatchWrapper86_f16779 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 856 67) = a (.wire 10 75) * a (.virt 2190) := by
  have c52731 := (publicBatchWrapper86_copies1647 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52732 := (publicBatchWrapper86_copies1647 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52733 := (publicBatchWrapper86_copies1647 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_856_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row856 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_856_16
  simp only [← c52731, ← c52732, ← c52733] at e_856_16
  have hr := e_856_16
  linear_combination hr

theorem publicBatchWrapper86_f16780 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 856 71) = a (.wire 10 75) * a (.virt 2191) := by
  have c52734 := (publicBatchWrapper86_copies1647 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52735 := (publicBatchWrapper86_copies1647 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c52736 := (publicBatchWrapper86_copies1648 a h).1
  have e_856_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row856 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_856_17
  simp only [← c52734, ← c52735, ← c52736] at e_856_17
  have hr := e_856_17
  linear_combination hr

theorem publicBatchWrapper86_f16781 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 856 75) = a (.wire 10 75) * a (.virt 2192) := by
  have c52737 := (publicBatchWrapper86_copies1648 a h).2.1
  have c52738 := (publicBatchWrapper86_copies1648 a h).2.2.1
  have c52739 := (publicBatchWrapper86_copies1648 a h).2.2.2.1
  have e_856_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row856 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_856_18
  simp only [← c52737, ← c52738, ← c52739] at e_856_18
  have hr := e_856_18
  linear_combination hr

theorem publicBatchWrapper86_f16782 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 856 79) = a (.wire 10 75) * a (.virt 2193) := by
  have c52740 := (publicBatchWrapper86_copies1648 a h).2.2.2.2.1
  have c52741 := (publicBatchWrapper86_copies1648 a h).2.2.2.2.2.1
  have c52742 := (publicBatchWrapper86_copies1648 a h).2.2.2.2.2.2.1
  have e_856_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row856 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_856_19
  simp only [← c52740, ← c52741, ← c52742] at e_856_19
  have hr := e_856_19
  linear_combination hr

theorem publicBatchWrapper86_f16783 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 857 3) = a (.wire 10 75) * a (.virt 2194) := by
  have c52743 := (publicBatchWrapper86_copies1648 a h).2.2.2.2.2.2.2.1
  have c52744 := (publicBatchWrapper86_copies1648 a h).2.2.2.2.2.2.2.2.1
  have c52745 := (publicBatchWrapper86_copies1648 a h).2.2.2.2.2.2.2.2.2.1
  have e_857_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row857 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_857_0
  simp only [← c52743, ← c52744, ← c52745] at e_857_0
  have hr := e_857_0
  linear_combination hr

theorem publicBatchWrapper86_f16784 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 857 7) = a (.wire 10 75) * a (.virt 2195) := by
  have c52746 := (publicBatchWrapper86_copies1648 a h).2.2.2.2.2.2.2.2.2.2.1
  have c52747 := (publicBatchWrapper86_copies1648 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c52748 := (publicBatchWrapper86_copies1648 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_857_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row857 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_857_1
  simp only [← c52746, ← c52747, ← c52748] at e_857_1
  have hr := e_857_1
  linear_combination hr

theorem publicBatchWrapper86_f16785 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 857 11) = a (.wire 10 75) * a (.virt 2196) := by
  have c52749 := (publicBatchWrapper86_copies1648 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52750 := (publicBatchWrapper86_copies1648 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52751 := (publicBatchWrapper86_copies1648 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_857_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row857 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_857_2
  simp only [← c52749, ← c52750, ← c52751] at e_857_2
  have hr := e_857_2
  linear_combination hr

theorem publicBatchWrapper86_f16786 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 857 15) = a (.wire 10 75) * a (.virt 2197) := by
  have c52752 := (publicBatchWrapper86_copies1648 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52753 := (publicBatchWrapper86_copies1648 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52754 := (publicBatchWrapper86_copies1648 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_857_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row857 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_857_3
  simp only [← c52752, ← c52753, ← c52754] at e_857_3
  have hr := e_857_3
  linear_combination hr

theorem publicBatchWrapper86_f16787 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 857 19) = a (.wire 10 75) * a (.virt 2198) := by
  have c52755 := (publicBatchWrapper86_copies1648 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52756 := (publicBatchWrapper86_copies1648 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52757 := (publicBatchWrapper86_copies1648 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_857_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row857 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_857_4
  simp only [← c52755, ← c52756, ← c52757] at e_857_4
  have hr := e_857_4
  linear_combination hr

theorem publicBatchWrapper86_f16788 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 857 23) = a (.wire 10 75) * a (.virt 2199) := by
  have c52758 := (publicBatchWrapper86_copies1648 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52759 := (publicBatchWrapper86_copies1648 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52760 := (publicBatchWrapper86_copies1648 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_857_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row857 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_857_5
  simp only [← c52758, ← c52759, ← c52760] at e_857_5
  have hr := e_857_5
  linear_combination hr

theorem publicBatchWrapper86_f16789 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 857 27) = a (.wire 10 75) * a (.virt 2200) := by
  have c52761 := (publicBatchWrapper86_copies1648 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52762 := (publicBatchWrapper86_copies1648 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52763 := (publicBatchWrapper86_copies1648 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_857_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row857 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_857_6
  simp only [← c52761, ← c52762, ← c52763] at e_857_6
  have hr := e_857_6
  linear_combination hr

theorem publicBatchWrapper86_f16790 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 857 31) = a (.wire 10 75) * a (.virt 2201) := by
  have c52764 := (publicBatchWrapper86_copies1648 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52765 := (publicBatchWrapper86_copies1648 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52766 := (publicBatchWrapper86_copies1648 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_857_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row857 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_857_7
  simp only [← c52764, ← c52765, ← c52766] at e_857_7
  have hr := e_857_7
  linear_combination hr

theorem publicBatchWrapper86_f16791 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 857 35) = a (.wire 12 31) * a (.virt 2370) := by
  have c52767 := (publicBatchWrapper86_copies1648 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c52768 := (publicBatchWrapper86_copies1649 a h).1
  have c52769 := (publicBatchWrapper86_copies1649 a h).2.1
  have e_857_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row857 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_857_8
  simp only [← c52767, ← c52768, ← c52769] at e_857_8
  have hr := e_857_8
  linear_combination hr

theorem publicBatchWrapper86_f16792 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 857 39) = a (.wire 12 31) * a (.virt 2371) := by
  have c52770 := (publicBatchWrapper86_copies1649 a h).2.2.1
  have c52771 := (publicBatchWrapper86_copies1649 a h).2.2.2.1
  have c52772 := (publicBatchWrapper86_copies1649 a h).2.2.2.2.1
  have e_857_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row857 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_857_9
  simp only [← c52770, ← c52771, ← c52772] at e_857_9
  have hr := e_857_9
  linear_combination hr

theorem publicBatchWrapper86_f16793 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 857 43) = a (.wire 12 31) * a (.virt 2372) := by
  have c52773 := (publicBatchWrapper86_copies1649 a h).2.2.2.2.2.1
  have c52774 := (publicBatchWrapper86_copies1649 a h).2.2.2.2.2.2.1
  have c52775 := (publicBatchWrapper86_copies1649 a h).2.2.2.2.2.2.2.1
  have e_857_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row857 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_857_10
  simp only [← c52773, ← c52774, ← c52775] at e_857_10
  have hr := e_857_10
  linear_combination hr

theorem publicBatchWrapper86_f16794 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 857 47) = a (.wire 12 31) * a (.virt 2373) := by
  have c52776 := (publicBatchWrapper86_copies1649 a h).2.2.2.2.2.2.2.2.1
  have c52777 := (publicBatchWrapper86_copies1649 a h).2.2.2.2.2.2.2.2.2.1
  have c52778 := (publicBatchWrapper86_copies1649 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_857_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row857 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_857_11
  simp only [← c52776, ← c52777, ← c52778] at e_857_11
  have hr := e_857_11
  linear_combination hr

theorem publicBatchWrapper86_f16795 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 857 51) = a (.wire 12 31) * a (.virt 2374) := by
  have c52779 := (publicBatchWrapper86_copies1649 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c52780 := (publicBatchWrapper86_copies1649 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52781 := (publicBatchWrapper86_copies1649 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_857_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row857 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_857_12
  simp only [← c52779, ← c52780, ← c52781] at e_857_12
  have hr := e_857_12
  linear_combination hr

theorem publicBatchWrapper86_f16796 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 857 55) = a (.wire 12 31) * a (.virt 2375) := by
  have c52782 := (publicBatchWrapper86_copies1649 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52783 := (publicBatchWrapper86_copies1649 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52784 := (publicBatchWrapper86_copies1649 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_857_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row857 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_857_13
  simp only [← c52782, ← c52783, ← c52784] at e_857_13
  have hr := e_857_13
  linear_combination hr

theorem publicBatchWrapper86_f16797 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 857 59) = a (.wire 12 31) * a (.virt 2376) := by
  have c52785 := (publicBatchWrapper86_copies1649 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52786 := (publicBatchWrapper86_copies1649 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52787 := (publicBatchWrapper86_copies1649 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_857_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row857 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_857_14
  simp only [← c52785, ← c52786, ← c52787] at e_857_14
  have hr := e_857_14
  linear_combination hr

theorem publicBatchWrapper86_f16798 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 857 63) = a (.wire 12 31) * a (.virt 2377) := by
  have c52788 := (publicBatchWrapper86_copies1649 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52789 := (publicBatchWrapper86_copies1649 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52790 := (publicBatchWrapper86_copies1649 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_857_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row857 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_857_15
  simp only [← c52788, ← c52789, ← c52790] at e_857_15
  have hr := e_857_15
  linear_combination hr

theorem publicBatchWrapper86_f16799 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 857 67) = a (.wire 12 31) * a (.virt 2378) := by
  have c52791 := (publicBatchWrapper86_copies1649 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52792 := (publicBatchWrapper86_copies1649 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52793 := (publicBatchWrapper86_copies1649 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_857_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row857 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_857_16
  simp only [← c52791, ← c52792, ← c52793] at e_857_16
  have hr := e_857_16
  linear_combination hr

theorem publicBatchWrapper86_f16800 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 857 71) = a (.wire 12 31) * a (.virt 2379) := by
  have c52794 := (publicBatchWrapper86_copies1649 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52795 := (publicBatchWrapper86_copies1649 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52796 := (publicBatchWrapper86_copies1649 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_857_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row857 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_857_17
  simp only [← c52794, ← c52795, ← c52796] at e_857_17
  have hr := e_857_17
  linear_combination hr

theorem publicBatchWrapper86_f16801 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 857 75) = a (.wire 12 31) * a (.virt 2380) := by
  have c52797 := (publicBatchWrapper86_copies1649 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52798 := (publicBatchWrapper86_copies1649 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52799 := (publicBatchWrapper86_copies1649 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_857_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row857 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_857_18
  simp only [← c52797, ← c52798, ← c52799] at e_857_18
  have hr := e_857_18
  linear_combination hr

theorem publicBatchWrapper86_f16802 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 857 79) = a (.wire 12 31) * a (.virt 2381) := by
  have c52800 := (publicBatchWrapper86_copies1650 a h).1
  have c52801 := (publicBatchWrapper86_copies1650 a h).2.1
  have c52802 := (publicBatchWrapper86_copies1650 a h).2.2.1
  have e_857_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row857 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_857_19
  simp only [← c52800, ← c52801, ← c52802] at e_857_19
  have hr := e_857_19
  linear_combination hr

theorem publicBatchWrapper86_f16803 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 858 3) = a (.wire 12 31) * a (.virt 2382) := by
  have c52803 := (publicBatchWrapper86_copies1650 a h).2.2.2.1
  have c52804 := (publicBatchWrapper86_copies1650 a h).2.2.2.2.1
  have c52805 := (publicBatchWrapper86_copies1650 a h).2.2.2.2.2.1
  have e_858_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row858 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_858_0
  simp only [← c52803, ← c52804, ← c52805] at e_858_0
  have hr := e_858_0
  linear_combination hr

theorem publicBatchWrapper86_f16804 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 858 7) = a (.wire 12 31) * a (.virt 2383) := by
  have c52806 := (publicBatchWrapper86_copies1650 a h).2.2.2.2.2.2.1
  have c52807 := (publicBatchWrapper86_copies1650 a h).2.2.2.2.2.2.2.1
  have c52808 := (publicBatchWrapper86_copies1650 a h).2.2.2.2.2.2.2.2.1
  have e_858_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row858 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_858_1
  simp only [← c52806, ← c52807, ← c52808] at e_858_1
  have hr := e_858_1
  linear_combination hr

theorem publicBatchWrapper86_f16805 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 858 11) = a (.wire 12 31) * a (.virt 2384) := by
  have c52809 := (publicBatchWrapper86_copies1650 a h).2.2.2.2.2.2.2.2.2.1
  have c52810 := (publicBatchWrapper86_copies1650 a h).2.2.2.2.2.2.2.2.2.2.1
  have c52811 := (publicBatchWrapper86_copies1650 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_858_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row858 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_858_2
  simp only [← c52809, ← c52810, ← c52811] at e_858_2
  have hr := e_858_2
  linear_combination hr

theorem publicBatchWrapper86_f16806 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 858 15) = a (.wire 12 31) * a (.virt 2385) := by
  have c52812 := (publicBatchWrapper86_copies1650 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52813 := (publicBatchWrapper86_copies1650 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52814 := (publicBatchWrapper86_copies1650 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_858_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row858 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_858_3
  simp only [← c52812, ← c52813, ← c52814] at e_858_3
  have hr := e_858_3
  linear_combination hr

theorem publicBatchWrapper86_f16807 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 858 19) = a (.wire 12 31) * a (.virt 2386) := by
  have c52815 := (publicBatchWrapper86_copies1650 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52816 := (publicBatchWrapper86_copies1650 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52817 := (publicBatchWrapper86_copies1650 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_858_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row858 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_858_4
  simp only [← c52815, ← c52816, ← c52817] at e_858_4
  have hr := e_858_4
  linear_combination hr

theorem publicBatchWrapper86_f16808 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 858 23) = a (.wire 12 31) * a (.virt 2387) := by
  have c52818 := (publicBatchWrapper86_copies1650 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52819 := (publicBatchWrapper86_copies1650 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52820 := (publicBatchWrapper86_copies1650 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_858_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row858 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_858_5
  simp only [← c52818, ← c52819, ← c52820] at e_858_5
  have hr := e_858_5
  linear_combination hr

theorem publicBatchWrapper86_f16809 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 858 27) = a (.wire 12 31) * a (.virt 2388) := by
  have c52821 := (publicBatchWrapper86_copies1650 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52822 := (publicBatchWrapper86_copies1650 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52823 := (publicBatchWrapper86_copies1650 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_858_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row858 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_858_6
  simp only [← c52821, ← c52822, ← c52823] at e_858_6
  have hr := e_858_6
  linear_combination hr

theorem publicBatchWrapper86_f16810 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 858 31) = a (.wire 12 31) * a (.virt 2389) := by
  have c52824 := (publicBatchWrapper86_copies1650 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52825 := (publicBatchWrapper86_copies1650 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52826 := (publicBatchWrapper86_copies1650 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_858_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row858 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_858_7
  simp only [← c52824, ← c52825, ← c52826] at e_858_7
  have hr := e_858_7
  linear_combination hr

theorem publicBatchWrapper86_f16811 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 858 35) = a (.wire 12 31) * a (.virt 2390) := by
  have c52827 := (publicBatchWrapper86_copies1650 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52828 := (publicBatchWrapper86_copies1650 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52829 := (publicBatchWrapper86_copies1650 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_858_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row858 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_858_8
  simp only [← c52827, ← c52828, ← c52829] at e_858_8
  have hr := e_858_8
  linear_combination hr

theorem publicBatchWrapper86_f16812 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 858 39) = a (.wire 12 31) * a (.virt 2391) := by
  have c52830 := (publicBatchWrapper86_copies1650 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52831 := (publicBatchWrapper86_copies1650 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c52832 := (publicBatchWrapper86_copies1651 a h).1
  have e_858_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row858 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_858_9
  simp only [← c52830, ← c52831, ← c52832] at e_858_9
  have hr := e_858_9
  linear_combination hr

theorem publicBatchWrapper86_f16813 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 858 43) = a (.wire 12 31) * a (.virt 2392) := by
  have c52833 := (publicBatchWrapper86_copies1651 a h).2.1
  have c52834 := (publicBatchWrapper86_copies1651 a h).2.2.1
  have c52835 := (publicBatchWrapper86_copies1651 a h).2.2.2.1
  have e_858_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row858 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_858_10
  simp only [← c52833, ← c52834, ← c52835] at e_858_10
  have hr := e_858_10
  linear_combination hr

theorem publicBatchWrapper86_f16814 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 858 47) = a (.wire 12 31) * a (.virt 2393) := by
  have c52836 := (publicBatchWrapper86_copies1651 a h).2.2.2.2.1
  have c52837 := (publicBatchWrapper86_copies1651 a h).2.2.2.2.2.1
  have c52838 := (publicBatchWrapper86_copies1651 a h).2.2.2.2.2.2.1
  have e_858_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row858 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_858_11
  simp only [← c52836, ← c52837, ← c52838] at e_858_11
  have hr := e_858_11
  linear_combination hr

theorem publicBatchWrapper86_f16815 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 858 51) = a (.wire 12 31) * a (.virt 2394) := by
  have c52839 := (publicBatchWrapper86_copies1651 a h).2.2.2.2.2.2.2.1
  have c52840 := (publicBatchWrapper86_copies1651 a h).2.2.2.2.2.2.2.2.1
  have c52841 := (publicBatchWrapper86_copies1651 a h).2.2.2.2.2.2.2.2.2.1
  have e_858_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row858 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_858_12
  simp only [← c52839, ← c52840, ← c52841] at e_858_12
  have hr := e_858_12
  linear_combination hr

theorem publicBatchWrapper86_f16816 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 858 55) = a (.wire 12 31) * a (.virt 2395) := by
  have c52842 := (publicBatchWrapper86_copies1651 a h).2.2.2.2.2.2.2.2.2.2.1
  have c52843 := (publicBatchWrapper86_copies1651 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c52844 := (publicBatchWrapper86_copies1651 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_858_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row858 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_858_13
  simp only [← c52842, ← c52843, ← c52844] at e_858_13
  have hr := e_858_13
  linear_combination hr

theorem publicBatchWrapper86_f16817 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 858 59) = a (.wire 12 31) * a (.virt 2396) := by
  have c52845 := (publicBatchWrapper86_copies1651 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52846 := (publicBatchWrapper86_copies1651 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52847 := (publicBatchWrapper86_copies1651 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_858_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row858 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_858_14
  simp only [← c52845, ← c52846, ← c52847] at e_858_14
  have hr := e_858_14
  linear_combination hr

theorem publicBatchWrapper86_f16818 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 858 63) = a (.wire 12 31) * a (.virt 2397) := by
  have c52848 := (publicBatchWrapper86_copies1651 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52849 := (publicBatchWrapper86_copies1651 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52850 := (publicBatchWrapper86_copies1651 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_858_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row858 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_858_15
  simp only [← c52848, ← c52849, ← c52850] at e_858_15
  have hr := e_858_15
  linear_combination hr

theorem publicBatchWrapper86_f16819 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 858 67) = a (.wire 12 31) * a (.virt 2398) := by
  have c52851 := (publicBatchWrapper86_copies1651 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52852 := (publicBatchWrapper86_copies1651 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52853 := (publicBatchWrapper86_copies1651 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_858_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row858 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_858_16
  simp only [← c52851, ← c52852, ← c52853] at e_858_16
  have hr := e_858_16
  linear_combination hr

theorem publicBatchWrapper86_f16820 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 858 71) = a (.wire 12 31) * a (.virt 2399) := by
  have c52854 := (publicBatchWrapper86_copies1651 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52855 := (publicBatchWrapper86_copies1651 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52856 := (publicBatchWrapper86_copies1651 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_858_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row858 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_858_17
  simp only [← c52854, ← c52855, ← c52856] at e_858_17
  have hr := e_858_17
  linear_combination hr

theorem publicBatchWrapper86_f16821 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 858 75) = a (.wire 12 31) * a (.virt 2400) := by
  have c52857 := (publicBatchWrapper86_copies1651 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52858 := (publicBatchWrapper86_copies1651 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52859 := (publicBatchWrapper86_copies1651 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_858_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row858 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_858_18
  simp only [← c52857, ← c52858, ← c52859] at e_858_18
  have hr := e_858_18
  linear_combination hr

theorem publicBatchWrapper86_f16822 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 858 79) = a (.wire 12 31) * a (.virt 2401) := by
  have c52860 := (publicBatchWrapper86_copies1651 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52861 := (publicBatchWrapper86_copies1651 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52862 := (publicBatchWrapper86_copies1651 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_858_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row858 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_858_19
  simp only [← c52860, ← c52861, ← c52862] at e_858_19
  have hr := e_858_19
  linear_combination hr

theorem publicBatchWrapper86_f16823 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 859 3) = a (.wire 12 67) * a (.virt 2570) := by
  have c52863 := (publicBatchWrapper86_copies1651 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c52864 := (publicBatchWrapper86_copies1652 a h).1
  have c52865 := (publicBatchWrapper86_copies1652 a h).2.1
  have e_859_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row859 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_859_0
  simp only [← c52863, ← c52864, ← c52865] at e_859_0
  have hr := e_859_0
  linear_combination hr

theorem publicBatchWrapper86_f16824 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 859 7) = a (.wire 12 67) * a (.virt 2571) := by
  have c52866 := (publicBatchWrapper86_copies1652 a h).2.2.1
  have c52867 := (publicBatchWrapper86_copies1652 a h).2.2.2.1
  have c52868 := (publicBatchWrapper86_copies1652 a h).2.2.2.2.1
  have e_859_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row859 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_859_1
  simp only [← c52866, ← c52867, ← c52868] at e_859_1
  have hr := e_859_1
  linear_combination hr

theorem publicBatchWrapper86_f16825 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 859 11) = a (.wire 12 67) * a (.virt 2572) := by
  have c52869 := (publicBatchWrapper86_copies1652 a h).2.2.2.2.2.1
  have c52870 := (publicBatchWrapper86_copies1652 a h).2.2.2.2.2.2.1
  have c52871 := (publicBatchWrapper86_copies1652 a h).2.2.2.2.2.2.2.1
  have e_859_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row859 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_859_2
  simp only [← c52869, ← c52870, ← c52871] at e_859_2
  have hr := e_859_2
  linear_combination hr

theorem publicBatchWrapper86_f16826 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 859 15) = a (.wire 12 67) * a (.virt 2573) := by
  have c52872 := (publicBatchWrapper86_copies1652 a h).2.2.2.2.2.2.2.2.1
  have c52873 := (publicBatchWrapper86_copies1652 a h).2.2.2.2.2.2.2.2.2.1
  have c52874 := (publicBatchWrapper86_copies1652 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_859_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row859 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_859_3
  simp only [← c52872, ← c52873, ← c52874] at e_859_3
  have hr := e_859_3
  linear_combination hr

theorem publicBatchWrapper86_f16827 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 859 19) = a (.wire 12 67) * a (.virt 2574) := by
  have c52875 := (publicBatchWrapper86_copies1652 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c52876 := (publicBatchWrapper86_copies1652 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52877 := (publicBatchWrapper86_copies1652 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_859_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row859 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_859_4
  simp only [← c52875, ← c52876, ← c52877] at e_859_4
  have hr := e_859_4
  linear_combination hr

theorem publicBatchWrapper86_f16828 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 859 23) = a (.wire 12 67) * a (.virt 2575) := by
  have c52878 := (publicBatchWrapper86_copies1652 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52879 := (publicBatchWrapper86_copies1652 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52880 := (publicBatchWrapper86_copies1652 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_859_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row859 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_859_5
  simp only [← c52878, ← c52879, ← c52880] at e_859_5
  have hr := e_859_5
  linear_combination hr

theorem publicBatchWrapper86_f16829 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 859 27) = a (.wire 12 67) * a (.virt 2576) := by
  have c52881 := (publicBatchWrapper86_copies1652 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52882 := (publicBatchWrapper86_copies1652 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52883 := (publicBatchWrapper86_copies1652 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_859_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row859 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_859_6
  simp only [← c52881, ← c52882, ← c52883] at e_859_6
  have hr := e_859_6
  linear_combination hr

theorem publicBatchWrapper86_f16830 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 859 31) = a (.wire 12 67) * a (.virt 2577) := by
  have c52884 := (publicBatchWrapper86_copies1652 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52885 := (publicBatchWrapper86_copies1652 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52886 := (publicBatchWrapper86_copies1652 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_859_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row859 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_859_7
  simp only [← c52884, ← c52885, ← c52886] at e_859_7
  have hr := e_859_7
  linear_combination hr

theorem publicBatchWrapper86_f16831 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 859 35) = a (.wire 12 67) * a (.virt 2578) := by
  have c52887 := (publicBatchWrapper86_copies1652 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52888 := (publicBatchWrapper86_copies1652 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52889 := (publicBatchWrapper86_copies1652 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_859_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row859 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_859_8
  simp only [← c52887, ← c52888, ← c52889] at e_859_8
  have hr := e_859_8
  linear_combination hr

theorem publicBatchWrapper86_f16832 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 859 39) = a (.wire 12 67) * a (.virt 2579) := by
  have c52890 := (publicBatchWrapper86_copies1652 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52891 := (publicBatchWrapper86_copies1652 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52892 := (publicBatchWrapper86_copies1652 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_859_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row859 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_859_9
  simp only [← c52890, ← c52891, ← c52892] at e_859_9
  have hr := e_859_9
  linear_combination hr

theorem publicBatchWrapper86_f16833 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 859 43) = a (.wire 12 67) * a (.virt 2580) := by
  have c52893 := (publicBatchWrapper86_copies1652 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52894 := (publicBatchWrapper86_copies1652 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52895 := (publicBatchWrapper86_copies1652 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_859_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row859 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_859_10
  simp only [← c52893, ← c52894, ← c52895] at e_859_10
  have hr := e_859_10
  linear_combination hr

theorem publicBatchWrapper86_f16834 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 859 47) = a (.wire 12 67) * a (.virt 2581) := by
  have c52896 := (publicBatchWrapper86_copies1653 a h).1
  have c52897 := (publicBatchWrapper86_copies1653 a h).2.1
  have c52898 := (publicBatchWrapper86_copies1653 a h).2.2.1
  have e_859_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row859 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_859_11
  simp only [← c52896, ← c52897, ← c52898] at e_859_11
  have hr := e_859_11
  linear_combination hr

theorem publicBatchWrapper86_f16835 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 859 51) = a (.wire 12 67) * a (.virt 2582) := by
  have c52899 := (publicBatchWrapper86_copies1653 a h).2.2.2.1
  have c52900 := (publicBatchWrapper86_copies1653 a h).2.2.2.2.1
  have c52901 := (publicBatchWrapper86_copies1653 a h).2.2.2.2.2.1
  have e_859_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row859 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_859_12
  simp only [← c52899, ← c52900, ← c52901] at e_859_12
  have hr := e_859_12
  linear_combination hr

theorem publicBatchWrapper86_f16836 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 859 55) = a (.wire 12 67) * a (.virt 2583) := by
  have c52902 := (publicBatchWrapper86_copies1653 a h).2.2.2.2.2.2.1
  have c52903 := (publicBatchWrapper86_copies1653 a h).2.2.2.2.2.2.2.1
  have c52904 := (publicBatchWrapper86_copies1653 a h).2.2.2.2.2.2.2.2.1
  have e_859_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row859 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_859_13
  simp only [← c52902, ← c52903, ← c52904] at e_859_13
  have hr := e_859_13
  linear_combination hr

theorem publicBatchWrapper86_f16837 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 859 59) = a (.wire 12 67) * a (.virt 2584) := by
  have c52905 := (publicBatchWrapper86_copies1653 a h).2.2.2.2.2.2.2.2.2.1
  have c52906 := (publicBatchWrapper86_copies1653 a h).2.2.2.2.2.2.2.2.2.2.1
  have c52907 := (publicBatchWrapper86_copies1653 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_859_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row859 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_859_14
  simp only [← c52905, ← c52906, ← c52907] at e_859_14
  have hr := e_859_14
  linear_combination hr

theorem publicBatchWrapper86_f16838 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 859 63) = a (.wire 12 67) * a (.virt 2585) := by
  have c52908 := (publicBatchWrapper86_copies1653 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52909 := (publicBatchWrapper86_copies1653 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52910 := (publicBatchWrapper86_copies1653 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_859_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row859 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_859_15
  simp only [← c52908, ← c52909, ← c52910] at e_859_15
  have hr := e_859_15
  linear_combination hr

theorem publicBatchWrapper86_f16839 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 859 67) = a (.wire 12 67) * a (.virt 2586) := by
  have c52911 := (publicBatchWrapper86_copies1653 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52912 := (publicBatchWrapper86_copies1653 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52913 := (publicBatchWrapper86_copies1653 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_859_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row859 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_859_16
  simp only [← c52911, ← c52912, ← c52913] at e_859_16
  have hr := e_859_16
  linear_combination hr

theorem publicBatchWrapper86_f16840 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 859 71) = a (.wire 12 67) * a (.virt 2587) := by
  have c52914 := (publicBatchWrapper86_copies1653 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52915 := (publicBatchWrapper86_copies1653 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52916 := (publicBatchWrapper86_copies1653 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_859_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row859 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_859_17
  simp only [← c52914, ← c52915, ← c52916] at e_859_17
  have hr := e_859_17
  linear_combination hr

theorem publicBatchWrapper86_f16841 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 859 75) = a (.wire 12 67) * a (.virt 2588) := by
  have c52917 := (publicBatchWrapper86_copies1653 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52918 := (publicBatchWrapper86_copies1653 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52919 := (publicBatchWrapper86_copies1653 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_859_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row859 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_859_18
  simp only [← c52917, ← c52918, ← c52919] at e_859_18
  have hr := e_859_18
  linear_combination hr

theorem publicBatchWrapper86_f16842 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 859 79) = a (.wire 12 67) * a (.virt 2589) := by
  have c52920 := (publicBatchWrapper86_copies1653 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52921 := (publicBatchWrapper86_copies1653 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52922 := (publicBatchWrapper86_copies1653 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_859_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row859 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_859_19
  simp only [← c52920, ← c52921, ← c52922] at e_859_19
  have hr := e_859_19
  linear_combination hr

theorem publicBatchWrapper86_f16843 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 860 3) = a (.wire 12 67) * a (.virt 2590) := by
  have c52923 := (publicBatchWrapper86_copies1653 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52924 := (publicBatchWrapper86_copies1653 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52925 := (publicBatchWrapper86_copies1653 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_860_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row860 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_860_0
  simp only [← c52923, ← c52924, ← c52925] at e_860_0
  have hr := e_860_0
  linear_combination hr

theorem publicBatchWrapper86_f16844 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 860 7) = a (.wire 12 67) * a (.virt 2591) := by
  have c52926 := (publicBatchWrapper86_copies1653 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52927 := (publicBatchWrapper86_copies1653 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c52928 := (publicBatchWrapper86_copies1654 a h).1
  have e_860_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row860 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_860_1
  simp only [← c52926, ← c52927, ← c52928] at e_860_1
  have hr := e_860_1
  linear_combination hr

theorem publicBatchWrapper86_f16845 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 860 11) = a (.wire 12 67) * a (.virt 2592) := by
  have c52929 := (publicBatchWrapper86_copies1654 a h).2.1
  have c52930 := (publicBatchWrapper86_copies1654 a h).2.2.1
  have c52931 := (publicBatchWrapper86_copies1654 a h).2.2.2.1
  have e_860_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row860 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_860_2
  simp only [← c52929, ← c52930, ← c52931] at e_860_2
  have hr := e_860_2
  linear_combination hr

theorem publicBatchWrapper86_f16846 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 860 15) = a (.wire 12 67) * a (.virt 2593) := by
  have c52932 := (publicBatchWrapper86_copies1654 a h).2.2.2.2.1
  have c52933 := (publicBatchWrapper86_copies1654 a h).2.2.2.2.2.1
  have c52934 := (publicBatchWrapper86_copies1654 a h).2.2.2.2.2.2.1
  have e_860_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row860 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_860_3
  simp only [← c52932, ← c52933, ← c52934] at e_860_3
  have hr := e_860_3
  linear_combination hr

theorem publicBatchWrapper86_f16847 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 860 19) = a (.wire 12 67) * a (.virt 2594) := by
  have c52935 := (publicBatchWrapper86_copies1654 a h).2.2.2.2.2.2.2.1
  have c52936 := (publicBatchWrapper86_copies1654 a h).2.2.2.2.2.2.2.2.1
  have c52937 := (publicBatchWrapper86_copies1654 a h).2.2.2.2.2.2.2.2.2.1
  have e_860_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row860 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_860_4
  simp only [← c52935, ← c52936, ← c52937] at e_860_4
  have hr := e_860_4
  linear_combination hr

theorem publicBatchWrapper86_f16848 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 860 23) = a (.wire 12 67) * a (.virt 2595) := by
  have c52938 := (publicBatchWrapper86_copies1654 a h).2.2.2.2.2.2.2.2.2.2.1
  have c52939 := (publicBatchWrapper86_copies1654 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c52940 := (publicBatchWrapper86_copies1654 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_860_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row860 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_860_5
  simp only [← c52938, ← c52939, ← c52940] at e_860_5
  have hr := e_860_5
  linear_combination hr

theorem publicBatchWrapper86_f16849 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 860 27) = a (.wire 12 67) * a (.virt 2596) := by
  have c52941 := (publicBatchWrapper86_copies1654 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52942 := (publicBatchWrapper86_copies1654 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52943 := (publicBatchWrapper86_copies1654 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_860_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row860 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_860_6
  simp only [← c52941, ← c52942, ← c52943] at e_860_6
  have hr := e_860_6
  linear_combination hr

theorem publicBatchWrapper86_f16850 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 860 31) = a (.wire 12 67) * a (.virt 2597) := by
  have c52944 := (publicBatchWrapper86_copies1654 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52945 := (publicBatchWrapper86_copies1654 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52946 := (publicBatchWrapper86_copies1654 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_860_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row860 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_860_7
  simp only [← c52944, ← c52945, ← c52946] at e_860_7
  have hr := e_860_7
  linear_combination hr

theorem publicBatchWrapper86_f16851 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 860 35) = a (.wire 12 67) * a (.virt 2598) := by
  have c52947 := (publicBatchWrapper86_copies1654 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52948 := (publicBatchWrapper86_copies1654 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52949 := (publicBatchWrapper86_copies1654 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_860_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row860 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_860_8
  simp only [← c52947, ← c52948, ← c52949] at e_860_8
  have hr := e_860_8
  linear_combination hr

theorem publicBatchWrapper86_f16852 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 860 39) = a (.wire 12 67) * a (.virt 2599) := by
  have c52950 := (publicBatchWrapper86_copies1654 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52951 := (publicBatchWrapper86_copies1654 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52952 := (publicBatchWrapper86_copies1654 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_860_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row860 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_860_9
  simp only [← c52950, ← c52951, ← c52952] at e_860_9
  have hr := e_860_9
  linear_combination hr

theorem publicBatchWrapper86_f16853 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 860 43) = a (.wire 12 67) * a (.virt 2600) := by
  have c52953 := (publicBatchWrapper86_copies1654 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52954 := (publicBatchWrapper86_copies1654 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52955 := (publicBatchWrapper86_copies1654 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_860_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row860 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_860_10
  simp only [← c52953, ← c52954, ← c52955] at e_860_10
  have hr := e_860_10
  linear_combination hr

theorem publicBatchWrapper86_f16854 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 860 47) = a (.wire 12 67) * a (.virt 2601) := by
  have c52956 := (publicBatchWrapper86_copies1654 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52957 := (publicBatchWrapper86_copies1654 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52958 := (publicBatchWrapper86_copies1654 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_860_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row860 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_860_11
  simp only [← c52956, ← c52957, ← c52958] at e_860_11
  have hr := e_860_11
  linear_combination hr

theorem publicBatchWrapper86_f16855 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 860 51) = a (.wire 15 23) * a (.virt 2770) := by
  have c52959 := (publicBatchWrapper86_copies1654 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c52960 := (publicBatchWrapper86_copies1655 a h).1
  have c52961 := (publicBatchWrapper86_copies1655 a h).2.1
  have e_860_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row860 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_860_12
  simp only [← c52959, ← c52960, ← c52961] at e_860_12
  have hr := e_860_12
  linear_combination hr

theorem publicBatchWrapper86_f16856 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 860 55) = a (.wire 15 23) * a (.virt 2771) := by
  have c52962 := (publicBatchWrapper86_copies1655 a h).2.2.1
  have c52963 := (publicBatchWrapper86_copies1655 a h).2.2.2.1
  have c52964 := (publicBatchWrapper86_copies1655 a h).2.2.2.2.1
  have e_860_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row860 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_860_13
  simp only [← c52962, ← c52963, ← c52964] at e_860_13
  have hr := e_860_13
  linear_combination hr

theorem publicBatchWrapper86_f16857 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 860 59) = a (.wire 15 23) * a (.virt 2772) := by
  have c52965 := (publicBatchWrapper86_copies1655 a h).2.2.2.2.2.1
  have c52966 := (publicBatchWrapper86_copies1655 a h).2.2.2.2.2.2.1
  have c52967 := (publicBatchWrapper86_copies1655 a h).2.2.2.2.2.2.2.1
  have e_860_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row860 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_860_14
  simp only [← c52965, ← c52966, ← c52967] at e_860_14
  have hr := e_860_14
  linear_combination hr

theorem publicBatchWrapper86_f16858 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 860 63) = a (.wire 15 23) * a (.virt 2773) := by
  have c52968 := (publicBatchWrapper86_copies1655 a h).2.2.2.2.2.2.2.2.1
  have c52969 := (publicBatchWrapper86_copies1655 a h).2.2.2.2.2.2.2.2.2.1
  have c52970 := (publicBatchWrapper86_copies1655 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_860_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row860 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_860_15
  simp only [← c52968, ← c52969, ← c52970] at e_860_15
  have hr := e_860_15
  linear_combination hr

theorem publicBatchWrapper86_f16859 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 860 67) = a (.wire 15 23) * a (.virt 2774) := by
  have c52971 := (publicBatchWrapper86_copies1655 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c52972 := (publicBatchWrapper86_copies1655 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52973 := (publicBatchWrapper86_copies1655 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_860_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row860 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_860_16
  simp only [← c52971, ← c52972, ← c52973] at e_860_16
  have hr := e_860_16
  linear_combination hr

theorem publicBatchWrapper86_f16860 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 860 71) = a (.wire 15 23) * a (.virt 2775) := by
  have c52974 := (publicBatchWrapper86_copies1655 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52975 := (publicBatchWrapper86_copies1655 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52976 := (publicBatchWrapper86_copies1655 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_860_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row860 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_860_17
  simp only [← c52974, ← c52975, ← c52976] at e_860_17
  have hr := e_860_17
  linear_combination hr

theorem publicBatchWrapper86_f16861 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 860 75) = a (.wire 15 23) * a (.virt 2776) := by
  have c52977 := (publicBatchWrapper86_copies1655 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52978 := (publicBatchWrapper86_copies1655 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52979 := (publicBatchWrapper86_copies1655 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_860_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row860 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_860_18
  simp only [← c52977, ← c52978, ← c52979] at e_860_18
  have hr := e_860_18
  linear_combination hr

theorem publicBatchWrapper86_f16862 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 860 79) = a (.wire 15 23) * a (.virt 2777) := by
  have c52980 := (publicBatchWrapper86_copies1655 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52981 := (publicBatchWrapper86_copies1655 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52982 := (publicBatchWrapper86_copies1655 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_860_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row860 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_860_19
  simp only [← c52980, ← c52981, ← c52982] at e_860_19
  have hr := e_860_19
  linear_combination hr

theorem publicBatchWrapper86_f16863 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 861 3) = a (.wire 15 23) * a (.virt 2778) := by
  have c52983 := (publicBatchWrapper86_copies1655 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52984 := (publicBatchWrapper86_copies1655 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52985 := (publicBatchWrapper86_copies1655 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_861_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row861 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_861_0
  simp only [← c52983, ← c52984, ← c52985] at e_861_0
  have hr := e_861_0
  linear_combination hr

theorem publicBatchWrapper86_f16864 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 861 7) = a (.wire 15 23) * a (.virt 2779) := by
  have c52986 := (publicBatchWrapper86_copies1655 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52987 := (publicBatchWrapper86_copies1655 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52988 := (publicBatchWrapper86_copies1655 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_861_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row861 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_861_1
  simp only [← c52986, ← c52987, ← c52988] at e_861_1
  have hr := e_861_1
  linear_combination hr

theorem publicBatchWrapper86_f16865 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 861 11) = a (.wire 15 23) * a (.virt 2780) := by
  have c52989 := (publicBatchWrapper86_copies1655 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52990 := (publicBatchWrapper86_copies1655 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52991 := (publicBatchWrapper86_copies1655 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_861_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row861 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_861_2
  simp only [← c52989, ← c52990, ← c52991] at e_861_2
  have hr := e_861_2
  linear_combination hr

theorem publicBatchWrapper86_f16866 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 861 15) = a (.wire 15 23) * a (.virt 2781) := by
  have c52992 := (publicBatchWrapper86_copies1656 a h).1
  have c52993 := (publicBatchWrapper86_copies1656 a h).2.1
  have c52994 := (publicBatchWrapper86_copies1656 a h).2.2.1
  have e_861_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row861 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_861_3
  simp only [← c52992, ← c52993, ← c52994] at e_861_3
  have hr := e_861_3
  linear_combination hr

theorem publicBatchWrapper86_f16867 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 861 19) = a (.wire 15 23) * a (.virt 2782) := by
  have c52995 := (publicBatchWrapper86_copies1656 a h).2.2.2.1
  have c52996 := (publicBatchWrapper86_copies1656 a h).2.2.2.2.1
  have c52997 := (publicBatchWrapper86_copies1656 a h).2.2.2.2.2.1
  have e_861_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row861 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_861_4
  simp only [← c52995, ← c52996, ← c52997] at e_861_4
  have hr := e_861_4
  linear_combination hr

theorem publicBatchWrapper86_f16868 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 861 23) = a (.wire 15 23) * a (.virt 2783) := by
  have c52998 := (publicBatchWrapper86_copies1656 a h).2.2.2.2.2.2.1
  have c52999 := (publicBatchWrapper86_copies1656 a h).2.2.2.2.2.2.2.1
  have c53000 := (publicBatchWrapper86_copies1656 a h).2.2.2.2.2.2.2.2.1
  have e_861_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row861 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_861_5
  simp only [← c52998, ← c52999, ← c53000] at e_861_5
  have hr := e_861_5
  linear_combination hr

theorem publicBatchWrapper86_f16869 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 861 27) = a (.wire 15 23) * a (.virt 2784) := by
  have c53001 := (publicBatchWrapper86_copies1656 a h).2.2.2.2.2.2.2.2.2.1
  have c53002 := (publicBatchWrapper86_copies1656 a h).2.2.2.2.2.2.2.2.2.2.1
  have c53003 := (publicBatchWrapper86_copies1656 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_861_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row861 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_861_6
  simp only [← c53001, ← c53002, ← c53003] at e_861_6
  have hr := e_861_6
  linear_combination hr

theorem publicBatchWrapper86_f16870 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 861 31) = a (.wire 15 23) * a (.virt 2785) := by
  have c53004 := (publicBatchWrapper86_copies1656 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53005 := (publicBatchWrapper86_copies1656 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53006 := (publicBatchWrapper86_copies1656 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_861_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row861 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_861_7
  simp only [← c53004, ← c53005, ← c53006] at e_861_7
  have hr := e_861_7
  linear_combination hr

theorem publicBatchWrapper86_f16871 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 861 35) = a (.wire 15 23) * a (.virt 2786) := by
  have c53007 := (publicBatchWrapper86_copies1656 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53008 := (publicBatchWrapper86_copies1656 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53009 := (publicBatchWrapper86_copies1656 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_861_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row861 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_861_8
  simp only [← c53007, ← c53008, ← c53009] at e_861_8
  have hr := e_861_8
  linear_combination hr

theorem publicBatchWrapper86_f16872 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 861 39) = a (.wire 15 23) * a (.virt 2787) := by
  have c53010 := (publicBatchWrapper86_copies1656 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53011 := (publicBatchWrapper86_copies1656 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53012 := (publicBatchWrapper86_copies1656 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_861_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row861 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_861_9
  simp only [← c53010, ← c53011, ← c53012] at e_861_9
  have hr := e_861_9
  linear_combination hr

theorem publicBatchWrapper86_f16873 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 861 43) = a (.wire 15 23) * a (.virt 2788) := by
  have c53013 := (publicBatchWrapper86_copies1656 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53014 := (publicBatchWrapper86_copies1656 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53015 := (publicBatchWrapper86_copies1656 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_861_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row861 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_861_10
  simp only [← c53013, ← c53014, ← c53015] at e_861_10
  have hr := e_861_10
  linear_combination hr

theorem publicBatchWrapper86_f16874 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 861 47) = a (.wire 15 23) * a (.virt 2789) := by
  have c53016 := (publicBatchWrapper86_copies1656 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53017 := (publicBatchWrapper86_copies1656 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53018 := (publicBatchWrapper86_copies1656 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_861_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row861 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_861_11
  simp only [← c53016, ← c53017, ← c53018] at e_861_11
  have hr := e_861_11
  linear_combination hr

theorem publicBatchWrapper86_f16875 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 861 51) = a (.wire 15 23) * a (.virt 2790) := by
  have c53019 := (publicBatchWrapper86_copies1656 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53020 := (publicBatchWrapper86_copies1656 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53021 := (publicBatchWrapper86_copies1656 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_861_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row861 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_861_12
  simp only [← c53019, ← c53020, ← c53021] at e_861_12
  have hr := e_861_12
  linear_combination hr

theorem publicBatchWrapper86_f16876 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 861 55) = a (.wire 15 23) * a (.virt 2791) := by
  have c53022 := (publicBatchWrapper86_copies1656 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53023 := (publicBatchWrapper86_copies1656 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c53024 := (publicBatchWrapper86_copies1657 a h).1
  have e_861_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row861 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_861_13
  simp only [← c53022, ← c53023, ← c53024] at e_861_13
  have hr := e_861_13
  linear_combination hr

theorem publicBatchWrapper86_f16877 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 861 59) = a (.wire 15 23) * a (.virt 2792) := by
  have c53025 := (publicBatchWrapper86_copies1657 a h).2.1
  have c53026 := (publicBatchWrapper86_copies1657 a h).2.2.1
  have c53027 := (publicBatchWrapper86_copies1657 a h).2.2.2.1
  have e_861_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row861 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_861_14
  simp only [← c53025, ← c53026, ← c53027] at e_861_14
  have hr := e_861_14
  linear_combination hr

theorem publicBatchWrapper86_f16878 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 861 63) = a (.wire 15 23) * a (.virt 2793) := by
  have c53028 := (publicBatchWrapper86_copies1657 a h).2.2.2.2.1
  have c53029 := (publicBatchWrapper86_copies1657 a h).2.2.2.2.2.1
  have c53030 := (publicBatchWrapper86_copies1657 a h).2.2.2.2.2.2.1
  have e_861_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row861 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_861_15
  simp only [← c53028, ← c53029, ← c53030] at e_861_15
  have hr := e_861_15
  linear_combination hr

theorem publicBatchWrapper86_f16879 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 861 67) = a (.wire 15 23) * a (.virt 2794) := by
  have c53031 := (publicBatchWrapper86_copies1657 a h).2.2.2.2.2.2.2.1
  have c53032 := (publicBatchWrapper86_copies1657 a h).2.2.2.2.2.2.2.2.1
  have c53033 := (publicBatchWrapper86_copies1657 a h).2.2.2.2.2.2.2.2.2.1
  have e_861_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row861 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_861_16
  simp only [← c53031, ← c53032, ← c53033] at e_861_16
  have hr := e_861_16
  linear_combination hr

theorem publicBatchWrapper86_f16880 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 861 71) = a (.wire 15 23) * a (.virt 2795) := by
  have c53034 := (publicBatchWrapper86_copies1657 a h).2.2.2.2.2.2.2.2.2.2.1
  have c53035 := (publicBatchWrapper86_copies1657 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c53036 := (publicBatchWrapper86_copies1657 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_861_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row861 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_861_17
  simp only [← c53034, ← c53035, ← c53036] at e_861_17
  have hr := e_861_17
  linear_combination hr

theorem publicBatchWrapper86_f16881 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 861 75) = a (.wire 15 23) * a (.virt 2796) := by
  have c53037 := (publicBatchWrapper86_copies1657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53038 := (publicBatchWrapper86_copies1657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53039 := (publicBatchWrapper86_copies1657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_861_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row861 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_861_18
  simp only [← c53037, ← c53038, ← c53039] at e_861_18
  have hr := e_861_18
  linear_combination hr

theorem publicBatchWrapper86_f16882 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 861 79) = a (.wire 15 23) * a (.virt 2797) := by
  have c53040 := (publicBatchWrapper86_copies1657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53041 := (publicBatchWrapper86_copies1657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53042 := (publicBatchWrapper86_copies1657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_861_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row861 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_861_19
  simp only [← c53040, ← c53041, ← c53042] at e_861_19
  have hr := e_861_19
  linear_combination hr

theorem publicBatchWrapper86_f16883 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 862 3) = a (.wire 15 23) * a (.virt 2798) := by
  have c53043 := (publicBatchWrapper86_copies1657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53044 := (publicBatchWrapper86_copies1657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53045 := (publicBatchWrapper86_copies1657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_862_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row862 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_862_0
  simp only [← c53043, ← c53044, ← c53045] at e_862_0
  have hr := e_862_0
  linear_combination hr

theorem publicBatchWrapper86_f16884 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 862 7) = a (.wire 15 23) * a (.virt 2799) := by
  have c53046 := (publicBatchWrapper86_copies1657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53047 := (publicBatchWrapper86_copies1657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53048 := (publicBatchWrapper86_copies1657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_862_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row862 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_862_1
  simp only [← c53046, ← c53047, ← c53048] at e_862_1
  have hr := e_862_1
  linear_combination hr

theorem publicBatchWrapper86_f16885 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 862 11) = a (.wire 15 23) * a (.virt 2800) := by
  have c53049 := (publicBatchWrapper86_copies1657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53050 := (publicBatchWrapper86_copies1657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53051 := (publicBatchWrapper86_copies1657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_862_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row862 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_862_2
  simp only [← c53049, ← c53050, ← c53051] at e_862_2
  have hr := e_862_2
  linear_combination hr

theorem publicBatchWrapper86_f16886 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 862 15) = a (.wire 15 23) * a (.virt 2801) := by
  have c53052 := (publicBatchWrapper86_copies1657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53053 := (publicBatchWrapper86_copies1657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53054 := (publicBatchWrapper86_copies1657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_862_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row862 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_862_3
  simp only [← c53052, ← c53053, ← c53054] at e_862_3
  have hr := e_862_3
  linear_combination hr

theorem publicBatchWrapper86_f16887 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 862 19) = a (.wire 15 59) * a (.virt 2970) := by
  have c53055 := (publicBatchWrapper86_copies1657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c53056 := (publicBatchWrapper86_copies1658 a h).1
  have c53057 := (publicBatchWrapper86_copies1658 a h).2.1
  have e_862_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row862 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_862_4
  simp only [← c53055, ← c53056, ← c53057] at e_862_4
  have hr := e_862_4
  linear_combination hr

theorem publicBatchWrapper86_f16888 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 862 23) = a (.wire 15 59) * a (.virt 2971) := by
  have c53058 := (publicBatchWrapper86_copies1658 a h).2.2.1
  have c53059 := (publicBatchWrapper86_copies1658 a h).2.2.2.1
  have c53060 := (publicBatchWrapper86_copies1658 a h).2.2.2.2.1
  have e_862_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row862 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_862_5
  simp only [← c53058, ← c53059, ← c53060] at e_862_5
  have hr := e_862_5
  linear_combination hr

theorem publicBatchWrapper86_f16889 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 862 27) = a (.wire 15 59) * a (.virt 2972) := by
  have c53061 := (publicBatchWrapper86_copies1658 a h).2.2.2.2.2.1
  have c53062 := (publicBatchWrapper86_copies1658 a h).2.2.2.2.2.2.1
  have c53063 := (publicBatchWrapper86_copies1658 a h).2.2.2.2.2.2.2.1
  have e_862_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row862 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_862_6
  simp only [← c53061, ← c53062, ← c53063] at e_862_6
  have hr := e_862_6
  linear_combination hr

theorem publicBatchWrapper86_f16890 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 862 31) = a (.wire 15 59) * a (.virt 2973) := by
  have c53064 := (publicBatchWrapper86_copies1658 a h).2.2.2.2.2.2.2.2.1
  have c53065 := (publicBatchWrapper86_copies1658 a h).2.2.2.2.2.2.2.2.2.1
  have c53066 := (publicBatchWrapper86_copies1658 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_862_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row862 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_862_7
  simp only [← c53064, ← c53065, ← c53066] at e_862_7
  have hr := e_862_7
  linear_combination hr

theorem publicBatchWrapper86_f16891 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 862 35) = a (.wire 15 59) * a (.virt 2974) := by
  have c53067 := (publicBatchWrapper86_copies1658 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c53068 := (publicBatchWrapper86_copies1658 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53069 := (publicBatchWrapper86_copies1658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_862_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row862 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_862_8
  simp only [← c53067, ← c53068, ← c53069] at e_862_8
  have hr := e_862_8
  linear_combination hr

theorem publicBatchWrapper86_f16892 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 862 39) = a (.wire 15 59) * a (.virt 2975) := by
  have c53070 := (publicBatchWrapper86_copies1658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53071 := (publicBatchWrapper86_copies1658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53072 := (publicBatchWrapper86_copies1658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_862_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row862 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_862_9
  simp only [← c53070, ← c53071, ← c53072] at e_862_9
  have hr := e_862_9
  linear_combination hr

theorem publicBatchWrapper86_f16893 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 862 43) = a (.wire 15 59) * a (.virt 2976) := by
  have c53073 := (publicBatchWrapper86_copies1658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53074 := (publicBatchWrapper86_copies1658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53075 := (publicBatchWrapper86_copies1658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_862_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row862 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_862_10
  simp only [← c53073, ← c53074, ← c53075] at e_862_10
  have hr := e_862_10
  linear_combination hr

theorem publicBatchWrapper86_f16894 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 862 47) = a (.wire 15 59) * a (.virt 2977) := by
  have c53076 := (publicBatchWrapper86_copies1658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53077 := (publicBatchWrapper86_copies1658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53078 := (publicBatchWrapper86_copies1658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_862_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row862 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_862_11
  simp only [← c53076, ← c53077, ← c53078] at e_862_11
  have hr := e_862_11
  linear_combination hr

theorem publicBatchWrapper86_f16895 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 862 51) = a (.wire 15 59) * a (.virt 2978) := by
  have c53079 := (publicBatchWrapper86_copies1658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53080 := (publicBatchWrapper86_copies1658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53081 := (publicBatchWrapper86_copies1658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_862_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row862 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_862_12
  simp only [← c53079, ← c53080, ← c53081] at e_862_12
  have hr := e_862_12
  linear_combination hr

theorem publicBatchWrapper86_f16896 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 862 55) = a (.wire 15 59) * a (.virt 2979) := by
  have c53082 := (publicBatchWrapper86_copies1658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53083 := (publicBatchWrapper86_copies1658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53084 := (publicBatchWrapper86_copies1658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_862_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row862 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_862_13
  simp only [← c53082, ← c53083, ← c53084] at e_862_13
  have hr := e_862_13
  linear_combination hr

theorem publicBatchWrapper86_f16897 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 862 59) = a (.wire 15 59) * a (.virt 2980) := by
  have c53085 := (publicBatchWrapper86_copies1658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53086 := (publicBatchWrapper86_copies1658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53087 := (publicBatchWrapper86_copies1658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_862_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row862 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_862_14
  simp only [← c53085, ← c53086, ← c53087] at e_862_14
  have hr := e_862_14
  linear_combination hr

theorem publicBatchWrapper86_f16898 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 862 63) = a (.wire 15 59) * a (.virt 2981) := by
  have c53088 := (publicBatchWrapper86_copies1659 a h).1
  have c53089 := (publicBatchWrapper86_copies1659 a h).2.1
  have c53090 := (publicBatchWrapper86_copies1659 a h).2.2.1
  have e_862_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row862 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_862_15
  simp only [← c53088, ← c53089, ← c53090] at e_862_15
  have hr := e_862_15
  linear_combination hr

theorem publicBatchWrapper86_f16899 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 862 67) = a (.wire 15 59) * a (.virt 2982) := by
  have c53091 := (publicBatchWrapper86_copies1659 a h).2.2.2.1
  have c53092 := (publicBatchWrapper86_copies1659 a h).2.2.2.2.1
  have c53093 := (publicBatchWrapper86_copies1659 a h).2.2.2.2.2.1
  have e_862_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row862 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_862_16
  simp only [← c53091, ← c53092, ← c53093] at e_862_16
  have hr := e_862_16
  linear_combination hr

theorem publicBatchWrapper86_f16900 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 862 71) = a (.wire 15 59) * a (.virt 2983) := by
  have c53094 := (publicBatchWrapper86_copies1659 a h).2.2.2.2.2.2.1
  have c53095 := (publicBatchWrapper86_copies1659 a h).2.2.2.2.2.2.2.1
  have c53096 := (publicBatchWrapper86_copies1659 a h).2.2.2.2.2.2.2.2.1
  have e_862_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row862 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_862_17
  simp only [← c53094, ← c53095, ← c53096] at e_862_17
  have hr := e_862_17
  linear_combination hr

theorem publicBatchWrapper86_f16901 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 862 75) = a (.wire 15 59) * a (.virt 2984) := by
  have c53097 := (publicBatchWrapper86_copies1659 a h).2.2.2.2.2.2.2.2.2.1
  have c53098 := (publicBatchWrapper86_copies1659 a h).2.2.2.2.2.2.2.2.2.2.1
  have c53099 := (publicBatchWrapper86_copies1659 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_862_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row862 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_862_18
  simp only [← c53097, ← c53098, ← c53099] at e_862_18
  have hr := e_862_18
  linear_combination hr

theorem publicBatchWrapper86_f16902 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 862 79) = a (.wire 15 59) * a (.virt 2985) := by
  have c53100 := (publicBatchWrapper86_copies1659 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53101 := (publicBatchWrapper86_copies1659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53102 := (publicBatchWrapper86_copies1659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_862_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row862 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_862_19
  simp only [← c53100, ← c53101, ← c53102] at e_862_19
  have hr := e_862_19
  linear_combination hr

theorem publicBatchWrapper86_f16903 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 863 3) = a (.wire 15 59) * a (.virt 2986) := by
  have c53103 := (publicBatchWrapper86_copies1659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53104 := (publicBatchWrapper86_copies1659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53105 := (publicBatchWrapper86_copies1659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_863_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row863 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_863_0
  simp only [← c53103, ← c53104, ← c53105] at e_863_0
  have hr := e_863_0
  linear_combination hr

theorem publicBatchWrapper86_f16904 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 863 7) = a (.wire 15 59) * a (.virt 2987) := by
  have c53106 := (publicBatchWrapper86_copies1659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53107 := (publicBatchWrapper86_copies1659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53108 := (publicBatchWrapper86_copies1659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_863_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row863 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_863_1
  simp only [← c53106, ← c53107, ← c53108] at e_863_1
  have hr := e_863_1
  linear_combination hr

theorem publicBatchWrapper86_f16905 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 863 11) = a (.wire 15 59) * a (.virt 2988) := by
  have c53109 := (publicBatchWrapper86_copies1659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53110 := (publicBatchWrapper86_copies1659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53111 := (publicBatchWrapper86_copies1659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_863_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row863 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_863_2
  simp only [← c53109, ← c53110, ← c53111] at e_863_2
  have hr := e_863_2
  linear_combination hr

theorem publicBatchWrapper86_f16906 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 863 15) = a (.wire 15 59) * a (.virt 2989) := by
  have c53112 := (publicBatchWrapper86_copies1659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53113 := (publicBatchWrapper86_copies1659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53114 := (publicBatchWrapper86_copies1659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_863_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row863 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_863_3
  simp only [← c53112, ← c53113, ← c53114] at e_863_3
  have hr := e_863_3
  linear_combination hr

theorem publicBatchWrapper86_f16907 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 863 19) = a (.wire 15 59) * a (.virt 2990) := by
  have c53115 := (publicBatchWrapper86_copies1659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53116 := (publicBatchWrapper86_copies1659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53117 := (publicBatchWrapper86_copies1659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_863_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row863 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_863_4
  simp only [← c53115, ← c53116, ← c53117] at e_863_4
  have hr := e_863_4
  linear_combination hr

theorem publicBatchWrapper86_f16908 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 863 23) = a (.wire 15 59) * a (.virt 2991) := by
  have c53118 := (publicBatchWrapper86_copies1659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53119 := (publicBatchWrapper86_copies1659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c53120 := (publicBatchWrapper86_copies1660 a h).1
  have e_863_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row863 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_863_5
  simp only [← c53118, ← c53119, ← c53120] at e_863_5
  have hr := e_863_5
  linear_combination hr

theorem publicBatchWrapper86_f16909 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 863 27) = a (.wire 15 59) * a (.virt 2992) := by
  have c53121 := (publicBatchWrapper86_copies1660 a h).2.1
  have c53122 := (publicBatchWrapper86_copies1660 a h).2.2.1
  have c53123 := (publicBatchWrapper86_copies1660 a h).2.2.2.1
  have e_863_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row863 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_863_6
  simp only [← c53121, ← c53122, ← c53123] at e_863_6
  have hr := e_863_6
  linear_combination hr

theorem publicBatchWrapper86_f16910 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 863 31) = a (.wire 15 59) * a (.virt 2993) := by
  have c53124 := (publicBatchWrapper86_copies1660 a h).2.2.2.2.1
  have c53125 := (publicBatchWrapper86_copies1660 a h).2.2.2.2.2.1
  have c53126 := (publicBatchWrapper86_copies1660 a h).2.2.2.2.2.2.1
  have e_863_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row863 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_863_7
  simp only [← c53124, ← c53125, ← c53126] at e_863_7
  have hr := e_863_7
  linear_combination hr

theorem publicBatchWrapper86_f16911 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 863 35) = a (.wire 15 59) * a (.virt 2994) := by
  have c53127 := (publicBatchWrapper86_copies1660 a h).2.2.2.2.2.2.2.1
  have c53128 := (publicBatchWrapper86_copies1660 a h).2.2.2.2.2.2.2.2.1
  have c53129 := (publicBatchWrapper86_copies1660 a h).2.2.2.2.2.2.2.2.2.1
  have e_863_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row863 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_863_8
  simp only [← c53127, ← c53128, ← c53129] at e_863_8
  have hr := e_863_8
  linear_combination hr

theorem publicBatchWrapper86_f16912 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 863 39) = a (.wire 15 59) * a (.virt 2995) := by
  have c53130 := (publicBatchWrapper86_copies1660 a h).2.2.2.2.2.2.2.2.2.2.1
  have c53131 := (publicBatchWrapper86_copies1660 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c53132 := (publicBatchWrapper86_copies1660 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_863_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row863 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_863_9
  simp only [← c53130, ← c53131, ← c53132] at e_863_9
  have hr := e_863_9
  linear_combination hr

theorem publicBatchWrapper86_f16913 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 863 43) = a (.wire 15 59) * a (.virt 2996) := by
  have c53133 := (publicBatchWrapper86_copies1660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53134 := (publicBatchWrapper86_copies1660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53135 := (publicBatchWrapper86_copies1660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_863_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row863 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_863_10
  simp only [← c53133, ← c53134, ← c53135] at e_863_10
  have hr := e_863_10
  linear_combination hr

theorem publicBatchWrapper86_f16914 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 863 47) = a (.wire 15 59) * a (.virt 2997) := by
  have c53136 := (publicBatchWrapper86_copies1660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53137 := (publicBatchWrapper86_copies1660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53138 := (publicBatchWrapper86_copies1660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_863_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row863 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_863_11
  simp only [← c53136, ← c53137, ← c53138] at e_863_11
  have hr := e_863_11
  linear_combination hr

theorem publicBatchWrapper86_f16915 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 863 51) = a (.wire 15 59) * a (.virt 2998) := by
  have c53139 := (publicBatchWrapper86_copies1660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53140 := (publicBatchWrapper86_copies1660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53141 := (publicBatchWrapper86_copies1660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_863_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row863 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_863_12
  simp only [← c53139, ← c53140, ← c53141] at e_863_12
  have hr := e_863_12
  linear_combination hr

theorem publicBatchWrapper86_f16916 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 863 55) = a (.wire 15 59) * a (.virt 2999) := by
  have c53142 := (publicBatchWrapper86_copies1660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53143 := (publicBatchWrapper86_copies1660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53144 := (publicBatchWrapper86_copies1660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_863_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row863 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_863_13
  simp only [← c53142, ← c53143, ← c53144] at e_863_13
  have hr := e_863_13
  linear_combination hr

theorem publicBatchWrapper86_f16917 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 863 59) = a (.wire 15 59) * a (.virt 3000) := by
  have c53145 := (publicBatchWrapper86_copies1660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53146 := (publicBatchWrapper86_copies1660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53147 := (publicBatchWrapper86_copies1660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_863_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row863 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_863_14
  simp only [← c53145, ← c53146, ← c53147] at e_863_14
  have hr := e_863_14
  linear_combination hr

theorem publicBatchWrapper86_f16918 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 863 63) = a (.wire 15 59) * a (.virt 3001) := by
  have c53148 := (publicBatchWrapper86_copies1660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53149 := (publicBatchWrapper86_copies1660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53150 := (publicBatchWrapper86_copies1660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_863_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row863 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_863_15
  simp only [← c53148, ← c53149, ← c53150] at e_863_15
  have hr := e_863_15
  linear_combination hr

theorem publicBatchWrapper86_f16919 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 863 67) = a (.wire 17 15) * a (.virt 3170) := by
  have c53151 := (publicBatchWrapper86_copies1660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c53152 := (publicBatchWrapper86_copies1661 a h).1
  have c53153 := (publicBatchWrapper86_copies1661 a h).2.1
  have e_863_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row863 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_863_16
  simp only [← c53151, ← c53152, ← c53153] at e_863_16
  have hr := e_863_16
  linear_combination hr

theorem publicBatchWrapper86_f16920 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 863 71) = a (.wire 17 15) * a (.virt 3171) := by
  have c53154 := (publicBatchWrapper86_copies1661 a h).2.2.1
  have c53155 := (publicBatchWrapper86_copies1661 a h).2.2.2.1
  have c53156 := (publicBatchWrapper86_copies1661 a h).2.2.2.2.1
  have e_863_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row863 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_863_17
  simp only [← c53154, ← c53155, ← c53156] at e_863_17
  have hr := e_863_17
  linear_combination hr

theorem publicBatchWrapper86_f16921 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 863 75) = a (.wire 17 15) * a (.virt 3172) := by
  have c53157 := (publicBatchWrapper86_copies1661 a h).2.2.2.2.2.1
  have c53158 := (publicBatchWrapper86_copies1661 a h).2.2.2.2.2.2.1
  have c53159 := (publicBatchWrapper86_copies1661 a h).2.2.2.2.2.2.2.1
  have e_863_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row863 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_863_18
  simp only [← c53157, ← c53158, ← c53159] at e_863_18
  have hr := e_863_18
  linear_combination hr

theorem publicBatchWrapper86_f16922 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 863 79) = a (.wire 17 15) * a (.virt 3173) := by
  have c53160 := (publicBatchWrapper86_copies1661 a h).2.2.2.2.2.2.2.2.1
  have c53161 := (publicBatchWrapper86_copies1661 a h).2.2.2.2.2.2.2.2.2.1
  have c53162 := (publicBatchWrapper86_copies1661 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_863_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row863 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_863_19
  simp only [← c53160, ← c53161, ← c53162] at e_863_19
  have hr := e_863_19
  linear_combination hr

theorem publicBatchWrapper86_f16923 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 864 3) = a (.wire 17 15) * a (.virt 3174) := by
  have c53163 := (publicBatchWrapper86_copies1661 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c53164 := (publicBatchWrapper86_copies1661 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53165 := (publicBatchWrapper86_copies1661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_864_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row864 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_864_0
  simp only [← c53163, ← c53164, ← c53165] at e_864_0
  have hr := e_864_0
  linear_combination hr

theorem publicBatchWrapper86_f16924 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 864 7) = a (.wire 17 15) * a (.virt 3175) := by
  have c53166 := (publicBatchWrapper86_copies1661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53167 := (publicBatchWrapper86_copies1661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53168 := (publicBatchWrapper86_copies1661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_864_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row864 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_864_1
  simp only [← c53166, ← c53167, ← c53168] at e_864_1
  have hr := e_864_1
  linear_combination hr

theorem publicBatchWrapper86_f16925 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 864 11) = a (.wire 17 15) * a (.virt 3176) := by
  have c53169 := (publicBatchWrapper86_copies1661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53170 := (publicBatchWrapper86_copies1661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53171 := (publicBatchWrapper86_copies1661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_864_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row864 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_864_2
  simp only [← c53169, ← c53170, ← c53171] at e_864_2
  have hr := e_864_2
  linear_combination hr

theorem publicBatchWrapper86_f16926 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 864 15) = a (.wire 17 15) * a (.virt 3177) := by
  have c53172 := (publicBatchWrapper86_copies1661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53173 := (publicBatchWrapper86_copies1661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53174 := (publicBatchWrapper86_copies1661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_864_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row864 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_864_3
  simp only [← c53172, ← c53173, ← c53174] at e_864_3
  have hr := e_864_3
  linear_combination hr

theorem publicBatchWrapper86_f16927 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 864 19) = a (.wire 17 15) * a (.virt 3178) := by
  have c53175 := (publicBatchWrapper86_copies1661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53176 := (publicBatchWrapper86_copies1661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53177 := (publicBatchWrapper86_copies1661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_864_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row864 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_864_4
  simp only [← c53175, ← c53176, ← c53177] at e_864_4
  have hr := e_864_4
  linear_combination hr

theorem publicBatchWrapper86_f16928 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 864 23) = a (.wire 17 15) * a (.virt 3179) := by
  have c53178 := (publicBatchWrapper86_copies1661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53179 := (publicBatchWrapper86_copies1661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53180 := (publicBatchWrapper86_copies1661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_864_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row864 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_864_5
  simp only [← c53178, ← c53179, ← c53180] at e_864_5
  have hr := e_864_5
  linear_combination hr

theorem publicBatchWrapper86_f16929 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 864 27) = a (.wire 17 15) * a (.virt 3180) := by
  have c53181 := (publicBatchWrapper86_copies1661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53182 := (publicBatchWrapper86_copies1661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53183 := (publicBatchWrapper86_copies1661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_864_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row864 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_864_6
  simp only [← c53181, ← c53182, ← c53183] at e_864_6
  have hr := e_864_6
  linear_combination hr

theorem publicBatchWrapper86_f16930 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 864 31) = a (.wire 17 15) * a (.virt 3181) := by
  have c53184 := (publicBatchWrapper86_copies1662 a h).1
  have c53185 := (publicBatchWrapper86_copies1662 a h).2.1
  have c53186 := (publicBatchWrapper86_copies1662 a h).2.2.1
  have e_864_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row864 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_864_7
  simp only [← c53184, ← c53185, ← c53186] at e_864_7
  have hr := e_864_7
  linear_combination hr

theorem publicBatchWrapper86_f16931 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 864 35) = a (.wire 17 15) * a (.virt 3182) := by
  have c53187 := (publicBatchWrapper86_copies1662 a h).2.2.2.1
  have c53188 := (publicBatchWrapper86_copies1662 a h).2.2.2.2.1
  have c53189 := (publicBatchWrapper86_copies1662 a h).2.2.2.2.2.1
  have e_864_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row864 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_864_8
  simp only [← c53187, ← c53188, ← c53189] at e_864_8
  have hr := e_864_8
  linear_combination hr

theorem publicBatchWrapper86_f16932 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 864 39) = a (.wire 17 15) * a (.virt 3183) := by
  have c53190 := (publicBatchWrapper86_copies1662 a h).2.2.2.2.2.2.1
  have c53191 := (publicBatchWrapper86_copies1662 a h).2.2.2.2.2.2.2.1
  have c53192 := (publicBatchWrapper86_copies1662 a h).2.2.2.2.2.2.2.2.1
  have e_864_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row864 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_864_9
  simp only [← c53190, ← c53191, ← c53192] at e_864_9
  have hr := e_864_9
  linear_combination hr

theorem publicBatchWrapper86_f16933 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 864 43) = a (.wire 17 15) * a (.virt 3184) := by
  have c53193 := (publicBatchWrapper86_copies1662 a h).2.2.2.2.2.2.2.2.2.1
  have c53194 := (publicBatchWrapper86_copies1662 a h).2.2.2.2.2.2.2.2.2.2.1
  have c53195 := (publicBatchWrapper86_copies1662 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_864_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row864 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_864_10
  simp only [← c53193, ← c53194, ← c53195] at e_864_10
  have hr := e_864_10
  linear_combination hr

theorem publicBatchWrapper86_f16934 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 864 47) = a (.wire 17 15) * a (.virt 3185) := by
  have c53196 := (publicBatchWrapper86_copies1662 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53197 := (publicBatchWrapper86_copies1662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53198 := (publicBatchWrapper86_copies1662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_864_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row864 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_864_11
  simp only [← c53196, ← c53197, ← c53198] at e_864_11
  have hr := e_864_11
  linear_combination hr

theorem publicBatchWrapper86_f16935 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 864 51) = a (.wire 17 15) * a (.virt 3186) := by
  have c53199 := (publicBatchWrapper86_copies1662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53200 := (publicBatchWrapper86_copies1662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53201 := (publicBatchWrapper86_copies1662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_864_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row864 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_864_12
  simp only [← c53199, ← c53200, ← c53201] at e_864_12
  have hr := e_864_12
  linear_combination hr

theorem publicBatchWrapper86_f16936 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 864 55) = a (.wire 17 15) * a (.virt 3187) := by
  have c53202 := (publicBatchWrapper86_copies1662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53203 := (publicBatchWrapper86_copies1662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53204 := (publicBatchWrapper86_copies1662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_864_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row864 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_864_13
  simp only [← c53202, ← c53203, ← c53204] at e_864_13
  have hr := e_864_13
  linear_combination hr

theorem publicBatchWrapper86_f16937 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 864 59) = a (.wire 17 15) * a (.virt 3188) := by
  have c53205 := (publicBatchWrapper86_copies1662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53206 := (publicBatchWrapper86_copies1662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53207 := (publicBatchWrapper86_copies1662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_864_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row864 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_864_14
  simp only [← c53205, ← c53206, ← c53207] at e_864_14
  have hr := e_864_14
  linear_combination hr

theorem publicBatchWrapper86_f16938 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 864 63) = a (.wire 17 15) * a (.virt 3189) := by
  have c53208 := (publicBatchWrapper86_copies1662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53209 := (publicBatchWrapper86_copies1662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53210 := (publicBatchWrapper86_copies1662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_864_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row864 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_864_15
  simp only [← c53208, ← c53209, ← c53210] at e_864_15
  have hr := e_864_15
  linear_combination hr

theorem publicBatchWrapper86_f16939 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 864 67) = a (.wire 17 15) * a (.virt 3190) := by
  have c53211 := (publicBatchWrapper86_copies1662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53212 := (publicBatchWrapper86_copies1662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53213 := (publicBatchWrapper86_copies1662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_864_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row864 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_864_16
  simp only [← c53211, ← c53212, ← c53213] at e_864_16
  have hr := e_864_16
  linear_combination hr

theorem publicBatchWrapper86_f16940 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 864 71) = a (.wire 17 15) * a (.virt 3191) := by
  have c53214 := (publicBatchWrapper86_copies1662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53215 := (publicBatchWrapper86_copies1662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c53216 := (publicBatchWrapper86_copies1663 a h).1
  have e_864_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row864 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_864_17
  simp only [← c53214, ← c53215, ← c53216] at e_864_17
  have hr := e_864_17
  linear_combination hr

theorem publicBatchWrapper86_f16941 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 864 75) = a (.wire 17 15) * a (.virt 3192) := by
  have c53217 := (publicBatchWrapper86_copies1663 a h).2.1
  have c53218 := (publicBatchWrapper86_copies1663 a h).2.2.1
  have c53219 := (publicBatchWrapper86_copies1663 a h).2.2.2.1
  have e_864_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row864 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_864_18
  simp only [← c53217, ← c53218, ← c53219] at e_864_18
  have hr := e_864_18
  linear_combination hr

theorem publicBatchWrapper86_f16942 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 864 79) = a (.wire 17 15) * a (.virt 3193) := by
  have c53220 := (publicBatchWrapper86_copies1663 a h).2.2.2.2.1
  have c53221 := (publicBatchWrapper86_copies1663 a h).2.2.2.2.2.1
  have c53222 := (publicBatchWrapper86_copies1663 a h).2.2.2.2.2.2.1
  have e_864_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row864 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_864_19
  simp only [← c53220, ← c53221, ← c53222] at e_864_19
  have hr := e_864_19
  linear_combination hr

theorem publicBatchWrapper86_f16943 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 865 3) = a (.wire 17 15) * a (.virt 3194) := by
  have c53223 := (publicBatchWrapper86_copies1663 a h).2.2.2.2.2.2.2.1
  have c53224 := (publicBatchWrapper86_copies1663 a h).2.2.2.2.2.2.2.2.1
  have c53225 := (publicBatchWrapper86_copies1663 a h).2.2.2.2.2.2.2.2.2.1
  have e_865_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row865 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_865_0
  simp only [← c53223, ← c53224, ← c53225] at e_865_0
  have hr := e_865_0
  linear_combination hr

theorem publicBatchWrapper86_f16944 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 865 7) = a (.wire 17 15) * a (.virt 3195) := by
  have c53226 := (publicBatchWrapper86_copies1663 a h).2.2.2.2.2.2.2.2.2.2.1
  have c53227 := (publicBatchWrapper86_copies1663 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c53228 := (publicBatchWrapper86_copies1663 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_865_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row865 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_865_1
  simp only [← c53226, ← c53227, ← c53228] at e_865_1
  have hr := e_865_1
  linear_combination hr

theorem publicBatchWrapper86_f16945 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 865 11) = a (.wire 17 15) * a (.virt 3196) := by
  have c53229 := (publicBatchWrapper86_copies1663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53230 := (publicBatchWrapper86_copies1663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53231 := (publicBatchWrapper86_copies1663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_865_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row865 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_865_2
  simp only [← c53229, ← c53230, ← c53231] at e_865_2
  have hr := e_865_2
  linear_combination hr

theorem publicBatchWrapper86_f16946 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 865 15) = a (.wire 17 15) * a (.virt 3197) := by
  have c53232 := (publicBatchWrapper86_copies1663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53233 := (publicBatchWrapper86_copies1663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53234 := (publicBatchWrapper86_copies1663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_865_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row865 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_865_3
  simp only [← c53232, ← c53233, ← c53234] at e_865_3
  have hr := e_865_3
  linear_combination hr

theorem publicBatchWrapper86_f16947 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 865 19) = a (.wire 17 15) * a (.virt 3198) := by
  have c53235 := (publicBatchWrapper86_copies1663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53236 := (publicBatchWrapper86_copies1663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53237 := (publicBatchWrapper86_copies1663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_865_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row865 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_865_4
  simp only [← c53235, ← c53236, ← c53237] at e_865_4
  have hr := e_865_4
  linear_combination hr

theorem publicBatchWrapper86_f16948 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 865 23) = a (.wire 17 15) * a (.virt 3199) := by
  have c53238 := (publicBatchWrapper86_copies1663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53239 := (publicBatchWrapper86_copies1663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53240 := (publicBatchWrapper86_copies1663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_865_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row865 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_865_5
  simp only [← c53238, ← c53239, ← c53240] at e_865_5
  have hr := e_865_5
  linear_combination hr

theorem publicBatchWrapper86_f16949 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 865 27) = a (.wire 17 15) * a (.virt 3200) := by
  have c53241 := (publicBatchWrapper86_copies1663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53242 := (publicBatchWrapper86_copies1663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53243 := (publicBatchWrapper86_copies1663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_865_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row865 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_865_6
  simp only [← c53241, ← c53242, ← c53243] at e_865_6
  have hr := e_865_6
  linear_combination hr

theorem publicBatchWrapper86_f16950 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 865 31) = a (.wire 17 15) * a (.virt 3201) := by
  have c53244 := (publicBatchWrapper86_copies1663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53245 := (publicBatchWrapper86_copies1663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53246 := (publicBatchWrapper86_copies1663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_865_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row865 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_865_7
  simp only [← c53244, ← c53245, ← c53246] at e_865_7
  have hr := e_865_7
  linear_combination hr

theorem publicBatchWrapper86_f16951 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 865 35) = a (.wire 17 51) * a (.virt 3370) := by
  have c53247 := (publicBatchWrapper86_copies1663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c53248 := (publicBatchWrapper86_copies1664 a h).1
  have c53249 := (publicBatchWrapper86_copies1664 a h).2.1
  have e_865_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row865 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_865_8
  simp only [← c53247, ← c53248, ← c53249] at e_865_8
  have hr := e_865_8
  linear_combination hr

theorem publicBatchWrapper86_f16952 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 865 39) = a (.wire 17 51) * a (.virt 3371) := by
  have c53250 := (publicBatchWrapper86_copies1664 a h).2.2.1
  have c53251 := (publicBatchWrapper86_copies1664 a h).2.2.2.1
  have c53252 := (publicBatchWrapper86_copies1664 a h).2.2.2.2.1
  have e_865_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row865 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_865_9
  simp only [← c53250, ← c53251, ← c53252] at e_865_9
  have hr := e_865_9
  linear_combination hr

theorem publicBatchWrapper86_f16953 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 865 43) = a (.wire 17 51) * a (.virt 3372) := by
  have c53253 := (publicBatchWrapper86_copies1664 a h).2.2.2.2.2.1
  have c53254 := (publicBatchWrapper86_copies1664 a h).2.2.2.2.2.2.1
  have c53255 := (publicBatchWrapper86_copies1664 a h).2.2.2.2.2.2.2.1
  have e_865_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row865 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_865_10
  simp only [← c53253, ← c53254, ← c53255] at e_865_10
  have hr := e_865_10
  linear_combination hr

theorem publicBatchWrapper86_f16954 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 865 47) = a (.wire 17 51) * a (.virt 3373) := by
  have c53256 := (publicBatchWrapper86_copies1664 a h).2.2.2.2.2.2.2.2.1
  have c53257 := (publicBatchWrapper86_copies1664 a h).2.2.2.2.2.2.2.2.2.1
  have c53258 := (publicBatchWrapper86_copies1664 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_865_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row865 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_865_11
  simp only [← c53256, ← c53257, ← c53258] at e_865_11
  have hr := e_865_11
  linear_combination hr

theorem publicBatchWrapper86_f16955 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 865 51) = a (.wire 17 51) * a (.virt 3374) := by
  have c53259 := (publicBatchWrapper86_copies1664 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c53260 := (publicBatchWrapper86_copies1664 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53261 := (publicBatchWrapper86_copies1664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_865_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row865 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_865_12
  simp only [← c53259, ← c53260, ← c53261] at e_865_12
  have hr := e_865_12
  linear_combination hr

theorem publicBatchWrapper86_f16956 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 865 55) = a (.wire 17 51) * a (.virt 3375) := by
  have c53262 := (publicBatchWrapper86_copies1664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53263 := (publicBatchWrapper86_copies1664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53264 := (publicBatchWrapper86_copies1664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_865_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row865 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_865_13
  simp only [← c53262, ← c53263, ← c53264] at e_865_13
  have hr := e_865_13
  linear_combination hr

theorem publicBatchWrapper86_f16957 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 865 59) = a (.wire 17 51) * a (.virt 3376) := by
  have c53265 := (publicBatchWrapper86_copies1664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53266 := (publicBatchWrapper86_copies1664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53267 := (publicBatchWrapper86_copies1664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_865_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row865 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_865_14
  simp only [← c53265, ← c53266, ← c53267] at e_865_14
  have hr := e_865_14
  linear_combination hr

theorem publicBatchWrapper86_f16958 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 865 63) = a (.wire 17 51) * a (.virt 3377) := by
  have c53268 := (publicBatchWrapper86_copies1664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53269 := (publicBatchWrapper86_copies1664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53270 := (publicBatchWrapper86_copies1664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_865_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row865 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_865_15
  simp only [← c53268, ← c53269, ← c53270] at e_865_15
  have hr := e_865_15
  linear_combination hr

theorem publicBatchWrapper86_f16959 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 865 67) = a (.wire 17 51) * a (.virt 3378) := by
  have c53271 := (publicBatchWrapper86_copies1664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53272 := (publicBatchWrapper86_copies1664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53273 := (publicBatchWrapper86_copies1664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_865_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row865 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_865_16
  simp only [← c53271, ← c53272, ← c53273] at e_865_16
  have hr := e_865_16
  linear_combination hr

theorem publicBatchWrapper86_f16960 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 865 71) = a (.wire 17 51) * a (.virt 3379) := by
  have c53274 := (publicBatchWrapper86_copies1664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53275 := (publicBatchWrapper86_copies1664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53276 := (publicBatchWrapper86_copies1664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_865_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row865 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_865_17
  simp only [← c53274, ← c53275, ← c53276] at e_865_17
  have hr := e_865_17
  linear_combination hr

theorem publicBatchWrapper86_f16961 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 865 75) = a (.wire 17 51) * a (.virt 3380) := by
  have c53277 := (publicBatchWrapper86_copies1664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53278 := (publicBatchWrapper86_copies1664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53279 := (publicBatchWrapper86_copies1664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_865_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row865 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_865_18
  simp only [← c53277, ← c53278, ← c53279] at e_865_18
  have hr := e_865_18
  linear_combination hr

theorem publicBatchWrapper86_f16962 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 865 79) = a (.wire 17 51) * a (.virt 3381) := by
  have c53280 := (publicBatchWrapper86_copies1665 a h).1
  have c53281 := (publicBatchWrapper86_copies1665 a h).2.1
  have c53282 := (publicBatchWrapper86_copies1665 a h).2.2.1
  have e_865_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row865 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_865_19
  simp only [← c53280, ← c53281, ← c53282] at e_865_19
  have hr := e_865_19
  linear_combination hr

theorem publicBatchWrapper86_f16963 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 866 3) = a (.wire 17 51) * a (.virt 3382) := by
  have c53283 := (publicBatchWrapper86_copies1665 a h).2.2.2.1
  have c53284 := (publicBatchWrapper86_copies1665 a h).2.2.2.2.1
  have c53285 := (publicBatchWrapper86_copies1665 a h).2.2.2.2.2.1
  have e_866_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row866 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_866_0
  simp only [← c53283, ← c53284, ← c53285] at e_866_0
  have hr := e_866_0
  linear_combination hr

theorem publicBatchWrapper86_f16964 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 866 7) = a (.wire 17 51) * a (.virt 3383) := by
  have c53286 := (publicBatchWrapper86_copies1665 a h).2.2.2.2.2.2.1
  have c53287 := (publicBatchWrapper86_copies1665 a h).2.2.2.2.2.2.2.1
  have c53288 := (publicBatchWrapper86_copies1665 a h).2.2.2.2.2.2.2.2.1
  have e_866_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row866 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_866_1
  simp only [← c53286, ← c53287, ← c53288] at e_866_1
  have hr := e_866_1
  linear_combination hr

theorem publicBatchWrapper86_f16965 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 866 11) = a (.wire 17 51) * a (.virt 3384) := by
  have c53289 := (publicBatchWrapper86_copies1665 a h).2.2.2.2.2.2.2.2.2.1
  have c53290 := (publicBatchWrapper86_copies1665 a h).2.2.2.2.2.2.2.2.2.2.1
  have c53291 := (publicBatchWrapper86_copies1665 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_866_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row866 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_866_2
  simp only [← c53289, ← c53290, ← c53291] at e_866_2
  have hr := e_866_2
  linear_combination hr

theorem publicBatchWrapper86_f16966 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 866 15) = a (.wire 17 51) * a (.virt 3385) := by
  have c53292 := (publicBatchWrapper86_copies1665 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53293 := (publicBatchWrapper86_copies1665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53294 := (publicBatchWrapper86_copies1665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_866_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row866 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_866_3
  simp only [← c53292, ← c53293, ← c53294] at e_866_3
  have hr := e_866_3
  linear_combination hr

theorem publicBatchWrapper86_f16967 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 866 19) = a (.wire 17 51) * a (.virt 3386) := by
  have c53295 := (publicBatchWrapper86_copies1665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53296 := (publicBatchWrapper86_copies1665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53297 := (publicBatchWrapper86_copies1665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_866_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row866 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_866_4
  simp only [← c53295, ← c53296, ← c53297] at e_866_4
  have hr := e_866_4
  linear_combination hr

theorem publicBatchWrapper86_f16968 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 866 23) = a (.wire 17 51) * a (.virt 3387) := by
  have c53298 := (publicBatchWrapper86_copies1665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53299 := (publicBatchWrapper86_copies1665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53300 := (publicBatchWrapper86_copies1665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_866_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row866 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_866_5
  simp only [← c53298, ← c53299, ← c53300] at e_866_5
  have hr := e_866_5
  linear_combination hr

theorem publicBatchWrapper86_f16969 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 866 27) = a (.wire 17 51) * a (.virt 3388) := by
  have c53301 := (publicBatchWrapper86_copies1665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53302 := (publicBatchWrapper86_copies1665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53303 := (publicBatchWrapper86_copies1665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_866_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row866 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_866_6
  simp only [← c53301, ← c53302, ← c53303] at e_866_6
  have hr := e_866_6
  linear_combination hr

theorem publicBatchWrapper86_f16970 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 866 31) = a (.wire 17 51) * a (.virt 3389) := by
  have c53304 := (publicBatchWrapper86_copies1665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53305 := (publicBatchWrapper86_copies1665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53306 := (publicBatchWrapper86_copies1665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_866_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row866 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_866_7
  simp only [← c53304, ← c53305, ← c53306] at e_866_7
  have hr := e_866_7
  linear_combination hr

theorem publicBatchWrapper86_f16971 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 866 35) = a (.wire 17 51) * a (.virt 3390) := by
  have c53307 := (publicBatchWrapper86_copies1665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53308 := (publicBatchWrapper86_copies1665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53309 := (publicBatchWrapper86_copies1665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_866_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row866 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_866_8
  simp only [← c53307, ← c53308, ← c53309] at e_866_8
  have hr := e_866_8
  linear_combination hr

theorem publicBatchWrapper86_f16972 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 866 39) = a (.wire 17 51) * a (.virt 3391) := by
  have c53310 := (publicBatchWrapper86_copies1665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53311 := (publicBatchWrapper86_copies1665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c53312 := (publicBatchWrapper86_copies1666 a h).1
  have e_866_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row866 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_866_9
  simp only [← c53310, ← c53311, ← c53312] at e_866_9
  have hr := e_866_9
  linear_combination hr

theorem publicBatchWrapper86_f16973 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 866 43) = a (.wire 17 51) * a (.virt 3392) := by
  have c53313 := (publicBatchWrapper86_copies1666 a h).2.1
  have c53314 := (publicBatchWrapper86_copies1666 a h).2.2.1
  have c53315 := (publicBatchWrapper86_copies1666 a h).2.2.2.1
  have e_866_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row866 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_866_10
  simp only [← c53313, ← c53314, ← c53315] at e_866_10
  have hr := e_866_10
  linear_combination hr

theorem publicBatchWrapper86_f16974 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 866 47) = a (.wire 17 51) * a (.virt 3393) := by
  have c53316 := (publicBatchWrapper86_copies1666 a h).2.2.2.2.1
  have c53317 := (publicBatchWrapper86_copies1666 a h).2.2.2.2.2.1
  have c53318 := (publicBatchWrapper86_copies1666 a h).2.2.2.2.2.2.1
  have e_866_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row866 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_866_11
  simp only [← c53316, ← c53317, ← c53318] at e_866_11
  have hr := e_866_11
  linear_combination hr

theorem publicBatchWrapper86_f16975 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 866 51) = a (.wire 17 51) * a (.virt 3394) := by
  have c53319 := (publicBatchWrapper86_copies1666 a h).2.2.2.2.2.2.2.1
  have c53320 := (publicBatchWrapper86_copies1666 a h).2.2.2.2.2.2.2.2.1
  have c53321 := (publicBatchWrapper86_copies1666 a h).2.2.2.2.2.2.2.2.2.1
  have e_866_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row866 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_866_12
  simp only [← c53319, ← c53320, ← c53321] at e_866_12
  have hr := e_866_12
  linear_combination hr

theorem publicBatchWrapper86_f16976 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 866 55) = a (.wire 17 51) * a (.virt 3395) := by
  have c53322 := (publicBatchWrapper86_copies1666 a h).2.2.2.2.2.2.2.2.2.2.1
  have c53323 := (publicBatchWrapper86_copies1666 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c53324 := (publicBatchWrapper86_copies1666 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_866_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row866 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_866_13
  simp only [← c53322, ← c53323, ← c53324] at e_866_13
  have hr := e_866_13
  linear_combination hr

theorem publicBatchWrapper86_f16977 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 866 59) = a (.wire 17 51) * a (.virt 3396) := by
  have c53325 := (publicBatchWrapper86_copies1666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53326 := (publicBatchWrapper86_copies1666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53327 := (publicBatchWrapper86_copies1666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_866_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row866 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_866_14
  simp only [← c53325, ← c53326, ← c53327] at e_866_14
  have hr := e_866_14
  linear_combination hr

theorem publicBatchWrapper86_f16978 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 866 63) = a (.wire 17 51) * a (.virt 3397) := by
  have c53328 := (publicBatchWrapper86_copies1666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53329 := (publicBatchWrapper86_copies1666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53330 := (publicBatchWrapper86_copies1666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_866_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row866 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_866_15
  simp only [← c53328, ← c53329, ← c53330] at e_866_15
  have hr := e_866_15
  linear_combination hr

theorem publicBatchWrapper86_f16979 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 866 67) = a (.wire 17 51) * a (.virt 3398) := by
  have c53331 := (publicBatchWrapper86_copies1666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53332 := (publicBatchWrapper86_copies1666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53333 := (publicBatchWrapper86_copies1666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_866_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row866 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_866_16
  simp only [← c53331, ← c53332, ← c53333] at e_866_16
  have hr := e_866_16
  linear_combination hr

theorem publicBatchWrapper86_f16980 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 866 71) = a (.wire 17 51) * a (.virt 3399) := by
  have c53334 := (publicBatchWrapper86_copies1666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53335 := (publicBatchWrapper86_copies1666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53336 := (publicBatchWrapper86_copies1666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_866_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row866 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_866_17
  simp only [← c53334, ← c53335, ← c53336] at e_866_17
  have hr := e_866_17
  linear_combination hr

theorem publicBatchWrapper86_f16981 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 866 75) = a (.wire 17 51) * a (.virt 3400) := by
  have c53337 := (publicBatchWrapper86_copies1666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53338 := (publicBatchWrapper86_copies1666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53339 := (publicBatchWrapper86_copies1666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_866_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row866 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_866_18
  simp only [← c53337, ← c53338, ← c53339] at e_866_18
  have hr := e_866_18
  linear_combination hr

theorem publicBatchWrapper86_f16982 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 866 79) = a (.wire 17 51) * a (.virt 3401) := by
  have c53340 := (publicBatchWrapper86_copies1666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53341 := (publicBatchWrapper86_copies1666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53342 := (publicBatchWrapper86_copies1666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_866_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row866 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_866_19
  simp only [← c53340, ← c53341, ← c53342] at e_866_19
  have hr := e_866_19
  linear_combination hr

theorem publicBatchWrapper86_f16983 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 867 3) = a (.wire 19 7) * a (.virt 3570) := by
  have c53343 := (publicBatchWrapper86_copies1666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c53344 := (publicBatchWrapper86_copies1667 a h).1
  have c53345 := (publicBatchWrapper86_copies1667 a h).2.1
  have e_867_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row867 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_867_0
  simp only [← c53343, ← c53344, ← c53345] at e_867_0
  have hr := e_867_0
  linear_combination hr

theorem publicBatchWrapper86_f16984 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 867 7) = a (.wire 19 7) * a (.virt 3571) := by
  have c53346 := (publicBatchWrapper86_copies1667 a h).2.2.1
  have c53347 := (publicBatchWrapper86_copies1667 a h).2.2.2.1
  have c53348 := (publicBatchWrapper86_copies1667 a h).2.2.2.2.1
  have e_867_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row867 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_867_1
  simp only [← c53346, ← c53347, ← c53348] at e_867_1
  have hr := e_867_1
  linear_combination hr

theorem publicBatchWrapper86_f16985 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 867 11) = a (.wire 19 7) * a (.virt 3572) := by
  have c53349 := (publicBatchWrapper86_copies1667 a h).2.2.2.2.2.1
  have c53350 := (publicBatchWrapper86_copies1667 a h).2.2.2.2.2.2.1
  have c53351 := (publicBatchWrapper86_copies1667 a h).2.2.2.2.2.2.2.1
  have e_867_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row867 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_867_2
  simp only [← c53349, ← c53350, ← c53351] at e_867_2
  have hr := e_867_2
  linear_combination hr

theorem publicBatchWrapper86_f16986 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 867 15) = a (.wire 19 7) * a (.virt 3573) := by
  have c53352 := (publicBatchWrapper86_copies1667 a h).2.2.2.2.2.2.2.2.1
  have c53353 := (publicBatchWrapper86_copies1667 a h).2.2.2.2.2.2.2.2.2.1
  have c53354 := (publicBatchWrapper86_copies1667 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_867_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row867 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_867_3
  simp only [← c53352, ← c53353, ← c53354] at e_867_3
  have hr := e_867_3
  linear_combination hr

theorem publicBatchWrapper86_f16987 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 867 19) = a (.wire 19 7) * a (.virt 3574) := by
  have c53355 := (publicBatchWrapper86_copies1667 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c53356 := (publicBatchWrapper86_copies1667 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53357 := (publicBatchWrapper86_copies1667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_867_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row867 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_867_4
  simp only [← c53355, ← c53356, ← c53357] at e_867_4
  have hr := e_867_4
  linear_combination hr

theorem publicBatchWrapper86_f16988 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 867 23) = a (.wire 19 7) * a (.virt 3575) := by
  have c53358 := (publicBatchWrapper86_copies1667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53359 := (publicBatchWrapper86_copies1667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53360 := (publicBatchWrapper86_copies1667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_867_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row867 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_867_5
  simp only [← c53358, ← c53359, ← c53360] at e_867_5
  have hr := e_867_5
  linear_combination hr

theorem publicBatchWrapper86_f16989 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 867 27) = a (.wire 19 7) * a (.virt 3576) := by
  have c53361 := (publicBatchWrapper86_copies1667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53362 := (publicBatchWrapper86_copies1667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53363 := (publicBatchWrapper86_copies1667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_867_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row867 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_867_6
  simp only [← c53361, ← c53362, ← c53363] at e_867_6
  have hr := e_867_6
  linear_combination hr

theorem publicBatchWrapper86_f16990 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 867 31) = a (.wire 19 7) * a (.virt 3577) := by
  have c53364 := (publicBatchWrapper86_copies1667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53365 := (publicBatchWrapper86_copies1667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53366 := (publicBatchWrapper86_copies1667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_867_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row867 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_867_7
  simp only [← c53364, ← c53365, ← c53366] at e_867_7
  have hr := e_867_7
  linear_combination hr

theorem publicBatchWrapper86_f16991 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 867 35) = a (.wire 19 7) * a (.virt 3578) := by
  have c53367 := (publicBatchWrapper86_copies1667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53368 := (publicBatchWrapper86_copies1667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53369 := (publicBatchWrapper86_copies1667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_867_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row867 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_867_8
  simp only [← c53367, ← c53368, ← c53369] at e_867_8
  have hr := e_867_8
  linear_combination hr

theorem publicBatchWrapper86_f16992 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 867 39) = a (.wire 19 7) * a (.virt 3579) := by
  have c53370 := (publicBatchWrapper86_copies1667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53371 := (publicBatchWrapper86_copies1667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53372 := (publicBatchWrapper86_copies1667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_867_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row867 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_867_9
  simp only [← c53370, ← c53371, ← c53372] at e_867_9
  have hr := e_867_9
  linear_combination hr

theorem publicBatchWrapper86_f16993 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 867 43) = a (.wire 19 7) * a (.virt 3580) := by
  have c53373 := (publicBatchWrapper86_copies1667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53374 := (publicBatchWrapper86_copies1667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53375 := (publicBatchWrapper86_copies1667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_867_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row867 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_867_10
  simp only [← c53373, ← c53374, ← c53375] at e_867_10
  have hr := e_867_10
  linear_combination hr

theorem publicBatchWrapper86_f16994 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 867 47) = a (.wire 19 7) * a (.virt 3581) := by
  have c53376 := (publicBatchWrapper86_copies1668 a h).1
  have c53377 := (publicBatchWrapper86_copies1668 a h).2.1
  have c53378 := (publicBatchWrapper86_copies1668 a h).2.2.1
  have e_867_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row867 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_867_11
  simp only [← c53376, ← c53377, ← c53378] at e_867_11
  have hr := e_867_11
  linear_combination hr

theorem publicBatchWrapper86_f16995 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 867 51) = a (.wire 19 7) * a (.virt 3582) := by
  have c53379 := (publicBatchWrapper86_copies1668 a h).2.2.2.1
  have c53380 := (publicBatchWrapper86_copies1668 a h).2.2.2.2.1
  have c53381 := (publicBatchWrapper86_copies1668 a h).2.2.2.2.2.1
  have e_867_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row867 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_867_12
  simp only [← c53379, ← c53380, ← c53381] at e_867_12
  have hr := e_867_12
  linear_combination hr

theorem publicBatchWrapper86_f16996 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 867 55) = a (.wire 19 7) * a (.virt 3583) := by
  have c53382 := (publicBatchWrapper86_copies1668 a h).2.2.2.2.2.2.1
  have c53383 := (publicBatchWrapper86_copies1668 a h).2.2.2.2.2.2.2.1
  have c53384 := (publicBatchWrapper86_copies1668 a h).2.2.2.2.2.2.2.2.1
  have e_867_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row867 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_867_13
  simp only [← c53382, ← c53383, ← c53384] at e_867_13
  have hr := e_867_13
  linear_combination hr

theorem publicBatchWrapper86_f16997 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 867 59) = a (.wire 19 7) * a (.virt 3584) := by
  have c53385 := (publicBatchWrapper86_copies1668 a h).2.2.2.2.2.2.2.2.2.1
  have c53386 := (publicBatchWrapper86_copies1668 a h).2.2.2.2.2.2.2.2.2.2.1
  have c53387 := (publicBatchWrapper86_copies1668 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_867_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row867 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_867_14
  simp only [← c53385, ← c53386, ← c53387] at e_867_14
  have hr := e_867_14
  linear_combination hr

theorem publicBatchWrapper86_f16998 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 867 63) = a (.wire 19 7) * a (.virt 3585) := by
  have c53388 := (publicBatchWrapper86_copies1668 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53389 := (publicBatchWrapper86_copies1668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53390 := (publicBatchWrapper86_copies1668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_867_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row867 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_867_15
  simp only [← c53388, ← c53389, ← c53390] at e_867_15
  have hr := e_867_15
  linear_combination hr

theorem publicBatchWrapper86_f16999 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 867 67) = a (.wire 19 7) * a (.virt 3586) := by
  have c53391 := (publicBatchWrapper86_copies1668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53392 := (publicBatchWrapper86_copies1668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53393 := (publicBatchWrapper86_copies1668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_867_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row867 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_867_16
  simp only [← c53391, ← c53392, ← c53393] at e_867_16
  have hr := e_867_16
  linear_combination hr

theorem publicBatchWrapper86_f17000 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 867 71) = a (.wire 19 7) * a (.virt 3587) := by
  have c53394 := (publicBatchWrapper86_copies1668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53395 := (publicBatchWrapper86_copies1668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53396 := (publicBatchWrapper86_copies1668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_867_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row867 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_867_17
  simp only [← c53394, ← c53395, ← c53396] at e_867_17
  have hr := e_867_17
  linear_combination hr

theorem publicBatchWrapper86_f17001 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 867 75) = a (.wire 19 7) * a (.virt 3588) := by
  have c53397 := (publicBatchWrapper86_copies1668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53398 := (publicBatchWrapper86_copies1668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53399 := (publicBatchWrapper86_copies1668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_867_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row867 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_867_18
  simp only [← c53397, ← c53398, ← c53399] at e_867_18
  have hr := e_867_18
  linear_combination hr

theorem publicBatchWrapper86_f17002 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 867 79) = a (.wire 19 7) * a (.virt 3589) := by
  have c53400 := (publicBatchWrapper86_copies1668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53401 := (publicBatchWrapper86_copies1668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53402 := (publicBatchWrapper86_copies1668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_867_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row867 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_867_19
  simp only [← c53400, ← c53401, ← c53402] at e_867_19
  have hr := e_867_19
  linear_combination hr

theorem publicBatchWrapper86_f17003 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 868 3) = a (.wire 19 7) * a (.virt 3590) := by
  have c53403 := (publicBatchWrapper86_copies1668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53404 := (publicBatchWrapper86_copies1668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53405 := (publicBatchWrapper86_copies1668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_868_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row868 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_868_0
  simp only [← c53403, ← c53404, ← c53405] at e_868_0
  have hr := e_868_0
  linear_combination hr

theorem publicBatchWrapper86_f17004 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 868 7) = a (.wire 19 7) * a (.virt 3591) := by
  have c53406 := (publicBatchWrapper86_copies1668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53407 := (publicBatchWrapper86_copies1668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c53408 := (publicBatchWrapper86_copies1669 a h).1
  have e_868_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row868 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_868_1
  simp only [← c53406, ← c53407, ← c53408] at e_868_1
  have hr := e_868_1
  linear_combination hr

theorem publicBatchWrapper86_f17005 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 868 11) = a (.wire 19 7) * a (.virt 3592) := by
  have c53409 := (publicBatchWrapper86_copies1669 a h).2.1
  have c53410 := (publicBatchWrapper86_copies1669 a h).2.2.1
  have c53411 := (publicBatchWrapper86_copies1669 a h).2.2.2.1
  have e_868_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row868 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_868_2
  simp only [← c53409, ← c53410, ← c53411] at e_868_2
  have hr := e_868_2
  linear_combination hr

theorem publicBatchWrapper86_f17006 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 868 15) = a (.wire 19 7) * a (.virt 3593) := by
  have c53412 := (publicBatchWrapper86_copies1669 a h).2.2.2.2.1
  have c53413 := (publicBatchWrapper86_copies1669 a h).2.2.2.2.2.1
  have c53414 := (publicBatchWrapper86_copies1669 a h).2.2.2.2.2.2.1
  have e_868_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row868 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_868_3
  simp only [← c53412, ← c53413, ← c53414] at e_868_3
  have hr := e_868_3
  linear_combination hr

theorem publicBatchWrapper86_f17007 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 868 19) = a (.wire 19 7) * a (.virt 3594) := by
  have c53415 := (publicBatchWrapper86_copies1669 a h).2.2.2.2.2.2.2.1
  have c53416 := (publicBatchWrapper86_copies1669 a h).2.2.2.2.2.2.2.2.1
  have c53417 := (publicBatchWrapper86_copies1669 a h).2.2.2.2.2.2.2.2.2.1
  have e_868_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row868 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_868_4
  simp only [← c53415, ← c53416, ← c53417] at e_868_4
  have hr := e_868_4
  linear_combination hr

theorem publicBatchWrapper86_f17008 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 868 23) = a (.wire 19 7) * a (.virt 3595) := by
  have c53418 := (publicBatchWrapper86_copies1669 a h).2.2.2.2.2.2.2.2.2.2.1
  have c53419 := (publicBatchWrapper86_copies1669 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c53420 := (publicBatchWrapper86_copies1669 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_868_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row868 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_868_5
  simp only [← c53418, ← c53419, ← c53420] at e_868_5
  have hr := e_868_5
  linear_combination hr

theorem publicBatchWrapper86_f17009 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 868 27) = a (.wire 19 7) * a (.virt 3596) := by
  have c53421 := (publicBatchWrapper86_copies1669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53422 := (publicBatchWrapper86_copies1669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53423 := (publicBatchWrapper86_copies1669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_868_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row868 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_868_6
  simp only [← c53421, ← c53422, ← c53423] at e_868_6
  have hr := e_868_6
  linear_combination hr

theorem publicBatchWrapper86_f17010 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 868 31) = a (.wire 19 7) * a (.virt 3597) := by
  have c53424 := (publicBatchWrapper86_copies1669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53425 := (publicBatchWrapper86_copies1669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53426 := (publicBatchWrapper86_copies1669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_868_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row868 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_868_7
  simp only [← c53424, ← c53425, ← c53426] at e_868_7
  have hr := e_868_7
  linear_combination hr

theorem publicBatchWrapper86_f17011 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 868 35) = a (.wire 19 7) * a (.virt 3598) := by
  have c53427 := (publicBatchWrapper86_copies1669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53428 := (publicBatchWrapper86_copies1669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53429 := (publicBatchWrapper86_copies1669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_868_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row868 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_868_8
  simp only [← c53427, ← c53428, ← c53429] at e_868_8
  have hr := e_868_8
  linear_combination hr

theorem publicBatchWrapper86_f17012 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 868 39) = a (.wire 19 7) * a (.virt 3599) := by
  have c53430 := (publicBatchWrapper86_copies1669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53431 := (publicBatchWrapper86_copies1669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53432 := (publicBatchWrapper86_copies1669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_868_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row868 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_868_9
  simp only [← c53430, ← c53431, ← c53432] at e_868_9
  have hr := e_868_9
  linear_combination hr

theorem publicBatchWrapper86_f17013 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 868 43) = a (.wire 19 7) * a (.virt 3600) := by
  have c53433 := (publicBatchWrapper86_copies1669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53434 := (publicBatchWrapper86_copies1669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53435 := (publicBatchWrapper86_copies1669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_868_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row868 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_868_10
  simp only [← c53433, ← c53434, ← c53435] at e_868_10
  have hr := e_868_10
  linear_combination hr

theorem publicBatchWrapper86_f17014 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 868 47) = a (.wire 19 7) * a (.virt 3601) := by
  have c53436 := (publicBatchWrapper86_copies1669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53437 := (publicBatchWrapper86_copies1669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53438 := (publicBatchWrapper86_copies1669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_868_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row868 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_868_11
  simp only [← c53436, ← c53437, ← c53438] at e_868_11
  have hr := e_868_11
  linear_combination hr

theorem publicBatchWrapper86_f17015 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 868 51) = a (.wire 19 43) * a (.virt 3770) := by
  have c53439 := (publicBatchWrapper86_copies1669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c53440 := (publicBatchWrapper86_copies1670 a h).1
  have c53441 := (publicBatchWrapper86_copies1670 a h).2.1
  have e_868_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row868 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_868_12
  simp only [← c53439, ← c53440, ← c53441] at e_868_12
  have hr := e_868_12
  linear_combination hr

theorem publicBatchWrapper86_f17016 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 868 55) = a (.wire 19 43) * a (.virt 3771) := by
  have c53442 := (publicBatchWrapper86_copies1670 a h).2.2.1
  have c53443 := (publicBatchWrapper86_copies1670 a h).2.2.2.1
  have c53444 := (publicBatchWrapper86_copies1670 a h).2.2.2.2.1
  have e_868_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row868 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_868_13
  simp only [← c53442, ← c53443, ← c53444] at e_868_13
  have hr := e_868_13
  linear_combination hr

theorem publicBatchWrapper86_f17017 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 868 59) = a (.wire 19 43) * a (.virt 3772) := by
  have c53445 := (publicBatchWrapper86_copies1670 a h).2.2.2.2.2.1
  have c53446 := (publicBatchWrapper86_copies1670 a h).2.2.2.2.2.2.1
  have c53447 := (publicBatchWrapper86_copies1670 a h).2.2.2.2.2.2.2.1
  have e_868_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row868 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_868_14
  simp only [← c53445, ← c53446, ← c53447] at e_868_14
  have hr := e_868_14
  linear_combination hr

theorem publicBatchWrapper86_f17018 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 868 63) = a (.wire 19 43) * a (.virt 3773) := by
  have c53448 := (publicBatchWrapper86_copies1670 a h).2.2.2.2.2.2.2.2.1
  have c53449 := (publicBatchWrapper86_copies1670 a h).2.2.2.2.2.2.2.2.2.1
  have c53450 := (publicBatchWrapper86_copies1670 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_868_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row868 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_868_15
  simp only [← c53448, ← c53449, ← c53450] at e_868_15
  have hr := e_868_15
  linear_combination hr

theorem publicBatchWrapper86_f17019 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 868 67) = a (.wire 19 43) * a (.virt 3774) := by
  have c53451 := (publicBatchWrapper86_copies1670 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c53452 := (publicBatchWrapper86_copies1670 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53453 := (publicBatchWrapper86_copies1670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_868_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row868 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_868_16
  simp only [← c53451, ← c53452, ← c53453] at e_868_16
  have hr := e_868_16
  linear_combination hr

theorem publicBatchWrapper86_f17020 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 868 71) = a (.wire 19 43) * a (.virt 3775) := by
  have c53454 := (publicBatchWrapper86_copies1670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53455 := (publicBatchWrapper86_copies1670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53456 := (publicBatchWrapper86_copies1670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_868_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row868 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_868_17
  simp only [← c53454, ← c53455, ← c53456] at e_868_17
  have hr := e_868_17
  linear_combination hr

theorem publicBatchWrapper86_f17021 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 868 75) = a (.wire 19 43) * a (.virt 3776) := by
  have c53457 := (publicBatchWrapper86_copies1670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53458 := (publicBatchWrapper86_copies1670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53459 := (publicBatchWrapper86_copies1670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_868_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row868 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_868_18
  simp only [← c53457, ← c53458, ← c53459] at e_868_18
  have hr := e_868_18
  linear_combination hr

theorem publicBatchWrapper86_f17022 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 868 79) = a (.wire 19 43) * a (.virt 3777) := by
  have c53460 := (publicBatchWrapper86_copies1670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53461 := (publicBatchWrapper86_copies1670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53462 := (publicBatchWrapper86_copies1670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_868_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row868 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_868_19
  simp only [← c53460, ← c53461, ← c53462] at e_868_19
  have hr := e_868_19
  linear_combination hr

theorem publicBatchWrapper86_f17023 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 869 3) = a (.wire 19 43) * a (.virt 3778) := by
  have c53463 := (publicBatchWrapper86_copies1670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53464 := (publicBatchWrapper86_copies1670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53465 := (publicBatchWrapper86_copies1670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_869_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row869 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_869_0
  simp only [← c53463, ← c53464, ← c53465] at e_869_0
  have hr := e_869_0
  linear_combination hr

theorem publicBatchWrapper86_f17024 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 869 7) = a (.wire 19 43) * a (.virt 3779) := by
  have c53466 := (publicBatchWrapper86_copies1670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53467 := (publicBatchWrapper86_copies1670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53468 := (publicBatchWrapper86_copies1670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_869_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row869 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_869_1
  simp only [← c53466, ← c53467, ← c53468] at e_869_1
  have hr := e_869_1
  linear_combination hr

theorem publicBatchWrapper86_f17025 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 869 11) = a (.wire 19 43) * a (.virt 3780) := by
  have c53469 := (publicBatchWrapper86_copies1670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53470 := (publicBatchWrapper86_copies1670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53471 := (publicBatchWrapper86_copies1670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_869_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row869 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_869_2
  simp only [← c53469, ← c53470, ← c53471] at e_869_2
  have hr := e_869_2
  linear_combination hr

theorem publicBatchWrapper86_f17026 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 869 15) = a (.wire 19 43) * a (.virt 3781) := by
  have c53472 := (publicBatchWrapper86_copies1671 a h).1
  have c53473 := (publicBatchWrapper86_copies1671 a h).2.1
  have c53474 := (publicBatchWrapper86_copies1671 a h).2.2.1
  have e_869_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row869 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_869_3
  simp only [← c53472, ← c53473, ← c53474] at e_869_3
  have hr := e_869_3
  linear_combination hr

theorem publicBatchWrapper86_f17027 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 869 19) = a (.wire 19 43) * a (.virt 3782) := by
  have c53475 := (publicBatchWrapper86_copies1671 a h).2.2.2.1
  have c53476 := (publicBatchWrapper86_copies1671 a h).2.2.2.2.1
  have c53477 := (publicBatchWrapper86_copies1671 a h).2.2.2.2.2.1
  have e_869_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row869 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_869_4
  simp only [← c53475, ← c53476, ← c53477] at e_869_4
  have hr := e_869_4
  linear_combination hr

theorem publicBatchWrapper86_f17028 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 869 23) = a (.wire 19 43) * a (.virt 3783) := by
  have c53478 := (publicBatchWrapper86_copies1671 a h).2.2.2.2.2.2.1
  have c53479 := (publicBatchWrapper86_copies1671 a h).2.2.2.2.2.2.2.1
  have c53480 := (publicBatchWrapper86_copies1671 a h).2.2.2.2.2.2.2.2.1
  have e_869_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row869 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_869_5
  simp only [← c53478, ← c53479, ← c53480] at e_869_5
  have hr := e_869_5
  linear_combination hr

theorem publicBatchWrapper86_f17029 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 869 27) = a (.wire 19 43) * a (.virt 3784) := by
  have c53481 := (publicBatchWrapper86_copies1671 a h).2.2.2.2.2.2.2.2.2.1
  have c53482 := (publicBatchWrapper86_copies1671 a h).2.2.2.2.2.2.2.2.2.2.1
  have c53483 := (publicBatchWrapper86_copies1671 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_869_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row869 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_869_6
  simp only [← c53481, ← c53482, ← c53483] at e_869_6
  have hr := e_869_6
  linear_combination hr

theorem publicBatchWrapper86_f17030 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 869 31) = a (.wire 19 43) * a (.virt 3785) := by
  have c53484 := (publicBatchWrapper86_copies1671 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53485 := (publicBatchWrapper86_copies1671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53486 := (publicBatchWrapper86_copies1671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_869_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row869 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_869_7
  simp only [← c53484, ← c53485, ← c53486] at e_869_7
  have hr := e_869_7
  linear_combination hr

theorem publicBatchWrapper86_f17031 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 869 35) = a (.wire 19 43) * a (.virt 3786) := by
  have c53487 := (publicBatchWrapper86_copies1671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53488 := (publicBatchWrapper86_copies1671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53489 := (publicBatchWrapper86_copies1671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_869_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row869 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_869_8
  simp only [← c53487, ← c53488, ← c53489] at e_869_8
  have hr := e_869_8
  linear_combination hr

theorem publicBatchWrapper86_f17032 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 869 39) = a (.wire 19 43) * a (.virt 3787) := by
  have c53490 := (publicBatchWrapper86_copies1671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53491 := (publicBatchWrapper86_copies1671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53492 := (publicBatchWrapper86_copies1671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_869_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row869 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_869_9
  simp only [← c53490, ← c53491, ← c53492] at e_869_9
  have hr := e_869_9
  linear_combination hr

theorem publicBatchWrapper86_f17033 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 869 43) = a (.wire 19 43) * a (.virt 3788) := by
  have c53493 := (publicBatchWrapper86_copies1671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53494 := (publicBatchWrapper86_copies1671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53495 := (publicBatchWrapper86_copies1671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_869_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row869 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_869_10
  simp only [← c53493, ← c53494, ← c53495] at e_869_10
  have hr := e_869_10
  linear_combination hr

theorem publicBatchWrapper86_f17034 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 869 47) = a (.wire 19 43) * a (.virt 3789) := by
  have c53496 := (publicBatchWrapper86_copies1671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53497 := (publicBatchWrapper86_copies1671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53498 := (publicBatchWrapper86_copies1671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_869_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row869 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_869_11
  simp only [← c53496, ← c53497, ← c53498] at e_869_11
  have hr := e_869_11
  linear_combination hr

theorem publicBatchWrapper86_f17035 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 869 51) = a (.wire 19 43) * a (.virt 3790) := by
  have c53499 := (publicBatchWrapper86_copies1671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53500 := (publicBatchWrapper86_copies1671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53501 := (publicBatchWrapper86_copies1671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_869_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row869 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_869_12
  simp only [← c53499, ← c53500, ← c53501] at e_869_12
  have hr := e_869_12
  linear_combination hr

theorem publicBatchWrapper86_f17036 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 869 55) = a (.wire 19 43) * a (.virt 3791) := by
  have c53502 := (publicBatchWrapper86_copies1671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53503 := (publicBatchWrapper86_copies1671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c53504 := (publicBatchWrapper86_copies1672 a h).1
  have e_869_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row869 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_869_13
  simp only [← c53502, ← c53503, ← c53504] at e_869_13
  have hr := e_869_13
  linear_combination hr

theorem publicBatchWrapper86_f17037 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 869 59) = a (.wire 19 43) * a (.virt 3792) := by
  have c53505 := (publicBatchWrapper86_copies1672 a h).2.1
  have c53506 := (publicBatchWrapper86_copies1672 a h).2.2.1
  have c53507 := (publicBatchWrapper86_copies1672 a h).2.2.2.1
  have e_869_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row869 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_869_14
  simp only [← c53505, ← c53506, ← c53507] at e_869_14
  have hr := e_869_14
  linear_combination hr

theorem publicBatchWrapper86_f17038 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 869 63) = a (.wire 19 43) * a (.virt 3793) := by
  have c53508 := (publicBatchWrapper86_copies1672 a h).2.2.2.2.1
  have c53509 := (publicBatchWrapper86_copies1672 a h).2.2.2.2.2.1
  have c53510 := (publicBatchWrapper86_copies1672 a h).2.2.2.2.2.2.1
  have e_869_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row869 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_869_15
  simp only [← c53508, ← c53509, ← c53510] at e_869_15
  have hr := e_869_15
  linear_combination hr

theorem publicBatchWrapper86_f17039 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 869 67) = a (.wire 19 43) * a (.virt 3794) := by
  have c53511 := (publicBatchWrapper86_copies1672 a h).2.2.2.2.2.2.2.1
  have c53512 := (publicBatchWrapper86_copies1672 a h).2.2.2.2.2.2.2.2.1
  have c53513 := (publicBatchWrapper86_copies1672 a h).2.2.2.2.2.2.2.2.2.1
  have e_869_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row869 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_869_16
  simp only [← c53511, ← c53512, ← c53513] at e_869_16
  have hr := e_869_16
  linear_combination hr

theorem publicBatchWrapper86_f17040 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 869 71) = a (.wire 19 43) * a (.virt 3795) := by
  have c53514 := (publicBatchWrapper86_copies1672 a h).2.2.2.2.2.2.2.2.2.2.1
  have c53515 := (publicBatchWrapper86_copies1672 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c53516 := (publicBatchWrapper86_copies1672 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_869_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row869 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_869_17
  simp only [← c53514, ← c53515, ← c53516] at e_869_17
  have hr := e_869_17
  linear_combination hr

theorem publicBatchWrapper86_f17041 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 869 75) = a (.wire 19 43) * a (.virt 3796) := by
  have c53517 := (publicBatchWrapper86_copies1672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53518 := (publicBatchWrapper86_copies1672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53519 := (publicBatchWrapper86_copies1672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_869_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row869 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_869_18
  simp only [← c53517, ← c53518, ← c53519] at e_869_18
  have hr := e_869_18
  linear_combination hr

theorem publicBatchWrapper86_f17042 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 869 79) = a (.wire 19 43) * a (.virt 3797) := by
  have c53520 := (publicBatchWrapper86_copies1672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53521 := (publicBatchWrapper86_copies1672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53522 := (publicBatchWrapper86_copies1672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_869_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row869 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_869_19
  simp only [← c53520, ← c53521, ← c53522] at e_869_19
  have hr := e_869_19
  linear_combination hr

theorem publicBatchWrapper86_f17043 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 870 3) = a (.wire 19 43) * a (.virt 3798) := by
  have c53523 := (publicBatchWrapper86_copies1672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53524 := (publicBatchWrapper86_copies1672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53525 := (publicBatchWrapper86_copies1672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_870_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row870 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_870_0
  simp only [← c53523, ← c53524, ← c53525] at e_870_0
  have hr := e_870_0
  linear_combination hr

theorem publicBatchWrapper86_f17044 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 870 7) = a (.wire 19 43) * a (.virt 3799) := by
  have c53526 := (publicBatchWrapper86_copies1672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53527 := (publicBatchWrapper86_copies1672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53528 := (publicBatchWrapper86_copies1672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_870_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row870 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_870_1
  simp only [← c53526, ← c53527, ← c53528] at e_870_1
  have hr := e_870_1
  linear_combination hr

theorem publicBatchWrapper86_f17045 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 870 11) = a (.wire 19 43) * a (.virt 3800) := by
  have c53529 := (publicBatchWrapper86_copies1672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53530 := (publicBatchWrapper86_copies1672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53531 := (publicBatchWrapper86_copies1672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_870_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row870 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_870_2
  simp only [← c53529, ← c53530, ← c53531] at e_870_2
  have hr := e_870_2
  linear_combination hr

theorem publicBatchWrapper86_f17046 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 870 15) = a (.wire 19 43) * a (.virt 3801) := by
  have c53532 := (publicBatchWrapper86_copies1672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53533 := (publicBatchWrapper86_copies1672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53534 := (publicBatchWrapper86_copies1672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_870_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row870 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_870_3
  simp only [← c53532, ← c53533, ← c53534] at e_870_3
  have hr := e_870_3
  linear_combination hr

theorem publicBatchWrapper86_f17047 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 870 19) = a (.wire 19 79) * a (.virt 3970) := by
  have c53535 := (publicBatchWrapper86_copies1672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c53536 := (publicBatchWrapper86_copies1673 a h).1
  have c53537 := (publicBatchWrapper86_copies1673 a h).2.1
  have e_870_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row870 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_870_4
  simp only [← c53535, ← c53536, ← c53537] at e_870_4
  have hr := e_870_4
  linear_combination hr

theorem publicBatchWrapper86_f17048 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 870 23) = a (.wire 19 79) * a (.virt 3971) := by
  have c53538 := (publicBatchWrapper86_copies1673 a h).2.2.1
  have c53539 := (publicBatchWrapper86_copies1673 a h).2.2.2.1
  have c53540 := (publicBatchWrapper86_copies1673 a h).2.2.2.2.1
  have e_870_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row870 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_870_5
  simp only [← c53538, ← c53539, ← c53540] at e_870_5
  have hr := e_870_5
  linear_combination hr

theorem publicBatchWrapper86_f17049 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 870 27) = a (.wire 19 79) * a (.virt 3972) := by
  have c53541 := (publicBatchWrapper86_copies1673 a h).2.2.2.2.2.1
  have c53542 := (publicBatchWrapper86_copies1673 a h).2.2.2.2.2.2.1
  have c53543 := (publicBatchWrapper86_copies1673 a h).2.2.2.2.2.2.2.1
  have e_870_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row870 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_870_6
  simp only [← c53541, ← c53542, ← c53543] at e_870_6
  have hr := e_870_6
  linear_combination hr

theorem publicBatchWrapper86_f17050 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 870 31) = a (.wire 19 79) * a (.virt 3973) := by
  have c53544 := (publicBatchWrapper86_copies1673 a h).2.2.2.2.2.2.2.2.1
  have c53545 := (publicBatchWrapper86_copies1673 a h).2.2.2.2.2.2.2.2.2.1
  have c53546 := (publicBatchWrapper86_copies1673 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_870_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row870 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_870_7
  simp only [← c53544, ← c53545, ← c53546] at e_870_7
  have hr := e_870_7
  linear_combination hr

theorem publicBatchWrapper86_f17051 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 870 35) = a (.wire 19 79) * a (.virt 3974) := by
  have c53547 := (publicBatchWrapper86_copies1673 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c53548 := (publicBatchWrapper86_copies1673 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53549 := (publicBatchWrapper86_copies1673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_870_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row870 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_870_8
  simp only [← c53547, ← c53548, ← c53549] at e_870_8
  have hr := e_870_8
  linear_combination hr

theorem publicBatchWrapper86_f17052 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 870 39) = a (.wire 19 79) * a (.virt 3975) := by
  have c53550 := (publicBatchWrapper86_copies1673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53551 := (publicBatchWrapper86_copies1673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53552 := (publicBatchWrapper86_copies1673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_870_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row870 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_870_9
  simp only [← c53550, ← c53551, ← c53552] at e_870_9
  have hr := e_870_9
  linear_combination hr

theorem publicBatchWrapper86_f17053 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 870 43) = a (.wire 19 79) * a (.virt 3976) := by
  have c53553 := (publicBatchWrapper86_copies1673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53554 := (publicBatchWrapper86_copies1673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53555 := (publicBatchWrapper86_copies1673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_870_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row870 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_870_10
  simp only [← c53553, ← c53554, ← c53555] at e_870_10
  have hr := e_870_10
  linear_combination hr

theorem publicBatchWrapper86_f17054 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 870 47) = a (.wire 19 79) * a (.virt 3977) := by
  have c53556 := (publicBatchWrapper86_copies1673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53557 := (publicBatchWrapper86_copies1673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53558 := (publicBatchWrapper86_copies1673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_870_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row870 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_870_11
  simp only [← c53556, ← c53557, ← c53558] at e_870_11
  have hr := e_870_11
  linear_combination hr

theorem publicBatchWrapper86_f17055 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 870 51) = a (.wire 19 79) * a (.virt 3978) := by
  have c53559 := (publicBatchWrapper86_copies1673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53560 := (publicBatchWrapper86_copies1673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53561 := (publicBatchWrapper86_copies1673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_870_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row870 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_870_12
  simp only [← c53559, ← c53560, ← c53561] at e_870_12
  have hr := e_870_12
  linear_combination hr

theorem publicBatchWrapper86_f17056 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 870 55) = a (.wire 19 79) * a (.virt 3979) := by
  have c53562 := (publicBatchWrapper86_copies1673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53563 := (publicBatchWrapper86_copies1673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53564 := (publicBatchWrapper86_copies1673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_870_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row870 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_870_13
  simp only [← c53562, ← c53563, ← c53564] at e_870_13
  have hr := e_870_13
  linear_combination hr

theorem publicBatchWrapper86_f17057 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 870 59) = a (.wire 19 79) * a (.virt 3980) := by
  have c53565 := (publicBatchWrapper86_copies1673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53566 := (publicBatchWrapper86_copies1673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53567 := (publicBatchWrapper86_copies1673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_870_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row870 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_870_14
  simp only [← c53565, ← c53566, ← c53567] at e_870_14
  have hr := e_870_14
  linear_combination hr

theorem publicBatchWrapper86_f17058 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 870 63) = a (.wire 19 79) * a (.virt 3981) := by
  have c53568 := (publicBatchWrapper86_copies1674 a h).1
  have c53569 := (publicBatchWrapper86_copies1674 a h).2.1
  have c53570 := (publicBatchWrapper86_copies1674 a h).2.2.1
  have e_870_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row870 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_870_15
  simp only [← c53568, ← c53569, ← c53570] at e_870_15
  have hr := e_870_15
  linear_combination hr

theorem publicBatchWrapper86_f17059 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 870 67) = a (.wire 19 79) * a (.virt 3982) := by
  have c53571 := (publicBatchWrapper86_copies1674 a h).2.2.2.1
  have c53572 := (publicBatchWrapper86_copies1674 a h).2.2.2.2.1
  have c53573 := (publicBatchWrapper86_copies1674 a h).2.2.2.2.2.1
  have e_870_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row870 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_870_16
  simp only [← c53571, ← c53572, ← c53573] at e_870_16
  have hr := e_870_16
  linear_combination hr

theorem publicBatchWrapper86_f17060 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 870 71) = a (.wire 19 79) * a (.virt 3983) := by
  have c53574 := (publicBatchWrapper86_copies1674 a h).2.2.2.2.2.2.1
  have c53575 := (publicBatchWrapper86_copies1674 a h).2.2.2.2.2.2.2.1
  have c53576 := (publicBatchWrapper86_copies1674 a h).2.2.2.2.2.2.2.2.1
  have e_870_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row870 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_870_17
  simp only [← c53574, ← c53575, ← c53576] at e_870_17
  have hr := e_870_17
  linear_combination hr

theorem publicBatchWrapper86_f17061 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 870 75) = a (.wire 19 79) * a (.virt 3984) := by
  have c53577 := (publicBatchWrapper86_copies1674 a h).2.2.2.2.2.2.2.2.2.1
  have c53578 := (publicBatchWrapper86_copies1674 a h).2.2.2.2.2.2.2.2.2.2.1
  have c53579 := (publicBatchWrapper86_copies1674 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_870_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row870 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_870_18
  simp only [← c53577, ← c53578, ← c53579] at e_870_18
  have hr := e_870_18
  linear_combination hr

theorem publicBatchWrapper86_f17062 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 870 79) = a (.wire 19 79) * a (.virt 3985) := by
  have c53580 := (publicBatchWrapper86_copies1674 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53581 := (publicBatchWrapper86_copies1674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53582 := (publicBatchWrapper86_copies1674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_870_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row870 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_870_19
  simp only [← c53580, ← c53581, ← c53582] at e_870_19
  have hr := e_870_19
  linear_combination hr

theorem publicBatchWrapper86_f17063 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 871 3) = a (.wire 19 79) * a (.virt 3986) := by
  have c53583 := (publicBatchWrapper86_copies1674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53584 := (publicBatchWrapper86_copies1674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53585 := (publicBatchWrapper86_copies1674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_871_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row871 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_871_0
  simp only [← c53583, ← c53584, ← c53585] at e_871_0
  have hr := e_871_0
  linear_combination hr

theorem publicBatchWrapper86_f17064 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 871 7) = a (.wire 19 79) * a (.virt 3987) := by
  have c53586 := (publicBatchWrapper86_copies1674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53587 := (publicBatchWrapper86_copies1674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53588 := (publicBatchWrapper86_copies1674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_871_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row871 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_871_1
  simp only [← c53586, ← c53587, ← c53588] at e_871_1
  have hr := e_871_1
  linear_combination hr

theorem publicBatchWrapper86_f17065 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 871 11) = a (.wire 19 79) * a (.virt 3988) := by
  have c53589 := (publicBatchWrapper86_copies1674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53590 := (publicBatchWrapper86_copies1674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53591 := (publicBatchWrapper86_copies1674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_871_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row871 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_871_2
  simp only [← c53589, ← c53590, ← c53591] at e_871_2
  have hr := e_871_2
  linear_combination hr

theorem publicBatchWrapper86_f17066 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 871 15) = a (.wire 19 79) * a (.virt 3989) := by
  have c53592 := (publicBatchWrapper86_copies1674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53593 := (publicBatchWrapper86_copies1674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53594 := (publicBatchWrapper86_copies1674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_871_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row871 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_871_3
  simp only [← c53592, ← c53593, ← c53594] at e_871_3
  have hr := e_871_3
  linear_combination hr

theorem publicBatchWrapper86_f17067 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 871 19) = a (.wire 19 79) * a (.virt 3990) := by
  have c53595 := (publicBatchWrapper86_copies1674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53596 := (publicBatchWrapper86_copies1674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53597 := (publicBatchWrapper86_copies1674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_871_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row871 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_871_4
  simp only [← c53595, ← c53596, ← c53597] at e_871_4
  have hr := e_871_4
  linear_combination hr

theorem publicBatchWrapper86_f17068 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 871 23) = a (.wire 19 79) * a (.virt 3991) := by
  have c53598 := (publicBatchWrapper86_copies1674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53599 := (publicBatchWrapper86_copies1674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c53600 := (publicBatchWrapper86_copies1675 a h).1
  have e_871_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row871 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_871_5
  simp only [← c53598, ← c53599, ← c53600] at e_871_5
  have hr := e_871_5
  linear_combination hr

theorem publicBatchWrapper86_f17069 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 871 27) = a (.wire 19 79) * a (.virt 3992) := by
  have c53601 := (publicBatchWrapper86_copies1675 a h).2.1
  have c53602 := (publicBatchWrapper86_copies1675 a h).2.2.1
  have c53603 := (publicBatchWrapper86_copies1675 a h).2.2.2.1
  have e_871_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row871 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_871_6
  simp only [← c53601, ← c53602, ← c53603] at e_871_6
  have hr := e_871_6
  linear_combination hr

theorem publicBatchWrapper86_f17070 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 871 31) = a (.wire 19 79) * a (.virt 3993) := by
  have c53604 := (publicBatchWrapper86_copies1675 a h).2.2.2.2.1
  have c53605 := (publicBatchWrapper86_copies1675 a h).2.2.2.2.2.1
  have c53606 := (publicBatchWrapper86_copies1675 a h).2.2.2.2.2.2.1
  have e_871_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row871 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_871_7
  simp only [← c53604, ← c53605, ← c53606] at e_871_7
  have hr := e_871_7
  linear_combination hr

theorem publicBatchWrapper86_f17071 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 871 35) = a (.wire 19 79) * a (.virt 3994) := by
  have c53607 := (publicBatchWrapper86_copies1675 a h).2.2.2.2.2.2.2.1
  have c53608 := (publicBatchWrapper86_copies1675 a h).2.2.2.2.2.2.2.2.1
  have c53609 := (publicBatchWrapper86_copies1675 a h).2.2.2.2.2.2.2.2.2.1
  have e_871_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row871 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_871_8
  simp only [← c53607, ← c53608, ← c53609] at e_871_8
  have hr := e_871_8
  linear_combination hr

theorem publicBatchWrapper86_f17072 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 871 39) = a (.wire 19 79) * a (.virt 3995) := by
  have c53610 := (publicBatchWrapper86_copies1675 a h).2.2.2.2.2.2.2.2.2.2.1
  have c53611 := (publicBatchWrapper86_copies1675 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c53612 := (publicBatchWrapper86_copies1675 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_871_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row871 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_871_9
  simp only [← c53610, ← c53611, ← c53612] at e_871_9
  have hr := e_871_9
  linear_combination hr

theorem publicBatchWrapper86_f17073 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 871 43) = a (.wire 19 79) * a (.virt 3996) := by
  have c53613 := (publicBatchWrapper86_copies1675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53614 := (publicBatchWrapper86_copies1675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53615 := (publicBatchWrapper86_copies1675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_871_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row871 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_871_10
  simp only [← c53613, ← c53614, ← c53615] at e_871_10
  have hr := e_871_10
  linear_combination hr

theorem publicBatchWrapper86_f17074 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 871 47) = a (.wire 19 79) * a (.virt 3997) := by
  have c53616 := (publicBatchWrapper86_copies1675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53617 := (publicBatchWrapper86_copies1675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53618 := (publicBatchWrapper86_copies1675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_871_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row871 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_871_11
  simp only [← c53616, ← c53617, ← c53618] at e_871_11
  have hr := e_871_11
  linear_combination hr

theorem publicBatchWrapper86_f17075 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 871 51) = a (.wire 19 79) * a (.virt 3998) := by
  have c53619 := (publicBatchWrapper86_copies1675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53620 := (publicBatchWrapper86_copies1675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53621 := (publicBatchWrapper86_copies1675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_871_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row871 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_871_12
  simp only [← c53619, ← c53620, ← c53621] at e_871_12
  have hr := e_871_12
  linear_combination hr

theorem publicBatchWrapper86_f17076 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 871 55) = a (.wire 19 79) * a (.virt 3999) := by
  have c53622 := (publicBatchWrapper86_copies1675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53623 := (publicBatchWrapper86_copies1675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53624 := (publicBatchWrapper86_copies1675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_871_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row871 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_871_13
  simp only [← c53622, ← c53623, ← c53624] at e_871_13
  have hr := e_871_13
  linear_combination hr

theorem publicBatchWrapper86_f17077 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 871 59) = a (.wire 19 79) * a (.virt 4000) := by
  have c53625 := (publicBatchWrapper86_copies1675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53626 := (publicBatchWrapper86_copies1675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53627 := (publicBatchWrapper86_copies1675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_871_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row871 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_871_14
  simp only [← c53625, ← c53626, ← c53627] at e_871_14
  have hr := e_871_14
  linear_combination hr

theorem publicBatchWrapper86_f17078 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 871 63) = a (.wire 19 79) * a (.virt 4001) := by
  have c53628 := (publicBatchWrapper86_copies1675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53629 := (publicBatchWrapper86_copies1675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53630 := (publicBatchWrapper86_copies1675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_871_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row871 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_871_15
  simp only [← c53628, ← c53629, ← c53630] at e_871_15
  have hr := e_871_15
  linear_combination hr

theorem publicBatchWrapper86_f17079 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 871 67) = a (.wire 21 35) * a (.virt 4170) := by
  have c53631 := (publicBatchWrapper86_copies1675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c53632 := (publicBatchWrapper86_copies1676 a h).1
  have c53633 := (publicBatchWrapper86_copies1676 a h).2.1
  have e_871_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row871 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_871_16
  simp only [← c53631, ← c53632, ← c53633] at e_871_16
  have hr := e_871_16
  linear_combination hr

theorem publicBatchWrapper86_f17080 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 871 71) = a (.wire 21 35) * a (.virt 4171) := by
  have c53634 := (publicBatchWrapper86_copies1676 a h).2.2.1
  have c53635 := (publicBatchWrapper86_copies1676 a h).2.2.2.1
  have c53636 := (publicBatchWrapper86_copies1676 a h).2.2.2.2.1
  have e_871_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row871 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_871_17
  simp only [← c53634, ← c53635, ← c53636] at e_871_17
  have hr := e_871_17
  linear_combination hr

theorem publicBatchWrapper86_f17081 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 871 75) = a (.wire 21 35) * a (.virt 4172) := by
  have c53637 := (publicBatchWrapper86_copies1676 a h).2.2.2.2.2.1
  have c53638 := (publicBatchWrapper86_copies1676 a h).2.2.2.2.2.2.1
  have c53639 := (publicBatchWrapper86_copies1676 a h).2.2.2.2.2.2.2.1
  have e_871_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row871 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_871_18
  simp only [← c53637, ← c53638, ← c53639] at e_871_18
  have hr := e_871_18
  linear_combination hr

theorem publicBatchWrapper86_f17082 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 871 79) = a (.wire 21 35) * a (.virt 4173) := by
  have c53640 := (publicBatchWrapper86_copies1676 a h).2.2.2.2.2.2.2.2.1
  have c53641 := (publicBatchWrapper86_copies1676 a h).2.2.2.2.2.2.2.2.2.1
  have c53642 := (publicBatchWrapper86_copies1676 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_871_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row871 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_871_19
  simp only [← c53640, ← c53641, ← c53642] at e_871_19
  have hr := e_871_19
  linear_combination hr

theorem publicBatchWrapper86_f17083 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 872 3) = a (.wire 21 35) * a (.virt 4174) := by
  have c53643 := (publicBatchWrapper86_copies1676 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c53644 := (publicBatchWrapper86_copies1676 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53645 := (publicBatchWrapper86_copies1676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_872_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row872 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_872_0
  simp only [← c53643, ← c53644, ← c53645] at e_872_0
  have hr := e_872_0
  linear_combination hr

theorem publicBatchWrapper86_f17084 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 872 7) = a (.wire 21 35) * a (.virt 4175) := by
  have c53646 := (publicBatchWrapper86_copies1676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53647 := (publicBatchWrapper86_copies1676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53648 := (publicBatchWrapper86_copies1676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_872_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row872 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_872_1
  simp only [← c53646, ← c53647, ← c53648] at e_872_1
  have hr := e_872_1
  linear_combination hr

theorem publicBatchWrapper86_f17085 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 872 11) = a (.wire 21 35) * a (.virt 4176) := by
  have c53649 := (publicBatchWrapper86_copies1676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53650 := (publicBatchWrapper86_copies1676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53651 := (publicBatchWrapper86_copies1676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_872_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row872 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_872_2
  simp only [← c53649, ← c53650, ← c53651] at e_872_2
  have hr := e_872_2
  linear_combination hr

theorem publicBatchWrapper86_f17086 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 872 15) = a (.wire 21 35) * a (.virt 4177) := by
  have c53652 := (publicBatchWrapper86_copies1676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53653 := (publicBatchWrapper86_copies1676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53654 := (publicBatchWrapper86_copies1676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_872_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row872 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_872_3
  simp only [← c53652, ← c53653, ← c53654] at e_872_3
  have hr := e_872_3
  linear_combination hr

theorem publicBatchWrapper86_f17087 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 872 19) = a (.wire 21 35) * a (.virt 4178) := by
  have c53655 := (publicBatchWrapper86_copies1676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53656 := (publicBatchWrapper86_copies1676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53657 := (publicBatchWrapper86_copies1676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_872_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row872 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_872_4
  simp only [← c53655, ← c53656, ← c53657] at e_872_4
  have hr := e_872_4
  linear_combination hr

theorem publicBatchWrapper86_f17088 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 872 23) = a (.wire 21 35) * a (.virt 4179) := by
  have c53658 := (publicBatchWrapper86_copies1676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53659 := (publicBatchWrapper86_copies1676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53660 := (publicBatchWrapper86_copies1676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_872_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row872 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_872_5
  simp only [← c53658, ← c53659, ← c53660] at e_872_5
  have hr := e_872_5
  linear_combination hr

theorem publicBatchWrapper86_f17089 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 872 27) = a (.wire 21 35) * a (.virt 4180) := by
  have c53661 := (publicBatchWrapper86_copies1676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53662 := (publicBatchWrapper86_copies1676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53663 := (publicBatchWrapper86_copies1676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_872_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row872 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_872_6
  simp only [← c53661, ← c53662, ← c53663] at e_872_6
  have hr := e_872_6
  linear_combination hr

theorem publicBatchWrapper86_f17090 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 872 31) = a (.wire 21 35) * a (.virt 4181) := by
  have c53664 := (publicBatchWrapper86_copies1677 a h).1
  have c53665 := (publicBatchWrapper86_copies1677 a h).2.1
  have c53666 := (publicBatchWrapper86_copies1677 a h).2.2.1
  have e_872_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row872 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_872_7
  simp only [← c53664, ← c53665, ← c53666] at e_872_7
  have hr := e_872_7
  linear_combination hr

theorem publicBatchWrapper86_f17091 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 872 35) = a (.wire 21 35) * a (.virt 4182) := by
  have c53667 := (publicBatchWrapper86_copies1677 a h).2.2.2.1
  have c53668 := (publicBatchWrapper86_copies1677 a h).2.2.2.2.1
  have c53669 := (publicBatchWrapper86_copies1677 a h).2.2.2.2.2.1
  have e_872_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row872 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_872_8
  simp only [← c53667, ← c53668, ← c53669] at e_872_8
  have hr := e_872_8
  linear_combination hr

theorem publicBatchWrapper86_f17092 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 872 39) = a (.wire 21 35) * a (.virt 4183) := by
  have c53670 := (publicBatchWrapper86_copies1677 a h).2.2.2.2.2.2.1
  have c53671 := (publicBatchWrapper86_copies1677 a h).2.2.2.2.2.2.2.1
  have c53672 := (publicBatchWrapper86_copies1677 a h).2.2.2.2.2.2.2.2.1
  have e_872_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row872 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_872_9
  simp only [← c53670, ← c53671, ← c53672] at e_872_9
  have hr := e_872_9
  linear_combination hr

theorem publicBatchWrapper86_f17093 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 872 43) = a (.wire 21 35) * a (.virt 4184) := by
  have c53673 := (publicBatchWrapper86_copies1677 a h).2.2.2.2.2.2.2.2.2.1
  have c53674 := (publicBatchWrapper86_copies1677 a h).2.2.2.2.2.2.2.2.2.2.1
  have c53675 := (publicBatchWrapper86_copies1677 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_872_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row872 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_872_10
  simp only [← c53673, ← c53674, ← c53675] at e_872_10
  have hr := e_872_10
  linear_combination hr

theorem publicBatchWrapper86_f17094 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 872 47) = a (.wire 21 35) * a (.virt 4185) := by
  have c53676 := (publicBatchWrapper86_copies1677 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53677 := (publicBatchWrapper86_copies1677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53678 := (publicBatchWrapper86_copies1677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_872_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row872 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_872_11
  simp only [← c53676, ← c53677, ← c53678] at e_872_11
  have hr := e_872_11
  linear_combination hr

theorem publicBatchWrapper86_f17095 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 872 51) = a (.wire 21 35) * a (.virt 4186) := by
  have c53679 := (publicBatchWrapper86_copies1677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53680 := (publicBatchWrapper86_copies1677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53681 := (publicBatchWrapper86_copies1677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_872_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row872 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_872_12
  simp only [← c53679, ← c53680, ← c53681] at e_872_12
  have hr := e_872_12
  linear_combination hr

theorem publicBatchWrapper86_f17096 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 872 55) = a (.wire 21 35) * a (.virt 4187) := by
  have c53682 := (publicBatchWrapper86_copies1677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53683 := (publicBatchWrapper86_copies1677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53684 := (publicBatchWrapper86_copies1677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_872_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row872 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_872_13
  simp only [← c53682, ← c53683, ← c53684] at e_872_13
  have hr := e_872_13
  linear_combination hr

theorem publicBatchWrapper86_f17097 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 872 59) = a (.wire 21 35) * a (.virt 4188) := by
  have c53685 := (publicBatchWrapper86_copies1677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53686 := (publicBatchWrapper86_copies1677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53687 := (publicBatchWrapper86_copies1677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_872_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row872 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_872_14
  simp only [← c53685, ← c53686, ← c53687] at e_872_14
  have hr := e_872_14
  linear_combination hr

theorem publicBatchWrapper86_f17098 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 872 63) = a (.wire 21 35) * a (.virt 4189) := by
  have c53688 := (publicBatchWrapper86_copies1677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53689 := (publicBatchWrapper86_copies1677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53690 := (publicBatchWrapper86_copies1677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_872_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row872 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_872_15
  simp only [← c53688, ← c53689, ← c53690] at e_872_15
  have hr := e_872_15
  linear_combination hr

theorem publicBatchWrapper86_f17099 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 872 67) = a (.wire 21 35) * a (.virt 4190) := by
  have c53691 := (publicBatchWrapper86_copies1677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53692 := (publicBatchWrapper86_copies1677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53693 := (publicBatchWrapper86_copies1677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_872_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row872 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_872_16
  simp only [← c53691, ← c53692, ← c53693] at e_872_16
  have hr := e_872_16
  linear_combination hr

theorem publicBatchWrapper86_f17100 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 872 71) = a (.wire 21 35) * a (.virt 4191) := by
  have c53694 := (publicBatchWrapper86_copies1677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53695 := (publicBatchWrapper86_copies1677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c53696 := (publicBatchWrapper86_copies1678 a h).1
  have e_872_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row872 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_872_17
  simp only [← c53694, ← c53695, ← c53696] at e_872_17
  have hr := e_872_17
  linear_combination hr

theorem publicBatchWrapper86_f17101 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 872 75) = a (.wire 21 35) * a (.virt 4192) := by
  have c53697 := (publicBatchWrapper86_copies1678 a h).2.1
  have c53698 := (publicBatchWrapper86_copies1678 a h).2.2.1
  have c53699 := (publicBatchWrapper86_copies1678 a h).2.2.2.1
  have e_872_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row872 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_872_18
  simp only [← c53697, ← c53698, ← c53699] at e_872_18
  have hr := e_872_18
  linear_combination hr

theorem publicBatchWrapper86_f17102 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 872 79) = a (.wire 21 35) * a (.virt 4193) := by
  have c53700 := (publicBatchWrapper86_copies1678 a h).2.2.2.2.1
  have c53701 := (publicBatchWrapper86_copies1678 a h).2.2.2.2.2.1
  have c53702 := (publicBatchWrapper86_copies1678 a h).2.2.2.2.2.2.1
  have e_872_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row872 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_872_19
  simp only [← c53700, ← c53701, ← c53702] at e_872_19
  have hr := e_872_19
  linear_combination hr

theorem publicBatchWrapper86_f17103 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 873 3) = a (.wire 21 35) * a (.virt 4194) := by
  have c53703 := (publicBatchWrapper86_copies1678 a h).2.2.2.2.2.2.2.1
  have c53704 := (publicBatchWrapper86_copies1678 a h).2.2.2.2.2.2.2.2.1
  have c53705 := (publicBatchWrapper86_copies1678 a h).2.2.2.2.2.2.2.2.2.1
  have e_873_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row873 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_873_0
  simp only [← c53703, ← c53704, ← c53705] at e_873_0
  have hr := e_873_0
  linear_combination hr

theorem publicBatchWrapper86_f17104 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 873 7) = a (.wire 21 35) * a (.virt 4195) := by
  have c53706 := (publicBatchWrapper86_copies1678 a h).2.2.2.2.2.2.2.2.2.2.1
  have c53707 := (publicBatchWrapper86_copies1678 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c53708 := (publicBatchWrapper86_copies1678 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_873_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row873 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_873_1
  simp only [← c53706, ← c53707, ← c53708] at e_873_1
  have hr := e_873_1
  linear_combination hr

theorem publicBatchWrapper86_f17105 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 873 11) = a (.wire 21 35) * a (.virt 4196) := by
  have c53709 := (publicBatchWrapper86_copies1678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53710 := (publicBatchWrapper86_copies1678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53711 := (publicBatchWrapper86_copies1678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_873_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row873 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_873_2
  simp only [← c53709, ← c53710, ← c53711] at e_873_2
  have hr := e_873_2
  linear_combination hr

theorem publicBatchWrapper86_f17106 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 873 15) = a (.wire 21 35) * a (.virt 4197) := by
  have c53712 := (publicBatchWrapper86_copies1678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53713 := (publicBatchWrapper86_copies1678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53714 := (publicBatchWrapper86_copies1678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_873_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row873 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_873_3
  simp only [← c53712, ← c53713, ← c53714] at e_873_3
  have hr := e_873_3
  linear_combination hr

theorem publicBatchWrapper86_f17107 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 873 19) = a (.wire 21 35) * a (.virt 4198) := by
  have c53715 := (publicBatchWrapper86_copies1678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53716 := (publicBatchWrapper86_copies1678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53717 := (publicBatchWrapper86_copies1678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_873_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row873 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_873_4
  simp only [← c53715, ← c53716, ← c53717] at e_873_4
  have hr := e_873_4
  linear_combination hr

theorem publicBatchWrapper86_f17108 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 873 23) = a (.wire 21 35) * a (.virt 4199) := by
  have c53718 := (publicBatchWrapper86_copies1678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53719 := (publicBatchWrapper86_copies1678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53720 := (publicBatchWrapper86_copies1678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_873_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row873 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_873_5
  simp only [← c53718, ← c53719, ← c53720] at e_873_5
  have hr := e_873_5
  linear_combination hr

theorem publicBatchWrapper86_f17109 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 873 27) = a (.wire 21 35) * a (.virt 4200) := by
  have c53721 := (publicBatchWrapper86_copies1678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53722 := (publicBatchWrapper86_copies1678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53723 := (publicBatchWrapper86_copies1678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_873_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row873 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_873_6
  simp only [← c53721, ← c53722, ← c53723] at e_873_6
  have hr := e_873_6
  linear_combination hr

theorem publicBatchWrapper86_f17110 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 873 31) = a (.wire 21 35) * a (.virt 4201) := by
  have c53724 := (publicBatchWrapper86_copies1678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53725 := (publicBatchWrapper86_copies1678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53726 := (publicBatchWrapper86_copies1678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_873_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row873 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_873_7
  simp only [← c53724, ← c53725, ← c53726] at e_873_7
  have hr := e_873_7
  linear_combination hr

theorem publicBatchWrapper86_f17111 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 873 35) = a (.wire 21 71) * a (.virt 4370) := by
  have c53727 := (publicBatchWrapper86_copies1678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c53728 := (publicBatchWrapper86_copies1679 a h).1
  have c53729 := (publicBatchWrapper86_copies1679 a h).2.1
  have e_873_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row873 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_873_8
  simp only [← c53727, ← c53728, ← c53729] at e_873_8
  have hr := e_873_8
  linear_combination hr

theorem publicBatchWrapper86_f17112 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 873 39) = a (.wire 21 71) * a (.virt 4371) := by
  have c53730 := (publicBatchWrapper86_copies1679 a h).2.2.1
  have c53731 := (publicBatchWrapper86_copies1679 a h).2.2.2.1
  have c53732 := (publicBatchWrapper86_copies1679 a h).2.2.2.2.1
  have e_873_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row873 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_873_9
  simp only [← c53730, ← c53731, ← c53732] at e_873_9
  have hr := e_873_9
  linear_combination hr

theorem publicBatchWrapper86_f17113 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 873 43) = a (.wire 21 71) * a (.virt 4372) := by
  have c53733 := (publicBatchWrapper86_copies1679 a h).2.2.2.2.2.1
  have c53734 := (publicBatchWrapper86_copies1679 a h).2.2.2.2.2.2.1
  have c53735 := (publicBatchWrapper86_copies1679 a h).2.2.2.2.2.2.2.1
  have e_873_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row873 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_873_10
  simp only [← c53733, ← c53734, ← c53735] at e_873_10
  have hr := e_873_10
  linear_combination hr

theorem publicBatchWrapper86_f17114 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 873 47) = a (.wire 21 71) * a (.virt 4373) := by
  have c53736 := (publicBatchWrapper86_copies1679 a h).2.2.2.2.2.2.2.2.1
  have c53737 := (publicBatchWrapper86_copies1679 a h).2.2.2.2.2.2.2.2.2.1
  have c53738 := (publicBatchWrapper86_copies1679 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_873_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row873 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_873_11
  simp only [← c53736, ← c53737, ← c53738] at e_873_11
  have hr := e_873_11
  linear_combination hr

theorem publicBatchWrapper86_f17115 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 873 51) = a (.wire 21 71) * a (.virt 4374) := by
  have c53739 := (publicBatchWrapper86_copies1679 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c53740 := (publicBatchWrapper86_copies1679 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53741 := (publicBatchWrapper86_copies1679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_873_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row873 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_873_12
  simp only [← c53739, ← c53740, ← c53741] at e_873_12
  have hr := e_873_12
  linear_combination hr

theorem publicBatchWrapper86_f17116 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 873 55) = a (.wire 21 71) * a (.virt 4375) := by
  have c53742 := (publicBatchWrapper86_copies1679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53743 := (publicBatchWrapper86_copies1679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53744 := (publicBatchWrapper86_copies1679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_873_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row873 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_873_13
  simp only [← c53742, ← c53743, ← c53744] at e_873_13
  have hr := e_873_13
  linear_combination hr

theorem publicBatchWrapper86_f17117 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 873 59) = a (.wire 21 71) * a (.virt 4376) := by
  have c53745 := (publicBatchWrapper86_copies1679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53746 := (publicBatchWrapper86_copies1679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53747 := (publicBatchWrapper86_copies1679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_873_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row873 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_873_14
  simp only [← c53745, ← c53746, ← c53747] at e_873_14
  have hr := e_873_14
  linear_combination hr

theorem publicBatchWrapper86_f17118 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 873 63) = a (.wire 21 71) * a (.virt 4377) := by
  have c53748 := (publicBatchWrapper86_copies1679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53749 := (publicBatchWrapper86_copies1679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53750 := (publicBatchWrapper86_copies1679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_873_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row873 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_873_15
  simp only [← c53748, ← c53749, ← c53750] at e_873_15
  have hr := e_873_15
  linear_combination hr

theorem publicBatchWrapper86_f17119 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 873 67) = a (.wire 21 71) * a (.virt 4378) := by
  have c53751 := (publicBatchWrapper86_copies1679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53752 := (publicBatchWrapper86_copies1679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53753 := (publicBatchWrapper86_copies1679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_873_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row873 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_873_16
  simp only [← c53751, ← c53752, ← c53753] at e_873_16
  have hr := e_873_16
  linear_combination hr

theorem publicBatchWrapper86_f17120 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 873 71) = a (.wire 21 71) * a (.virt 4379) := by
  have c53754 := (publicBatchWrapper86_copies1679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53755 := (publicBatchWrapper86_copies1679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53756 := (publicBatchWrapper86_copies1679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_873_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row873 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_873_17
  simp only [← c53754, ← c53755, ← c53756] at e_873_17
  have hr := e_873_17
  linear_combination hr

theorem publicBatchWrapper86_f17121 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 873 75) = a (.wire 21 71) * a (.virt 4380) := by
  have c53757 := (publicBatchWrapper86_copies1679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53758 := (publicBatchWrapper86_copies1679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53759 := (publicBatchWrapper86_copies1679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_873_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row873 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_873_18
  simp only [← c53757, ← c53758, ← c53759] at e_873_18
  have hr := e_873_18
  linear_combination hr

theorem publicBatchWrapper86_f17122 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 873 79) = a (.wire 21 71) * a (.virt 4381) := by
  have c53760 := (publicBatchWrapper86_copies1680 a h).1
  have c53761 := (publicBatchWrapper86_copies1680 a h).2.1
  have c53762 := (publicBatchWrapper86_copies1680 a h).2.2.1
  have e_873_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row873 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_873_19
  simp only [← c53760, ← c53761, ← c53762] at e_873_19
  have hr := e_873_19
  linear_combination hr

theorem publicBatchWrapper86_f17123 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 874 3) = a (.wire 21 71) * a (.virt 4382) := by
  have c53763 := (publicBatchWrapper86_copies1680 a h).2.2.2.1
  have c53764 := (publicBatchWrapper86_copies1680 a h).2.2.2.2.1
  have c53765 := (publicBatchWrapper86_copies1680 a h).2.2.2.2.2.1
  have e_874_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row874 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_874_0
  simp only [← c53763, ← c53764, ← c53765] at e_874_0
  have hr := e_874_0
  linear_combination hr

theorem publicBatchWrapper86_f17124 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 874 7) = a (.wire 21 71) * a (.virt 4383) := by
  have c53766 := (publicBatchWrapper86_copies1680 a h).2.2.2.2.2.2.1
  have c53767 := (publicBatchWrapper86_copies1680 a h).2.2.2.2.2.2.2.1
  have c53768 := (publicBatchWrapper86_copies1680 a h).2.2.2.2.2.2.2.2.1
  have e_874_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row874 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_874_1
  simp only [← c53766, ← c53767, ← c53768] at e_874_1
  have hr := e_874_1
  linear_combination hr

theorem publicBatchWrapper86_f17125 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 874 11) = a (.wire 21 71) * a (.virt 4384) := by
  have c53769 := (publicBatchWrapper86_copies1680 a h).2.2.2.2.2.2.2.2.2.1
  have c53770 := (publicBatchWrapper86_copies1680 a h).2.2.2.2.2.2.2.2.2.2.1
  have c53771 := (publicBatchWrapper86_copies1680 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_874_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row874 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_874_2
  simp only [← c53769, ← c53770, ← c53771] at e_874_2
  have hr := e_874_2
  linear_combination hr

theorem publicBatchWrapper86_f17126 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 874 15) = a (.wire 21 71) * a (.virt 4385) := by
  have c53772 := (publicBatchWrapper86_copies1680 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53773 := (publicBatchWrapper86_copies1680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53774 := (publicBatchWrapper86_copies1680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_874_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row874 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_874_3
  simp only [← c53772, ← c53773, ← c53774] at e_874_3
  have hr := e_874_3
  linear_combination hr

theorem publicBatchWrapper86_f17127 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 874 19) = a (.wire 21 71) * a (.virt 4386) := by
  have c53775 := (publicBatchWrapper86_copies1680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53776 := (publicBatchWrapper86_copies1680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53777 := (publicBatchWrapper86_copies1680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_874_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row874 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_874_4
  simp only [← c53775, ← c53776, ← c53777] at e_874_4
  have hr := e_874_4
  linear_combination hr

theorem publicBatchWrapper86_f17128 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 874 23) = a (.wire 21 71) * a (.virt 4387) := by
  have c53778 := (publicBatchWrapper86_copies1680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53779 := (publicBatchWrapper86_copies1680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53780 := (publicBatchWrapper86_copies1680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_874_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row874 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_874_5
  simp only [← c53778, ← c53779, ← c53780] at e_874_5
  have hr := e_874_5
  linear_combination hr

theorem publicBatchWrapper86_f17129 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 874 27) = a (.wire 21 71) * a (.virt 4388) := by
  have c53781 := (publicBatchWrapper86_copies1680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53782 := (publicBatchWrapper86_copies1680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53783 := (publicBatchWrapper86_copies1680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_874_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row874 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_874_6
  simp only [← c53781, ← c53782, ← c53783] at e_874_6
  have hr := e_874_6
  linear_combination hr

theorem publicBatchWrapper86_f17130 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 874 31) = a (.wire 21 71) * a (.virt 4389) := by
  have c53784 := (publicBatchWrapper86_copies1680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53785 := (publicBatchWrapper86_copies1680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53786 := (publicBatchWrapper86_copies1680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_874_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row874 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_874_7
  simp only [← c53784, ← c53785, ← c53786] at e_874_7
  have hr := e_874_7
  linear_combination hr

theorem publicBatchWrapper86_f17131 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 874 35) = a (.wire 21 71) * a (.virt 4390) := by
  have c53787 := (publicBatchWrapper86_copies1680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53788 := (publicBatchWrapper86_copies1680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53789 := (publicBatchWrapper86_copies1680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_874_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row874 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_874_8
  simp only [← c53787, ← c53788, ← c53789] at e_874_8
  have hr := e_874_8
  linear_combination hr

theorem publicBatchWrapper86_f17132 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 874 39) = a (.wire 21 71) * a (.virt 4391) := by
  have c53790 := (publicBatchWrapper86_copies1680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53791 := (publicBatchWrapper86_copies1680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c53792 := (publicBatchWrapper86_copies1681 a h).1
  have e_874_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row874 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_874_9
  simp only [← c53790, ← c53791, ← c53792] at e_874_9
  have hr := e_874_9
  linear_combination hr

theorem publicBatchWrapper86_f17133 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 874 43) = a (.wire 21 71) * a (.virt 4392) := by
  have c53793 := (publicBatchWrapper86_copies1681 a h).2.1
  have c53794 := (publicBatchWrapper86_copies1681 a h).2.2.1
  have c53795 := (publicBatchWrapper86_copies1681 a h).2.2.2.1
  have e_874_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row874 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_874_10
  simp only [← c53793, ← c53794, ← c53795] at e_874_10
  have hr := e_874_10
  linear_combination hr

theorem publicBatchWrapper86_f17134 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 874 47) = a (.wire 21 71) * a (.virt 4393) := by
  have c53796 := (publicBatchWrapper86_copies1681 a h).2.2.2.2.1
  have c53797 := (publicBatchWrapper86_copies1681 a h).2.2.2.2.2.1
  have c53798 := (publicBatchWrapper86_copies1681 a h).2.2.2.2.2.2.1
  have e_874_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row874 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_874_11
  simp only [← c53796, ← c53797, ← c53798] at e_874_11
  have hr := e_874_11
  linear_combination hr

theorem publicBatchWrapper86_f17135 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 874 51) = a (.wire 21 71) * a (.virt 4394) := by
  have c53799 := (publicBatchWrapper86_copies1681 a h).2.2.2.2.2.2.2.1
  have c53800 := (publicBatchWrapper86_copies1681 a h).2.2.2.2.2.2.2.2.1
  have c53801 := (publicBatchWrapper86_copies1681 a h).2.2.2.2.2.2.2.2.2.1
  have e_874_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row874 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_874_12
  simp only [← c53799, ← c53800, ← c53801] at e_874_12
  have hr := e_874_12
  linear_combination hr

theorem publicBatchWrapper86_f17136 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 874 55) = a (.wire 21 71) * a (.virt 4395) := by
  have c53802 := (publicBatchWrapper86_copies1681 a h).2.2.2.2.2.2.2.2.2.2.1
  have c53803 := (publicBatchWrapper86_copies1681 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c53804 := (publicBatchWrapper86_copies1681 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_874_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row874 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_874_13
  simp only [← c53802, ← c53803, ← c53804] at e_874_13
  have hr := e_874_13
  linear_combination hr

theorem publicBatchWrapper86_f17137 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 874 59) = a (.wire 21 71) * a (.virt 4396) := by
  have c53805 := (publicBatchWrapper86_copies1681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53806 := (publicBatchWrapper86_copies1681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53807 := (publicBatchWrapper86_copies1681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_874_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row874 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_874_14
  simp only [← c53805, ← c53806, ← c53807] at e_874_14
  have hr := e_874_14
  linear_combination hr

theorem publicBatchWrapper86_f17138 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 874 63) = a (.wire 21 71) * a (.virt 4397) := by
  have c53808 := (publicBatchWrapper86_copies1681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53809 := (publicBatchWrapper86_copies1681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53810 := (publicBatchWrapper86_copies1681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_874_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row874 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_874_15
  simp only [← c53808, ← c53809, ← c53810] at e_874_15
  have hr := e_874_15
  linear_combination hr

theorem publicBatchWrapper86_f17139 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 874 67) = a (.wire 21 71) * a (.virt 4398) := by
  have c53811 := (publicBatchWrapper86_copies1681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53812 := (publicBatchWrapper86_copies1681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53813 := (publicBatchWrapper86_copies1681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_874_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row874 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_874_16
  simp only [← c53811, ← c53812, ← c53813] at e_874_16
  have hr := e_874_16
  linear_combination hr

theorem publicBatchWrapper86_f17140 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 874 71) = a (.wire 21 71) * a (.virt 4399) := by
  have c53814 := (publicBatchWrapper86_copies1681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53815 := (publicBatchWrapper86_copies1681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53816 := (publicBatchWrapper86_copies1681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_874_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row874 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_874_17
  simp only [← c53814, ← c53815, ← c53816] at e_874_17
  have hr := e_874_17
  linear_combination hr

theorem publicBatchWrapper86_f17141 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 874 75) = a (.wire 21 71) * a (.virt 4400) := by
  have c53817 := (publicBatchWrapper86_copies1681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53818 := (publicBatchWrapper86_copies1681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53819 := (publicBatchWrapper86_copies1681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_874_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row874 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_874_18
  simp only [← c53817, ← c53818, ← c53819] at e_874_18
  have hr := e_874_18
  linear_combination hr

theorem publicBatchWrapper86_f17142 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 874 79) = a (.wire 21 71) * a (.virt 4401) := by
  have c53820 := (publicBatchWrapper86_copies1681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53821 := (publicBatchWrapper86_copies1681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53822 := (publicBatchWrapper86_copies1681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_874_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row874 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_874_19
  simp only [← c53820, ← c53821, ← c53822] at e_874_19
  have hr := e_874_19
  linear_combination hr

theorem publicBatchWrapper86_f17143 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 875 3) = a (.wire 23 27) * a (.virt 4570) := by
  have c53823 := (publicBatchWrapper86_copies1681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c53824 := (publicBatchWrapper86_copies1682 a h).1
  have c53825 := (publicBatchWrapper86_copies1682 a h).2.1
  have e_875_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row875 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_875_0
  simp only [← c53823, ← c53824, ← c53825] at e_875_0
  have hr := e_875_0
  linear_combination hr

theorem publicBatchWrapper86_f17144 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 875 7) = a (.wire 23 27) * a (.virt 4571) := by
  have c53826 := (publicBatchWrapper86_copies1682 a h).2.2.1
  have c53827 := (publicBatchWrapper86_copies1682 a h).2.2.2.1
  have c53828 := (publicBatchWrapper86_copies1682 a h).2.2.2.2.1
  have e_875_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row875 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_875_1
  simp only [← c53826, ← c53827, ← c53828] at e_875_1
  have hr := e_875_1
  linear_combination hr

theorem publicBatchWrapper86_f17145 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 875 11) = a (.wire 23 27) * a (.virt 4572) := by
  have c53829 := (publicBatchWrapper86_copies1682 a h).2.2.2.2.2.1
  have c53830 := (publicBatchWrapper86_copies1682 a h).2.2.2.2.2.2.1
  have c53831 := (publicBatchWrapper86_copies1682 a h).2.2.2.2.2.2.2.1
  have e_875_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row875 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_875_2
  simp only [← c53829, ← c53830, ← c53831] at e_875_2
  have hr := e_875_2
  linear_combination hr

theorem publicBatchWrapper86_f17146 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 875 15) = a (.wire 23 27) * a (.virt 4573) := by
  have c53832 := (publicBatchWrapper86_copies1682 a h).2.2.2.2.2.2.2.2.1
  have c53833 := (publicBatchWrapper86_copies1682 a h).2.2.2.2.2.2.2.2.2.1
  have c53834 := (publicBatchWrapper86_copies1682 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_875_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row875 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_875_3
  simp only [← c53832, ← c53833, ← c53834] at e_875_3
  have hr := e_875_3
  linear_combination hr

theorem publicBatchWrapper86_f17147 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 875 19) = a (.wire 23 27) * a (.virt 4574) := by
  have c53835 := (publicBatchWrapper86_copies1682 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c53836 := (publicBatchWrapper86_copies1682 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53837 := (publicBatchWrapper86_copies1682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_875_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row875 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_875_4
  simp only [← c53835, ← c53836, ← c53837] at e_875_4
  have hr := e_875_4
  linear_combination hr

theorem publicBatchWrapper86_f17148 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 875 23) = a (.wire 23 27) * a (.virt 4575) := by
  have c53838 := (publicBatchWrapper86_copies1682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53839 := (publicBatchWrapper86_copies1682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53840 := (publicBatchWrapper86_copies1682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_875_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row875 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_875_5
  simp only [← c53838, ← c53839, ← c53840] at e_875_5
  have hr := e_875_5
  linear_combination hr

theorem publicBatchWrapper86_f17149 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 875 27) = a (.wire 23 27) * a (.virt 4576) := by
  have c53841 := (publicBatchWrapper86_copies1682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53842 := (publicBatchWrapper86_copies1682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53843 := (publicBatchWrapper86_copies1682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_875_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row875 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_875_6
  simp only [← c53841, ← c53842, ← c53843] at e_875_6
  have hr := e_875_6
  linear_combination hr

theorem publicBatchWrapper86_f17150 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 875 31) = a (.wire 23 27) * a (.virt 4577) := by
  have c53844 := (publicBatchWrapper86_copies1682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53845 := (publicBatchWrapper86_copies1682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53846 := (publicBatchWrapper86_copies1682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_875_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row875 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_875_7
  simp only [← c53844, ← c53845, ← c53846] at e_875_7
  have hr := e_875_7
  linear_combination hr

theorem publicBatchWrapper86_f17151 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 875 35) = a (.wire 23 27) * a (.virt 4578) := by
  have c53847 := (publicBatchWrapper86_copies1682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53848 := (publicBatchWrapper86_copies1682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53849 := (publicBatchWrapper86_copies1682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_875_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row875 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_875_8
  simp only [← c53847, ← c53848, ← c53849] at e_875_8
  have hr := e_875_8
  linear_combination hr

theorem publicBatchWrapper86_f17152 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 875 39) = a (.wire 23 27) * a (.virt 4579) := by
  have c53850 := (publicBatchWrapper86_copies1682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53851 := (publicBatchWrapper86_copies1682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53852 := (publicBatchWrapper86_copies1682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_875_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row875 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_875_9
  simp only [← c53850, ← c53851, ← c53852] at e_875_9
  have hr := e_875_9
  linear_combination hr

theorem publicBatchWrapper86_f17153 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 875 43) = a (.wire 23 27) * a (.virt 4580) := by
  have c53853 := (publicBatchWrapper86_copies1682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53854 := (publicBatchWrapper86_copies1682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53855 := (publicBatchWrapper86_copies1682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_875_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row875 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_875_10
  simp only [← c53853, ← c53854, ← c53855] at e_875_10
  have hr := e_875_10
  linear_combination hr

theorem publicBatchWrapper86_f17154 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 875 47) = a (.wire 23 27) * a (.virt 4581) := by
  have c53856 := (publicBatchWrapper86_copies1683 a h).1
  have c53857 := (publicBatchWrapper86_copies1683 a h).2.1
  have c53858 := (publicBatchWrapper86_copies1683 a h).2.2.1
  have e_875_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row875 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_875_11
  simp only [← c53856, ← c53857, ← c53858] at e_875_11
  have hr := e_875_11
  linear_combination hr

theorem publicBatchWrapper86_f17155 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 875 51) = a (.wire 23 27) * a (.virt 4582) := by
  have c53859 := (publicBatchWrapper86_copies1683 a h).2.2.2.1
  have c53860 := (publicBatchWrapper86_copies1683 a h).2.2.2.2.1
  have c53861 := (publicBatchWrapper86_copies1683 a h).2.2.2.2.2.1
  have e_875_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row875 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_875_12
  simp only [← c53859, ← c53860, ← c53861] at e_875_12
  have hr := e_875_12
  linear_combination hr

theorem publicBatchWrapper86_f17156 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 875 55) = a (.wire 23 27) * a (.virt 4583) := by
  have c53862 := (publicBatchWrapper86_copies1683 a h).2.2.2.2.2.2.1
  have c53863 := (publicBatchWrapper86_copies1683 a h).2.2.2.2.2.2.2.1
  have c53864 := (publicBatchWrapper86_copies1683 a h).2.2.2.2.2.2.2.2.1
  have e_875_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row875 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_875_13
  simp only [← c53862, ← c53863, ← c53864] at e_875_13
  have hr := e_875_13
  linear_combination hr

theorem publicBatchWrapper86_f17157 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 875 59) = a (.wire 23 27) * a (.virt 4584) := by
  have c53865 := (publicBatchWrapper86_copies1683 a h).2.2.2.2.2.2.2.2.2.1
  have c53866 := (publicBatchWrapper86_copies1683 a h).2.2.2.2.2.2.2.2.2.2.1
  have c53867 := (publicBatchWrapper86_copies1683 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_875_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row875 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_875_14
  simp only [← c53865, ← c53866, ← c53867] at e_875_14
  have hr := e_875_14
  linear_combination hr

theorem publicBatchWrapper86_f17158 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 875 63) = a (.wire 23 27) * a (.virt 4585) := by
  have c53868 := (publicBatchWrapper86_copies1683 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53869 := (publicBatchWrapper86_copies1683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53870 := (publicBatchWrapper86_copies1683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_875_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row875 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_875_15
  simp only [← c53868, ← c53869, ← c53870] at e_875_15
  have hr := e_875_15
  linear_combination hr

theorem publicBatchWrapper86_f17159 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 875 67) = a (.wire 23 27) * a (.virt 4586) := by
  have c53871 := (publicBatchWrapper86_copies1683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53872 := (publicBatchWrapper86_copies1683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53873 := (publicBatchWrapper86_copies1683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_875_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row875 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_875_16
  simp only [← c53871, ← c53872, ← c53873] at e_875_16
  have hr := e_875_16
  linear_combination hr

theorem publicBatchWrapper86_f17160 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 875 71) = a (.wire 23 27) * a (.virt 4587) := by
  have c53874 := (publicBatchWrapper86_copies1683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53875 := (publicBatchWrapper86_copies1683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53876 := (publicBatchWrapper86_copies1683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_875_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row875 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_875_17
  simp only [← c53874, ← c53875, ← c53876] at e_875_17
  have hr := e_875_17
  linear_combination hr

theorem publicBatchWrapper86_f17161 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 875 75) = a (.wire 23 27) * a (.virt 4588) := by
  have c53877 := (publicBatchWrapper86_copies1683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53878 := (publicBatchWrapper86_copies1683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53879 := (publicBatchWrapper86_copies1683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_875_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row875 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_875_18
  simp only [← c53877, ← c53878, ← c53879] at e_875_18
  have hr := e_875_18
  linear_combination hr

theorem publicBatchWrapper86_f17162 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 875 79) = a (.wire 23 27) * a (.virt 4589) := by
  have c53880 := (publicBatchWrapper86_copies1683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53881 := (publicBatchWrapper86_copies1683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53882 := (publicBatchWrapper86_copies1683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_875_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row875 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_875_19
  simp only [← c53880, ← c53881, ← c53882] at e_875_19
  have hr := e_875_19
  linear_combination hr

theorem publicBatchWrapper86_f17163 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 876 3) = a (.wire 23 27) * a (.virt 4590) := by
  have c53883 := (publicBatchWrapper86_copies1683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53884 := (publicBatchWrapper86_copies1683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53885 := (publicBatchWrapper86_copies1683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_876_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row876 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_876_0
  simp only [← c53883, ← c53884, ← c53885] at e_876_0
  have hr := e_876_0
  linear_combination hr

theorem publicBatchWrapper86_f17164 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 876 7) = a (.wire 23 27) * a (.virt 4591) := by
  have c53886 := (publicBatchWrapper86_copies1683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53887 := (publicBatchWrapper86_copies1683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c53888 := (publicBatchWrapper86_copies1684 a h).1
  have e_876_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row876 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_876_1
  simp only [← c53886, ← c53887, ← c53888] at e_876_1
  have hr := e_876_1
  linear_combination hr

theorem publicBatchWrapper86_f17165 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 876 11) = a (.wire 23 27) * a (.virt 4592) := by
  have c53889 := (publicBatchWrapper86_copies1684 a h).2.1
  have c53890 := (publicBatchWrapper86_copies1684 a h).2.2.1
  have c53891 := (publicBatchWrapper86_copies1684 a h).2.2.2.1
  have e_876_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row876 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_876_2
  simp only [← c53889, ← c53890, ← c53891] at e_876_2
  have hr := e_876_2
  linear_combination hr

theorem publicBatchWrapper86_f17166 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 876 15) = a (.wire 23 27) * a (.virt 4593) := by
  have c53892 := (publicBatchWrapper86_copies1684 a h).2.2.2.2.1
  have c53893 := (publicBatchWrapper86_copies1684 a h).2.2.2.2.2.1
  have c53894 := (publicBatchWrapper86_copies1684 a h).2.2.2.2.2.2.1
  have e_876_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row876 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_876_3
  simp only [← c53892, ← c53893, ← c53894] at e_876_3
  have hr := e_876_3
  linear_combination hr

theorem publicBatchWrapper86_f17167 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 876 19) = a (.wire 23 27) * a (.virt 4594) := by
  have c53895 := (publicBatchWrapper86_copies1684 a h).2.2.2.2.2.2.2.1
  have c53896 := (publicBatchWrapper86_copies1684 a h).2.2.2.2.2.2.2.2.1
  have c53897 := (publicBatchWrapper86_copies1684 a h).2.2.2.2.2.2.2.2.2.1
  have e_876_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row876 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_876_4
  simp only [← c53895, ← c53896, ← c53897] at e_876_4
  have hr := e_876_4
  linear_combination hr

theorem publicBatchWrapper86_f17168 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 876 23) = a (.wire 23 27) * a (.virt 4595) := by
  have c53898 := (publicBatchWrapper86_copies1684 a h).2.2.2.2.2.2.2.2.2.2.1
  have c53899 := (publicBatchWrapper86_copies1684 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c53900 := (publicBatchWrapper86_copies1684 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_876_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row876 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_876_5
  simp only [← c53898, ← c53899, ← c53900] at e_876_5
  have hr := e_876_5
  linear_combination hr

theorem publicBatchWrapper86_f17169 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 876 27) = a (.wire 23 27) * a (.virt 4596) := by
  have c53901 := (publicBatchWrapper86_copies1684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53902 := (publicBatchWrapper86_copies1684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53903 := (publicBatchWrapper86_copies1684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_876_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row876 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_876_6
  simp only [← c53901, ← c53902, ← c53903] at e_876_6
  have hr := e_876_6
  linear_combination hr

theorem publicBatchWrapper86_f17170 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 876 31) = a (.wire 23 27) * a (.virt 4597) := by
  have c53904 := (publicBatchWrapper86_copies1684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53905 := (publicBatchWrapper86_copies1684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53906 := (publicBatchWrapper86_copies1684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_876_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row876 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_876_7
  simp only [← c53904, ← c53905, ← c53906] at e_876_7
  have hr := e_876_7
  linear_combination hr

theorem publicBatchWrapper86_f17171 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 876 35) = a (.wire 23 27) * a (.virt 4598) := by
  have c53907 := (publicBatchWrapper86_copies1684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53908 := (publicBatchWrapper86_copies1684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53909 := (publicBatchWrapper86_copies1684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_876_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row876 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_876_8
  simp only [← c53907, ← c53908, ← c53909] at e_876_8
  have hr := e_876_8
  linear_combination hr

theorem publicBatchWrapper86_f17172 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 876 39) = a (.wire 23 27) * a (.virt 4599) := by
  have c53910 := (publicBatchWrapper86_copies1684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53911 := (publicBatchWrapper86_copies1684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53912 := (publicBatchWrapper86_copies1684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_876_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row876 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_876_9
  simp only [← c53910, ← c53911, ← c53912] at e_876_9
  have hr := e_876_9
  linear_combination hr

theorem publicBatchWrapper86_f17173 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 876 43) = a (.wire 23 27) * a (.virt 4600) := by
  have c53913 := (publicBatchWrapper86_copies1684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53914 := (publicBatchWrapper86_copies1684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53915 := (publicBatchWrapper86_copies1684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_876_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row876 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_876_10
  simp only [← c53913, ← c53914, ← c53915] at e_876_10
  have hr := e_876_10
  linear_combination hr

theorem publicBatchWrapper86_f17174 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 876 47) = a (.wire 23 27) * a (.virt 4601) := by
  have c53916 := (publicBatchWrapper86_copies1684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53917 := (publicBatchWrapper86_copies1684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53918 := (publicBatchWrapper86_copies1684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_876_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row876 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_876_11
  simp only [← c53916, ← c53917, ← c53918] at e_876_11
  have hr := e_876_11
  linear_combination hr

theorem publicBatchWrapper86_f17175 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 876 51) = a (.wire 23 63) * a (.virt 4770) := by
  have c53919 := (publicBatchWrapper86_copies1684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c53920 := (publicBatchWrapper86_copies1685 a h).1
  have c53921 := (publicBatchWrapper86_copies1685 a h).2.1
  have e_876_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row876 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_876_12
  simp only [← c53919, ← c53920, ← c53921] at e_876_12
  have hr := e_876_12
  linear_combination hr

theorem publicBatchWrapper86_f17176 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 876 55) = a (.wire 23 63) * a (.virt 4771) := by
  have c53922 := (publicBatchWrapper86_copies1685 a h).2.2.1
  have c53923 := (publicBatchWrapper86_copies1685 a h).2.2.2.1
  have c53924 := (publicBatchWrapper86_copies1685 a h).2.2.2.2.1
  have e_876_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row876 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_876_13
  simp only [← c53922, ← c53923, ← c53924] at e_876_13
  have hr := e_876_13
  linear_combination hr

theorem publicBatchWrapper86_f17177 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 876 59) = a (.wire 23 63) * a (.virt 4772) := by
  have c53925 := (publicBatchWrapper86_copies1685 a h).2.2.2.2.2.1
  have c53926 := (publicBatchWrapper86_copies1685 a h).2.2.2.2.2.2.1
  have c53927 := (publicBatchWrapper86_copies1685 a h).2.2.2.2.2.2.2.1
  have e_876_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row876 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_876_14
  simp only [← c53925, ← c53926, ← c53927] at e_876_14
  have hr := e_876_14
  linear_combination hr

theorem publicBatchWrapper86_f17178 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 876 63) = a (.wire 23 63) * a (.virt 4773) := by
  have c53928 := (publicBatchWrapper86_copies1685 a h).2.2.2.2.2.2.2.2.1
  have c53929 := (publicBatchWrapper86_copies1685 a h).2.2.2.2.2.2.2.2.2.1
  have c53930 := (publicBatchWrapper86_copies1685 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_876_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row876 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_876_15
  simp only [← c53928, ← c53929, ← c53930] at e_876_15
  have hr := e_876_15
  linear_combination hr

theorem publicBatchWrapper86_f17179 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 876 67) = a (.wire 23 63) * a (.virt 4774) := by
  have c53931 := (publicBatchWrapper86_copies1685 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c53932 := (publicBatchWrapper86_copies1685 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53933 := (publicBatchWrapper86_copies1685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_876_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row876 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_876_16
  simp only [← c53931, ← c53932, ← c53933] at e_876_16
  have hr := e_876_16
  linear_combination hr

theorem publicBatchWrapper86_f17180 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 876 71) = a (.wire 23 63) * a (.virt 4775) := by
  have c53934 := (publicBatchWrapper86_copies1685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53935 := (publicBatchWrapper86_copies1685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53936 := (publicBatchWrapper86_copies1685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_876_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row876 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_876_17
  simp only [← c53934, ← c53935, ← c53936] at e_876_17
  have hr := e_876_17
  linear_combination hr

theorem publicBatchWrapper86_f17181 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 876 75) = a (.wire 23 63) * a (.virt 4776) := by
  have c53937 := (publicBatchWrapper86_copies1685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53938 := (publicBatchWrapper86_copies1685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53939 := (publicBatchWrapper86_copies1685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_876_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row876 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_876_18
  simp only [← c53937, ← c53938, ← c53939] at e_876_18
  have hr := e_876_18
  linear_combination hr

theorem publicBatchWrapper86_f17182 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 876 79) = a (.wire 23 63) * a (.virt 4777) := by
  have c53940 := (publicBatchWrapper86_copies1685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53941 := (publicBatchWrapper86_copies1685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53942 := (publicBatchWrapper86_copies1685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_876_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row876 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_876_19
  simp only [← c53940, ← c53941, ← c53942] at e_876_19
  have hr := e_876_19
  linear_combination hr

theorem publicBatchWrapper86_f17183 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 877 3) = a (.wire 23 63) * a (.virt 4778) := by
  have c53943 := (publicBatchWrapper86_copies1685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53944 := (publicBatchWrapper86_copies1685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53945 := (publicBatchWrapper86_copies1685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_877_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row877 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_877_0
  simp only [← c53943, ← c53944, ← c53945] at e_877_0
  have hr := e_877_0
  linear_combination hr

theorem publicBatchWrapper86_f17184 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 877 7) = a (.wire 23 63) * a (.virt 4779) := by
  have c53946 := (publicBatchWrapper86_copies1685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53947 := (publicBatchWrapper86_copies1685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53948 := (publicBatchWrapper86_copies1685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_877_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row877 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_877_1
  simp only [← c53946, ← c53947, ← c53948] at e_877_1
  have hr := e_877_1
  linear_combination hr

theorem publicBatchWrapper86_f17185 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 877 11) = a (.wire 23 63) * a (.virt 4780) := by
  have c53949 := (publicBatchWrapper86_copies1685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53950 := (publicBatchWrapper86_copies1685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53951 := (publicBatchWrapper86_copies1685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_877_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row877 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_877_2
  simp only [← c53949, ← c53950, ← c53951] at e_877_2
  have hr := e_877_2
  linear_combination hr

theorem publicBatchWrapper86_f17186 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 877 15) = a (.wire 23 63) * a (.virt 4781) := by
  have c53952 := (publicBatchWrapper86_copies1686 a h).1
  have c53953 := (publicBatchWrapper86_copies1686 a h).2.1
  have c53954 := (publicBatchWrapper86_copies1686 a h).2.2.1
  have e_877_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row877 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_877_3
  simp only [← c53952, ← c53953, ← c53954] at e_877_3
  have hr := e_877_3
  linear_combination hr

theorem publicBatchWrapper86_f17187 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 877 19) = a (.wire 23 63) * a (.virt 4782) := by
  have c53955 := (publicBatchWrapper86_copies1686 a h).2.2.2.1
  have c53956 := (publicBatchWrapper86_copies1686 a h).2.2.2.2.1
  have c53957 := (publicBatchWrapper86_copies1686 a h).2.2.2.2.2.1
  have e_877_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row877 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_877_4
  simp only [← c53955, ← c53956, ← c53957] at e_877_4
  have hr := e_877_4
  linear_combination hr

theorem publicBatchWrapper86_f17188 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 877 23) = a (.wire 23 63) * a (.virt 4783) := by
  have c53958 := (publicBatchWrapper86_copies1686 a h).2.2.2.2.2.2.1
  have c53959 := (publicBatchWrapper86_copies1686 a h).2.2.2.2.2.2.2.1
  have c53960 := (publicBatchWrapper86_copies1686 a h).2.2.2.2.2.2.2.2.1
  have e_877_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row877 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_877_5
  simp only [← c53958, ← c53959, ← c53960] at e_877_5
  have hr := e_877_5
  linear_combination hr

theorem publicBatchWrapper86_f17189 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 877 27) = a (.wire 23 63) * a (.virt 4784) := by
  have c53961 := (publicBatchWrapper86_copies1686 a h).2.2.2.2.2.2.2.2.2.1
  have c53962 := (publicBatchWrapper86_copies1686 a h).2.2.2.2.2.2.2.2.2.2.1
  have c53963 := (publicBatchWrapper86_copies1686 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_877_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row877 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_877_6
  simp only [← c53961, ← c53962, ← c53963] at e_877_6
  have hr := e_877_6
  linear_combination hr

theorem publicBatchWrapper86_f17190 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 877 31) = a (.wire 23 63) * a (.virt 4785) := by
  have c53964 := (publicBatchWrapper86_copies1686 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53965 := (publicBatchWrapper86_copies1686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53966 := (publicBatchWrapper86_copies1686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_877_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row877 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_877_7
  simp only [← c53964, ← c53965, ← c53966] at e_877_7
  have hr := e_877_7
  linear_combination hr

theorem publicBatchWrapper86_f17191 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 877 35) = a (.wire 23 63) * a (.virt 4786) := by
  have c53967 := (publicBatchWrapper86_copies1686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53968 := (publicBatchWrapper86_copies1686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53969 := (publicBatchWrapper86_copies1686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_877_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row877 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_877_8
  simp only [← c53967, ← c53968, ← c53969] at e_877_8
  have hr := e_877_8
  linear_combination hr

theorem publicBatchWrapper86_f17192 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 877 39) = a (.wire 23 63) * a (.virt 4787) := by
  have c53970 := (publicBatchWrapper86_copies1686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53971 := (publicBatchWrapper86_copies1686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53972 := (publicBatchWrapper86_copies1686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_877_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row877 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_877_9
  simp only [← c53970, ← c53971, ← c53972] at e_877_9
  have hr := e_877_9
  linear_combination hr

theorem publicBatchWrapper86_f17193 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 877 43) = a (.wire 23 63) * a (.virt 4788) := by
  have c53973 := (publicBatchWrapper86_copies1686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53974 := (publicBatchWrapper86_copies1686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53975 := (publicBatchWrapper86_copies1686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_877_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row877 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_877_10
  simp only [← c53973, ← c53974, ← c53975] at e_877_10
  have hr := e_877_10
  linear_combination hr

theorem publicBatchWrapper86_f17194 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 877 47) = a (.wire 23 63) * a (.virt 4789) := by
  have c53976 := (publicBatchWrapper86_copies1686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53977 := (publicBatchWrapper86_copies1686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53978 := (publicBatchWrapper86_copies1686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_877_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row877 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_877_11
  simp only [← c53976, ← c53977, ← c53978] at e_877_11
  have hr := e_877_11
  linear_combination hr

theorem publicBatchWrapper86_f17195 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 877 51) = a (.wire 23 63) * a (.virt 4790) := by
  have c53979 := (publicBatchWrapper86_copies1686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53980 := (publicBatchWrapper86_copies1686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53981 := (publicBatchWrapper86_copies1686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_877_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row877 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_877_12
  simp only [← c53979, ← c53980, ← c53981] at e_877_12
  have hr := e_877_12
  linear_combination hr

theorem publicBatchWrapper86_f17196 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 877 55) = a (.wire 23 63) * a (.virt 4791) := by
  have c53982 := (publicBatchWrapper86_copies1686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53983 := (publicBatchWrapper86_copies1686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c53984 := (publicBatchWrapper86_copies1687 a h).1
  have e_877_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row877 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_877_13
  simp only [← c53982, ← c53983, ← c53984] at e_877_13
  have hr := e_877_13
  linear_combination hr

theorem publicBatchWrapper86_f17197 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 877 59) = a (.wire 23 63) * a (.virt 4792) := by
  have c53985 := (publicBatchWrapper86_copies1687 a h).2.1
  have c53986 := (publicBatchWrapper86_copies1687 a h).2.2.1
  have c53987 := (publicBatchWrapper86_copies1687 a h).2.2.2.1
  have e_877_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row877 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_877_14
  simp only [← c53985, ← c53986, ← c53987] at e_877_14
  have hr := e_877_14
  linear_combination hr

theorem publicBatchWrapper86_f17198 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 877 63) = a (.wire 23 63) * a (.virt 4793) := by
  have c53988 := (publicBatchWrapper86_copies1687 a h).2.2.2.2.1
  have c53989 := (publicBatchWrapper86_copies1687 a h).2.2.2.2.2.1
  have c53990 := (publicBatchWrapper86_copies1687 a h).2.2.2.2.2.2.1
  have e_877_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row877 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_877_15
  simp only [← c53988, ← c53989, ← c53990] at e_877_15
  have hr := e_877_15
  linear_combination hr

theorem publicBatchWrapper86_f17199 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 877 67) = a (.wire 23 63) * a (.virt 4794) := by
  have c53991 := (publicBatchWrapper86_copies1687 a h).2.2.2.2.2.2.2.1
  have c53992 := (publicBatchWrapper86_copies1687 a h).2.2.2.2.2.2.2.2.1
  have c53993 := (publicBatchWrapper86_copies1687 a h).2.2.2.2.2.2.2.2.2.1
  have e_877_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row877 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_877_16
  simp only [← c53991, ← c53992, ← c53993] at e_877_16
  have hr := e_877_16
  linear_combination hr

theorem publicBatchWrapper86_f17200 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 877 71) = a (.wire 23 63) * a (.virt 4795) := by
  have c53994 := (publicBatchWrapper86_copies1687 a h).2.2.2.2.2.2.2.2.2.2.1
  have c53995 := (publicBatchWrapper86_copies1687 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c53996 := (publicBatchWrapper86_copies1687 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_877_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row877 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_877_17
  simp only [← c53994, ← c53995, ← c53996] at e_877_17
  have hr := e_877_17
  linear_combination hr

theorem publicBatchWrapper86_f17201 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 877 75) = a (.wire 23 63) * a (.virt 4796) := by
  have c53997 := (publicBatchWrapper86_copies1687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53998 := (publicBatchWrapper86_copies1687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c53999 := (publicBatchWrapper86_copies1687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_877_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row877 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_877_18
  simp only [← c53997, ← c53998, ← c53999] at e_877_18
  have hr := e_877_18
  linear_combination hr

theorem publicBatchWrapper86_f17202 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 877 79) = a (.wire 23 63) * a (.virt 4797) := by
  have c54000 := (publicBatchWrapper86_copies1687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54001 := (publicBatchWrapper86_copies1687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54002 := (publicBatchWrapper86_copies1687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_877_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row877 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_877_19
  simp only [← c54000, ← c54001, ← c54002] at e_877_19
  have hr := e_877_19
  linear_combination hr

theorem publicBatchWrapper86_f17203 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 878 3) = a (.wire 23 63) * a (.virt 4798) := by
  have c54003 := (publicBatchWrapper86_copies1687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54004 := (publicBatchWrapper86_copies1687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54005 := (publicBatchWrapper86_copies1687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_878_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row878 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_878_0
  simp only [← c54003, ← c54004, ← c54005] at e_878_0
  have hr := e_878_0
  linear_combination hr

theorem publicBatchWrapper86_f17204 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 878 7) = a (.wire 23 63) * a (.virt 4799) := by
  have c54006 := (publicBatchWrapper86_copies1687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54007 := (publicBatchWrapper86_copies1687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54008 := (publicBatchWrapper86_copies1687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_878_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row878 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_878_1
  simp only [← c54006, ← c54007, ← c54008] at e_878_1
  have hr := e_878_1
  linear_combination hr

theorem publicBatchWrapper86_f17205 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 878 11) = a (.wire 23 63) * a (.virt 4800) := by
  have c54009 := (publicBatchWrapper86_copies1687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54010 := (publicBatchWrapper86_copies1687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54011 := (publicBatchWrapper86_copies1687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_878_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row878 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_878_2
  simp only [← c54009, ← c54010, ← c54011] at e_878_2
  have hr := e_878_2
  linear_combination hr

theorem publicBatchWrapper86_f17206 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 878 15) = a (.wire 23 63) * a (.virt 4801) := by
  have c54012 := (publicBatchWrapper86_copies1687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54013 := (publicBatchWrapper86_copies1687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54014 := (publicBatchWrapper86_copies1687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_878_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row878 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_878_3
  simp only [← c54012, ← c54013, ← c54014] at e_878_3
  have hr := e_878_3
  linear_combination hr

theorem publicBatchWrapper86_f17207 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 878 19) = a (.wire 26 19) * a (.virt 4970) := by
  have c54015 := (publicBatchWrapper86_copies1687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c54016 := (publicBatchWrapper86_copies1688 a h).1
  have c54017 := (publicBatchWrapper86_copies1688 a h).2.1
  have e_878_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row878 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_878_4
  simp only [← c54015, ← c54016, ← c54017] at e_878_4
  have hr := e_878_4
  linear_combination hr

theorem publicBatchWrapper86_f17208 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 878 23) = a (.wire 26 19) * a (.virt 4971) := by
  have c54018 := (publicBatchWrapper86_copies1688 a h).2.2.1
  have c54019 := (publicBatchWrapper86_copies1688 a h).2.2.2.1
  have c54020 := (publicBatchWrapper86_copies1688 a h).2.2.2.2.1
  have e_878_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row878 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_878_5
  simp only [← c54018, ← c54019, ← c54020] at e_878_5
  have hr := e_878_5
  linear_combination hr

theorem publicBatchWrapper86_f17209 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 878 27) = a (.wire 26 19) * a (.virt 4972) := by
  have c54021 := (publicBatchWrapper86_copies1688 a h).2.2.2.2.2.1
  have c54022 := (publicBatchWrapper86_copies1688 a h).2.2.2.2.2.2.1
  have c54023 := (publicBatchWrapper86_copies1688 a h).2.2.2.2.2.2.2.1
  have e_878_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row878 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_878_6
  simp only [← c54021, ← c54022, ← c54023] at e_878_6
  have hr := e_878_6
  linear_combination hr

theorem publicBatchWrapper86_f17210 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 878 31) = a (.wire 26 19) * a (.virt 4973) := by
  have c54024 := (publicBatchWrapper86_copies1688 a h).2.2.2.2.2.2.2.2.1
  have c54025 := (publicBatchWrapper86_copies1688 a h).2.2.2.2.2.2.2.2.2.1
  have c54026 := (publicBatchWrapper86_copies1688 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_878_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row878 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_878_7
  simp only [← c54024, ← c54025, ← c54026] at e_878_7
  have hr := e_878_7
  linear_combination hr

theorem publicBatchWrapper86_f17211 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 878 35) = a (.wire 26 19) * a (.virt 4974) := by
  have c54027 := (publicBatchWrapper86_copies1688 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c54028 := (publicBatchWrapper86_copies1688 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54029 := (publicBatchWrapper86_copies1688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_878_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row878 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_878_8
  simp only [← c54027, ← c54028, ← c54029] at e_878_8
  have hr := e_878_8
  linear_combination hr

theorem publicBatchWrapper86_f17212 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 878 39) = a (.wire 26 19) * a (.virt 4975) := by
  have c54030 := (publicBatchWrapper86_copies1688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54031 := (publicBatchWrapper86_copies1688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54032 := (publicBatchWrapper86_copies1688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_878_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row878 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_878_9
  simp only [← c54030, ← c54031, ← c54032] at e_878_9
  have hr := e_878_9
  linear_combination hr

theorem publicBatchWrapper86_f17213 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 878 43) = a (.wire 26 19) * a (.virt 4976) := by
  have c54033 := (publicBatchWrapper86_copies1688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54034 := (publicBatchWrapper86_copies1688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54035 := (publicBatchWrapper86_copies1688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_878_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row878 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_878_10
  simp only [← c54033, ← c54034, ← c54035] at e_878_10
  have hr := e_878_10
  linear_combination hr

theorem publicBatchWrapper86_f17214 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 878 47) = a (.wire 26 19) * a (.virt 4977) := by
  have c54036 := (publicBatchWrapper86_copies1688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54037 := (publicBatchWrapper86_copies1688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54038 := (publicBatchWrapper86_copies1688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_878_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row878 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_878_11
  simp only [← c54036, ← c54037, ← c54038] at e_878_11
  have hr := e_878_11
  linear_combination hr

theorem publicBatchWrapper86_f17215 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 878 51) = a (.wire 26 19) * a (.virt 4978) := by
  have c54039 := (publicBatchWrapper86_copies1688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54040 := (publicBatchWrapper86_copies1688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54041 := (publicBatchWrapper86_copies1688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_878_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row878 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_878_12
  simp only [← c54039, ← c54040, ← c54041] at e_878_12
  have hr := e_878_12
  linear_combination hr

theorem publicBatchWrapper86_f17216 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 878 55) = a (.wire 26 19) * a (.virt 4979) := by
  have c54042 := (publicBatchWrapper86_copies1688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54043 := (publicBatchWrapper86_copies1688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54044 := (publicBatchWrapper86_copies1688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_878_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row878 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_878_13
  simp only [← c54042, ← c54043, ← c54044] at e_878_13
  have hr := e_878_13
  linear_combination hr

theorem publicBatchWrapper86_f17217 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 878 59) = a (.wire 26 19) * a (.virt 4980) := by
  have c54045 := (publicBatchWrapper86_copies1688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54046 := (publicBatchWrapper86_copies1688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54047 := (publicBatchWrapper86_copies1688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_878_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row878 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_878_14
  simp only [← c54045, ← c54046, ← c54047] at e_878_14
  have hr := e_878_14
  linear_combination hr

theorem publicBatchWrapper86_f17218 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 878 63) = a (.wire 26 19) * a (.virt 4981) := by
  have c54048 := (publicBatchWrapper86_copies1689 a h).1
  have c54049 := (publicBatchWrapper86_copies1689 a h).2.1
  have c54050 := (publicBatchWrapper86_copies1689 a h).2.2.1
  have e_878_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row878 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_878_15
  simp only [← c54048, ← c54049, ← c54050] at e_878_15
  have hr := e_878_15
  linear_combination hr

theorem publicBatchWrapper86_f17219 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 878 67) = a (.wire 26 19) * a (.virt 4982) := by
  have c54051 := (publicBatchWrapper86_copies1689 a h).2.2.2.1
  have c54052 := (publicBatchWrapper86_copies1689 a h).2.2.2.2.1
  have c54053 := (publicBatchWrapper86_copies1689 a h).2.2.2.2.2.1
  have e_878_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row878 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_878_16
  simp only [← c54051, ← c54052, ← c54053] at e_878_16
  have hr := e_878_16
  linear_combination hr

theorem publicBatchWrapper86_f17220 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 878 71) = a (.wire 26 19) * a (.virt 4983) := by
  have c54054 := (publicBatchWrapper86_copies1689 a h).2.2.2.2.2.2.1
  have c54055 := (publicBatchWrapper86_copies1689 a h).2.2.2.2.2.2.2.1
  have c54056 := (publicBatchWrapper86_copies1689 a h).2.2.2.2.2.2.2.2.1
  have e_878_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row878 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_878_17
  simp only [← c54054, ← c54055, ← c54056] at e_878_17
  have hr := e_878_17
  linear_combination hr

theorem publicBatchWrapper86_f17221 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 878 75) = a (.wire 26 19) * a (.virt 4984) := by
  have c54057 := (publicBatchWrapper86_copies1689 a h).2.2.2.2.2.2.2.2.2.1
  have c54058 := (publicBatchWrapper86_copies1689 a h).2.2.2.2.2.2.2.2.2.2.1
  have c54059 := (publicBatchWrapper86_copies1689 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_878_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row878 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_878_18
  simp only [← c54057, ← c54058, ← c54059] at e_878_18
  have hr := e_878_18
  linear_combination hr

theorem publicBatchWrapper86_f17222 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 878 79) = a (.wire 26 19) * a (.virt 4985) := by
  have c54060 := (publicBatchWrapper86_copies1689 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54061 := (publicBatchWrapper86_copies1689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54062 := (publicBatchWrapper86_copies1689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_878_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row878 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_878_19
  simp only [← c54060, ← c54061, ← c54062] at e_878_19
  have hr := e_878_19
  linear_combination hr

theorem publicBatchWrapper86_f17223 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 879 3) = a (.wire 26 19) * a (.virt 4986) := by
  have c54063 := (publicBatchWrapper86_copies1689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54064 := (publicBatchWrapper86_copies1689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54065 := (publicBatchWrapper86_copies1689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_879_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row879 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_879_0
  simp only [← c54063, ← c54064, ← c54065] at e_879_0
  have hr := e_879_0
  linear_combination hr

theorem publicBatchWrapper86_f17224 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 879 7) = a (.wire 26 19) * a (.virt 4987) := by
  have c54066 := (publicBatchWrapper86_copies1689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54067 := (publicBatchWrapper86_copies1689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54068 := (publicBatchWrapper86_copies1689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_879_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row879 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_879_1
  simp only [← c54066, ← c54067, ← c54068] at e_879_1
  have hr := e_879_1
  linear_combination hr

theorem publicBatchWrapper86_f17225 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 879 11) = a (.wire 26 19) * a (.virt 4988) := by
  have c54069 := (publicBatchWrapper86_copies1689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54070 := (publicBatchWrapper86_copies1689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54071 := (publicBatchWrapper86_copies1689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_879_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row879 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_879_2
  simp only [← c54069, ← c54070, ← c54071] at e_879_2
  have hr := e_879_2
  linear_combination hr

theorem publicBatchWrapper86_f17226 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 879 15) = a (.wire 26 19) * a (.virt 4989) := by
  have c54072 := (publicBatchWrapper86_copies1689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54073 := (publicBatchWrapper86_copies1689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54074 := (publicBatchWrapper86_copies1689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_879_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row879 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_879_3
  simp only [← c54072, ← c54073, ← c54074] at e_879_3
  have hr := e_879_3
  linear_combination hr

theorem publicBatchWrapper86_f17227 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 879 19) = a (.wire 26 19) * a (.virt 4990) := by
  have c54075 := (publicBatchWrapper86_copies1689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54076 := (publicBatchWrapper86_copies1689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54077 := (publicBatchWrapper86_copies1689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_879_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row879 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_879_4
  simp only [← c54075, ← c54076, ← c54077] at e_879_4
  have hr := e_879_4
  linear_combination hr

theorem publicBatchWrapper86_f17228 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 879 23) = a (.wire 26 19) * a (.virt 4991) := by
  have c54078 := (publicBatchWrapper86_copies1689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54079 := (publicBatchWrapper86_copies1689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c54080 := (publicBatchWrapper86_copies1690 a h).1
  have e_879_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row879 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_879_5
  simp only [← c54078, ← c54079, ← c54080] at e_879_5
  have hr := e_879_5
  linear_combination hr

theorem publicBatchWrapper86_f17229 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 879 27) = a (.wire 26 19) * a (.virt 4992) := by
  have c54081 := (publicBatchWrapper86_copies1690 a h).2.1
  have c54082 := (publicBatchWrapper86_copies1690 a h).2.2.1
  have c54083 := (publicBatchWrapper86_copies1690 a h).2.2.2.1
  have e_879_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row879 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_879_6
  simp only [← c54081, ← c54082, ← c54083] at e_879_6
  have hr := e_879_6
  linear_combination hr

theorem publicBatchWrapper86_f17230 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 879 31) = a (.wire 26 19) * a (.virt 4993) := by
  have c54084 := (publicBatchWrapper86_copies1690 a h).2.2.2.2.1
  have c54085 := (publicBatchWrapper86_copies1690 a h).2.2.2.2.2.1
  have c54086 := (publicBatchWrapper86_copies1690 a h).2.2.2.2.2.2.1
  have e_879_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row879 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_879_7
  simp only [← c54084, ← c54085, ← c54086] at e_879_7
  have hr := e_879_7
  linear_combination hr

theorem publicBatchWrapper86_f17231 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 879 35) = a (.wire 26 19) * a (.virt 4994) := by
  have c54087 := (publicBatchWrapper86_copies1690 a h).2.2.2.2.2.2.2.1
  have c54088 := (publicBatchWrapper86_copies1690 a h).2.2.2.2.2.2.2.2.1
  have c54089 := (publicBatchWrapper86_copies1690 a h).2.2.2.2.2.2.2.2.2.1
  have e_879_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row879 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_879_8
  simp only [← c54087, ← c54088, ← c54089] at e_879_8
  have hr := e_879_8
  linear_combination hr

theorem publicBatchWrapper86_f17232 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 879 39) = a (.wire 26 19) * a (.virt 4995) := by
  have c54090 := (publicBatchWrapper86_copies1690 a h).2.2.2.2.2.2.2.2.2.2.1
  have c54091 := (publicBatchWrapper86_copies1690 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c54092 := (publicBatchWrapper86_copies1690 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_879_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row879 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_879_9
  simp only [← c54090, ← c54091, ← c54092] at e_879_9
  have hr := e_879_9
  linear_combination hr

theorem publicBatchWrapper86_f17233 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 879 43) = a (.wire 26 19) * a (.virt 4996) := by
  have c54093 := (publicBatchWrapper86_copies1690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54094 := (publicBatchWrapper86_copies1690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54095 := (publicBatchWrapper86_copies1690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_879_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row879 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_879_10
  simp only [← c54093, ← c54094, ← c54095] at e_879_10
  have hr := e_879_10
  linear_combination hr

theorem publicBatchWrapper86_f17234 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 879 47) = a (.wire 26 19) * a (.virt 4997) := by
  have c54096 := (publicBatchWrapper86_copies1690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54097 := (publicBatchWrapper86_copies1690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54098 := (publicBatchWrapper86_copies1690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_879_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row879 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_879_11
  simp only [← c54096, ← c54097, ← c54098] at e_879_11
  have hr := e_879_11
  linear_combination hr

theorem publicBatchWrapper86_f17235 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 879 51) = a (.wire 26 19) * a (.virt 4998) := by
  have c54099 := (publicBatchWrapper86_copies1690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54100 := (publicBatchWrapper86_copies1690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54101 := (publicBatchWrapper86_copies1690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_879_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row879 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_879_12
  simp only [← c54099, ← c54100, ← c54101] at e_879_12
  have hr := e_879_12
  linear_combination hr

theorem publicBatchWrapper86_f17236 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 879 55) = a (.wire 26 19) * a (.virt 4999) := by
  have c54102 := (publicBatchWrapper86_copies1690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54103 := (publicBatchWrapper86_copies1690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54104 := (publicBatchWrapper86_copies1690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_879_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row879 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_879_13
  simp only [← c54102, ← c54103, ← c54104] at e_879_13
  have hr := e_879_13
  linear_combination hr

theorem publicBatchWrapper86_f17237 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 879 59) = a (.wire 26 19) * a (.virt 5000) := by
  have c54105 := (publicBatchWrapper86_copies1690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54106 := (publicBatchWrapper86_copies1690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54107 := (publicBatchWrapper86_copies1690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_879_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row879 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_879_14
  simp only [← c54105, ← c54106, ← c54107] at e_879_14
  have hr := e_879_14
  linear_combination hr

theorem publicBatchWrapper86_f17238 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 879 63) = a (.wire 26 19) * a (.virt 5001) := by
  have c54108 := (publicBatchWrapper86_copies1690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54109 := (publicBatchWrapper86_copies1690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54110 := (publicBatchWrapper86_copies1690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_879_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row879 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_879_15
  simp only [← c54108, ← c54109, ← c54110] at e_879_15
  have hr := e_879_15
  linear_combination hr

theorem publicBatchWrapper86_f17239 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 879 67) = a (.wire 26 55) * a (.virt 5170) := by
  have c54111 := (publicBatchWrapper86_copies1690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c54112 := (publicBatchWrapper86_copies1691 a h).1
  have c54113 := (publicBatchWrapper86_copies1691 a h).2.1
  have e_879_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row879 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_879_16
  simp only [← c54111, ← c54112, ← c54113] at e_879_16
  have hr := e_879_16
  linear_combination hr

theorem publicBatchWrapper86_f17240 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 879 71) = a (.wire 26 55) * a (.virt 5171) := by
  have c54114 := (publicBatchWrapper86_copies1691 a h).2.2.1
  have c54115 := (publicBatchWrapper86_copies1691 a h).2.2.2.1
  have c54116 := (publicBatchWrapper86_copies1691 a h).2.2.2.2.1
  have e_879_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row879 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_879_17
  simp only [← c54114, ← c54115, ← c54116] at e_879_17
  have hr := e_879_17
  linear_combination hr

theorem publicBatchWrapper86_f17241 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 879 75) = a (.wire 26 55) * a (.virt 5172) := by
  have c54117 := (publicBatchWrapper86_copies1691 a h).2.2.2.2.2.1
  have c54118 := (publicBatchWrapper86_copies1691 a h).2.2.2.2.2.2.1
  have c54119 := (publicBatchWrapper86_copies1691 a h).2.2.2.2.2.2.2.1
  have e_879_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row879 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_879_18
  simp only [← c54117, ← c54118, ← c54119] at e_879_18
  have hr := e_879_18
  linear_combination hr

theorem publicBatchWrapper86_f17242 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 879 79) = a (.wire 26 55) * a (.virt 5173) := by
  have c54120 := (publicBatchWrapper86_copies1691 a h).2.2.2.2.2.2.2.2.1
  have c54121 := (publicBatchWrapper86_copies1691 a h).2.2.2.2.2.2.2.2.2.1
  have c54122 := (publicBatchWrapper86_copies1691 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_879_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row879 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_879_19
  simp only [← c54120, ← c54121, ← c54122] at e_879_19
  have hr := e_879_19
  linear_combination hr

theorem publicBatchWrapper86_f17243 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 880 3) = a (.wire 26 55) * a (.virt 5174) := by
  have c54123 := (publicBatchWrapper86_copies1691 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c54124 := (publicBatchWrapper86_copies1691 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54125 := (publicBatchWrapper86_copies1691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_880_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row880 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_880_0
  simp only [← c54123, ← c54124, ← c54125] at e_880_0
  have hr := e_880_0
  linear_combination hr

theorem publicBatchWrapper86_f17244 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 880 7) = a (.wire 26 55) * a (.virt 5175) := by
  have c54126 := (publicBatchWrapper86_copies1691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54127 := (publicBatchWrapper86_copies1691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54128 := (publicBatchWrapper86_copies1691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_880_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row880 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_880_1
  simp only [← c54126, ← c54127, ← c54128] at e_880_1
  have hr := e_880_1
  linear_combination hr

theorem publicBatchWrapper86_f17245 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 880 11) = a (.wire 26 55) * a (.virt 5176) := by
  have c54129 := (publicBatchWrapper86_copies1691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54130 := (publicBatchWrapper86_copies1691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54131 := (publicBatchWrapper86_copies1691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_880_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row880 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_880_2
  simp only [← c54129, ← c54130, ← c54131] at e_880_2
  have hr := e_880_2
  linear_combination hr

theorem publicBatchWrapper86_f17246 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 880 15) = a (.wire 26 55) * a (.virt 5177) := by
  have c54132 := (publicBatchWrapper86_copies1691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54133 := (publicBatchWrapper86_copies1691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54134 := (publicBatchWrapper86_copies1691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_880_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row880 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_880_3
  simp only [← c54132, ← c54133, ← c54134] at e_880_3
  have hr := e_880_3
  linear_combination hr

theorem publicBatchWrapper86_f17247 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 880 19) = a (.wire 26 55) * a (.virt 5178) := by
  have c54135 := (publicBatchWrapper86_copies1691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54136 := (publicBatchWrapper86_copies1691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54137 := (publicBatchWrapper86_copies1691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_880_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row880 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_880_4
  simp only [← c54135, ← c54136, ← c54137] at e_880_4
  have hr := e_880_4
  linear_combination hr

theorem publicBatchWrapper86_f17248 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 880 23) = a (.wire 26 55) * a (.virt 5179) := by
  have c54138 := (publicBatchWrapper86_copies1691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54139 := (publicBatchWrapper86_copies1691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54140 := (publicBatchWrapper86_copies1691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_880_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row880 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_880_5
  simp only [← c54138, ← c54139, ← c54140] at e_880_5
  have hr := e_880_5
  linear_combination hr

theorem publicBatchWrapper86_f17249 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 880 27) = a (.wire 26 55) * a (.virt 5180) := by
  have c54141 := (publicBatchWrapper86_copies1691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54142 := (publicBatchWrapper86_copies1691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54143 := (publicBatchWrapper86_copies1691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_880_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row880 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_880_6
  simp only [← c54141, ← c54142, ← c54143] at e_880_6
  have hr := e_880_6
  linear_combination hr

theorem publicBatchWrapper86_f17250 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 880 31) = a (.wire 26 55) * a (.virt 5181) := by
  have c54144 := (publicBatchWrapper86_copies1692 a h).1
  have c54145 := (publicBatchWrapper86_copies1692 a h).2.1
  have c54146 := (publicBatchWrapper86_copies1692 a h).2.2.1
  have e_880_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row880 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_880_7
  simp only [← c54144, ← c54145, ← c54146] at e_880_7
  have hr := e_880_7
  linear_combination hr

theorem publicBatchWrapper86_f17251 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 880 35) = a (.wire 26 55) * a (.virt 5182) := by
  have c54147 := (publicBatchWrapper86_copies1692 a h).2.2.2.1
  have c54148 := (publicBatchWrapper86_copies1692 a h).2.2.2.2.1
  have c54149 := (publicBatchWrapper86_copies1692 a h).2.2.2.2.2.1
  have e_880_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row880 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_880_8
  simp only [← c54147, ← c54148, ← c54149] at e_880_8
  have hr := e_880_8
  linear_combination hr

theorem publicBatchWrapper86_f17252 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 880 39) = a (.wire 26 55) * a (.virt 5183) := by
  have c54150 := (publicBatchWrapper86_copies1692 a h).2.2.2.2.2.2.1
  have c54151 := (publicBatchWrapper86_copies1692 a h).2.2.2.2.2.2.2.1
  have c54152 := (publicBatchWrapper86_copies1692 a h).2.2.2.2.2.2.2.2.1
  have e_880_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row880 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_880_9
  simp only [← c54150, ← c54151, ← c54152] at e_880_9
  have hr := e_880_9
  linear_combination hr

theorem publicBatchWrapper86_f17253 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 880 43) = a (.wire 26 55) * a (.virt 5184) := by
  have c54153 := (publicBatchWrapper86_copies1692 a h).2.2.2.2.2.2.2.2.2.1
  have c54154 := (publicBatchWrapper86_copies1692 a h).2.2.2.2.2.2.2.2.2.2.1
  have c54155 := (publicBatchWrapper86_copies1692 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_880_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row880 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_880_10
  simp only [← c54153, ← c54154, ← c54155] at e_880_10
  have hr := e_880_10
  linear_combination hr

theorem publicBatchWrapper86_f17254 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 880 47) = a (.wire 26 55) * a (.virt 5185) := by
  have c54156 := (publicBatchWrapper86_copies1692 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54157 := (publicBatchWrapper86_copies1692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54158 := (publicBatchWrapper86_copies1692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_880_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row880 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_880_11
  simp only [← c54156, ← c54157, ← c54158] at e_880_11
  have hr := e_880_11
  linear_combination hr

theorem publicBatchWrapper86_f17255 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 880 51) = a (.wire 26 55) * a (.virt 5186) := by
  have c54159 := (publicBatchWrapper86_copies1692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54160 := (publicBatchWrapper86_copies1692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54161 := (publicBatchWrapper86_copies1692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_880_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row880 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_880_12
  simp only [← c54159, ← c54160, ← c54161] at e_880_12
  have hr := e_880_12
  linear_combination hr

theorem publicBatchWrapper86_f17256 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 880 55) = a (.wire 26 55) * a (.virt 5187) := by
  have c54162 := (publicBatchWrapper86_copies1692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54163 := (publicBatchWrapper86_copies1692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54164 := (publicBatchWrapper86_copies1692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_880_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row880 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_880_13
  simp only [← c54162, ← c54163, ← c54164] at e_880_13
  have hr := e_880_13
  linear_combination hr

theorem publicBatchWrapper86_f17257 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 880 59) = a (.wire 26 55) * a (.virt 5188) := by
  have c54165 := (publicBatchWrapper86_copies1692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54166 := (publicBatchWrapper86_copies1692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54167 := (publicBatchWrapper86_copies1692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_880_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row880 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_880_14
  simp only [← c54165, ← c54166, ← c54167] at e_880_14
  have hr := e_880_14
  linear_combination hr

theorem publicBatchWrapper86_f17258 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 880 63) = a (.wire 26 55) * a (.virt 5189) := by
  have c54168 := (publicBatchWrapper86_copies1692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54169 := (publicBatchWrapper86_copies1692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54170 := (publicBatchWrapper86_copies1692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_880_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row880 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_880_15
  simp only [← c54168, ← c54169, ← c54170] at e_880_15
  have hr := e_880_15
  linear_combination hr

theorem publicBatchWrapper86_f17259 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 880 67) = a (.wire 26 55) * a (.virt 5190) := by
  have c54171 := (publicBatchWrapper86_copies1692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54172 := (publicBatchWrapper86_copies1692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54173 := (publicBatchWrapper86_copies1692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_880_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row880 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_880_16
  simp only [← c54171, ← c54172, ← c54173] at e_880_16
  have hr := e_880_16
  linear_combination hr

theorem publicBatchWrapper86_f17260 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 880 71) = a (.wire 26 55) * a (.virt 5191) := by
  have c54174 := (publicBatchWrapper86_copies1692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54175 := (publicBatchWrapper86_copies1692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c54176 := (publicBatchWrapper86_copies1693 a h).1
  have e_880_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row880 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_880_17
  simp only [← c54174, ← c54175, ← c54176] at e_880_17
  have hr := e_880_17
  linear_combination hr

theorem publicBatchWrapper86_f17261 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 880 75) = a (.wire 26 55) * a (.virt 5192) := by
  have c54177 := (publicBatchWrapper86_copies1693 a h).2.1
  have c54178 := (publicBatchWrapper86_copies1693 a h).2.2.1
  have c54179 := (publicBatchWrapper86_copies1693 a h).2.2.2.1
  have e_880_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row880 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_880_18
  simp only [← c54177, ← c54178, ← c54179] at e_880_18
  have hr := e_880_18
  linear_combination hr

theorem publicBatchWrapper86_f17262 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 880 79) = a (.wire 26 55) * a (.virt 5193) := by
  have c54180 := (publicBatchWrapper86_copies1693 a h).2.2.2.2.1
  have c54181 := (publicBatchWrapper86_copies1693 a h).2.2.2.2.2.1
  have c54182 := (publicBatchWrapper86_copies1693 a h).2.2.2.2.2.2.1
  have e_880_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row880 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_880_19
  simp only [← c54180, ← c54181, ← c54182] at e_880_19
  have hr := e_880_19
  linear_combination hr

theorem publicBatchWrapper86_f17263 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 881 3) = a (.wire 26 55) * a (.virt 5194) := by
  have c54183 := (publicBatchWrapper86_copies1693 a h).2.2.2.2.2.2.2.1
  have c54184 := (publicBatchWrapper86_copies1693 a h).2.2.2.2.2.2.2.2.1
  have c54185 := (publicBatchWrapper86_copies1693 a h).2.2.2.2.2.2.2.2.2.1
  have e_881_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row881 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_881_0
  simp only [← c54183, ← c54184, ← c54185] at e_881_0
  have hr := e_881_0
  linear_combination hr

theorem publicBatchWrapper86_f17264 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 881 7) = a (.wire 26 55) * a (.virt 5195) := by
  have c54186 := (publicBatchWrapper86_copies1693 a h).2.2.2.2.2.2.2.2.2.2.1
  have c54187 := (publicBatchWrapper86_copies1693 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c54188 := (publicBatchWrapper86_copies1693 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_881_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row881 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_881_1
  simp only [← c54186, ← c54187, ← c54188] at e_881_1
  have hr := e_881_1
  linear_combination hr

theorem publicBatchWrapper86_f17265 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 881 11) = a (.wire 26 55) * a (.virt 5196) := by
  have c54189 := (publicBatchWrapper86_copies1693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54190 := (publicBatchWrapper86_copies1693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54191 := (publicBatchWrapper86_copies1693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_881_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row881 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_881_2
  simp only [← c54189, ← c54190, ← c54191] at e_881_2
  have hr := e_881_2
  linear_combination hr

theorem publicBatchWrapper86_f17266 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 881 15) = a (.wire 26 55) * a (.virt 5197) := by
  have c54192 := (publicBatchWrapper86_copies1693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54193 := (publicBatchWrapper86_copies1693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54194 := (publicBatchWrapper86_copies1693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_881_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row881 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_881_3
  simp only [← c54192, ← c54193, ← c54194] at e_881_3
  have hr := e_881_3
  linear_combination hr

theorem publicBatchWrapper86_f17267 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 881 19) = a (.wire 26 55) * a (.virt 5198) := by
  have c54195 := (publicBatchWrapper86_copies1693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54196 := (publicBatchWrapper86_copies1693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54197 := (publicBatchWrapper86_copies1693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_881_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row881 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_881_4
  simp only [← c54195, ← c54196, ← c54197] at e_881_4
  have hr := e_881_4
  linear_combination hr

theorem publicBatchWrapper86_f17268 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 881 23) = a (.wire 26 55) * a (.virt 5199) := by
  have c54198 := (publicBatchWrapper86_copies1693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54199 := (publicBatchWrapper86_copies1693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54200 := (publicBatchWrapper86_copies1693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_881_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row881 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_881_5
  simp only [← c54198, ← c54199, ← c54200] at e_881_5
  have hr := e_881_5
  linear_combination hr

theorem publicBatchWrapper86_f17269 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 881 27) = a (.wire 26 55) * a (.virt 5200) := by
  have c54201 := (publicBatchWrapper86_copies1693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54202 := (publicBatchWrapper86_copies1693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54203 := (publicBatchWrapper86_copies1693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_881_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row881 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_881_6
  simp only [← c54201, ← c54202, ← c54203] at e_881_6
  have hr := e_881_6
  linear_combination hr

theorem publicBatchWrapper86_f17270 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 881 31) = a (.wire 26 55) * a (.virt 5201) := by
  have c54204 := (publicBatchWrapper86_copies1693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54205 := (publicBatchWrapper86_copies1693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54206 := (publicBatchWrapper86_copies1693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_881_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row881 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_881_7
  simp only [← c54204, ← c54205, ← c54206] at e_881_7
  have hr := e_881_7
  linear_combination hr

theorem publicBatchWrapper86_f17271 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 881 35) = a (.wire 28 11) * a (.virt 5370) := by
  have c54207 := (publicBatchWrapper86_copies1693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c54208 := (publicBatchWrapper86_copies1694 a h).1
  have c54209 := (publicBatchWrapper86_copies1694 a h).2.1
  have e_881_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row881 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_881_8
  simp only [← c54207, ← c54208, ← c54209] at e_881_8
  have hr := e_881_8
  linear_combination hr

theorem publicBatchWrapper86_f17272 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 881 39) = a (.wire 28 11) * a (.virt 5371) := by
  have c54210 := (publicBatchWrapper86_copies1694 a h).2.2.1
  have c54211 := (publicBatchWrapper86_copies1694 a h).2.2.2.1
  have c54212 := (publicBatchWrapper86_copies1694 a h).2.2.2.2.1
  have e_881_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row881 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_881_9
  simp only [← c54210, ← c54211, ← c54212] at e_881_9
  have hr := e_881_9
  linear_combination hr

theorem publicBatchWrapper86_f17273 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 881 43) = a (.wire 28 11) * a (.virt 5372) := by
  have c54213 := (publicBatchWrapper86_copies1694 a h).2.2.2.2.2.1
  have c54214 := (publicBatchWrapper86_copies1694 a h).2.2.2.2.2.2.1
  have c54215 := (publicBatchWrapper86_copies1694 a h).2.2.2.2.2.2.2.1
  have e_881_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row881 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_881_10
  simp only [← c54213, ← c54214, ← c54215] at e_881_10
  have hr := e_881_10
  linear_combination hr

theorem publicBatchWrapper86_f17274 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 881 47) = a (.wire 28 11) * a (.virt 5373) := by
  have c54216 := (publicBatchWrapper86_copies1694 a h).2.2.2.2.2.2.2.2.1
  have c54217 := (publicBatchWrapper86_copies1694 a h).2.2.2.2.2.2.2.2.2.1
  have c54218 := (publicBatchWrapper86_copies1694 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_881_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row881 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_881_11
  simp only [← c54216, ← c54217, ← c54218] at e_881_11
  have hr := e_881_11
  linear_combination hr

theorem publicBatchWrapper86_f17275 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 881 51) = a (.wire 28 11) * a (.virt 5374) := by
  have c54219 := (publicBatchWrapper86_copies1694 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c54220 := (publicBatchWrapper86_copies1694 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54221 := (publicBatchWrapper86_copies1694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_881_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row881 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_881_12
  simp only [← c54219, ← c54220, ← c54221] at e_881_12
  have hr := e_881_12
  linear_combination hr

theorem publicBatchWrapper86_f17276 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 881 55) = a (.wire 28 11) * a (.virt 5375) := by
  have c54222 := (publicBatchWrapper86_copies1694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54223 := (publicBatchWrapper86_copies1694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54224 := (publicBatchWrapper86_copies1694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_881_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row881 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_881_13
  simp only [← c54222, ← c54223, ← c54224] at e_881_13
  have hr := e_881_13
  linear_combination hr

theorem publicBatchWrapper86_f17277 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 881 59) = a (.wire 28 11) * a (.virt 5376) := by
  have c54225 := (publicBatchWrapper86_copies1694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54226 := (publicBatchWrapper86_copies1694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54227 := (publicBatchWrapper86_copies1694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_881_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row881 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_881_14
  simp only [← c54225, ← c54226, ← c54227] at e_881_14
  have hr := e_881_14
  linear_combination hr

theorem publicBatchWrapper86_f17278 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 881 63) = a (.wire 28 11) * a (.virt 5377) := by
  have c54228 := (publicBatchWrapper86_copies1694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54229 := (publicBatchWrapper86_copies1694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54230 := (publicBatchWrapper86_copies1694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_881_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row881 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_881_15
  simp only [← c54228, ← c54229, ← c54230] at e_881_15
  have hr := e_881_15
  linear_combination hr

theorem publicBatchWrapper86_f17279 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 881 67) = a (.wire 28 11) * a (.virt 5378) := by
  have c54231 := (publicBatchWrapper86_copies1694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54232 := (publicBatchWrapper86_copies1694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54233 := (publicBatchWrapper86_copies1694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_881_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row881 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_881_16
  simp only [← c54231, ← c54232, ← c54233] at e_881_16
  have hr := e_881_16
  linear_combination hr

theorem publicBatchWrapper86_f17280 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 881 71) = a (.wire 28 11) * a (.virt 5379) := by
  have c54234 := (publicBatchWrapper86_copies1694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54235 := (publicBatchWrapper86_copies1694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54236 := (publicBatchWrapper86_copies1694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_881_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row881 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_881_17
  simp only [← c54234, ← c54235, ← c54236] at e_881_17
  have hr := e_881_17
  linear_combination hr

theorem publicBatchWrapper86_f17281 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 881 75) = a (.wire 28 11) * a (.virt 5380) := by
  have c54237 := (publicBatchWrapper86_copies1694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54238 := (publicBatchWrapper86_copies1694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54239 := (publicBatchWrapper86_copies1694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_881_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row881 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_881_18
  simp only [← c54237, ← c54238, ← c54239] at e_881_18
  have hr := e_881_18
  linear_combination hr

theorem publicBatchWrapper86_f17282 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 881 79) = a (.wire 28 11) * a (.virt 5381) := by
  have c54240 := (publicBatchWrapper86_copies1695 a h).1
  have c54241 := (publicBatchWrapper86_copies1695 a h).2.1
  have c54242 := (publicBatchWrapper86_copies1695 a h).2.2.1
  have e_881_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row881 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_881_19
  simp only [← c54240, ← c54241, ← c54242] at e_881_19
  have hr := e_881_19
  linear_combination hr

theorem publicBatchWrapper86_f17283 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 882 3) = a (.wire 28 11) * a (.virt 5382) := by
  have c54243 := (publicBatchWrapper86_copies1695 a h).2.2.2.1
  have c54244 := (publicBatchWrapper86_copies1695 a h).2.2.2.2.1
  have c54245 := (publicBatchWrapper86_copies1695 a h).2.2.2.2.2.1
  have e_882_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row882 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_882_0
  simp only [← c54243, ← c54244, ← c54245] at e_882_0
  have hr := e_882_0
  linear_combination hr

theorem publicBatchWrapper86_f17284 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 882 7) = a (.wire 28 11) * a (.virt 5383) := by
  have c54246 := (publicBatchWrapper86_copies1695 a h).2.2.2.2.2.2.1
  have c54247 := (publicBatchWrapper86_copies1695 a h).2.2.2.2.2.2.2.1
  have c54248 := (publicBatchWrapper86_copies1695 a h).2.2.2.2.2.2.2.2.1
  have e_882_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row882 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_882_1
  simp only [← c54246, ← c54247, ← c54248] at e_882_1
  have hr := e_882_1
  linear_combination hr

theorem publicBatchWrapper86_f17285 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 882 11) = a (.wire 28 11) * a (.virt 5384) := by
  have c54249 := (publicBatchWrapper86_copies1695 a h).2.2.2.2.2.2.2.2.2.1
  have c54250 := (publicBatchWrapper86_copies1695 a h).2.2.2.2.2.2.2.2.2.2.1
  have c54251 := (publicBatchWrapper86_copies1695 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_882_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row882 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_882_2
  simp only [← c54249, ← c54250, ← c54251] at e_882_2
  have hr := e_882_2
  linear_combination hr

theorem publicBatchWrapper86_f17286 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 882 15) = a (.wire 28 11) * a (.virt 5385) := by
  have c54252 := (publicBatchWrapper86_copies1695 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54253 := (publicBatchWrapper86_copies1695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54254 := (publicBatchWrapper86_copies1695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_882_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row882 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_882_3
  simp only [← c54252, ← c54253, ← c54254] at e_882_3
  have hr := e_882_3
  linear_combination hr

theorem publicBatchWrapper86_f17287 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 882 19) = a (.wire 28 11) * a (.virt 5386) := by
  have c54255 := (publicBatchWrapper86_copies1695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54256 := (publicBatchWrapper86_copies1695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54257 := (publicBatchWrapper86_copies1695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_882_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row882 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_882_4
  simp only [← c54255, ← c54256, ← c54257] at e_882_4
  have hr := e_882_4
  linear_combination hr

theorem publicBatchWrapper86_f17288 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 882 23) = a (.wire 28 11) * a (.virt 5387) := by
  have c54258 := (publicBatchWrapper86_copies1695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54259 := (publicBatchWrapper86_copies1695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54260 := (publicBatchWrapper86_copies1695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_882_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row882 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_882_5
  simp only [← c54258, ← c54259, ← c54260] at e_882_5
  have hr := e_882_5
  linear_combination hr

theorem publicBatchWrapper86_f17289 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 882 27) = a (.wire 28 11) * a (.virt 5388) := by
  have c54261 := (publicBatchWrapper86_copies1695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54262 := (publicBatchWrapper86_copies1695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54263 := (publicBatchWrapper86_copies1695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_882_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row882 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_882_6
  simp only [← c54261, ← c54262, ← c54263] at e_882_6
  have hr := e_882_6
  linear_combination hr

theorem publicBatchWrapper86_f17290 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 882 31) = a (.wire 28 11) * a (.virt 5389) := by
  have c54264 := (publicBatchWrapper86_copies1695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54265 := (publicBatchWrapper86_copies1695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54266 := (publicBatchWrapper86_copies1695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_882_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row882 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_882_7
  simp only [← c54264, ← c54265, ← c54266] at e_882_7
  have hr := e_882_7
  linear_combination hr

theorem publicBatchWrapper86_f17291 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 882 35) = a (.wire 28 11) * a (.virt 5390) := by
  have c54267 := (publicBatchWrapper86_copies1695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54268 := (publicBatchWrapper86_copies1695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54269 := (publicBatchWrapper86_copies1695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_882_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row882 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_882_8
  simp only [← c54267, ← c54268, ← c54269] at e_882_8
  have hr := e_882_8
  linear_combination hr

theorem publicBatchWrapper86_f17292 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 882 39) = a (.wire 28 11) * a (.virt 5391) := by
  have c54270 := (publicBatchWrapper86_copies1695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54271 := (publicBatchWrapper86_copies1695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c54272 := (publicBatchWrapper86_copies1696 a h).1
  have e_882_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row882 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_882_9
  simp only [← c54270, ← c54271, ← c54272] at e_882_9
  have hr := e_882_9
  linear_combination hr

theorem publicBatchWrapper86_f17293 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 882 43) = a (.wire 28 11) * a (.virt 5392) := by
  have c54273 := (publicBatchWrapper86_copies1696 a h).2.1
  have c54274 := (publicBatchWrapper86_copies1696 a h).2.2.1
  have c54275 := (publicBatchWrapper86_copies1696 a h).2.2.2.1
  have e_882_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row882 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_882_10
  simp only [← c54273, ← c54274, ← c54275] at e_882_10
  have hr := e_882_10
  linear_combination hr

theorem publicBatchWrapper86_f17294 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 882 47) = a (.wire 28 11) * a (.virt 5393) := by
  have c54276 := (publicBatchWrapper86_copies1696 a h).2.2.2.2.1
  have c54277 := (publicBatchWrapper86_copies1696 a h).2.2.2.2.2.1
  have c54278 := (publicBatchWrapper86_copies1696 a h).2.2.2.2.2.2.1
  have e_882_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row882 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_882_11
  simp only [← c54276, ← c54277, ← c54278] at e_882_11
  have hr := e_882_11
  linear_combination hr

theorem publicBatchWrapper86_f17295 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 882 51) = a (.wire 28 11) * a (.virt 5394) := by
  have c54279 := (publicBatchWrapper86_copies1696 a h).2.2.2.2.2.2.2.1
  have c54280 := (publicBatchWrapper86_copies1696 a h).2.2.2.2.2.2.2.2.1
  have c54281 := (publicBatchWrapper86_copies1696 a h).2.2.2.2.2.2.2.2.2.1
  have e_882_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row882 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_882_12
  simp only [← c54279, ← c54280, ← c54281] at e_882_12
  have hr := e_882_12
  linear_combination hr

theorem publicBatchWrapper86_f17296 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 882 55) = a (.wire 28 11) * a (.virt 5395) := by
  have c54282 := (publicBatchWrapper86_copies1696 a h).2.2.2.2.2.2.2.2.2.2.1
  have c54283 := (publicBatchWrapper86_copies1696 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c54284 := (publicBatchWrapper86_copies1696 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_882_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row882 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_882_13
  simp only [← c54282, ← c54283, ← c54284] at e_882_13
  have hr := e_882_13
  linear_combination hr

theorem publicBatchWrapper86_f17297 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 882 59) = a (.wire 28 11) * a (.virt 5396) := by
  have c54285 := (publicBatchWrapper86_copies1696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54286 := (publicBatchWrapper86_copies1696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54287 := (publicBatchWrapper86_copies1696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_882_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row882 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_882_14
  simp only [← c54285, ← c54286, ← c54287] at e_882_14
  have hr := e_882_14
  linear_combination hr

theorem publicBatchWrapper86_f17298 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 882 63) = a (.wire 28 11) * a (.virt 5397) := by
  have c54288 := (publicBatchWrapper86_copies1696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54289 := (publicBatchWrapper86_copies1696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54290 := (publicBatchWrapper86_copies1696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_882_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row882 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_882_15
  simp only [← c54288, ← c54289, ← c54290] at e_882_15
  have hr := e_882_15
  linear_combination hr

theorem publicBatchWrapper86_f17299 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 882 67) = a (.wire 28 11) * a (.virt 5398) := by
  have c54291 := (publicBatchWrapper86_copies1696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54292 := (publicBatchWrapper86_copies1696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54293 := (publicBatchWrapper86_copies1696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_882_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row882 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_882_16
  simp only [← c54291, ← c54292, ← c54293] at e_882_16
  have hr := e_882_16
  linear_combination hr

theorem publicBatchWrapper86_f17300 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 882 71) = a (.wire 28 11) * a (.virt 5399) := by
  have c54294 := (publicBatchWrapper86_copies1696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54295 := (publicBatchWrapper86_copies1696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54296 := (publicBatchWrapper86_copies1696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_882_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row882 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_882_17
  simp only [← c54294, ← c54295, ← c54296] at e_882_17
  have hr := e_882_17
  linear_combination hr

theorem publicBatchWrapper86_f17301 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 882 75) = a (.wire 28 11) * a (.virt 5400) := by
  have c54297 := (publicBatchWrapper86_copies1696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54298 := (publicBatchWrapper86_copies1696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54299 := (publicBatchWrapper86_copies1696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_882_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row882 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_882_18
  simp only [← c54297, ← c54298, ← c54299] at e_882_18
  have hr := e_882_18
  linear_combination hr

theorem publicBatchWrapper86_f17302 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 882 79) = a (.wire 28 11) * a (.virt 5401) := by
  have c54300 := (publicBatchWrapper86_copies1696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54301 := (publicBatchWrapper86_copies1696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54302 := (publicBatchWrapper86_copies1696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_882_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row882 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_882_19
  simp only [← c54300, ← c54301, ← c54302] at e_882_19
  have hr := e_882_19
  linear_combination hr

theorem publicBatchWrapper86_f17303 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 883 3) = a (.wire 28 47) * a (.virt 5570) := by
  have c54303 := (publicBatchWrapper86_copies1696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c54304 := (publicBatchWrapper86_copies1697 a h).1
  have c54305 := (publicBatchWrapper86_copies1697 a h).2.1
  have e_883_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row883 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_883_0
  simp only [← c54303, ← c54304, ← c54305] at e_883_0
  have hr := e_883_0
  linear_combination hr

theorem publicBatchWrapper86_f17304 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 883 7) = a (.wire 28 47) * a (.virt 5571) := by
  have c54306 := (publicBatchWrapper86_copies1697 a h).2.2.1
  have c54307 := (publicBatchWrapper86_copies1697 a h).2.2.2.1
  have c54308 := (publicBatchWrapper86_copies1697 a h).2.2.2.2.1
  have e_883_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row883 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_883_1
  simp only [← c54306, ← c54307, ← c54308] at e_883_1
  have hr := e_883_1
  linear_combination hr

theorem publicBatchWrapper86_f17305 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 883 11) = a (.wire 28 47) * a (.virt 5572) := by
  have c54309 := (publicBatchWrapper86_copies1697 a h).2.2.2.2.2.1
  have c54310 := (publicBatchWrapper86_copies1697 a h).2.2.2.2.2.2.1
  have c54311 := (publicBatchWrapper86_copies1697 a h).2.2.2.2.2.2.2.1
  have e_883_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row883 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_883_2
  simp only [← c54309, ← c54310, ← c54311] at e_883_2
  have hr := e_883_2
  linear_combination hr

theorem publicBatchWrapper86_f17306 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 883 15) = a (.wire 28 47) * a (.virt 5573) := by
  have c54312 := (publicBatchWrapper86_copies1697 a h).2.2.2.2.2.2.2.2.1
  have c54313 := (publicBatchWrapper86_copies1697 a h).2.2.2.2.2.2.2.2.2.1
  have c54314 := (publicBatchWrapper86_copies1697 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_883_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row883 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_883_3
  simp only [← c54312, ← c54313, ← c54314] at e_883_3
  have hr := e_883_3
  linear_combination hr

theorem publicBatchWrapper86_f17307 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 883 19) = a (.wire 28 47) * a (.virt 5574) := by
  have c54315 := (publicBatchWrapper86_copies1697 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c54316 := (publicBatchWrapper86_copies1697 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54317 := (publicBatchWrapper86_copies1697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_883_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row883 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_883_4
  simp only [← c54315, ← c54316, ← c54317] at e_883_4
  have hr := e_883_4
  linear_combination hr

theorem publicBatchWrapper86_f17308 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 883 23) = a (.wire 28 47) * a (.virt 5575) := by
  have c54318 := (publicBatchWrapper86_copies1697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54319 := (publicBatchWrapper86_copies1697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54320 := (publicBatchWrapper86_copies1697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_883_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row883 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_883_5
  simp only [← c54318, ← c54319, ← c54320] at e_883_5
  have hr := e_883_5
  linear_combination hr

theorem publicBatchWrapper86_f17309 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 883 27) = a (.wire 28 47) * a (.virt 5576) := by
  have c54321 := (publicBatchWrapper86_copies1697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54322 := (publicBatchWrapper86_copies1697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54323 := (publicBatchWrapper86_copies1697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_883_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row883 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_883_6
  simp only [← c54321, ← c54322, ← c54323] at e_883_6
  have hr := e_883_6
  linear_combination hr

theorem publicBatchWrapper86_f17310 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 883 31) = a (.wire 28 47) * a (.virt 5577) := by
  have c54324 := (publicBatchWrapper86_copies1697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54325 := (publicBatchWrapper86_copies1697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54326 := (publicBatchWrapper86_copies1697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_883_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row883 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_883_7
  simp only [← c54324, ← c54325, ← c54326] at e_883_7
  have hr := e_883_7
  linear_combination hr

theorem publicBatchWrapper86_f17311 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 883 35) = a (.wire 28 47) * a (.virt 5578) := by
  have c54327 := (publicBatchWrapper86_copies1697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54328 := (publicBatchWrapper86_copies1697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54329 := (publicBatchWrapper86_copies1697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_883_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row883 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_883_8
  simp only [← c54327, ← c54328, ← c54329] at e_883_8
  have hr := e_883_8
  linear_combination hr

theorem publicBatchWrapper86_f17312 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 883 39) = a (.wire 28 47) * a (.virt 5579) := by
  have c54330 := (publicBatchWrapper86_copies1697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54331 := (publicBatchWrapper86_copies1697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54332 := (publicBatchWrapper86_copies1697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_883_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row883 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_883_9
  simp only [← c54330, ← c54331, ← c54332] at e_883_9
  have hr := e_883_9
  linear_combination hr

theorem publicBatchWrapper86_f17313 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 883 43) = a (.wire 28 47) * a (.virt 5580) := by
  have c54333 := (publicBatchWrapper86_copies1697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54334 := (publicBatchWrapper86_copies1697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54335 := (publicBatchWrapper86_copies1697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_883_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row883 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_883_10
  simp only [← c54333, ← c54334, ← c54335] at e_883_10
  have hr := e_883_10
  linear_combination hr

theorem publicBatchWrapper86_f17314 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 883 47) = a (.wire 28 47) * a (.virt 5581) := by
  have c54336 := (publicBatchWrapper86_copies1698 a h).1
  have c54337 := (publicBatchWrapper86_copies1698 a h).2.1
  have c54338 := (publicBatchWrapper86_copies1698 a h).2.2.1
  have e_883_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row883 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_883_11
  simp only [← c54336, ← c54337, ← c54338] at e_883_11
  have hr := e_883_11
  linear_combination hr

theorem publicBatchWrapper86_f17315 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 883 51) = a (.wire 28 47) * a (.virt 5582) := by
  have c54339 := (publicBatchWrapper86_copies1698 a h).2.2.2.1
  have c54340 := (publicBatchWrapper86_copies1698 a h).2.2.2.2.1
  have c54341 := (publicBatchWrapper86_copies1698 a h).2.2.2.2.2.1
  have e_883_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row883 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_883_12
  simp only [← c54339, ← c54340, ← c54341] at e_883_12
  have hr := e_883_12
  linear_combination hr

theorem publicBatchWrapper86_f17316 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 883 55) = a (.wire 28 47) * a (.virt 5583) := by
  have c54342 := (publicBatchWrapper86_copies1698 a h).2.2.2.2.2.2.1
  have c54343 := (publicBatchWrapper86_copies1698 a h).2.2.2.2.2.2.2.1
  have c54344 := (publicBatchWrapper86_copies1698 a h).2.2.2.2.2.2.2.2.1
  have e_883_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row883 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_883_13
  simp only [← c54342, ← c54343, ← c54344] at e_883_13
  have hr := e_883_13
  linear_combination hr

theorem publicBatchWrapper86_f17317 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 883 59) = a (.wire 28 47) * a (.virt 5584) := by
  have c54345 := (publicBatchWrapper86_copies1698 a h).2.2.2.2.2.2.2.2.2.1
  have c54346 := (publicBatchWrapper86_copies1698 a h).2.2.2.2.2.2.2.2.2.2.1
  have c54347 := (publicBatchWrapper86_copies1698 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_883_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row883 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_883_14
  simp only [← c54345, ← c54346, ← c54347] at e_883_14
  have hr := e_883_14
  linear_combination hr

theorem publicBatchWrapper86_f17318 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 883 63) = a (.wire 28 47) * a (.virt 5585) := by
  have c54348 := (publicBatchWrapper86_copies1698 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54349 := (publicBatchWrapper86_copies1698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54350 := (publicBatchWrapper86_copies1698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_883_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row883 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_883_15
  simp only [← c54348, ← c54349, ← c54350] at e_883_15
  have hr := e_883_15
  linear_combination hr

theorem publicBatchWrapper86_f17319 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 883 67) = a (.wire 28 47) * a (.virt 5586) := by
  have c54351 := (publicBatchWrapper86_copies1698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54352 := (publicBatchWrapper86_copies1698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54353 := (publicBatchWrapper86_copies1698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_883_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row883 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_883_16
  simp only [← c54351, ← c54352, ← c54353] at e_883_16
  have hr := e_883_16
  linear_combination hr

theorem publicBatchWrapper86_f17320 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 883 71) = a (.wire 28 47) * a (.virt 5587) := by
  have c54354 := (publicBatchWrapper86_copies1698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54355 := (publicBatchWrapper86_copies1698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54356 := (publicBatchWrapper86_copies1698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_883_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row883 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_883_17
  simp only [← c54354, ← c54355, ← c54356] at e_883_17
  have hr := e_883_17
  linear_combination hr

theorem publicBatchWrapper86_f17321 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 883 75) = a (.wire 28 47) * a (.virt 5588) := by
  have c54357 := (publicBatchWrapper86_copies1698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54358 := (publicBatchWrapper86_copies1698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54359 := (publicBatchWrapper86_copies1698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_883_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row883 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_883_18
  simp only [← c54357, ← c54358, ← c54359] at e_883_18
  have hr := e_883_18
  linear_combination hr

theorem publicBatchWrapper86_f17322 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 883 79) = a (.wire 28 47) * a (.virt 5589) := by
  have c54360 := (publicBatchWrapper86_copies1698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54361 := (publicBatchWrapper86_copies1698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54362 := (publicBatchWrapper86_copies1698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_883_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row883 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_883_19
  simp only [← c54360, ← c54361, ← c54362] at e_883_19
  have hr := e_883_19
  linear_combination hr

theorem publicBatchWrapper86_f17323 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 884 3) = a (.wire 28 47) * a (.virt 5590) := by
  have c54363 := (publicBatchWrapper86_copies1698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54364 := (publicBatchWrapper86_copies1698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54365 := (publicBatchWrapper86_copies1698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_884_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row884 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_884_0
  simp only [← c54363, ← c54364, ← c54365] at e_884_0
  have hr := e_884_0
  linear_combination hr

theorem publicBatchWrapper86_f17324 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 884 7) = a (.wire 28 47) * a (.virt 5591) := by
  have c54366 := (publicBatchWrapper86_copies1698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54367 := (publicBatchWrapper86_copies1698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c54368 := (publicBatchWrapper86_copies1699 a h).1
  have e_884_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row884 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_884_1
  simp only [← c54366, ← c54367, ← c54368] at e_884_1
  have hr := e_884_1
  linear_combination hr

theorem publicBatchWrapper86_f17325 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 884 11) = a (.wire 28 47) * a (.virt 5592) := by
  have c54369 := (publicBatchWrapper86_copies1699 a h).2.1
  have c54370 := (publicBatchWrapper86_copies1699 a h).2.2.1
  have c54371 := (publicBatchWrapper86_copies1699 a h).2.2.2.1
  have e_884_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row884 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_884_2
  simp only [← c54369, ← c54370, ← c54371] at e_884_2
  have hr := e_884_2
  linear_combination hr

theorem publicBatchWrapper86_f17326 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 884 15) = a (.wire 28 47) * a (.virt 5593) := by
  have c54372 := (publicBatchWrapper86_copies1699 a h).2.2.2.2.1
  have c54373 := (publicBatchWrapper86_copies1699 a h).2.2.2.2.2.1
  have c54374 := (publicBatchWrapper86_copies1699 a h).2.2.2.2.2.2.1
  have e_884_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row884 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_884_3
  simp only [← c54372, ← c54373, ← c54374] at e_884_3
  have hr := e_884_3
  linear_combination hr

theorem publicBatchWrapper86_f17327 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 884 19) = a (.wire 28 47) * a (.virt 5594) := by
  have c54375 := (publicBatchWrapper86_copies1699 a h).2.2.2.2.2.2.2.1
  have c54376 := (publicBatchWrapper86_copies1699 a h).2.2.2.2.2.2.2.2.1
  have c54377 := (publicBatchWrapper86_copies1699 a h).2.2.2.2.2.2.2.2.2.1
  have e_884_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row884 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_884_4
  simp only [← c54375, ← c54376, ← c54377] at e_884_4
  have hr := e_884_4
  linear_combination hr

theorem publicBatchWrapper86_f17328 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 884 23) = a (.wire 28 47) * a (.virt 5595) := by
  have c54378 := (publicBatchWrapper86_copies1699 a h).2.2.2.2.2.2.2.2.2.2.1
  have c54379 := (publicBatchWrapper86_copies1699 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c54380 := (publicBatchWrapper86_copies1699 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_884_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row884 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_884_5
  simp only [← c54378, ← c54379, ← c54380] at e_884_5
  have hr := e_884_5
  linear_combination hr

theorem publicBatchWrapper86_f17329 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 884 27) = a (.wire 28 47) * a (.virt 5596) := by
  have c54381 := (publicBatchWrapper86_copies1699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54382 := (publicBatchWrapper86_copies1699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54383 := (publicBatchWrapper86_copies1699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_884_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row884 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_884_6
  simp only [← c54381, ← c54382, ← c54383] at e_884_6
  have hr := e_884_6
  linear_combination hr

theorem publicBatchWrapper86_f17330 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 884 31) = a (.wire 28 47) * a (.virt 5597) := by
  have c54384 := (publicBatchWrapper86_copies1699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54385 := (publicBatchWrapper86_copies1699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54386 := (publicBatchWrapper86_copies1699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_884_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row884 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_884_7
  simp only [← c54384, ← c54385, ← c54386] at e_884_7
  have hr := e_884_7
  linear_combination hr

theorem publicBatchWrapper86_f17331 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 884 35) = a (.wire 28 47) * a (.virt 5598) := by
  have c54387 := (publicBatchWrapper86_copies1699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54388 := (publicBatchWrapper86_copies1699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54389 := (publicBatchWrapper86_copies1699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_884_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row884 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_884_8
  simp only [← c54387, ← c54388, ← c54389] at e_884_8
  have hr := e_884_8
  linear_combination hr

theorem publicBatchWrapper86_f17332 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 884 39) = a (.wire 28 47) * a (.virt 5599) := by
  have c54390 := (publicBatchWrapper86_copies1699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54391 := (publicBatchWrapper86_copies1699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54392 := (publicBatchWrapper86_copies1699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_884_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row884 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_884_9
  simp only [← c54390, ← c54391, ← c54392] at e_884_9
  have hr := e_884_9
  linear_combination hr

theorem publicBatchWrapper86_f17333 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 884 43) = a (.wire 28 47) * a (.virt 5600) := by
  have c54393 := (publicBatchWrapper86_copies1699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54394 := (publicBatchWrapper86_copies1699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54395 := (publicBatchWrapper86_copies1699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_884_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row884 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_884_10
  simp only [← c54393, ← c54394, ← c54395] at e_884_10
  have hr := e_884_10
  linear_combination hr

theorem publicBatchWrapper86_f17334 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 884 47) = a (.wire 28 47) * a (.virt 5601) := by
  have c54396 := (publicBatchWrapper86_copies1699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54397 := (publicBatchWrapper86_copies1699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54398 := (publicBatchWrapper86_copies1699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_884_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row884 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_884_11
  simp only [← c54396, ← c54397, ← c54398] at e_884_11
  have hr := e_884_11
  linear_combination hr

theorem publicBatchWrapper86_f17335 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 884 51) = a (.wire 30 3) * a (.virt 5770) := by
  have c54399 := (publicBatchWrapper86_copies1699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c54400 := (publicBatchWrapper86_copies1700 a h).1
  have c54401 := (publicBatchWrapper86_copies1700 a h).2.1
  have e_884_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row884 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_884_12
  simp only [← c54399, ← c54400, ← c54401] at e_884_12
  have hr := e_884_12
  linear_combination hr

theorem publicBatchWrapper86_f17336 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 884 55) = a (.wire 30 3) * a (.virt 5771) := by
  have c54402 := (publicBatchWrapper86_copies1700 a h).2.2.1
  have c54403 := (publicBatchWrapper86_copies1700 a h).2.2.2.1
  have c54404 := (publicBatchWrapper86_copies1700 a h).2.2.2.2.1
  have e_884_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row884 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_884_13
  simp only [← c54402, ← c54403, ← c54404] at e_884_13
  have hr := e_884_13
  linear_combination hr

theorem publicBatchWrapper86_f17337 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 884 59) = a (.wire 30 3) * a (.virt 5772) := by
  have c54405 := (publicBatchWrapper86_copies1700 a h).2.2.2.2.2.1
  have c54406 := (publicBatchWrapper86_copies1700 a h).2.2.2.2.2.2.1
  have c54407 := (publicBatchWrapper86_copies1700 a h).2.2.2.2.2.2.2.1
  have e_884_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row884 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_884_14
  simp only [← c54405, ← c54406, ← c54407] at e_884_14
  have hr := e_884_14
  linear_combination hr

theorem publicBatchWrapper86_f17338 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 884 63) = a (.wire 30 3) * a (.virt 5773) := by
  have c54408 := (publicBatchWrapper86_copies1700 a h).2.2.2.2.2.2.2.2.1
  have c54409 := (publicBatchWrapper86_copies1700 a h).2.2.2.2.2.2.2.2.2.1
  have c54410 := (publicBatchWrapper86_copies1700 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_884_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row884 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_884_15
  simp only [← c54408, ← c54409, ← c54410] at e_884_15
  have hr := e_884_15
  linear_combination hr

theorem publicBatchWrapper86_f17339 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 884 67) = a (.wire 30 3) * a (.virt 5774) := by
  have c54411 := (publicBatchWrapper86_copies1700 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c54412 := (publicBatchWrapper86_copies1700 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54413 := (publicBatchWrapper86_copies1700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_884_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row884 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_884_16
  simp only [← c54411, ← c54412, ← c54413] at e_884_16
  have hr := e_884_16
  linear_combination hr

theorem publicBatchWrapper86_f17340 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 884 71) = a (.wire 30 3) * a (.virt 5775) := by
  have c54414 := (publicBatchWrapper86_copies1700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54415 := (publicBatchWrapper86_copies1700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54416 := (publicBatchWrapper86_copies1700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_884_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row884 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_884_17
  simp only [← c54414, ← c54415, ← c54416] at e_884_17
  have hr := e_884_17
  linear_combination hr

theorem publicBatchWrapper86_f17341 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 884 75) = a (.wire 30 3) * a (.virt 5776) := by
  have c54417 := (publicBatchWrapper86_copies1700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54418 := (publicBatchWrapper86_copies1700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54419 := (publicBatchWrapper86_copies1700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_884_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row884 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_884_18
  simp only [← c54417, ← c54418, ← c54419] at e_884_18
  have hr := e_884_18
  linear_combination hr

theorem publicBatchWrapper86_f17342 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 884 79) = a (.wire 30 3) * a (.virt 5777) := by
  have c54420 := (publicBatchWrapper86_copies1700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54421 := (publicBatchWrapper86_copies1700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54422 := (publicBatchWrapper86_copies1700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_884_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row884 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_884_19
  simp only [← c54420, ← c54421, ← c54422] at e_884_19
  have hr := e_884_19
  linear_combination hr

theorem publicBatchWrapper86_f17343 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 885 3) = a (.wire 30 3) * a (.virt 5778) := by
  have c54423 := (publicBatchWrapper86_copies1700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54424 := (publicBatchWrapper86_copies1700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54425 := (publicBatchWrapper86_copies1700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_885_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row885 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_885_0
  simp only [← c54423, ← c54424, ← c54425] at e_885_0
  have hr := e_885_0
  linear_combination hr

theorem publicBatchWrapper86_f17344 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 885 7) = a (.wire 30 3) * a (.virt 5779) := by
  have c54426 := (publicBatchWrapper86_copies1700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54427 := (publicBatchWrapper86_copies1700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54428 := (publicBatchWrapper86_copies1700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_885_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row885 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_885_1
  simp only [← c54426, ← c54427, ← c54428] at e_885_1
  have hr := e_885_1
  linear_combination hr

theorem publicBatchWrapper86_f17345 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 885 11) = a (.wire 30 3) * a (.virt 5780) := by
  have c54429 := (publicBatchWrapper86_copies1700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54430 := (publicBatchWrapper86_copies1700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54431 := (publicBatchWrapper86_copies1700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_885_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row885 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_885_2
  simp only [← c54429, ← c54430, ← c54431] at e_885_2
  have hr := e_885_2
  linear_combination hr

theorem publicBatchWrapper86_f17346 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 885 15) = a (.wire 30 3) * a (.virt 5781) := by
  have c54432 := (publicBatchWrapper86_copies1701 a h).1
  have c54433 := (publicBatchWrapper86_copies1701 a h).2.1
  have c54434 := (publicBatchWrapper86_copies1701 a h).2.2.1
  have e_885_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row885 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_885_3
  simp only [← c54432, ← c54433, ← c54434] at e_885_3
  have hr := e_885_3
  linear_combination hr

theorem publicBatchWrapper86_f17347 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 885 19) = a (.wire 30 3) * a (.virt 5782) := by
  have c54435 := (publicBatchWrapper86_copies1701 a h).2.2.2.1
  have c54436 := (publicBatchWrapper86_copies1701 a h).2.2.2.2.1
  have c54437 := (publicBatchWrapper86_copies1701 a h).2.2.2.2.2.1
  have e_885_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row885 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_885_4
  simp only [← c54435, ← c54436, ← c54437] at e_885_4
  have hr := e_885_4
  linear_combination hr

theorem publicBatchWrapper86_f17348 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 885 23) = a (.wire 30 3) * a (.virt 5783) := by
  have c54438 := (publicBatchWrapper86_copies1701 a h).2.2.2.2.2.2.1
  have c54439 := (publicBatchWrapper86_copies1701 a h).2.2.2.2.2.2.2.1
  have c54440 := (publicBatchWrapper86_copies1701 a h).2.2.2.2.2.2.2.2.1
  have e_885_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row885 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_885_5
  simp only [← c54438, ← c54439, ← c54440] at e_885_5
  have hr := e_885_5
  linear_combination hr

theorem publicBatchWrapper86_f17349 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 885 27) = a (.wire 30 3) * a (.virt 5784) := by
  have c54441 := (publicBatchWrapper86_copies1701 a h).2.2.2.2.2.2.2.2.2.1
  have c54442 := (publicBatchWrapper86_copies1701 a h).2.2.2.2.2.2.2.2.2.2.1
  have c54443 := (publicBatchWrapper86_copies1701 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_885_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row885 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_885_6
  simp only [← c54441, ← c54442, ← c54443] at e_885_6
  have hr := e_885_6
  linear_combination hr

theorem publicBatchWrapper86_f17350 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 885 31) = a (.wire 30 3) * a (.virt 5785) := by
  have c54444 := (publicBatchWrapper86_copies1701 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54445 := (publicBatchWrapper86_copies1701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54446 := (publicBatchWrapper86_copies1701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_885_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row885 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_885_7
  simp only [← c54444, ← c54445, ← c54446] at e_885_7
  have hr := e_885_7
  linear_combination hr

theorem publicBatchWrapper86_f17351 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 885 35) = a (.wire 30 3) * a (.virt 5786) := by
  have c54447 := (publicBatchWrapper86_copies1701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54448 := (publicBatchWrapper86_copies1701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54449 := (publicBatchWrapper86_copies1701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_885_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row885 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_885_8
  simp only [← c54447, ← c54448, ← c54449] at e_885_8
  have hr := e_885_8
  linear_combination hr

theorem publicBatchWrapper86_f17352 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 885 39) = a (.wire 30 3) * a (.virt 5787) := by
  have c54450 := (publicBatchWrapper86_copies1701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54451 := (publicBatchWrapper86_copies1701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54452 := (publicBatchWrapper86_copies1701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_885_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row885 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_885_9
  simp only [← c54450, ← c54451, ← c54452] at e_885_9
  have hr := e_885_9
  linear_combination hr

theorem publicBatchWrapper86_f17353 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 885 43) = a (.wire 30 3) * a (.virt 5788) := by
  have c54453 := (publicBatchWrapper86_copies1701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54454 := (publicBatchWrapper86_copies1701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54455 := (publicBatchWrapper86_copies1701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_885_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row885 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_885_10
  simp only [← c54453, ← c54454, ← c54455] at e_885_10
  have hr := e_885_10
  linear_combination hr

theorem publicBatchWrapper86_f17354 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 885 47) = a (.wire 30 3) * a (.virt 5789) := by
  have c54456 := (publicBatchWrapper86_copies1701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54457 := (publicBatchWrapper86_copies1701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54458 := (publicBatchWrapper86_copies1701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_885_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row885 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_885_11
  simp only [← c54456, ← c54457, ← c54458] at e_885_11
  have hr := e_885_11
  linear_combination hr

theorem publicBatchWrapper86_f17355 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 885 51) = a (.wire 30 3) * a (.virt 5790) := by
  have c54459 := (publicBatchWrapper86_copies1701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54460 := (publicBatchWrapper86_copies1701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54461 := (publicBatchWrapper86_copies1701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_885_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row885 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_885_12
  simp only [← c54459, ← c54460, ← c54461] at e_885_12
  have hr := e_885_12
  linear_combination hr

theorem publicBatchWrapper86_f17356 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 885 55) = a (.wire 30 3) * a (.virt 5791) := by
  have c54462 := (publicBatchWrapper86_copies1701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54463 := (publicBatchWrapper86_copies1701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c54464 := (publicBatchWrapper86_copies1702 a h).1
  have e_885_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row885 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_885_13
  simp only [← c54462, ← c54463, ← c54464] at e_885_13
  have hr := e_885_13
  linear_combination hr

theorem publicBatchWrapper86_f17357 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 885 59) = a (.wire 30 3) * a (.virt 5792) := by
  have c54465 := (publicBatchWrapper86_copies1702 a h).2.1
  have c54466 := (publicBatchWrapper86_copies1702 a h).2.2.1
  have c54467 := (publicBatchWrapper86_copies1702 a h).2.2.2.1
  have e_885_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row885 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_885_14
  simp only [← c54465, ← c54466, ← c54467] at e_885_14
  have hr := e_885_14
  linear_combination hr

theorem publicBatchWrapper86_f17358 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 885 63) = a (.wire 30 3) * a (.virt 5793) := by
  have c54468 := (publicBatchWrapper86_copies1702 a h).2.2.2.2.1
  have c54469 := (publicBatchWrapper86_copies1702 a h).2.2.2.2.2.1
  have c54470 := (publicBatchWrapper86_copies1702 a h).2.2.2.2.2.2.1
  have e_885_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row885 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_885_15
  simp only [← c54468, ← c54469, ← c54470] at e_885_15
  have hr := e_885_15
  linear_combination hr

theorem publicBatchWrapper86_f17359 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 885 67) = a (.wire 30 3) * a (.virt 5794) := by
  have c54471 := (publicBatchWrapper86_copies1702 a h).2.2.2.2.2.2.2.1
  have c54472 := (publicBatchWrapper86_copies1702 a h).2.2.2.2.2.2.2.2.1
  have c54473 := (publicBatchWrapper86_copies1702 a h).2.2.2.2.2.2.2.2.2.1
  have e_885_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row885 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_885_16
  simp only [← c54471, ← c54472, ← c54473] at e_885_16
  have hr := e_885_16
  linear_combination hr

theorem publicBatchWrapper86_f17360 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 885 71) = a (.wire 30 3) * a (.virt 5795) := by
  have c54474 := (publicBatchWrapper86_copies1702 a h).2.2.2.2.2.2.2.2.2.2.1
  have c54475 := (publicBatchWrapper86_copies1702 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c54476 := (publicBatchWrapper86_copies1702 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_885_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row885 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_885_17
  simp only [← c54474, ← c54475, ← c54476] at e_885_17
  have hr := e_885_17
  linear_combination hr

theorem publicBatchWrapper86_f17361 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 885 75) = a (.wire 30 3) * a (.virt 5796) := by
  have c54477 := (publicBatchWrapper86_copies1702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54478 := (publicBatchWrapper86_copies1702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54479 := (publicBatchWrapper86_copies1702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_885_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row885 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_885_18
  simp only [← c54477, ← c54478, ← c54479] at e_885_18
  have hr := e_885_18
  linear_combination hr

theorem publicBatchWrapper86_f17362 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 885 79) = a (.wire 30 3) * a (.virt 5797) := by
  have c54480 := (publicBatchWrapper86_copies1702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54481 := (publicBatchWrapper86_copies1702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54482 := (publicBatchWrapper86_copies1702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_885_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row885 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_885_19
  simp only [← c54480, ← c54481, ← c54482] at e_885_19
  have hr := e_885_19
  linear_combination hr

theorem publicBatchWrapper86_f17363 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 886 3) = a (.wire 30 3) * a (.virt 5798) := by
  have c54483 := (publicBatchWrapper86_copies1702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54484 := (publicBatchWrapper86_copies1702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54485 := (publicBatchWrapper86_copies1702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_886_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row886 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_886_0
  simp only [← c54483, ← c54484, ← c54485] at e_886_0
  have hr := e_886_0
  linear_combination hr

theorem publicBatchWrapper86_f17364 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 886 7) = a (.wire 30 3) * a (.virt 5799) := by
  have c54486 := (publicBatchWrapper86_copies1702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54487 := (publicBatchWrapper86_copies1702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54488 := (publicBatchWrapper86_copies1702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_886_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row886 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_886_1
  simp only [← c54486, ← c54487, ← c54488] at e_886_1
  have hr := e_886_1
  linear_combination hr

theorem publicBatchWrapper86_f17365 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 886 11) = a (.wire 30 3) * a (.virt 5800) := by
  have c54489 := (publicBatchWrapper86_copies1702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54490 := (publicBatchWrapper86_copies1702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54491 := (publicBatchWrapper86_copies1702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_886_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row886 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_886_2
  simp only [← c54489, ← c54490, ← c54491] at e_886_2
  have hr := e_886_2
  linear_combination hr

theorem publicBatchWrapper86_f17366 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 886 15) = a (.wire 30 3) * a (.virt 5801) := by
  have c54492 := (publicBatchWrapper86_copies1702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54493 := (publicBatchWrapper86_copies1702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54494 := (publicBatchWrapper86_copies1702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_886_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row886 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_886_3
  simp only [← c54492, ← c54493, ← c54494] at e_886_3
  have hr := e_886_3
  linear_combination hr

theorem publicBatchWrapper86_f17367 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 886 19) = a (.wire 30 39) * a (.virt 5970) := by
  have c54495 := (publicBatchWrapper86_copies1702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c54496 := (publicBatchWrapper86_copies1703 a h).1
  have c54497 := (publicBatchWrapper86_copies1703 a h).2.1
  have e_886_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row886 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_886_4
  simp only [← c54495, ← c54496, ← c54497] at e_886_4
  have hr := e_886_4
  linear_combination hr

theorem publicBatchWrapper86_f17368 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 886 23) = a (.wire 30 39) * a (.virt 5971) := by
  have c54498 := (publicBatchWrapper86_copies1703 a h).2.2.1
  have c54499 := (publicBatchWrapper86_copies1703 a h).2.2.2.1
  have c54500 := (publicBatchWrapper86_copies1703 a h).2.2.2.2.1
  have e_886_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row886 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_886_5
  simp only [← c54498, ← c54499, ← c54500] at e_886_5
  have hr := e_886_5
  linear_combination hr

theorem publicBatchWrapper86_f17369 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 886 27) = a (.wire 30 39) * a (.virt 5972) := by
  have c54501 := (publicBatchWrapper86_copies1703 a h).2.2.2.2.2.1
  have c54502 := (publicBatchWrapper86_copies1703 a h).2.2.2.2.2.2.1
  have c54503 := (publicBatchWrapper86_copies1703 a h).2.2.2.2.2.2.2.1
  have e_886_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row886 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_886_6
  simp only [← c54501, ← c54502, ← c54503] at e_886_6
  have hr := e_886_6
  linear_combination hr

theorem publicBatchWrapper86_f17370 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 886 31) = a (.wire 30 39) * a (.virt 5973) := by
  have c54504 := (publicBatchWrapper86_copies1703 a h).2.2.2.2.2.2.2.2.1
  have c54505 := (publicBatchWrapper86_copies1703 a h).2.2.2.2.2.2.2.2.2.1
  have c54506 := (publicBatchWrapper86_copies1703 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_886_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row886 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_886_7
  simp only [← c54504, ← c54505, ← c54506] at e_886_7
  have hr := e_886_7
  linear_combination hr

theorem publicBatchWrapper86_f17371 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 886 35) = a (.wire 30 39) * a (.virt 5974) := by
  have c54507 := (publicBatchWrapper86_copies1703 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c54508 := (publicBatchWrapper86_copies1703 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54509 := (publicBatchWrapper86_copies1703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_886_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row886 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_886_8
  simp only [← c54507, ← c54508, ← c54509] at e_886_8
  have hr := e_886_8
  linear_combination hr

theorem publicBatchWrapper86_f17372 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 886 39) = a (.wire 30 39) * a (.virt 5975) := by
  have c54510 := (publicBatchWrapper86_copies1703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54511 := (publicBatchWrapper86_copies1703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54512 := (publicBatchWrapper86_copies1703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_886_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row886 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_886_9
  simp only [← c54510, ← c54511, ← c54512] at e_886_9
  have hr := e_886_9
  linear_combination hr

theorem publicBatchWrapper86_f17373 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 886 43) = a (.wire 30 39) * a (.virt 5976) := by
  have c54513 := (publicBatchWrapper86_copies1703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54514 := (publicBatchWrapper86_copies1703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54515 := (publicBatchWrapper86_copies1703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_886_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row886 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_886_10
  simp only [← c54513, ← c54514, ← c54515] at e_886_10
  have hr := e_886_10
  linear_combination hr

theorem publicBatchWrapper86_f17374 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 886 47) = a (.wire 30 39) * a (.virt 5977) := by
  have c54516 := (publicBatchWrapper86_copies1703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54517 := (publicBatchWrapper86_copies1703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54518 := (publicBatchWrapper86_copies1703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_886_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row886 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_886_11
  simp only [← c54516, ← c54517, ← c54518] at e_886_11
  have hr := e_886_11
  linear_combination hr

theorem publicBatchWrapper86_f17375 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 886 51) = a (.wire 30 39) * a (.virt 5978) := by
  have c54519 := (publicBatchWrapper86_copies1703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54520 := (publicBatchWrapper86_copies1703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54521 := (publicBatchWrapper86_copies1703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_886_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row886 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_886_12
  simp only [← c54519, ← c54520, ← c54521] at e_886_12
  have hr := e_886_12
  linear_combination hr

theorem publicBatchWrapper86_f17376 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 886 55) = a (.wire 30 39) * a (.virt 5979) := by
  have c54522 := (publicBatchWrapper86_copies1703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54523 := (publicBatchWrapper86_copies1703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54524 := (publicBatchWrapper86_copies1703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_886_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row886 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_886_13
  simp only [← c54522, ← c54523, ← c54524] at e_886_13
  have hr := e_886_13
  linear_combination hr

theorem publicBatchWrapper86_f17377 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 886 59) = a (.wire 30 39) * a (.virt 5980) := by
  have c54525 := (publicBatchWrapper86_copies1703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54526 := (publicBatchWrapper86_copies1703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54527 := (publicBatchWrapper86_copies1703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_886_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row886 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_886_14
  simp only [← c54525, ← c54526, ← c54527] at e_886_14
  have hr := e_886_14
  linear_combination hr

theorem publicBatchWrapper86_f17378 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 886 63) = a (.wire 30 39) * a (.virt 5981) := by
  have c54528 := (publicBatchWrapper86_copies1704 a h).1
  have c54529 := (publicBatchWrapper86_copies1704 a h).2.1
  have c54530 := (publicBatchWrapper86_copies1704 a h).2.2.1
  have e_886_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row886 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_886_15
  simp only [← c54528, ← c54529, ← c54530] at e_886_15
  have hr := e_886_15
  linear_combination hr

theorem publicBatchWrapper86_f17379 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 886 67) = a (.wire 30 39) * a (.virt 5982) := by
  have c54531 := (publicBatchWrapper86_copies1704 a h).2.2.2.1
  have c54532 := (publicBatchWrapper86_copies1704 a h).2.2.2.2.1
  have c54533 := (publicBatchWrapper86_copies1704 a h).2.2.2.2.2.1
  have e_886_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row886 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_886_16
  simp only [← c54531, ← c54532, ← c54533] at e_886_16
  have hr := e_886_16
  linear_combination hr

theorem publicBatchWrapper86_f17380 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 886 71) = a (.wire 30 39) * a (.virt 5983) := by
  have c54534 := (publicBatchWrapper86_copies1704 a h).2.2.2.2.2.2.1
  have c54535 := (publicBatchWrapper86_copies1704 a h).2.2.2.2.2.2.2.1
  have c54536 := (publicBatchWrapper86_copies1704 a h).2.2.2.2.2.2.2.2.1
  have e_886_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row886 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_886_17
  simp only [← c54534, ← c54535, ← c54536] at e_886_17
  have hr := e_886_17
  linear_combination hr

theorem publicBatchWrapper86_f17381 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 886 75) = a (.wire 30 39) * a (.virt 5984) := by
  have c54537 := (publicBatchWrapper86_copies1704 a h).2.2.2.2.2.2.2.2.2.1
  have c54538 := (publicBatchWrapper86_copies1704 a h).2.2.2.2.2.2.2.2.2.2.1
  have c54539 := (publicBatchWrapper86_copies1704 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_886_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row886 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_886_18
  simp only [← c54537, ← c54538, ← c54539] at e_886_18
  have hr := e_886_18
  linear_combination hr

theorem publicBatchWrapper86_f17382 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 886 79) = a (.wire 30 39) * a (.virt 5985) := by
  have c54540 := (publicBatchWrapper86_copies1704 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54541 := (publicBatchWrapper86_copies1704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54542 := (publicBatchWrapper86_copies1704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_886_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row886 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_886_19
  simp only [← c54540, ← c54541, ← c54542] at e_886_19
  have hr := e_886_19
  linear_combination hr

theorem publicBatchWrapper86_f17383 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 887 3) = a (.wire 30 39) * a (.virt 5986) := by
  have c54543 := (publicBatchWrapper86_copies1704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54544 := (publicBatchWrapper86_copies1704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54545 := (publicBatchWrapper86_copies1704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_887_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row887 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_887_0
  simp only [← c54543, ← c54544, ← c54545] at e_887_0
  have hr := e_887_0
  linear_combination hr

theorem publicBatchWrapper86_f17384 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 887 7) = a (.wire 30 39) * a (.virt 5987) := by
  have c54546 := (publicBatchWrapper86_copies1704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54547 := (publicBatchWrapper86_copies1704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54548 := (publicBatchWrapper86_copies1704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_887_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row887 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_887_1
  simp only [← c54546, ← c54547, ← c54548] at e_887_1
  have hr := e_887_1
  linear_combination hr

theorem publicBatchWrapper86_f17385 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 887 11) = a (.wire 30 39) * a (.virt 5988) := by
  have c54549 := (publicBatchWrapper86_copies1704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54550 := (publicBatchWrapper86_copies1704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54551 := (publicBatchWrapper86_copies1704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_887_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row887 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_887_2
  simp only [← c54549, ← c54550, ← c54551] at e_887_2
  have hr := e_887_2
  linear_combination hr

theorem publicBatchWrapper86_f17386 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 887 15) = a (.wire 30 39) * a (.virt 5989) := by
  have c54552 := (publicBatchWrapper86_copies1704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54553 := (publicBatchWrapper86_copies1704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54554 := (publicBatchWrapper86_copies1704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_887_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row887 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_887_3
  simp only [← c54552, ← c54553, ← c54554] at e_887_3
  have hr := e_887_3
  linear_combination hr

theorem publicBatchWrapper86_f17387 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 887 19) = a (.wire 30 39) * a (.virt 5990) := by
  have c54555 := (publicBatchWrapper86_copies1704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54556 := (publicBatchWrapper86_copies1704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54557 := (publicBatchWrapper86_copies1704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_887_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row887 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_887_4
  simp only [← c54555, ← c54556, ← c54557] at e_887_4
  have hr := e_887_4
  linear_combination hr

theorem publicBatchWrapper86_f17388 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 887 23) = a (.wire 30 39) * a (.virt 5991) := by
  have c54558 := (publicBatchWrapper86_copies1704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54559 := (publicBatchWrapper86_copies1704 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c54560 := (publicBatchWrapper86_copies1705 a h).1
  have e_887_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row887 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_887_5
  simp only [← c54558, ← c54559, ← c54560] at e_887_5
  have hr := e_887_5
  linear_combination hr

theorem publicBatchWrapper86_f17389 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 887 27) = a (.wire 30 39) * a (.virt 5992) := by
  have c54561 := (publicBatchWrapper86_copies1705 a h).2.1
  have c54562 := (publicBatchWrapper86_copies1705 a h).2.2.1
  have c54563 := (publicBatchWrapper86_copies1705 a h).2.2.2.1
  have e_887_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row887 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_887_6
  simp only [← c54561, ← c54562, ← c54563] at e_887_6
  have hr := e_887_6
  linear_combination hr

theorem publicBatchWrapper86_f17390 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 887 31) = a (.wire 30 39) * a (.virt 5993) := by
  have c54564 := (publicBatchWrapper86_copies1705 a h).2.2.2.2.1
  have c54565 := (publicBatchWrapper86_copies1705 a h).2.2.2.2.2.1
  have c54566 := (publicBatchWrapper86_copies1705 a h).2.2.2.2.2.2.1
  have e_887_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row887 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_887_7
  simp only [← c54564, ← c54565, ← c54566] at e_887_7
  have hr := e_887_7
  linear_combination hr

theorem publicBatchWrapper86_f17391 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 887 35) = a (.wire 30 39) * a (.virt 5994) := by
  have c54567 := (publicBatchWrapper86_copies1705 a h).2.2.2.2.2.2.2.1
  have c54568 := (publicBatchWrapper86_copies1705 a h).2.2.2.2.2.2.2.2.1
  have c54569 := (publicBatchWrapper86_copies1705 a h).2.2.2.2.2.2.2.2.2.1
  have e_887_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row887 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_887_8
  simp only [← c54567, ← c54568, ← c54569] at e_887_8
  have hr := e_887_8
  linear_combination hr

theorem publicBatchWrapper86_f17392 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 887 39) = a (.wire 30 39) * a (.virt 5995) := by
  have c54570 := (publicBatchWrapper86_copies1705 a h).2.2.2.2.2.2.2.2.2.2.1
  have c54571 := (publicBatchWrapper86_copies1705 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c54572 := (publicBatchWrapper86_copies1705 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_887_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row887 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_887_9
  simp only [← c54570, ← c54571, ← c54572] at e_887_9
  have hr := e_887_9
  linear_combination hr

theorem publicBatchWrapper86_f17393 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 887 43) = a (.wire 30 39) * a (.virt 5996) := by
  have c54573 := (publicBatchWrapper86_copies1705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54574 := (publicBatchWrapper86_copies1705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54575 := (publicBatchWrapper86_copies1705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_887_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row887 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_887_10
  simp only [← c54573, ← c54574, ← c54575] at e_887_10
  have hr := e_887_10
  linear_combination hr

theorem publicBatchWrapper86_f17394 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 887 47) = a (.wire 30 39) * a (.virt 5997) := by
  have c54576 := (publicBatchWrapper86_copies1705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54577 := (publicBatchWrapper86_copies1705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54578 := (publicBatchWrapper86_copies1705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_887_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row887 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_887_11
  simp only [← c54576, ← c54577, ← c54578] at e_887_11
  have hr := e_887_11
  linear_combination hr

theorem publicBatchWrapper86_f17395 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 887 51) = a (.wire 30 39) * a (.virt 5998) := by
  have c54579 := (publicBatchWrapper86_copies1705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54580 := (publicBatchWrapper86_copies1705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54581 := (publicBatchWrapper86_copies1705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_887_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row887 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_887_12
  simp only [← c54579, ← c54580, ← c54581] at e_887_12
  have hr := e_887_12
  linear_combination hr

theorem publicBatchWrapper86_f17396 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 887 55) = a (.wire 30 39) * a (.virt 5999) := by
  have c54582 := (publicBatchWrapper86_copies1705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54583 := (publicBatchWrapper86_copies1705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54584 := (publicBatchWrapper86_copies1705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_887_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row887 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_887_13
  simp only [← c54582, ← c54583, ← c54584] at e_887_13
  have hr := e_887_13
  linear_combination hr

theorem publicBatchWrapper86_f17397 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 887 59) = a (.wire 30 39) * a (.virt 6000) := by
  have c54585 := (publicBatchWrapper86_copies1705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54586 := (publicBatchWrapper86_copies1705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54587 := (publicBatchWrapper86_copies1705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_887_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row887 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_887_14
  simp only [← c54585, ← c54586, ← c54587] at e_887_14
  have hr := e_887_14
  linear_combination hr

theorem publicBatchWrapper86_f17398 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 887 63) = a (.wire 30 39) * a (.virt 6001) := by
  have c54588 := (publicBatchWrapper86_copies1705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54589 := (publicBatchWrapper86_copies1705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54590 := (publicBatchWrapper86_copies1705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_887_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row887 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_887_15
  simp only [← c54588, ← c54589, ← c54590] at e_887_15
  have hr := e_887_15
  linear_combination hr

theorem publicBatchWrapper86_f17399 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 887 67) = a (.wire 30 75) * a (.virt 6170) := by
  have c54591 := (publicBatchWrapper86_copies1705 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c54592 := (publicBatchWrapper86_copies1706 a h).1
  have c54593 := (publicBatchWrapper86_copies1706 a h).2.1
  have e_887_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row887 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_887_16
  simp only [← c54591, ← c54592, ← c54593] at e_887_16
  have hr := e_887_16
  linear_combination hr

theorem publicBatchWrapper86_f17400 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 887 71) = a (.wire 30 75) * a (.virt 6171) := by
  have c54594 := (publicBatchWrapper86_copies1706 a h).2.2.1
  have c54595 := (publicBatchWrapper86_copies1706 a h).2.2.2.1
  have c54596 := (publicBatchWrapper86_copies1706 a h).2.2.2.2.1
  have e_887_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row887 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_887_17
  simp only [← c54594, ← c54595, ← c54596] at e_887_17
  have hr := e_887_17
  linear_combination hr

theorem publicBatchWrapper86_f17401 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 887 75) = a (.wire 30 75) * a (.virt 6172) := by
  have c54597 := (publicBatchWrapper86_copies1706 a h).2.2.2.2.2.1
  have c54598 := (publicBatchWrapper86_copies1706 a h).2.2.2.2.2.2.1
  have c54599 := (publicBatchWrapper86_copies1706 a h).2.2.2.2.2.2.2.1
  have e_887_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row887 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_887_18
  simp only [← c54597, ← c54598, ← c54599] at e_887_18
  have hr := e_887_18
  linear_combination hr

theorem publicBatchWrapper86_f17402 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 887 79) = a (.wire 30 75) * a (.virt 6173) := by
  have c54600 := (publicBatchWrapper86_copies1706 a h).2.2.2.2.2.2.2.2.1
  have c54601 := (publicBatchWrapper86_copies1706 a h).2.2.2.2.2.2.2.2.2.1
  have c54602 := (publicBatchWrapper86_copies1706 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_887_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row887 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_887_19
  simp only [← c54600, ← c54601, ← c54602] at e_887_19
  have hr := e_887_19
  linear_combination hr

theorem publicBatchWrapper86_f17403 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 888 3) = a (.wire 30 75) * a (.virt 6174) := by
  have c54603 := (publicBatchWrapper86_copies1706 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c54604 := (publicBatchWrapper86_copies1706 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54605 := (publicBatchWrapper86_copies1706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_888_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row888 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_888_0
  simp only [← c54603, ← c54604, ← c54605] at e_888_0
  have hr := e_888_0
  linear_combination hr

theorem publicBatchWrapper86_f17404 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 888 7) = a (.wire 30 75) * a (.virt 6175) := by
  have c54606 := (publicBatchWrapper86_copies1706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54607 := (publicBatchWrapper86_copies1706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54608 := (publicBatchWrapper86_copies1706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_888_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row888 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_888_1
  simp only [← c54606, ← c54607, ← c54608] at e_888_1
  have hr := e_888_1
  linear_combination hr

theorem publicBatchWrapper86_f17405 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 888 11) = a (.wire 30 75) * a (.virt 6176) := by
  have c54609 := (publicBatchWrapper86_copies1706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54610 := (publicBatchWrapper86_copies1706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54611 := (publicBatchWrapper86_copies1706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_888_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row888 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_888_2
  simp only [← c54609, ← c54610, ← c54611] at e_888_2
  have hr := e_888_2
  linear_combination hr

theorem publicBatchWrapper86_f17406 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 888 15) = a (.wire 30 75) * a (.virt 6177) := by
  have c54612 := (publicBatchWrapper86_copies1706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54613 := (publicBatchWrapper86_copies1706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54614 := (publicBatchWrapper86_copies1706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_888_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row888 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_888_3
  simp only [← c54612, ← c54613, ← c54614] at e_888_3
  have hr := e_888_3
  linear_combination hr

theorem publicBatchWrapper86_f17407 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 888 19) = a (.wire 30 75) * a (.virt 6178) := by
  have c54615 := (publicBatchWrapper86_copies1706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54616 := (publicBatchWrapper86_copies1706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54617 := (publicBatchWrapper86_copies1706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_888_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row888 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_888_4
  simp only [← c54615, ← c54616, ← c54617] at e_888_4
  have hr := e_888_4
  linear_combination hr

theorem publicBatchWrapper86_f17408 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 888 23) = a (.wire 30 75) * a (.virt 6179) := by
  have c54618 := (publicBatchWrapper86_copies1706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54619 := (publicBatchWrapper86_copies1706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54620 := (publicBatchWrapper86_copies1706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_888_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row888 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_888_5
  simp only [← c54618, ← c54619, ← c54620] at e_888_5
  have hr := e_888_5
  linear_combination hr

theorem publicBatchWrapper86_f17409 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 888 27) = a (.wire 30 75) * a (.virt 6180) := by
  have c54621 := (publicBatchWrapper86_copies1706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54622 := (publicBatchWrapper86_copies1706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54623 := (publicBatchWrapper86_copies1706 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_888_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row888 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_888_6
  simp only [← c54621, ← c54622, ← c54623] at e_888_6
  have hr := e_888_6
  linear_combination hr

theorem publicBatchWrapper86_f17410 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 888 31) = a (.wire 30 75) * a (.virt 6181) := by
  have c54624 := (publicBatchWrapper86_copies1707 a h).1
  have c54625 := (publicBatchWrapper86_copies1707 a h).2.1
  have c54626 := (publicBatchWrapper86_copies1707 a h).2.2.1
  have e_888_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row888 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_888_7
  simp only [← c54624, ← c54625, ← c54626] at e_888_7
  have hr := e_888_7
  linear_combination hr

theorem publicBatchWrapper86_f17411 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 888 35) = a (.wire 30 75) * a (.virt 6182) := by
  have c54627 := (publicBatchWrapper86_copies1707 a h).2.2.2.1
  have c54628 := (publicBatchWrapper86_copies1707 a h).2.2.2.2.1
  have c54629 := (publicBatchWrapper86_copies1707 a h).2.2.2.2.2.1
  have e_888_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row888 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_888_8
  simp only [← c54627, ← c54628, ← c54629] at e_888_8
  have hr := e_888_8
  linear_combination hr

theorem publicBatchWrapper86_f17412 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 888 39) = a (.wire 30 75) * a (.virt 6183) := by
  have c54630 := (publicBatchWrapper86_copies1707 a h).2.2.2.2.2.2.1
  have c54631 := (publicBatchWrapper86_copies1707 a h).2.2.2.2.2.2.2.1
  have c54632 := (publicBatchWrapper86_copies1707 a h).2.2.2.2.2.2.2.2.1
  have e_888_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row888 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_888_9
  simp only [← c54630, ← c54631, ← c54632] at e_888_9
  have hr := e_888_9
  linear_combination hr

theorem publicBatchWrapper86_f17413 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 888 43) = a (.wire 30 75) * a (.virt 6184) := by
  have c54633 := (publicBatchWrapper86_copies1707 a h).2.2.2.2.2.2.2.2.2.1
  have c54634 := (publicBatchWrapper86_copies1707 a h).2.2.2.2.2.2.2.2.2.2.1
  have c54635 := (publicBatchWrapper86_copies1707 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_888_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row888 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_888_10
  simp only [← c54633, ← c54634, ← c54635] at e_888_10
  have hr := e_888_10
  linear_combination hr

theorem publicBatchWrapper86_f17414 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 888 47) = a (.wire 30 75) * a (.virt 6185) := by
  have c54636 := (publicBatchWrapper86_copies1707 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54637 := (publicBatchWrapper86_copies1707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54638 := (publicBatchWrapper86_copies1707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_888_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row888 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_888_11
  simp only [← c54636, ← c54637, ← c54638] at e_888_11
  have hr := e_888_11
  linear_combination hr

theorem publicBatchWrapper86_f17415 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 888 51) = a (.wire 30 75) * a (.virt 6186) := by
  have c54639 := (publicBatchWrapper86_copies1707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54640 := (publicBatchWrapper86_copies1707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54641 := (publicBatchWrapper86_copies1707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_888_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row888 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_888_12
  simp only [← c54639, ← c54640, ← c54641] at e_888_12
  have hr := e_888_12
  linear_combination hr

theorem publicBatchWrapper86_f17416 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 888 55) = a (.wire 30 75) * a (.virt 6187) := by
  have c54642 := (publicBatchWrapper86_copies1707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54643 := (publicBatchWrapper86_copies1707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54644 := (publicBatchWrapper86_copies1707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_888_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row888 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_888_13
  simp only [← c54642, ← c54643, ← c54644] at e_888_13
  have hr := e_888_13
  linear_combination hr

theorem publicBatchWrapper86_f17417 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 888 59) = a (.wire 30 75) * a (.virt 6188) := by
  have c54645 := (publicBatchWrapper86_copies1707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54646 := (publicBatchWrapper86_copies1707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54647 := (publicBatchWrapper86_copies1707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_888_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row888 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_888_14
  simp only [← c54645, ← c54646, ← c54647] at e_888_14
  have hr := e_888_14
  linear_combination hr

theorem publicBatchWrapper86_f17418 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 888 63) = a (.wire 30 75) * a (.virt 6189) := by
  have c54648 := (publicBatchWrapper86_copies1707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54649 := (publicBatchWrapper86_copies1707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54650 := (publicBatchWrapper86_copies1707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_888_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row888 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_888_15
  simp only [← c54648, ← c54649, ← c54650] at e_888_15
  have hr := e_888_15
  linear_combination hr

theorem publicBatchWrapper86_f17419 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 888 67) = a (.wire 30 75) * a (.virt 6190) := by
  have c54651 := (publicBatchWrapper86_copies1707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54652 := (publicBatchWrapper86_copies1707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54653 := (publicBatchWrapper86_copies1707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_888_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row888 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_888_16
  simp only [← c54651, ← c54652, ← c54653] at e_888_16
  have hr := e_888_16
  linear_combination hr

theorem publicBatchWrapper86_f17420 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 888 71) = a (.wire 30 75) * a (.virt 6191) := by
  have c54654 := (publicBatchWrapper86_copies1707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54655 := (publicBatchWrapper86_copies1707 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c54656 := (publicBatchWrapper86_copies1708 a h).1
  have e_888_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row888 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_888_17
  simp only [← c54654, ← c54655, ← c54656] at e_888_17
  have hr := e_888_17
  linear_combination hr

theorem publicBatchWrapper86_f17421 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 888 75) = a (.wire 30 75) * a (.virt 6192) := by
  have c54657 := (publicBatchWrapper86_copies1708 a h).2.1
  have c54658 := (publicBatchWrapper86_copies1708 a h).2.2.1
  have c54659 := (publicBatchWrapper86_copies1708 a h).2.2.2.1
  have e_888_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row888 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_888_18
  simp only [← c54657, ← c54658, ← c54659] at e_888_18
  have hr := e_888_18
  linear_combination hr

theorem publicBatchWrapper86_f17422 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 888 79) = a (.wire 30 75) * a (.virt 6193) := by
  have c54660 := (publicBatchWrapper86_copies1708 a h).2.2.2.2.1
  have c54661 := (publicBatchWrapper86_copies1708 a h).2.2.2.2.2.1
  have c54662 := (publicBatchWrapper86_copies1708 a h).2.2.2.2.2.2.1
  have e_888_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row888 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_888_19
  simp only [← c54660, ← c54661, ← c54662] at e_888_19
  have hr := e_888_19
  linear_combination hr

theorem publicBatchWrapper86_f17423 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 889 3) = a (.wire 30 75) * a (.virt 6194) := by
  have c54663 := (publicBatchWrapper86_copies1708 a h).2.2.2.2.2.2.2.1
  have c54664 := (publicBatchWrapper86_copies1708 a h).2.2.2.2.2.2.2.2.1
  have c54665 := (publicBatchWrapper86_copies1708 a h).2.2.2.2.2.2.2.2.2.1
  have e_889_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row889 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_889_0
  simp only [← c54663, ← c54664, ← c54665] at e_889_0
  have hr := e_889_0
  linear_combination hr

theorem publicBatchWrapper86_f17424 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 889 7) = a (.wire 30 75) * a (.virt 6195) := by
  have c54666 := (publicBatchWrapper86_copies1708 a h).2.2.2.2.2.2.2.2.2.2.1
  have c54667 := (publicBatchWrapper86_copies1708 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c54668 := (publicBatchWrapper86_copies1708 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_889_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row889 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_889_1
  simp only [← c54666, ← c54667, ← c54668] at e_889_1
  have hr := e_889_1
  linear_combination hr

theorem publicBatchWrapper86_f17425 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 889 11) = a (.wire 30 75) * a (.virt 6196) := by
  have c54669 := (publicBatchWrapper86_copies1708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54670 := (publicBatchWrapper86_copies1708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54671 := (publicBatchWrapper86_copies1708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_889_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row889 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_889_2
  simp only [← c54669, ← c54670, ← c54671] at e_889_2
  have hr := e_889_2
  linear_combination hr

theorem publicBatchWrapper86_f17426 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 889 15) = a (.wire 30 75) * a (.virt 6197) := by
  have c54672 := (publicBatchWrapper86_copies1708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54673 := (publicBatchWrapper86_copies1708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54674 := (publicBatchWrapper86_copies1708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_889_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row889 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_889_3
  simp only [← c54672, ← c54673, ← c54674] at e_889_3
  have hr := e_889_3
  linear_combination hr

theorem publicBatchWrapper86_f17427 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 889 19) = a (.wire 30 75) * a (.virt 6198) := by
  have c54675 := (publicBatchWrapper86_copies1708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54676 := (publicBatchWrapper86_copies1708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54677 := (publicBatchWrapper86_copies1708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_889_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row889 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_889_4
  simp only [← c54675, ← c54676, ← c54677] at e_889_4
  have hr := e_889_4
  linear_combination hr

theorem publicBatchWrapper86_f17428 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 889 23) = a (.wire 30 75) * a (.virt 6199) := by
  have c54678 := (publicBatchWrapper86_copies1708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54679 := (publicBatchWrapper86_copies1708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54680 := (publicBatchWrapper86_copies1708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_889_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row889 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_889_5
  simp only [← c54678, ← c54679, ← c54680] at e_889_5
  have hr := e_889_5
  linear_combination hr

theorem publicBatchWrapper86_f17429 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 889 27) = a (.wire 30 75) * a (.virt 6200) := by
  have c54681 := (publicBatchWrapper86_copies1708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54682 := (publicBatchWrapper86_copies1708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54683 := (publicBatchWrapper86_copies1708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_889_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row889 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_889_6
  simp only [← c54681, ← c54682, ← c54683] at e_889_6
  have hr := e_889_6
  linear_combination hr

theorem publicBatchWrapper86_f17430 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 889 31) = a (.wire 30 75) * a (.virt 6201) := by
  have c54684 := (publicBatchWrapper86_copies1708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54685 := (publicBatchWrapper86_copies1708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54686 := (publicBatchWrapper86_copies1708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_889_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row889 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_889_7
  simp only [← c54684, ← c54685, ← c54686] at e_889_7
  have hr := e_889_7
  linear_combination hr

theorem publicBatchWrapper86_f17431 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 889 35) = a (.wire 32 31) * a (.virt 6370) := by
  have c54687 := (publicBatchWrapper86_copies1708 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c54688 := (publicBatchWrapper86_copies1709 a h).1
  have c54689 := (publicBatchWrapper86_copies1709 a h).2.1
  have e_889_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row889 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_889_8
  simp only [← c54687, ← c54688, ← c54689] at e_889_8
  have hr := e_889_8
  linear_combination hr

theorem publicBatchWrapper86_f17432 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 889 39) = a (.wire 32 31) * a (.virt 6371) := by
  have c54690 := (publicBatchWrapper86_copies1709 a h).2.2.1
  have c54691 := (publicBatchWrapper86_copies1709 a h).2.2.2.1
  have c54692 := (publicBatchWrapper86_copies1709 a h).2.2.2.2.1
  have e_889_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row889 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_889_9
  simp only [← c54690, ← c54691, ← c54692] at e_889_9
  have hr := e_889_9
  linear_combination hr

theorem publicBatchWrapper86_f17433 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 889 43) = a (.wire 32 31) * a (.virt 6372) := by
  have c54693 := (publicBatchWrapper86_copies1709 a h).2.2.2.2.2.1
  have c54694 := (publicBatchWrapper86_copies1709 a h).2.2.2.2.2.2.1
  have c54695 := (publicBatchWrapper86_copies1709 a h).2.2.2.2.2.2.2.1
  have e_889_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row889 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_889_10
  simp only [← c54693, ← c54694, ← c54695] at e_889_10
  have hr := e_889_10
  linear_combination hr

theorem publicBatchWrapper86_f17434 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 889 47) = a (.wire 32 31) * a (.virt 6373) := by
  have c54696 := (publicBatchWrapper86_copies1709 a h).2.2.2.2.2.2.2.2.1
  have c54697 := (publicBatchWrapper86_copies1709 a h).2.2.2.2.2.2.2.2.2.1
  have c54698 := (publicBatchWrapper86_copies1709 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_889_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row889 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_889_11
  simp only [← c54696, ← c54697, ← c54698] at e_889_11
  have hr := e_889_11
  linear_combination hr

theorem publicBatchWrapper86_f17435 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 889 51) = a (.wire 32 31) * a (.virt 6374) := by
  have c54699 := (publicBatchWrapper86_copies1709 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c54700 := (publicBatchWrapper86_copies1709 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54701 := (publicBatchWrapper86_copies1709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_889_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row889 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_889_12
  simp only [← c54699, ← c54700, ← c54701] at e_889_12
  have hr := e_889_12
  linear_combination hr

theorem publicBatchWrapper86_f17436 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 889 55) = a (.wire 32 31) * a (.virt 6375) := by
  have c54702 := (publicBatchWrapper86_copies1709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54703 := (publicBatchWrapper86_copies1709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54704 := (publicBatchWrapper86_copies1709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_889_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row889 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_889_13
  simp only [← c54702, ← c54703, ← c54704] at e_889_13
  have hr := e_889_13
  linear_combination hr

theorem publicBatchWrapper86_f17437 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 889 59) = a (.wire 32 31) * a (.virt 6376) := by
  have c54705 := (publicBatchWrapper86_copies1709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54706 := (publicBatchWrapper86_copies1709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54707 := (publicBatchWrapper86_copies1709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_889_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row889 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_889_14
  simp only [← c54705, ← c54706, ← c54707] at e_889_14
  have hr := e_889_14
  linear_combination hr

theorem publicBatchWrapper86_f17438 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 889 63) = a (.wire 32 31) * a (.virt 6377) := by
  have c54708 := (publicBatchWrapper86_copies1709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54709 := (publicBatchWrapper86_copies1709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54710 := (publicBatchWrapper86_copies1709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_889_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row889 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_889_15
  simp only [← c54708, ← c54709, ← c54710] at e_889_15
  have hr := e_889_15
  linear_combination hr

theorem publicBatchWrapper86_f17439 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 889 67) = a (.wire 32 31) * a (.virt 6378) := by
  have c54711 := (publicBatchWrapper86_copies1709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54712 := (publicBatchWrapper86_copies1709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54713 := (publicBatchWrapper86_copies1709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_889_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row889 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_889_16
  simp only [← c54711, ← c54712, ← c54713] at e_889_16
  have hr := e_889_16
  linear_combination hr

theorem publicBatchWrapper86_f17440 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 889 71) = a (.wire 32 31) * a (.virt 6379) := by
  have c54714 := (publicBatchWrapper86_copies1709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54715 := (publicBatchWrapper86_copies1709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54716 := (publicBatchWrapper86_copies1709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_889_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row889 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_889_17
  simp only [← c54714, ← c54715, ← c54716] at e_889_17
  have hr := e_889_17
  linear_combination hr

theorem publicBatchWrapper86_f17441 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 889 75) = a (.wire 32 31) * a (.virt 6380) := by
  have c54717 := (publicBatchWrapper86_copies1709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54718 := (publicBatchWrapper86_copies1709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54719 := (publicBatchWrapper86_copies1709 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_889_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row889 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_889_18
  simp only [← c54717, ← c54718, ← c54719] at e_889_18
  have hr := e_889_18
  linear_combination hr

theorem publicBatchWrapper86_f17442 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 889 79) = a (.wire 32 31) * a (.virt 6381) := by
  have c54720 := (publicBatchWrapper86_copies1710 a h).1
  have c54721 := (publicBatchWrapper86_copies1710 a h).2.1
  have c54722 := (publicBatchWrapper86_copies1710 a h).2.2.1
  have e_889_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row889 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_889_19
  simp only [← c54720, ← c54721, ← c54722] at e_889_19
  have hr := e_889_19
  linear_combination hr

theorem publicBatchWrapper86_f17443 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 890 3) = a (.wire 32 31) * a (.virt 6382) := by
  have c54723 := (publicBatchWrapper86_copies1710 a h).2.2.2.1
  have c54724 := (publicBatchWrapper86_copies1710 a h).2.2.2.2.1
  have c54725 := (publicBatchWrapper86_copies1710 a h).2.2.2.2.2.1
  have e_890_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row890 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_890_0
  simp only [← c54723, ← c54724, ← c54725] at e_890_0
  have hr := e_890_0
  linear_combination hr

theorem publicBatchWrapper86_f17444 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 890 7) = a (.wire 32 31) * a (.virt 6383) := by
  have c54726 := (publicBatchWrapper86_copies1710 a h).2.2.2.2.2.2.1
  have c54727 := (publicBatchWrapper86_copies1710 a h).2.2.2.2.2.2.2.1
  have c54728 := (publicBatchWrapper86_copies1710 a h).2.2.2.2.2.2.2.2.1
  have e_890_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row890 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_890_1
  simp only [← c54726, ← c54727, ← c54728] at e_890_1
  have hr := e_890_1
  linear_combination hr

theorem publicBatchWrapper86_f17445 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 890 11) = a (.wire 32 31) * a (.virt 6384) := by
  have c54729 := (publicBatchWrapper86_copies1710 a h).2.2.2.2.2.2.2.2.2.1
  have c54730 := (publicBatchWrapper86_copies1710 a h).2.2.2.2.2.2.2.2.2.2.1
  have c54731 := (publicBatchWrapper86_copies1710 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_890_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row890 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_890_2
  simp only [← c54729, ← c54730, ← c54731] at e_890_2
  have hr := e_890_2
  linear_combination hr

theorem publicBatchWrapper86_f17446 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 890 15) = a (.wire 32 31) * a (.virt 6385) := by
  have c54732 := (publicBatchWrapper86_copies1710 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54733 := (publicBatchWrapper86_copies1710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54734 := (publicBatchWrapper86_copies1710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_890_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row890 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_890_3
  simp only [← c54732, ← c54733, ← c54734] at e_890_3
  have hr := e_890_3
  linear_combination hr

theorem publicBatchWrapper86_f17447 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 890 19) = a (.wire 32 31) * a (.virt 6386) := by
  have c54735 := (publicBatchWrapper86_copies1710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54736 := (publicBatchWrapper86_copies1710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54737 := (publicBatchWrapper86_copies1710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_890_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row890 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_890_4
  simp only [← c54735, ← c54736, ← c54737] at e_890_4
  have hr := e_890_4
  linear_combination hr

theorem publicBatchWrapper86_f17448 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 890 23) = a (.wire 32 31) * a (.virt 6387) := by
  have c54738 := (publicBatchWrapper86_copies1710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54739 := (publicBatchWrapper86_copies1710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54740 := (publicBatchWrapper86_copies1710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_890_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row890 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_890_5
  simp only [← c54738, ← c54739, ← c54740] at e_890_5
  have hr := e_890_5
  linear_combination hr

theorem publicBatchWrapper86_f17449 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 890 27) = a (.wire 32 31) * a (.virt 6388) := by
  have c54741 := (publicBatchWrapper86_copies1710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54742 := (publicBatchWrapper86_copies1710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54743 := (publicBatchWrapper86_copies1710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_890_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row890 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_890_6
  simp only [← c54741, ← c54742, ← c54743] at e_890_6
  have hr := e_890_6
  linear_combination hr

theorem publicBatchWrapper86_f17450 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 890 31) = a (.wire 32 31) * a (.virt 6389) := by
  have c54744 := (publicBatchWrapper86_copies1710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54745 := (publicBatchWrapper86_copies1710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54746 := (publicBatchWrapper86_copies1710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_890_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row890 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_890_7
  simp only [← c54744, ← c54745, ← c54746] at e_890_7
  have hr := e_890_7
  linear_combination hr

theorem publicBatchWrapper86_f17451 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 890 35) = a (.wire 32 31) * a (.virt 6390) := by
  have c54747 := (publicBatchWrapper86_copies1710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54748 := (publicBatchWrapper86_copies1710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54749 := (publicBatchWrapper86_copies1710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_890_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row890 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_890_8
  simp only [← c54747, ← c54748, ← c54749] at e_890_8
  have hr := e_890_8
  linear_combination hr

theorem publicBatchWrapper86_f17452 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 890 39) = a (.wire 32 31) * a (.virt 6391) := by
  have c54750 := (publicBatchWrapper86_copies1710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54751 := (publicBatchWrapper86_copies1710 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c54752 := (publicBatchWrapper86_copies1711 a h).1
  have e_890_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row890 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_890_9
  simp only [← c54750, ← c54751, ← c54752] at e_890_9
  have hr := e_890_9
  linear_combination hr

theorem publicBatchWrapper86_f17453 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 890 43) = a (.wire 32 31) * a (.virt 6392) := by
  have c54753 := (publicBatchWrapper86_copies1711 a h).2.1
  have c54754 := (publicBatchWrapper86_copies1711 a h).2.2.1
  have c54755 := (publicBatchWrapper86_copies1711 a h).2.2.2.1
  have e_890_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row890 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_890_10
  simp only [← c54753, ← c54754, ← c54755] at e_890_10
  have hr := e_890_10
  linear_combination hr

theorem publicBatchWrapper86_f17454 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 890 47) = a (.wire 32 31) * a (.virt 6393) := by
  have c54756 := (publicBatchWrapper86_copies1711 a h).2.2.2.2.1
  have c54757 := (publicBatchWrapper86_copies1711 a h).2.2.2.2.2.1
  have c54758 := (publicBatchWrapper86_copies1711 a h).2.2.2.2.2.2.1
  have e_890_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row890 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_890_11
  simp only [← c54756, ← c54757, ← c54758] at e_890_11
  have hr := e_890_11
  linear_combination hr

theorem publicBatchWrapper86_f17455 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 890 51) = a (.wire 32 31) * a (.virt 6394) := by
  have c54759 := (publicBatchWrapper86_copies1711 a h).2.2.2.2.2.2.2.1
  have c54760 := (publicBatchWrapper86_copies1711 a h).2.2.2.2.2.2.2.2.1
  have c54761 := (publicBatchWrapper86_copies1711 a h).2.2.2.2.2.2.2.2.2.1
  have e_890_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row890 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_890_12
  simp only [← c54759, ← c54760, ← c54761] at e_890_12
  have hr := e_890_12
  linear_combination hr

theorem publicBatchWrapper86_f17456 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 890 55) = a (.wire 32 31) * a (.virt 6395) := by
  have c54762 := (publicBatchWrapper86_copies1711 a h).2.2.2.2.2.2.2.2.2.2.1
  have c54763 := (publicBatchWrapper86_copies1711 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c54764 := (publicBatchWrapper86_copies1711 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_890_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row890 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_890_13
  simp only [← c54762, ← c54763, ← c54764] at e_890_13
  have hr := e_890_13
  linear_combination hr

theorem publicBatchWrapper86_f17457 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 890 59) = a (.wire 32 31) * a (.virt 6396) := by
  have c54765 := (publicBatchWrapper86_copies1711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54766 := (publicBatchWrapper86_copies1711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54767 := (publicBatchWrapper86_copies1711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_890_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row890 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_890_14
  simp only [← c54765, ← c54766, ← c54767] at e_890_14
  have hr := e_890_14
  linear_combination hr

theorem publicBatchWrapper86_f17458 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 890 63) = a (.wire 32 31) * a (.virt 6397) := by
  have c54768 := (publicBatchWrapper86_copies1711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54769 := (publicBatchWrapper86_copies1711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54770 := (publicBatchWrapper86_copies1711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_890_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row890 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_890_15
  simp only [← c54768, ← c54769, ← c54770] at e_890_15
  have hr := e_890_15
  linear_combination hr

theorem publicBatchWrapper86_f17459 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 890 67) = a (.wire 32 31) * a (.virt 6398) := by
  have c54771 := (publicBatchWrapper86_copies1711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54772 := (publicBatchWrapper86_copies1711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54773 := (publicBatchWrapper86_copies1711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_890_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row890 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_890_16
  simp only [← c54771, ← c54772, ← c54773] at e_890_16
  have hr := e_890_16
  linear_combination hr

theorem publicBatchWrapper86_f17460 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 890 71) = a (.wire 32 31) * a (.virt 6399) := by
  have c54774 := (publicBatchWrapper86_copies1711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54775 := (publicBatchWrapper86_copies1711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54776 := (publicBatchWrapper86_copies1711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_890_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row890 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_890_17
  simp only [← c54774, ← c54775, ← c54776] at e_890_17
  have hr := e_890_17
  linear_combination hr

theorem publicBatchWrapper86_f17461 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 890 75) = a (.wire 32 31) * a (.virt 6400) := by
  have c54777 := (publicBatchWrapper86_copies1711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54778 := (publicBatchWrapper86_copies1711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54779 := (publicBatchWrapper86_copies1711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_890_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row890 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_890_18
  simp only [← c54777, ← c54778, ← c54779] at e_890_18
  have hr := e_890_18
  linear_combination hr

theorem publicBatchWrapper86_f17462 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 890 79) = a (.wire 32 31) * a (.virt 6401) := by
  have c54780 := (publicBatchWrapper86_copies1711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54781 := (publicBatchWrapper86_copies1711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54782 := (publicBatchWrapper86_copies1711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_890_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row890 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_890_19
  simp only [← c54780, ← c54781, ← c54782] at e_890_19
  have hr := e_890_19
  linear_combination hr

theorem publicBatchWrapper86_f17463 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 891 3) = a (.wire 32 67) * a (.virt 6570) := by
  have c54783 := (publicBatchWrapper86_copies1711 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c54784 := (publicBatchWrapper86_copies1712 a h).1
  have c54785 := (publicBatchWrapper86_copies1712 a h).2.1
  have e_891_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row891 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_891_0
  simp only [← c54783, ← c54784, ← c54785] at e_891_0
  have hr := e_891_0
  linear_combination hr

theorem publicBatchWrapper86_f17464 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 891 7) = a (.wire 32 67) * a (.virt 6571) := by
  have c54786 := (publicBatchWrapper86_copies1712 a h).2.2.1
  have c54787 := (publicBatchWrapper86_copies1712 a h).2.2.2.1
  have c54788 := (publicBatchWrapper86_copies1712 a h).2.2.2.2.1
  have e_891_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row891 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_891_1
  simp only [← c54786, ← c54787, ← c54788] at e_891_1
  have hr := e_891_1
  linear_combination hr

theorem publicBatchWrapper86_f17465 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 891 11) = a (.wire 32 67) * a (.virt 6572) := by
  have c54789 := (publicBatchWrapper86_copies1712 a h).2.2.2.2.2.1
  have c54790 := (publicBatchWrapper86_copies1712 a h).2.2.2.2.2.2.1
  have c54791 := (publicBatchWrapper86_copies1712 a h).2.2.2.2.2.2.2.1
  have e_891_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row891 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_891_2
  simp only [← c54789, ← c54790, ← c54791] at e_891_2
  have hr := e_891_2
  linear_combination hr

theorem publicBatchWrapper86_f17466 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 891 15) = a (.wire 32 67) * a (.virt 6573) := by
  have c54792 := (publicBatchWrapper86_copies1712 a h).2.2.2.2.2.2.2.2.1
  have c54793 := (publicBatchWrapper86_copies1712 a h).2.2.2.2.2.2.2.2.2.1
  have c54794 := (publicBatchWrapper86_copies1712 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_891_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row891 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_891_3
  simp only [← c54792, ← c54793, ← c54794] at e_891_3
  have hr := e_891_3
  linear_combination hr

theorem publicBatchWrapper86_f17467 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 891 19) = a (.wire 32 67) * a (.virt 6574) := by
  have c54795 := (publicBatchWrapper86_copies1712 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c54796 := (publicBatchWrapper86_copies1712 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54797 := (publicBatchWrapper86_copies1712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_891_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row891 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_891_4
  simp only [← c54795, ← c54796, ← c54797] at e_891_4
  have hr := e_891_4
  linear_combination hr

theorem publicBatchWrapper86_f17468 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 891 23) = a (.wire 32 67) * a (.virt 6575) := by
  have c54798 := (publicBatchWrapper86_copies1712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54799 := (publicBatchWrapper86_copies1712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54800 := (publicBatchWrapper86_copies1712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_891_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row891 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_891_5
  simp only [← c54798, ← c54799, ← c54800] at e_891_5
  have hr := e_891_5
  linear_combination hr

theorem publicBatchWrapper86_f17469 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 891 27) = a (.wire 32 67) * a (.virt 6576) := by
  have c54801 := (publicBatchWrapper86_copies1712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54802 := (publicBatchWrapper86_copies1712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54803 := (publicBatchWrapper86_copies1712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_891_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row891 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_891_6
  simp only [← c54801, ← c54802, ← c54803] at e_891_6
  have hr := e_891_6
  linear_combination hr

theorem publicBatchWrapper86_f17470 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 891 31) = a (.wire 32 67) * a (.virt 6577) := by
  have c54804 := (publicBatchWrapper86_copies1712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54805 := (publicBatchWrapper86_copies1712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54806 := (publicBatchWrapper86_copies1712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_891_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row891 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_891_7
  simp only [← c54804, ← c54805, ← c54806] at e_891_7
  have hr := e_891_7
  linear_combination hr

theorem publicBatchWrapper86_f17471 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 891 35) = a (.wire 32 67) * a (.virt 6578) := by
  have c54807 := (publicBatchWrapper86_copies1712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54808 := (publicBatchWrapper86_copies1712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54809 := (publicBatchWrapper86_copies1712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_891_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row891 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_891_8
  simp only [← c54807, ← c54808, ← c54809] at e_891_8
  have hr := e_891_8
  linear_combination hr

theorem publicBatchWrapper86_f17472 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 891 39) = a (.wire 32 67) * a (.virt 6579) := by
  have c54810 := (publicBatchWrapper86_copies1712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54811 := (publicBatchWrapper86_copies1712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54812 := (publicBatchWrapper86_copies1712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_891_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row891 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_891_9
  simp only [← c54810, ← c54811, ← c54812] at e_891_9
  have hr := e_891_9
  linear_combination hr

theorem publicBatchWrapper86_f17473 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 891 43) = a (.wire 32 67) * a (.virt 6580) := by
  have c54813 := (publicBatchWrapper86_copies1712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54814 := (publicBatchWrapper86_copies1712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54815 := (publicBatchWrapper86_copies1712 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_891_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row891 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_891_10
  simp only [← c54813, ← c54814, ← c54815] at e_891_10
  have hr := e_891_10
  linear_combination hr

theorem publicBatchWrapper86_f17474 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 891 47) = a (.wire 32 67) * a (.virt 6581) := by
  have c54816 := (publicBatchWrapper86_copies1713 a h).1
  have c54817 := (publicBatchWrapper86_copies1713 a h).2.1
  have c54818 := (publicBatchWrapper86_copies1713 a h).2.2.1
  have e_891_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row891 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_891_11
  simp only [← c54816, ← c54817, ← c54818] at e_891_11
  have hr := e_891_11
  linear_combination hr

theorem publicBatchWrapper86_f17475 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 891 51) = a (.wire 32 67) * a (.virt 6582) := by
  have c54819 := (publicBatchWrapper86_copies1713 a h).2.2.2.1
  have c54820 := (publicBatchWrapper86_copies1713 a h).2.2.2.2.1
  have c54821 := (publicBatchWrapper86_copies1713 a h).2.2.2.2.2.1
  have e_891_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row891 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_891_12
  simp only [← c54819, ← c54820, ← c54821] at e_891_12
  have hr := e_891_12
  linear_combination hr

theorem publicBatchWrapper86_f17476 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 891 55) = a (.wire 32 67) * a (.virt 6583) := by
  have c54822 := (publicBatchWrapper86_copies1713 a h).2.2.2.2.2.2.1
  have c54823 := (publicBatchWrapper86_copies1713 a h).2.2.2.2.2.2.2.1
  have c54824 := (publicBatchWrapper86_copies1713 a h).2.2.2.2.2.2.2.2.1
  have e_891_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row891 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_891_13
  simp only [← c54822, ← c54823, ← c54824] at e_891_13
  have hr := e_891_13
  linear_combination hr

theorem publicBatchWrapper86_f17477 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 891 59) = a (.wire 32 67) * a (.virt 6584) := by
  have c54825 := (publicBatchWrapper86_copies1713 a h).2.2.2.2.2.2.2.2.2.1
  have c54826 := (publicBatchWrapper86_copies1713 a h).2.2.2.2.2.2.2.2.2.2.1
  have c54827 := (publicBatchWrapper86_copies1713 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_891_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row891 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_891_14
  simp only [← c54825, ← c54826, ← c54827] at e_891_14
  have hr := e_891_14
  linear_combination hr

theorem publicBatchWrapper86_f17478 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 891 63) = a (.wire 32 67) * a (.virt 6585) := by
  have c54828 := (publicBatchWrapper86_copies1713 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54829 := (publicBatchWrapper86_copies1713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54830 := (publicBatchWrapper86_copies1713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_891_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row891 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_891_15
  simp only [← c54828, ← c54829, ← c54830] at e_891_15
  have hr := e_891_15
  linear_combination hr

theorem publicBatchWrapper86_f17479 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 891 67) = a (.wire 32 67) * a (.virt 6586) := by
  have c54831 := (publicBatchWrapper86_copies1713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54832 := (publicBatchWrapper86_copies1713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54833 := (publicBatchWrapper86_copies1713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_891_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row891 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_891_16
  simp only [← c54831, ← c54832, ← c54833] at e_891_16
  have hr := e_891_16
  linear_combination hr

theorem publicBatchWrapper86_f17480 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 891 71) = a (.wire 32 67) * a (.virt 6587) := by
  have c54834 := (publicBatchWrapper86_copies1713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54835 := (publicBatchWrapper86_copies1713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54836 := (publicBatchWrapper86_copies1713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_891_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row891 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_891_17
  simp only [← c54834, ← c54835, ← c54836] at e_891_17
  have hr := e_891_17
  linear_combination hr

theorem publicBatchWrapper86_f17481 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 891 75) = a (.wire 32 67) * a (.virt 6588) := by
  have c54837 := (publicBatchWrapper86_copies1713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54838 := (publicBatchWrapper86_copies1713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54839 := (publicBatchWrapper86_copies1713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_891_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row891 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_891_18
  simp only [← c54837, ← c54838, ← c54839] at e_891_18
  have hr := e_891_18
  linear_combination hr

theorem publicBatchWrapper86_f17482 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 891 79) = a (.wire 32 67) * a (.virt 6589) := by
  have c54840 := (publicBatchWrapper86_copies1713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54841 := (publicBatchWrapper86_copies1713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54842 := (publicBatchWrapper86_copies1713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_891_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row891 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_891_19
  simp only [← c54840, ← c54841, ← c54842] at e_891_19
  have hr := e_891_19
  linear_combination hr

theorem publicBatchWrapper86_f17483 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 892 3) = a (.wire 32 67) * a (.virt 6590) := by
  have c54843 := (publicBatchWrapper86_copies1713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54844 := (publicBatchWrapper86_copies1713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54845 := (publicBatchWrapper86_copies1713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_892_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row892 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_892_0
  simp only [← c54843, ← c54844, ← c54845] at e_892_0
  have hr := e_892_0
  linear_combination hr

theorem publicBatchWrapper86_f17484 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 892 7) = a (.wire 32 67) * a (.virt 6591) := by
  have c54846 := (publicBatchWrapper86_copies1713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54847 := (publicBatchWrapper86_copies1713 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c54848 := (publicBatchWrapper86_copies1714 a h).1
  have e_892_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row892 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_892_1
  simp only [← c54846, ← c54847, ← c54848] at e_892_1
  have hr := e_892_1
  linear_combination hr

theorem publicBatchWrapper86_f17485 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 892 11) = a (.wire 32 67) * a (.virt 6592) := by
  have c54849 := (publicBatchWrapper86_copies1714 a h).2.1
  have c54850 := (publicBatchWrapper86_copies1714 a h).2.2.1
  have c54851 := (publicBatchWrapper86_copies1714 a h).2.2.2.1
  have e_892_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row892 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_892_2
  simp only [← c54849, ← c54850, ← c54851] at e_892_2
  have hr := e_892_2
  linear_combination hr

theorem publicBatchWrapper86_f17486 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 892 15) = a (.wire 32 67) * a (.virt 6593) := by
  have c54852 := (publicBatchWrapper86_copies1714 a h).2.2.2.2.1
  have c54853 := (publicBatchWrapper86_copies1714 a h).2.2.2.2.2.1
  have c54854 := (publicBatchWrapper86_copies1714 a h).2.2.2.2.2.2.1
  have e_892_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row892 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_892_3
  simp only [← c54852, ← c54853, ← c54854] at e_892_3
  have hr := e_892_3
  linear_combination hr

theorem publicBatchWrapper86_f17487 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 892 19) = a (.wire 32 67) * a (.virt 6594) := by
  have c54855 := (publicBatchWrapper86_copies1714 a h).2.2.2.2.2.2.2.1
  have c54856 := (publicBatchWrapper86_copies1714 a h).2.2.2.2.2.2.2.2.1
  have c54857 := (publicBatchWrapper86_copies1714 a h).2.2.2.2.2.2.2.2.2.1
  have e_892_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row892 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_892_4
  simp only [← c54855, ← c54856, ← c54857] at e_892_4
  have hr := e_892_4
  linear_combination hr

theorem publicBatchWrapper86_f17488 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 892 23) = a (.wire 32 67) * a (.virt 6595) := by
  have c54858 := (publicBatchWrapper86_copies1714 a h).2.2.2.2.2.2.2.2.2.2.1
  have c54859 := (publicBatchWrapper86_copies1714 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c54860 := (publicBatchWrapper86_copies1714 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_892_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row892 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_892_5
  simp only [← c54858, ← c54859, ← c54860] at e_892_5
  have hr := e_892_5
  linear_combination hr

theorem publicBatchWrapper86_f17489 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 892 27) = a (.wire 32 67) * a (.virt 6596) := by
  have c54861 := (publicBatchWrapper86_copies1714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54862 := (publicBatchWrapper86_copies1714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54863 := (publicBatchWrapper86_copies1714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_892_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row892 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_892_6
  simp only [← c54861, ← c54862, ← c54863] at e_892_6
  have hr := e_892_6
  linear_combination hr

theorem publicBatchWrapper86_f17490 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 892 31) = a (.wire 32 67) * a (.virt 6597) := by
  have c54864 := (publicBatchWrapper86_copies1714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54865 := (publicBatchWrapper86_copies1714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54866 := (publicBatchWrapper86_copies1714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_892_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row892 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_892_7
  simp only [← c54864, ← c54865, ← c54866] at e_892_7
  have hr := e_892_7
  linear_combination hr

theorem publicBatchWrapper86_f17491 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 892 35) = a (.wire 32 67) * a (.virt 6598) := by
  have c54867 := (publicBatchWrapper86_copies1714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54868 := (publicBatchWrapper86_copies1714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54869 := (publicBatchWrapper86_copies1714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_892_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row892 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_892_8
  simp only [← c54867, ← c54868, ← c54869] at e_892_8
  have hr := e_892_8
  linear_combination hr

theorem publicBatchWrapper86_f17492 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 892 39) = a (.wire 32 67) * a (.virt 6599) := by
  have c54870 := (publicBatchWrapper86_copies1714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54871 := (publicBatchWrapper86_copies1714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54872 := (publicBatchWrapper86_copies1714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_892_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row892 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_892_9
  simp only [← c54870, ← c54871, ← c54872] at e_892_9
  have hr := e_892_9
  linear_combination hr

theorem publicBatchWrapper86_f17493 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 892 43) = a (.wire 32 67) * a (.virt 6600) := by
  have c54873 := (publicBatchWrapper86_copies1714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54874 := (publicBatchWrapper86_copies1714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54875 := (publicBatchWrapper86_copies1714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_892_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row892 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_892_10
  simp only [← c54873, ← c54874, ← c54875] at e_892_10
  have hr := e_892_10
  linear_combination hr

theorem publicBatchWrapper86_f17494 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 892 47) = a (.wire 32 67) * a (.virt 6601) := by
  have c54876 := (publicBatchWrapper86_copies1714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54877 := (publicBatchWrapper86_copies1714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54878 := (publicBatchWrapper86_copies1714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_892_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row892 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_892_11
  simp only [← c54876, ← c54877, ← c54878] at e_892_11
  have hr := e_892_11
  linear_combination hr

theorem publicBatchWrapper86_f17495 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 892 51) = a (.wire 35 23) * a (.virt 6770) := by
  have c54879 := (publicBatchWrapper86_copies1714 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c54880 := (publicBatchWrapper86_copies1715 a h).1
  have c54881 := (publicBatchWrapper86_copies1715 a h).2.1
  have e_892_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row892 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_892_12
  simp only [← c54879, ← c54880, ← c54881] at e_892_12
  have hr := e_892_12
  linear_combination hr

theorem publicBatchWrapper86_f17496 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 892 55) = a (.wire 35 23) * a (.virt 6771) := by
  have c54882 := (publicBatchWrapper86_copies1715 a h).2.2.1
  have c54883 := (publicBatchWrapper86_copies1715 a h).2.2.2.1
  have c54884 := (publicBatchWrapper86_copies1715 a h).2.2.2.2.1
  have e_892_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row892 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_892_13
  simp only [← c54882, ← c54883, ← c54884] at e_892_13
  have hr := e_892_13
  linear_combination hr

theorem publicBatchWrapper86_f17497 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 892 59) = a (.wire 35 23) * a (.virt 6772) := by
  have c54885 := (publicBatchWrapper86_copies1715 a h).2.2.2.2.2.1
  have c54886 := (publicBatchWrapper86_copies1715 a h).2.2.2.2.2.2.1
  have c54887 := (publicBatchWrapper86_copies1715 a h).2.2.2.2.2.2.2.1
  have e_892_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row892 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_892_14
  simp only [← c54885, ← c54886, ← c54887] at e_892_14
  have hr := e_892_14
  linear_combination hr

theorem publicBatchWrapper86_f17498 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 892 63) = a (.wire 35 23) * a (.virt 6773) := by
  have c54888 := (publicBatchWrapper86_copies1715 a h).2.2.2.2.2.2.2.2.1
  have c54889 := (publicBatchWrapper86_copies1715 a h).2.2.2.2.2.2.2.2.2.1
  have c54890 := (publicBatchWrapper86_copies1715 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_892_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row892 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_892_15
  simp only [← c54888, ← c54889, ← c54890] at e_892_15
  have hr := e_892_15
  linear_combination hr

theorem publicBatchWrapper86_f17499 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 892 67) = a (.wire 35 23) * a (.virt 6774) := by
  have c54891 := (publicBatchWrapper86_copies1715 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c54892 := (publicBatchWrapper86_copies1715 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54893 := (publicBatchWrapper86_copies1715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_892_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row892 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_892_16
  simp only [← c54891, ← c54892, ← c54893] at e_892_16
  have hr := e_892_16
  linear_combination hr

theorem publicBatchWrapper86_f17500 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 892 71) = a (.wire 35 23) * a (.virt 6775) := by
  have c54894 := (publicBatchWrapper86_copies1715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54895 := (publicBatchWrapper86_copies1715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54896 := (publicBatchWrapper86_copies1715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_892_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row892 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_892_17
  simp only [← c54894, ← c54895, ← c54896] at e_892_17
  have hr := e_892_17
  linear_combination hr

theorem publicBatchWrapper86_f17501 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 892 75) = a (.wire 35 23) * a (.virt 6776) := by
  have c54897 := (publicBatchWrapper86_copies1715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54898 := (publicBatchWrapper86_copies1715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54899 := (publicBatchWrapper86_copies1715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_892_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row892 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_892_18
  simp only [← c54897, ← c54898, ← c54899] at e_892_18
  have hr := e_892_18
  linear_combination hr

theorem publicBatchWrapper86_f17502 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 892 79) = a (.wire 35 23) * a (.virt 6777) := by
  have c54900 := (publicBatchWrapper86_copies1715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54901 := (publicBatchWrapper86_copies1715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54902 := (publicBatchWrapper86_copies1715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_892_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row892 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_892_19
  simp only [← c54900, ← c54901, ← c54902] at e_892_19
  have hr := e_892_19
  linear_combination hr

theorem publicBatchWrapper86_f17503 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 893 3) = a (.wire 35 23) * a (.virt 6778) := by
  have c54903 := (publicBatchWrapper86_copies1715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54904 := (publicBatchWrapper86_copies1715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54905 := (publicBatchWrapper86_copies1715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_893_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row893 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_893_0
  simp only [← c54903, ← c54904, ← c54905] at e_893_0
  have hr := e_893_0
  linear_combination hr

theorem publicBatchWrapper86_f17504 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 893 7) = a (.wire 35 23) * a (.virt 6779) := by
  have c54906 := (publicBatchWrapper86_copies1715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54907 := (publicBatchWrapper86_copies1715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54908 := (publicBatchWrapper86_copies1715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_893_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row893 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_893_1
  simp only [← c54906, ← c54907, ← c54908] at e_893_1
  have hr := e_893_1
  linear_combination hr

theorem publicBatchWrapper86_f17505 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 893 11) = a (.wire 35 23) * a (.virt 6780) := by
  have c54909 := (publicBatchWrapper86_copies1715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54910 := (publicBatchWrapper86_copies1715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54911 := (publicBatchWrapper86_copies1715 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_893_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row893 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_893_2
  simp only [← c54909, ← c54910, ← c54911] at e_893_2
  have hr := e_893_2
  linear_combination hr

theorem publicBatchWrapper86_f17506 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 893 15) = a (.wire 35 23) * a (.virt 6781) := by
  have c54912 := (publicBatchWrapper86_copies1716 a h).1
  have c54913 := (publicBatchWrapper86_copies1716 a h).2.1
  have c54914 := (publicBatchWrapper86_copies1716 a h).2.2.1
  have e_893_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row893 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_893_3
  simp only [← c54912, ← c54913, ← c54914] at e_893_3
  have hr := e_893_3
  linear_combination hr

theorem publicBatchWrapper86_f17507 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 893 19) = a (.wire 35 23) * a (.virt 6782) := by
  have c54915 := (publicBatchWrapper86_copies1716 a h).2.2.2.1
  have c54916 := (publicBatchWrapper86_copies1716 a h).2.2.2.2.1
  have c54917 := (publicBatchWrapper86_copies1716 a h).2.2.2.2.2.1
  have e_893_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row893 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_893_4
  simp only [← c54915, ← c54916, ← c54917] at e_893_4
  have hr := e_893_4
  linear_combination hr

theorem publicBatchWrapper86_f17508 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 893 23) = a (.wire 35 23) * a (.virt 6783) := by
  have c54918 := (publicBatchWrapper86_copies1716 a h).2.2.2.2.2.2.1
  have c54919 := (publicBatchWrapper86_copies1716 a h).2.2.2.2.2.2.2.1
  have c54920 := (publicBatchWrapper86_copies1716 a h).2.2.2.2.2.2.2.2.1
  have e_893_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row893 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_893_5
  simp only [← c54918, ← c54919, ← c54920] at e_893_5
  have hr := e_893_5
  linear_combination hr

theorem publicBatchWrapper86_f17509 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 893 27) = a (.wire 35 23) * a (.virt 6784) := by
  have c54921 := (publicBatchWrapper86_copies1716 a h).2.2.2.2.2.2.2.2.2.1
  have c54922 := (publicBatchWrapper86_copies1716 a h).2.2.2.2.2.2.2.2.2.2.1
  have c54923 := (publicBatchWrapper86_copies1716 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_893_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row893 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_893_6
  simp only [← c54921, ← c54922, ← c54923] at e_893_6
  have hr := e_893_6
  linear_combination hr

theorem publicBatchWrapper86_f17510 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 893 31) = a (.wire 35 23) * a (.virt 6785) := by
  have c54924 := (publicBatchWrapper86_copies1716 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54925 := (publicBatchWrapper86_copies1716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54926 := (publicBatchWrapper86_copies1716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_893_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row893 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_893_7
  simp only [← c54924, ← c54925, ← c54926] at e_893_7
  have hr := e_893_7
  linear_combination hr

theorem publicBatchWrapper86_f17511 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 893 35) = a (.wire 35 23) * a (.virt 6786) := by
  have c54927 := (publicBatchWrapper86_copies1716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54928 := (publicBatchWrapper86_copies1716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54929 := (publicBatchWrapper86_copies1716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_893_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row893 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_893_8
  simp only [← c54927, ← c54928, ← c54929] at e_893_8
  have hr := e_893_8
  linear_combination hr

theorem publicBatchWrapper86_f17512 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 893 39) = a (.wire 35 23) * a (.virt 6787) := by
  have c54930 := (publicBatchWrapper86_copies1716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54931 := (publicBatchWrapper86_copies1716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54932 := (publicBatchWrapper86_copies1716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_893_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row893 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_893_9
  simp only [← c54930, ← c54931, ← c54932] at e_893_9
  have hr := e_893_9
  linear_combination hr

theorem publicBatchWrapper86_f17513 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 893 43) = a (.wire 35 23) * a (.virt 6788) := by
  have c54933 := (publicBatchWrapper86_copies1716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54934 := (publicBatchWrapper86_copies1716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54935 := (publicBatchWrapper86_copies1716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_893_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row893 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_893_10
  simp only [← c54933, ← c54934, ← c54935] at e_893_10
  have hr := e_893_10
  linear_combination hr

theorem publicBatchWrapper86_f17514 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 893 47) = a (.wire 35 23) * a (.virt 6789) := by
  have c54936 := (publicBatchWrapper86_copies1716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54937 := (publicBatchWrapper86_copies1716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54938 := (publicBatchWrapper86_copies1716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_893_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row893 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_893_11
  simp only [← c54936, ← c54937, ← c54938] at e_893_11
  have hr := e_893_11
  linear_combination hr

theorem publicBatchWrapper86_f17515 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 893 51) = a (.wire 35 23) * a (.virt 6790) := by
  have c54939 := (publicBatchWrapper86_copies1716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54940 := (publicBatchWrapper86_copies1716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54941 := (publicBatchWrapper86_copies1716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_893_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row893 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_893_12
  simp only [← c54939, ← c54940, ← c54941] at e_893_12
  have hr := e_893_12
  linear_combination hr

theorem publicBatchWrapper86_f17516 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 893 55) = a (.wire 35 23) * a (.virt 6791) := by
  have c54942 := (publicBatchWrapper86_copies1716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54943 := (publicBatchWrapper86_copies1716 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c54944 := (publicBatchWrapper86_copies1717 a h).1
  have e_893_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row893 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_893_13
  simp only [← c54942, ← c54943, ← c54944] at e_893_13
  have hr := e_893_13
  linear_combination hr

theorem publicBatchWrapper86_f17517 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 893 59) = a (.wire 35 23) * a (.virt 6792) := by
  have c54945 := (publicBatchWrapper86_copies1717 a h).2.1
  have c54946 := (publicBatchWrapper86_copies1717 a h).2.2.1
  have c54947 := (publicBatchWrapper86_copies1717 a h).2.2.2.1
  have e_893_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row893 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_893_14
  simp only [← c54945, ← c54946, ← c54947] at e_893_14
  have hr := e_893_14
  linear_combination hr

theorem publicBatchWrapper86_f17518 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 893 63) = a (.wire 35 23) * a (.virt 6793) := by
  have c54948 := (publicBatchWrapper86_copies1717 a h).2.2.2.2.1
  have c54949 := (publicBatchWrapper86_copies1717 a h).2.2.2.2.2.1
  have c54950 := (publicBatchWrapper86_copies1717 a h).2.2.2.2.2.2.1
  have e_893_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row893 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_893_15
  simp only [← c54948, ← c54949, ← c54950] at e_893_15
  have hr := e_893_15
  linear_combination hr

theorem publicBatchWrapper86_f17519 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 893 67) = a (.wire 35 23) * a (.virt 6794) := by
  have c54951 := (publicBatchWrapper86_copies1717 a h).2.2.2.2.2.2.2.1
  have c54952 := (publicBatchWrapper86_copies1717 a h).2.2.2.2.2.2.2.2.1
  have c54953 := (publicBatchWrapper86_copies1717 a h).2.2.2.2.2.2.2.2.2.1
  have e_893_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row893 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_893_16
  simp only [← c54951, ← c54952, ← c54953] at e_893_16
  have hr := e_893_16
  linear_combination hr

theorem publicBatchWrapper86_f17520 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 893 71) = a (.wire 35 23) * a (.virt 6795) := by
  have c54954 := (publicBatchWrapper86_copies1717 a h).2.2.2.2.2.2.2.2.2.2.1
  have c54955 := (publicBatchWrapper86_copies1717 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c54956 := (publicBatchWrapper86_copies1717 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_893_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row893 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_893_17
  simp only [← c54954, ← c54955, ← c54956] at e_893_17
  have hr := e_893_17
  linear_combination hr

theorem publicBatchWrapper86_f17521 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 893 75) = a (.wire 35 23) * a (.virt 6796) := by
  have c54957 := (publicBatchWrapper86_copies1717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54958 := (publicBatchWrapper86_copies1717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54959 := (publicBatchWrapper86_copies1717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_893_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row893 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_893_18
  simp only [← c54957, ← c54958, ← c54959] at e_893_18
  have hr := e_893_18
  linear_combination hr

theorem publicBatchWrapper86_f17522 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 893 79) = a (.wire 35 23) * a (.virt 6797) := by
  have c54960 := (publicBatchWrapper86_copies1717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54961 := (publicBatchWrapper86_copies1717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54962 := (publicBatchWrapper86_copies1717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_893_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row893 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_893_19
  simp only [← c54960, ← c54961, ← c54962] at e_893_19
  have hr := e_893_19
  linear_combination hr

theorem publicBatchWrapper86_f17523 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 894 3) = a (.wire 35 23) * a (.virt 6798) := by
  have c54963 := (publicBatchWrapper86_copies1717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54964 := (publicBatchWrapper86_copies1717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54965 := (publicBatchWrapper86_copies1717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_894_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row894 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_894_0
  simp only [← c54963, ← c54964, ← c54965] at e_894_0
  have hr := e_894_0
  linear_combination hr

theorem publicBatchWrapper86_f17524 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 894 7) = a (.wire 35 23) * a (.virt 6799) := by
  have c54966 := (publicBatchWrapper86_copies1717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54967 := (publicBatchWrapper86_copies1717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54968 := (publicBatchWrapper86_copies1717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_894_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row894 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_894_1
  simp only [← c54966, ← c54967, ← c54968] at e_894_1
  have hr := e_894_1
  linear_combination hr

theorem publicBatchWrapper86_f17525 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 894 11) = a (.wire 35 23) * a (.virt 6800) := by
  have c54969 := (publicBatchWrapper86_copies1717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54970 := (publicBatchWrapper86_copies1717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54971 := (publicBatchWrapper86_copies1717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_894_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row894 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_894_2
  simp only [← c54969, ← c54970, ← c54971] at e_894_2
  have hr := e_894_2
  linear_combination hr

theorem publicBatchWrapper86_f17526 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 894 15) = a (.wire 35 23) * a (.virt 6801) := by
  have c54972 := (publicBatchWrapper86_copies1717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54973 := (publicBatchWrapper86_copies1717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54974 := (publicBatchWrapper86_copies1717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_894_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row894 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_894_3
  simp only [← c54972, ← c54973, ← c54974] at e_894_3
  have hr := e_894_3
  linear_combination hr

theorem publicBatchWrapper86_f17527 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 894 19) = a (.wire 35 59) * a (.virt 6970) := by
  have c54975 := (publicBatchWrapper86_copies1717 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c54976 := (publicBatchWrapper86_copies1718 a h).1
  have c54977 := (publicBatchWrapper86_copies1718 a h).2.1
  have e_894_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row894 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_894_4
  simp only [← c54975, ← c54976, ← c54977] at e_894_4
  have hr := e_894_4
  linear_combination hr

theorem publicBatchWrapper86_f17528 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 894 23) = a (.wire 35 59) * a (.virt 6971) := by
  have c54978 := (publicBatchWrapper86_copies1718 a h).2.2.1
  have c54979 := (publicBatchWrapper86_copies1718 a h).2.2.2.1
  have c54980 := (publicBatchWrapper86_copies1718 a h).2.2.2.2.1
  have e_894_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row894 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_894_5
  simp only [← c54978, ← c54979, ← c54980] at e_894_5
  have hr := e_894_5
  linear_combination hr

theorem publicBatchWrapper86_f17529 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 894 27) = a (.wire 35 59) * a (.virt 6972) := by
  have c54981 := (publicBatchWrapper86_copies1718 a h).2.2.2.2.2.1
  have c54982 := (publicBatchWrapper86_copies1718 a h).2.2.2.2.2.2.1
  have c54983 := (publicBatchWrapper86_copies1718 a h).2.2.2.2.2.2.2.1
  have e_894_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row894 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_894_6
  simp only [← c54981, ← c54982, ← c54983] at e_894_6
  have hr := e_894_6
  linear_combination hr

theorem publicBatchWrapper86_f17530 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 894 31) = a (.wire 35 59) * a (.virt 6973) := by
  have c54984 := (publicBatchWrapper86_copies1718 a h).2.2.2.2.2.2.2.2.1
  have c54985 := (publicBatchWrapper86_copies1718 a h).2.2.2.2.2.2.2.2.2.1
  have c54986 := (publicBatchWrapper86_copies1718 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_894_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row894 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_894_7
  simp only [← c54984, ← c54985, ← c54986] at e_894_7
  have hr := e_894_7
  linear_combination hr

theorem publicBatchWrapper86_f17531 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 894 35) = a (.wire 35 59) * a (.virt 6974) := by
  have c54987 := (publicBatchWrapper86_copies1718 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c54988 := (publicBatchWrapper86_copies1718 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54989 := (publicBatchWrapper86_copies1718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_894_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row894 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_894_8
  simp only [← c54987, ← c54988, ← c54989] at e_894_8
  have hr := e_894_8
  linear_combination hr

theorem publicBatchWrapper86_f17532 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 894 39) = a (.wire 35 59) * a (.virt 6975) := by
  have c54990 := (publicBatchWrapper86_copies1718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54991 := (publicBatchWrapper86_copies1718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54992 := (publicBatchWrapper86_copies1718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_894_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row894 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_894_9
  simp only [← c54990, ← c54991, ← c54992] at e_894_9
  have hr := e_894_9
  linear_combination hr

theorem publicBatchWrapper86_f17533 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 894 43) = a (.wire 35 59) * a (.virt 6976) := by
  have c54993 := (publicBatchWrapper86_copies1718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54994 := (publicBatchWrapper86_copies1718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54995 := (publicBatchWrapper86_copies1718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_894_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row894 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_894_10
  simp only [← c54993, ← c54994, ← c54995] at e_894_10
  have hr := e_894_10
  linear_combination hr

theorem publicBatchWrapper86_f17534 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 894 47) = a (.wire 35 59) * a (.virt 6977) := by
  have c54996 := (publicBatchWrapper86_copies1718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54997 := (publicBatchWrapper86_copies1718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c54998 := (publicBatchWrapper86_copies1718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_894_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row894 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_894_11
  simp only [← c54996, ← c54997, ← c54998] at e_894_11
  have hr := e_894_11
  linear_combination hr

theorem publicBatchWrapper86_f17535 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 894 51) = a (.wire 35 59) * a (.virt 6978) := by
  have c54999 := (publicBatchWrapper86_copies1718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55000 := (publicBatchWrapper86_copies1718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55001 := (publicBatchWrapper86_copies1718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_894_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row894 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_894_12
  simp only [← c54999, ← c55000, ← c55001] at e_894_12
  have hr := e_894_12
  linear_combination hr

theorem publicBatchWrapper86_f17536 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 894 55) = a (.wire 35 59) * a (.virt 6979) := by
  have c55002 := (publicBatchWrapper86_copies1718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55003 := (publicBatchWrapper86_copies1718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55004 := (publicBatchWrapper86_copies1718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_894_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row894 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_894_13
  simp only [← c55002, ← c55003, ← c55004] at e_894_13
  have hr := e_894_13
  linear_combination hr

theorem publicBatchWrapper86_f17537 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 894 59) = a (.wire 35 59) * a (.virt 6980) := by
  have c55005 := (publicBatchWrapper86_copies1718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55006 := (publicBatchWrapper86_copies1718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55007 := (publicBatchWrapper86_copies1718 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_894_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row894 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_894_14
  simp only [← c55005, ← c55006, ← c55007] at e_894_14
  have hr := e_894_14
  linear_combination hr

theorem publicBatchWrapper86_f17538 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 894 63) = a (.wire 35 59) * a (.virt 6981) := by
  have c55008 := (publicBatchWrapper86_copies1719 a h).1
  have c55009 := (publicBatchWrapper86_copies1719 a h).2.1
  have c55010 := (publicBatchWrapper86_copies1719 a h).2.2.1
  have e_894_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row894 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_894_15
  simp only [← c55008, ← c55009, ← c55010] at e_894_15
  have hr := e_894_15
  linear_combination hr

theorem publicBatchWrapper86_f17539 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 894 67) = a (.wire 35 59) * a (.virt 6982) := by
  have c55011 := (publicBatchWrapper86_copies1719 a h).2.2.2.1
  have c55012 := (publicBatchWrapper86_copies1719 a h).2.2.2.2.1
  have c55013 := (publicBatchWrapper86_copies1719 a h).2.2.2.2.2.1
  have e_894_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row894 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_894_16
  simp only [← c55011, ← c55012, ← c55013] at e_894_16
  have hr := e_894_16
  linear_combination hr

theorem publicBatchWrapper86_f17540 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 894 71) = a (.wire 35 59) * a (.virt 6983) := by
  have c55014 := (publicBatchWrapper86_copies1719 a h).2.2.2.2.2.2.1
  have c55015 := (publicBatchWrapper86_copies1719 a h).2.2.2.2.2.2.2.1
  have c55016 := (publicBatchWrapper86_copies1719 a h).2.2.2.2.2.2.2.2.1
  have e_894_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row894 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_894_17
  simp only [← c55014, ← c55015, ← c55016] at e_894_17
  have hr := e_894_17
  linear_combination hr

theorem publicBatchWrapper86_f17541 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 894 75) = a (.wire 35 59) * a (.virt 6984) := by
  have c55017 := (publicBatchWrapper86_copies1719 a h).2.2.2.2.2.2.2.2.2.1
  have c55018 := (publicBatchWrapper86_copies1719 a h).2.2.2.2.2.2.2.2.2.2.1
  have c55019 := (publicBatchWrapper86_copies1719 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_894_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row894 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_894_18
  simp only [← c55017, ← c55018, ← c55019] at e_894_18
  have hr := e_894_18
  linear_combination hr

theorem publicBatchWrapper86_f17542 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 894 79) = a (.wire 35 59) * a (.virt 6985) := by
  have c55020 := (publicBatchWrapper86_copies1719 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55021 := (publicBatchWrapper86_copies1719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55022 := (publicBatchWrapper86_copies1719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_894_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row894 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_894_19
  simp only [← c55020, ← c55021, ← c55022] at e_894_19
  have hr := e_894_19
  linear_combination hr

theorem publicBatchWrapper86_f17543 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 895 3) = a (.wire 35 59) * a (.virt 6986) := by
  have c55023 := (publicBatchWrapper86_copies1719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55024 := (publicBatchWrapper86_copies1719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55025 := (publicBatchWrapper86_copies1719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_895_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row895 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_895_0
  simp only [← c55023, ← c55024, ← c55025] at e_895_0
  have hr := e_895_0
  linear_combination hr

theorem publicBatchWrapper86_f17544 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 895 7) = a (.wire 35 59) * a (.virt 6987) := by
  have c55026 := (publicBatchWrapper86_copies1719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55027 := (publicBatchWrapper86_copies1719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55028 := (publicBatchWrapper86_copies1719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_895_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row895 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_895_1
  simp only [← c55026, ← c55027, ← c55028] at e_895_1
  have hr := e_895_1
  linear_combination hr

theorem publicBatchWrapper86_f17545 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 895 11) = a (.wire 35 59) * a (.virt 6988) := by
  have c55029 := (publicBatchWrapper86_copies1719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55030 := (publicBatchWrapper86_copies1719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55031 := (publicBatchWrapper86_copies1719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_895_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row895 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_895_2
  simp only [← c55029, ← c55030, ← c55031] at e_895_2
  have hr := e_895_2
  linear_combination hr

theorem publicBatchWrapper86_f17546 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 895 15) = a (.wire 35 59) * a (.virt 6989) := by
  have c55032 := (publicBatchWrapper86_copies1719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55033 := (publicBatchWrapper86_copies1719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55034 := (publicBatchWrapper86_copies1719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_895_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row895 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_895_3
  simp only [← c55032, ← c55033, ← c55034] at e_895_3
  have hr := e_895_3
  linear_combination hr

theorem publicBatchWrapper86_f17547 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 895 19) = a (.wire 35 59) * a (.virt 6990) := by
  have c55035 := (publicBatchWrapper86_copies1719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55036 := (publicBatchWrapper86_copies1719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55037 := (publicBatchWrapper86_copies1719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_895_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row895 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_895_4
  simp only [← c55035, ← c55036, ← c55037] at e_895_4
  have hr := e_895_4
  linear_combination hr

theorem publicBatchWrapper86_f17548 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 895 23) = a (.wire 35 59) * a (.virt 6991) := by
  have c55038 := (publicBatchWrapper86_copies1719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55039 := (publicBatchWrapper86_copies1719 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c55040 := (publicBatchWrapper86_copies1720 a h).1
  have e_895_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row895 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_895_5
  simp only [← c55038, ← c55039, ← c55040] at e_895_5
  have hr := e_895_5
  linear_combination hr

theorem publicBatchWrapper86_f17549 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 895 27) = a (.wire 35 59) * a (.virt 6992) := by
  have c55041 := (publicBatchWrapper86_copies1720 a h).2.1
  have c55042 := (publicBatchWrapper86_copies1720 a h).2.2.1
  have c55043 := (publicBatchWrapper86_copies1720 a h).2.2.2.1
  have e_895_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row895 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_895_6
  simp only [← c55041, ← c55042, ← c55043] at e_895_6
  have hr := e_895_6
  linear_combination hr

theorem publicBatchWrapper86_f17550 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 895 31) = a (.wire 35 59) * a (.virt 6993) := by
  have c55044 := (publicBatchWrapper86_copies1720 a h).2.2.2.2.1
  have c55045 := (publicBatchWrapper86_copies1720 a h).2.2.2.2.2.1
  have c55046 := (publicBatchWrapper86_copies1720 a h).2.2.2.2.2.2.1
  have e_895_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row895 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_895_7
  simp only [← c55044, ← c55045, ← c55046] at e_895_7
  have hr := e_895_7
  linear_combination hr

theorem publicBatchWrapper86_f17551 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 895 35) = a (.wire 35 59) * a (.virt 6994) := by
  have c55047 := (publicBatchWrapper86_copies1720 a h).2.2.2.2.2.2.2.1
  have c55048 := (publicBatchWrapper86_copies1720 a h).2.2.2.2.2.2.2.2.1
  have c55049 := (publicBatchWrapper86_copies1720 a h).2.2.2.2.2.2.2.2.2.1
  have e_895_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row895 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_895_8
  simp only [← c55047, ← c55048, ← c55049] at e_895_8
  have hr := e_895_8
  linear_combination hr

theorem publicBatchWrapper86_f17552 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 895 39) = a (.wire 35 59) * a (.virt 6995) := by
  have c55050 := (publicBatchWrapper86_copies1720 a h).2.2.2.2.2.2.2.2.2.2.1
  have c55051 := (publicBatchWrapper86_copies1720 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c55052 := (publicBatchWrapper86_copies1720 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_895_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row895 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_895_9
  simp only [← c55050, ← c55051, ← c55052] at e_895_9
  have hr := e_895_9
  linear_combination hr

theorem publicBatchWrapper86_f17553 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 895 43) = a (.wire 35 59) * a (.virt 6996) := by
  have c55053 := (publicBatchWrapper86_copies1720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55054 := (publicBatchWrapper86_copies1720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55055 := (publicBatchWrapper86_copies1720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_895_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row895 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_895_10
  simp only [← c55053, ← c55054, ← c55055] at e_895_10
  have hr := e_895_10
  linear_combination hr

theorem publicBatchWrapper86_f17554 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 895 47) = a (.wire 35 59) * a (.virt 6997) := by
  have c55056 := (publicBatchWrapper86_copies1720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55057 := (publicBatchWrapper86_copies1720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55058 := (publicBatchWrapper86_copies1720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_895_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row895 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_895_11
  simp only [← c55056, ← c55057, ← c55058] at e_895_11
  have hr := e_895_11
  linear_combination hr

theorem publicBatchWrapper86_f17555 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 895 51) = a (.wire 35 59) * a (.virt 6998) := by
  have c55059 := (publicBatchWrapper86_copies1720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55060 := (publicBatchWrapper86_copies1720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55061 := (publicBatchWrapper86_copies1720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_895_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row895 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_895_12
  simp only [← c55059, ← c55060, ← c55061] at e_895_12
  have hr := e_895_12
  linear_combination hr

theorem publicBatchWrapper86_f17556 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 895 55) = a (.wire 35 59) * a (.virt 6999) := by
  have c55062 := (publicBatchWrapper86_copies1720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55063 := (publicBatchWrapper86_copies1720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55064 := (publicBatchWrapper86_copies1720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_895_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row895 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_895_13
  simp only [← c55062, ← c55063, ← c55064] at e_895_13
  have hr := e_895_13
  linear_combination hr

theorem publicBatchWrapper86_f17557 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 895 59) = a (.wire 35 59) * a (.virt 7000) := by
  have c55065 := (publicBatchWrapper86_copies1720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55066 := (publicBatchWrapper86_copies1720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55067 := (publicBatchWrapper86_copies1720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_895_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row895 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_895_14
  simp only [← c55065, ← c55066, ← c55067] at e_895_14
  have hr := e_895_14
  linear_combination hr

theorem publicBatchWrapper86_f17558 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 895 63) = a (.wire 35 59) * a (.virt 7001) := by
  have c55068 := (publicBatchWrapper86_copies1720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55069 := (publicBatchWrapper86_copies1720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55070 := (publicBatchWrapper86_copies1720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_895_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row895 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_895_15
  simp only [← c55068, ← c55069, ← c55070] at e_895_15
  have hr := e_895_15
  linear_combination hr

theorem publicBatchWrapper86_f17559 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 895 67) = a (.wire 37 15) * a (.virt 7170) := by
  have c55071 := (publicBatchWrapper86_copies1720 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c55072 := (publicBatchWrapper86_copies1721 a h).1
  have c55073 := (publicBatchWrapper86_copies1721 a h).2.1
  have e_895_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row895 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_895_16
  simp only [← c55071, ← c55072, ← c55073] at e_895_16
  have hr := e_895_16
  linear_combination hr

theorem publicBatchWrapper86_f17560 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 895 71) = a (.wire 37 15) * a (.virt 7171) := by
  have c55074 := (publicBatchWrapper86_copies1721 a h).2.2.1
  have c55075 := (publicBatchWrapper86_copies1721 a h).2.2.2.1
  have c55076 := (publicBatchWrapper86_copies1721 a h).2.2.2.2.1
  have e_895_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row895 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_895_17
  simp only [← c55074, ← c55075, ← c55076] at e_895_17
  have hr := e_895_17
  linear_combination hr

theorem publicBatchWrapper86_f17561 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 895 75) = a (.wire 37 15) * a (.virt 7172) := by
  have c55077 := (publicBatchWrapper86_copies1721 a h).2.2.2.2.2.1
  have c55078 := (publicBatchWrapper86_copies1721 a h).2.2.2.2.2.2.1
  have c55079 := (publicBatchWrapper86_copies1721 a h).2.2.2.2.2.2.2.1
  have e_895_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row895 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_895_18
  simp only [← c55077, ← c55078, ← c55079] at e_895_18
  have hr := e_895_18
  linear_combination hr

theorem publicBatchWrapper86_f17562 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 895 79) = a (.wire 37 15) * a (.virt 7173) := by
  have c55080 := (publicBatchWrapper86_copies1721 a h).2.2.2.2.2.2.2.2.1
  have c55081 := (publicBatchWrapper86_copies1721 a h).2.2.2.2.2.2.2.2.2.1
  have c55082 := (publicBatchWrapper86_copies1721 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_895_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row895 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_895_19
  simp only [← c55080, ← c55081, ← c55082] at e_895_19
  have hr := e_895_19
  linear_combination hr

theorem publicBatchWrapper86_f17563 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 896 3) = a (.wire 37 15) * a (.virt 7174) := by
  have c55083 := (publicBatchWrapper86_copies1721 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c55084 := (publicBatchWrapper86_copies1721 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55085 := (publicBatchWrapper86_copies1721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_896_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row896 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_896_0
  simp only [← c55083, ← c55084, ← c55085] at e_896_0
  have hr := e_896_0
  linear_combination hr

theorem publicBatchWrapper86_f17564 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 896 7) = a (.wire 37 15) * a (.virt 7175) := by
  have c55086 := (publicBatchWrapper86_copies1721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55087 := (publicBatchWrapper86_copies1721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55088 := (publicBatchWrapper86_copies1721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_896_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row896 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_896_1
  simp only [← c55086, ← c55087, ← c55088] at e_896_1
  have hr := e_896_1
  linear_combination hr

theorem publicBatchWrapper86_f17565 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 896 11) = a (.wire 37 15) * a (.virt 7176) := by
  have c55089 := (publicBatchWrapper86_copies1721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55090 := (publicBatchWrapper86_copies1721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55091 := (publicBatchWrapper86_copies1721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_896_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row896 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_896_2
  simp only [← c55089, ← c55090, ← c55091] at e_896_2
  have hr := e_896_2
  linear_combination hr

theorem publicBatchWrapper86_f17566 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 896 15) = a (.wire 37 15) * a (.virt 7177) := by
  have c55092 := (publicBatchWrapper86_copies1721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55093 := (publicBatchWrapper86_copies1721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55094 := (publicBatchWrapper86_copies1721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_896_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row896 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_896_3
  simp only [← c55092, ← c55093, ← c55094] at e_896_3
  have hr := e_896_3
  linear_combination hr

theorem publicBatchWrapper86_f17567 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 896 19) = a (.wire 37 15) * a (.virt 7178) := by
  have c55095 := (publicBatchWrapper86_copies1721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55096 := (publicBatchWrapper86_copies1721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55097 := (publicBatchWrapper86_copies1721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_896_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row896 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_896_4
  simp only [← c55095, ← c55096, ← c55097] at e_896_4
  have hr := e_896_4
  linear_combination hr

theorem publicBatchWrapper86_f17568 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 896 23) = a (.wire 37 15) * a (.virt 7179) := by
  have c55098 := (publicBatchWrapper86_copies1721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55099 := (publicBatchWrapper86_copies1721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55100 := (publicBatchWrapper86_copies1721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_896_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row896 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_896_5
  simp only [← c55098, ← c55099, ← c55100] at e_896_5
  have hr := e_896_5
  linear_combination hr

theorem publicBatchWrapper86_f17569 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 896 27) = a (.wire 37 15) * a (.virt 7180) := by
  have c55101 := (publicBatchWrapper86_copies1721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55102 := (publicBatchWrapper86_copies1721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55103 := (publicBatchWrapper86_copies1721 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_896_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row896 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_896_6
  simp only [← c55101, ← c55102, ← c55103] at e_896_6
  have hr := e_896_6
  linear_combination hr

theorem publicBatchWrapper86_f17570 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 896 31) = a (.wire 37 15) * a (.virt 7181) := by
  have c55104 := (publicBatchWrapper86_copies1722 a h).1
  have c55105 := (publicBatchWrapper86_copies1722 a h).2.1
  have c55106 := (publicBatchWrapper86_copies1722 a h).2.2.1
  have e_896_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row896 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_896_7
  simp only [← c55104, ← c55105, ← c55106] at e_896_7
  have hr := e_896_7
  linear_combination hr

theorem publicBatchWrapper86_f17571 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 896 35) = a (.wire 37 15) * a (.virt 7182) := by
  have c55107 := (publicBatchWrapper86_copies1722 a h).2.2.2.1
  have c55108 := (publicBatchWrapper86_copies1722 a h).2.2.2.2.1
  have c55109 := (publicBatchWrapper86_copies1722 a h).2.2.2.2.2.1
  have e_896_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row896 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_896_8
  simp only [← c55107, ← c55108, ← c55109] at e_896_8
  have hr := e_896_8
  linear_combination hr

theorem publicBatchWrapper86_f17572 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 896 39) = a (.wire 37 15) * a (.virt 7183) := by
  have c55110 := (publicBatchWrapper86_copies1722 a h).2.2.2.2.2.2.1
  have c55111 := (publicBatchWrapper86_copies1722 a h).2.2.2.2.2.2.2.1
  have c55112 := (publicBatchWrapper86_copies1722 a h).2.2.2.2.2.2.2.2.1
  have e_896_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row896 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_896_9
  simp only [← c55110, ← c55111, ← c55112] at e_896_9
  have hr := e_896_9
  linear_combination hr

theorem publicBatchWrapper86_f17573 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 896 43) = a (.wire 37 15) * a (.virt 7184) := by
  have c55113 := (publicBatchWrapper86_copies1722 a h).2.2.2.2.2.2.2.2.2.1
  have c55114 := (publicBatchWrapper86_copies1722 a h).2.2.2.2.2.2.2.2.2.2.1
  have c55115 := (publicBatchWrapper86_copies1722 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_896_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row896 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_896_10
  simp only [← c55113, ← c55114, ← c55115] at e_896_10
  have hr := e_896_10
  linear_combination hr

theorem publicBatchWrapper86_f17574 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 896 47) = a (.wire 37 15) * a (.virt 7185) := by
  have c55116 := (publicBatchWrapper86_copies1722 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55117 := (publicBatchWrapper86_copies1722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55118 := (publicBatchWrapper86_copies1722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_896_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row896 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_896_11
  simp only [← c55116, ← c55117, ← c55118] at e_896_11
  have hr := e_896_11
  linear_combination hr

theorem publicBatchWrapper86_f17575 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 896 51) = a (.wire 37 15) * a (.virt 7186) := by
  have c55119 := (publicBatchWrapper86_copies1722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55120 := (publicBatchWrapper86_copies1722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55121 := (publicBatchWrapper86_copies1722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_896_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row896 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_896_12
  simp only [← c55119, ← c55120, ← c55121] at e_896_12
  have hr := e_896_12
  linear_combination hr

theorem publicBatchWrapper86_f17576 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 896 55) = a (.wire 37 15) * a (.virt 7187) := by
  have c55122 := (publicBatchWrapper86_copies1722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55123 := (publicBatchWrapper86_copies1722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55124 := (publicBatchWrapper86_copies1722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_896_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row896 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_896_13
  simp only [← c55122, ← c55123, ← c55124] at e_896_13
  have hr := e_896_13
  linear_combination hr

theorem publicBatchWrapper86_f17577 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 896 59) = a (.wire 37 15) * a (.virt 7188) := by
  have c55125 := (publicBatchWrapper86_copies1722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55126 := (publicBatchWrapper86_copies1722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55127 := (publicBatchWrapper86_copies1722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_896_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row896 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_896_14
  simp only [← c55125, ← c55126, ← c55127] at e_896_14
  have hr := e_896_14
  linear_combination hr

theorem publicBatchWrapper86_f17578 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 896 63) = a (.wire 37 15) * a (.virt 7189) := by
  have c55128 := (publicBatchWrapper86_copies1722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55129 := (publicBatchWrapper86_copies1722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55130 := (publicBatchWrapper86_copies1722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_896_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row896 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_896_15
  simp only [← c55128, ← c55129, ← c55130] at e_896_15
  have hr := e_896_15
  linear_combination hr

theorem publicBatchWrapper86_f17579 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 896 67) = a (.wire 37 15) * a (.virt 7190) := by
  have c55131 := (publicBatchWrapper86_copies1722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55132 := (publicBatchWrapper86_copies1722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55133 := (publicBatchWrapper86_copies1722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_896_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row896 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_896_16
  simp only [← c55131, ← c55132, ← c55133] at e_896_16
  have hr := e_896_16
  linear_combination hr

theorem publicBatchWrapper86_f17580 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 896 71) = a (.wire 37 15) * a (.virt 7191) := by
  have c55134 := (publicBatchWrapper86_copies1722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55135 := (publicBatchWrapper86_copies1722 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c55136 := (publicBatchWrapper86_copies1723 a h).1
  have e_896_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row896 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_896_17
  simp only [← c55134, ← c55135, ← c55136] at e_896_17
  have hr := e_896_17
  linear_combination hr

theorem publicBatchWrapper86_f17581 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 896 75) = a (.wire 37 15) * a (.virt 7192) := by
  have c55137 := (publicBatchWrapper86_copies1723 a h).2.1
  have c55138 := (publicBatchWrapper86_copies1723 a h).2.2.1
  have c55139 := (publicBatchWrapper86_copies1723 a h).2.2.2.1
  have e_896_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row896 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_896_18
  simp only [← c55137, ← c55138, ← c55139] at e_896_18
  have hr := e_896_18
  linear_combination hr

theorem publicBatchWrapper86_f17582 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 896 79) = a (.wire 37 15) * a (.virt 7193) := by
  have c55140 := (publicBatchWrapper86_copies1723 a h).2.2.2.2.1
  have c55141 := (publicBatchWrapper86_copies1723 a h).2.2.2.2.2.1
  have c55142 := (publicBatchWrapper86_copies1723 a h).2.2.2.2.2.2.1
  have e_896_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row896 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_896_19
  simp only [← c55140, ← c55141, ← c55142] at e_896_19
  have hr := e_896_19
  linear_combination hr

theorem publicBatchWrapper86_f17583 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 897 3) = a (.wire 37 15) * a (.virt 7194) := by
  have c55143 := (publicBatchWrapper86_copies1723 a h).2.2.2.2.2.2.2.1
  have c55144 := (publicBatchWrapper86_copies1723 a h).2.2.2.2.2.2.2.2.1
  have c55145 := (publicBatchWrapper86_copies1723 a h).2.2.2.2.2.2.2.2.2.1
  have e_897_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row897 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_897_0
  simp only [← c55143, ← c55144, ← c55145] at e_897_0
  have hr := e_897_0
  linear_combination hr

theorem publicBatchWrapper86_f17584 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 897 7) = a (.wire 37 15) * a (.virt 7195) := by
  have c55146 := (publicBatchWrapper86_copies1723 a h).2.2.2.2.2.2.2.2.2.2.1
  have c55147 := (publicBatchWrapper86_copies1723 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c55148 := (publicBatchWrapper86_copies1723 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_897_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row897 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_897_1
  simp only [← c55146, ← c55147, ← c55148] at e_897_1
  have hr := e_897_1
  linear_combination hr

theorem publicBatchWrapper86_f17585 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 897 11) = a (.wire 37 15) * a (.virt 7196) := by
  have c55149 := (publicBatchWrapper86_copies1723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55150 := (publicBatchWrapper86_copies1723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55151 := (publicBatchWrapper86_copies1723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_897_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row897 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_897_2
  simp only [← c55149, ← c55150, ← c55151] at e_897_2
  have hr := e_897_2
  linear_combination hr

theorem publicBatchWrapper86_f17586 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 897 15) = a (.wire 37 15) * a (.virt 7197) := by
  have c55152 := (publicBatchWrapper86_copies1723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55153 := (publicBatchWrapper86_copies1723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55154 := (publicBatchWrapper86_copies1723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_897_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row897 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_897_3
  simp only [← c55152, ← c55153, ← c55154] at e_897_3
  have hr := e_897_3
  linear_combination hr

theorem publicBatchWrapper86_f17587 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 897 19) = a (.wire 37 15) * a (.virt 7198) := by
  have c55155 := (publicBatchWrapper86_copies1723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55156 := (publicBatchWrapper86_copies1723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55157 := (publicBatchWrapper86_copies1723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_897_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row897 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_897_4
  simp only [← c55155, ← c55156, ← c55157] at e_897_4
  have hr := e_897_4
  linear_combination hr

theorem publicBatchWrapper86_f17588 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 897 23) = a (.wire 37 15) * a (.virt 7199) := by
  have c55158 := (publicBatchWrapper86_copies1723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55159 := (publicBatchWrapper86_copies1723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55160 := (publicBatchWrapper86_copies1723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_897_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row897 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_897_5
  simp only [← c55158, ← c55159, ← c55160] at e_897_5
  have hr := e_897_5
  linear_combination hr

theorem publicBatchWrapper86_f17589 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 897 27) = a (.wire 37 15) * a (.virt 7200) := by
  have c55161 := (publicBatchWrapper86_copies1723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55162 := (publicBatchWrapper86_copies1723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55163 := (publicBatchWrapper86_copies1723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_897_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row897 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_897_6
  simp only [← c55161, ← c55162, ← c55163] at e_897_6
  have hr := e_897_6
  linear_combination hr

theorem publicBatchWrapper86_f17590 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 897 31) = a (.wire 37 15) * a (.virt 7201) := by
  have c55164 := (publicBatchWrapper86_copies1723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55165 := (publicBatchWrapper86_copies1723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55166 := (publicBatchWrapper86_copies1723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_897_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row897 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_897_7
  simp only [← c55164, ← c55165, ← c55166] at e_897_7
  have hr := e_897_7
  linear_combination hr

theorem publicBatchWrapper86_f17591 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 897 35) = a (.wire 37 51) * a (.virt 7370) := by
  have c55167 := (publicBatchWrapper86_copies1723 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c55168 := (publicBatchWrapper86_copies1724 a h).1
  have c55169 := (publicBatchWrapper86_copies1724 a h).2.1
  have e_897_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row897 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_897_8
  simp only [← c55167, ← c55168, ← c55169] at e_897_8
  have hr := e_897_8
  linear_combination hr

theorem publicBatchWrapper86_f17592 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 897 39) = a (.wire 37 51) * a (.virt 7371) := by
  have c55170 := (publicBatchWrapper86_copies1724 a h).2.2.1
  have c55171 := (publicBatchWrapper86_copies1724 a h).2.2.2.1
  have c55172 := (publicBatchWrapper86_copies1724 a h).2.2.2.2.1
  have e_897_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row897 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_897_9
  simp only [← c55170, ← c55171, ← c55172] at e_897_9
  have hr := e_897_9
  linear_combination hr

theorem publicBatchWrapper86_f17593 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 897 43) = a (.wire 37 51) * a (.virt 7372) := by
  have c55173 := (publicBatchWrapper86_copies1724 a h).2.2.2.2.2.1
  have c55174 := (publicBatchWrapper86_copies1724 a h).2.2.2.2.2.2.1
  have c55175 := (publicBatchWrapper86_copies1724 a h).2.2.2.2.2.2.2.1
  have e_897_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row897 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_897_10
  simp only [← c55173, ← c55174, ← c55175] at e_897_10
  have hr := e_897_10
  linear_combination hr

theorem publicBatchWrapper86_f17594 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 897 47) = a (.wire 37 51) * a (.virt 7373) := by
  have c55176 := (publicBatchWrapper86_copies1724 a h).2.2.2.2.2.2.2.2.1
  have c55177 := (publicBatchWrapper86_copies1724 a h).2.2.2.2.2.2.2.2.2.1
  have c55178 := (publicBatchWrapper86_copies1724 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_897_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row897 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_897_11
  simp only [← c55176, ← c55177, ← c55178] at e_897_11
  have hr := e_897_11
  linear_combination hr

theorem publicBatchWrapper86_f17595 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 897 51) = a (.wire 37 51) * a (.virt 7374) := by
  have c55179 := (publicBatchWrapper86_copies1724 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c55180 := (publicBatchWrapper86_copies1724 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55181 := (publicBatchWrapper86_copies1724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_897_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row897 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_897_12
  simp only [← c55179, ← c55180, ← c55181] at e_897_12
  have hr := e_897_12
  linear_combination hr

theorem publicBatchWrapper86_f17596 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 897 55) = a (.wire 37 51) * a (.virt 7375) := by
  have c55182 := (publicBatchWrapper86_copies1724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55183 := (publicBatchWrapper86_copies1724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55184 := (publicBatchWrapper86_copies1724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_897_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row897 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_897_13
  simp only [← c55182, ← c55183, ← c55184] at e_897_13
  have hr := e_897_13
  linear_combination hr

theorem publicBatchWrapper86_f17597 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 897 59) = a (.wire 37 51) * a (.virt 7376) := by
  have c55185 := (publicBatchWrapper86_copies1724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55186 := (publicBatchWrapper86_copies1724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55187 := (publicBatchWrapper86_copies1724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_897_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row897 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_897_14
  simp only [← c55185, ← c55186, ← c55187] at e_897_14
  have hr := e_897_14
  linear_combination hr

theorem publicBatchWrapper86_f17598 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 897 63) = a (.wire 37 51) * a (.virt 7377) := by
  have c55188 := (publicBatchWrapper86_copies1724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55189 := (publicBatchWrapper86_copies1724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55190 := (publicBatchWrapper86_copies1724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_897_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row897 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_897_15
  simp only [← c55188, ← c55189, ← c55190] at e_897_15
  have hr := e_897_15
  linear_combination hr

theorem publicBatchWrapper86_f17599 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 897 67) = a (.wire 37 51) * a (.virt 7378) := by
  have c55191 := (publicBatchWrapper86_copies1724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55192 := (publicBatchWrapper86_copies1724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55193 := (publicBatchWrapper86_copies1724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_897_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row897 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_897_16
  simp only [← c55191, ← c55192, ← c55193] at e_897_16
  have hr := e_897_16
  linear_combination hr

theorem publicBatchWrapper86_f17600 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 897 71) = a (.wire 37 51) * a (.virt 7379) := by
  have c55194 := (publicBatchWrapper86_copies1724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55195 := (publicBatchWrapper86_copies1724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55196 := (publicBatchWrapper86_copies1724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_897_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row897 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_897_17
  simp only [← c55194, ← c55195, ← c55196] at e_897_17
  have hr := e_897_17
  linear_combination hr

theorem publicBatchWrapper86_f17601 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 897 75) = a (.wire 37 51) * a (.virt 7380) := by
  have c55197 := (publicBatchWrapper86_copies1724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55198 := (publicBatchWrapper86_copies1724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55199 := (publicBatchWrapper86_copies1724 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_897_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row897 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_897_18
  simp only [← c55197, ← c55198, ← c55199] at e_897_18
  have hr := e_897_18
  linear_combination hr

theorem publicBatchWrapper86_f17602 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 897 79) = a (.wire 37 51) * a (.virt 7381) := by
  have c55200 := (publicBatchWrapper86_copies1725 a h).1
  have c55201 := (publicBatchWrapper86_copies1725 a h).2.1
  have c55202 := (publicBatchWrapper86_copies1725 a h).2.2.1
  have e_897_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row897 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_897_19
  simp only [← c55200, ← c55201, ← c55202] at e_897_19
  have hr := e_897_19
  linear_combination hr

theorem publicBatchWrapper86_f17603 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 898 3) = a (.wire 37 51) * a (.virt 7382) := by
  have c55203 := (publicBatchWrapper86_copies1725 a h).2.2.2.1
  have c55204 := (publicBatchWrapper86_copies1725 a h).2.2.2.2.1
  have c55205 := (publicBatchWrapper86_copies1725 a h).2.2.2.2.2.1
  have e_898_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row898 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_898_0
  simp only [← c55203, ← c55204, ← c55205] at e_898_0
  have hr := e_898_0
  linear_combination hr

theorem publicBatchWrapper86_f17604 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 898 7) = a (.wire 37 51) * a (.virt 7383) := by
  have c55206 := (publicBatchWrapper86_copies1725 a h).2.2.2.2.2.2.1
  have c55207 := (publicBatchWrapper86_copies1725 a h).2.2.2.2.2.2.2.1
  have c55208 := (publicBatchWrapper86_copies1725 a h).2.2.2.2.2.2.2.2.1
  have e_898_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row898 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_898_1
  simp only [← c55206, ← c55207, ← c55208] at e_898_1
  have hr := e_898_1
  linear_combination hr

theorem publicBatchWrapper86_f17605 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 898 11) = a (.wire 37 51) * a (.virt 7384) := by
  have c55209 := (publicBatchWrapper86_copies1725 a h).2.2.2.2.2.2.2.2.2.1
  have c55210 := (publicBatchWrapper86_copies1725 a h).2.2.2.2.2.2.2.2.2.2.1
  have c55211 := (publicBatchWrapper86_copies1725 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_898_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row898 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_898_2
  simp only [← c55209, ← c55210, ← c55211] at e_898_2
  have hr := e_898_2
  linear_combination hr

theorem publicBatchWrapper86_f17606 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 898 15) = a (.wire 37 51) * a (.virt 7385) := by
  have c55212 := (publicBatchWrapper86_copies1725 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55213 := (publicBatchWrapper86_copies1725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55214 := (publicBatchWrapper86_copies1725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_898_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row898 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_898_3
  simp only [← c55212, ← c55213, ← c55214] at e_898_3
  have hr := e_898_3
  linear_combination hr

theorem publicBatchWrapper86_f17607 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 898 19) = a (.wire 37 51) * a (.virt 7386) := by
  have c55215 := (publicBatchWrapper86_copies1725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55216 := (publicBatchWrapper86_copies1725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55217 := (publicBatchWrapper86_copies1725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_898_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row898 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_898_4
  simp only [← c55215, ← c55216, ← c55217] at e_898_4
  have hr := e_898_4
  linear_combination hr

theorem publicBatchWrapper86_f17608 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 898 23) = a (.wire 37 51) * a (.virt 7387) := by
  have c55218 := (publicBatchWrapper86_copies1725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55219 := (publicBatchWrapper86_copies1725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55220 := (publicBatchWrapper86_copies1725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_898_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row898 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_898_5
  simp only [← c55218, ← c55219, ← c55220] at e_898_5
  have hr := e_898_5
  linear_combination hr

theorem publicBatchWrapper86_f17609 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 898 27) = a (.wire 37 51) * a (.virt 7388) := by
  have c55221 := (publicBatchWrapper86_copies1725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55222 := (publicBatchWrapper86_copies1725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55223 := (publicBatchWrapper86_copies1725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_898_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row898 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_898_6
  simp only [← c55221, ← c55222, ← c55223] at e_898_6
  have hr := e_898_6
  linear_combination hr

theorem publicBatchWrapper86_f17610 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 898 31) = a (.wire 37 51) * a (.virt 7389) := by
  have c55224 := (publicBatchWrapper86_copies1725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55225 := (publicBatchWrapper86_copies1725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55226 := (publicBatchWrapper86_copies1725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_898_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row898 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_898_7
  simp only [← c55224, ← c55225, ← c55226] at e_898_7
  have hr := e_898_7
  linear_combination hr

theorem publicBatchWrapper86_f17611 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 898 35) = a (.wire 37 51) * a (.virt 7390) := by
  have c55227 := (publicBatchWrapper86_copies1725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55228 := (publicBatchWrapper86_copies1725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55229 := (publicBatchWrapper86_copies1725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_898_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row898 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_898_8
  simp only [← c55227, ← c55228, ← c55229] at e_898_8
  have hr := e_898_8
  linear_combination hr

theorem publicBatchWrapper86_f17612 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 898 39) = a (.wire 37 51) * a (.virt 7391) := by
  have c55230 := (publicBatchWrapper86_copies1725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55231 := (publicBatchWrapper86_copies1725 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c55232 := (publicBatchWrapper86_copies1726 a h).1
  have e_898_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row898 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_898_9
  simp only [← c55230, ← c55231, ← c55232] at e_898_9
  have hr := e_898_9
  linear_combination hr

theorem publicBatchWrapper86_f17613 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 898 43) = a (.wire 37 51) * a (.virt 7392) := by
  have c55233 := (publicBatchWrapper86_copies1726 a h).2.1
  have c55234 := (publicBatchWrapper86_copies1726 a h).2.2.1
  have c55235 := (publicBatchWrapper86_copies1726 a h).2.2.2.1
  have e_898_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row898 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_898_10
  simp only [← c55233, ← c55234, ← c55235] at e_898_10
  have hr := e_898_10
  linear_combination hr

theorem publicBatchWrapper86_f17614 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 898 47) = a (.wire 37 51) * a (.virt 7393) := by
  have c55236 := (publicBatchWrapper86_copies1726 a h).2.2.2.2.1
  have c55237 := (publicBatchWrapper86_copies1726 a h).2.2.2.2.2.1
  have c55238 := (publicBatchWrapper86_copies1726 a h).2.2.2.2.2.2.1
  have e_898_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row898 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_898_11
  simp only [← c55236, ← c55237, ← c55238] at e_898_11
  have hr := e_898_11
  linear_combination hr

theorem publicBatchWrapper86_f17615 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 898 51) = a (.wire 37 51) * a (.virt 7394) := by
  have c55239 := (publicBatchWrapper86_copies1726 a h).2.2.2.2.2.2.2.1
  have c55240 := (publicBatchWrapper86_copies1726 a h).2.2.2.2.2.2.2.2.1
  have c55241 := (publicBatchWrapper86_copies1726 a h).2.2.2.2.2.2.2.2.2.1
  have e_898_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row898 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_898_12
  simp only [← c55239, ← c55240, ← c55241] at e_898_12
  have hr := e_898_12
  linear_combination hr

theorem publicBatchWrapper86_f17616 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 898 55) = a (.wire 37 51) * a (.virt 7395) := by
  have c55242 := (publicBatchWrapper86_copies1726 a h).2.2.2.2.2.2.2.2.2.2.1
  have c55243 := (publicBatchWrapper86_copies1726 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c55244 := (publicBatchWrapper86_copies1726 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_898_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row898 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_898_13
  simp only [← c55242, ← c55243, ← c55244] at e_898_13
  have hr := e_898_13
  linear_combination hr

theorem publicBatchWrapper86_f17617 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 898 59) = a (.wire 37 51) * a (.virt 7396) := by
  have c55245 := (publicBatchWrapper86_copies1726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55246 := (publicBatchWrapper86_copies1726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55247 := (publicBatchWrapper86_copies1726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_898_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row898 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_898_14
  simp only [← c55245, ← c55246, ← c55247] at e_898_14
  have hr := e_898_14
  linear_combination hr

theorem publicBatchWrapper86_f17618 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 898 63) = a (.wire 37 51) * a (.virt 7397) := by
  have c55248 := (publicBatchWrapper86_copies1726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55249 := (publicBatchWrapper86_copies1726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55250 := (publicBatchWrapper86_copies1726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_898_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row898 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_898_15
  simp only [← c55248, ← c55249, ← c55250] at e_898_15
  have hr := e_898_15
  linear_combination hr

theorem publicBatchWrapper86_f17619 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 898 67) = a (.wire 37 51) * a (.virt 7398) := by
  have c55251 := (publicBatchWrapper86_copies1726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55252 := (publicBatchWrapper86_copies1726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55253 := (publicBatchWrapper86_copies1726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_898_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row898 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_898_16
  simp only [← c55251, ← c55252, ← c55253] at e_898_16
  have hr := e_898_16
  linear_combination hr

theorem publicBatchWrapper86_f17620 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 898 71) = a (.wire 37 51) * a (.virt 7399) := by
  have c55254 := (publicBatchWrapper86_copies1726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55255 := (publicBatchWrapper86_copies1726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55256 := (publicBatchWrapper86_copies1726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_898_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row898 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_898_17
  simp only [← c55254, ← c55255, ← c55256] at e_898_17
  have hr := e_898_17
  linear_combination hr

theorem publicBatchWrapper86_f17621 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 898 75) = a (.wire 37 51) * a (.virt 7400) := by
  have c55257 := (publicBatchWrapper86_copies1726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55258 := (publicBatchWrapper86_copies1726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55259 := (publicBatchWrapper86_copies1726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_898_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row898 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_898_18
  simp only [← c55257, ← c55258, ← c55259] at e_898_18
  have hr := e_898_18
  linear_combination hr

theorem publicBatchWrapper86_f17622 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 898 79) = a (.wire 37 51) * a (.virt 7401) := by
  have c55260 := (publicBatchWrapper86_copies1726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55261 := (publicBatchWrapper86_copies1726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55262 := (publicBatchWrapper86_copies1726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_898_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row898 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_898_19
  simp only [← c55260, ← c55261, ← c55262] at e_898_19
  have hr := e_898_19
  linear_combination hr

theorem publicBatchWrapper86_f17623 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 899 3) = a (.wire 39 7) * a (.virt 7570) := by
  have c55263 := (publicBatchWrapper86_copies1726 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c55264 := (publicBatchWrapper86_copies1727 a h).1
  have c55265 := (publicBatchWrapper86_copies1727 a h).2.1
  have e_899_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row899 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_899_0
  simp only [← c55263, ← c55264, ← c55265] at e_899_0
  have hr := e_899_0
  linear_combination hr

theorem publicBatchWrapper86_f17624 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 899 7) = a (.wire 39 7) * a (.virt 7571) := by
  have c55266 := (publicBatchWrapper86_copies1727 a h).2.2.1
  have c55267 := (publicBatchWrapper86_copies1727 a h).2.2.2.1
  have c55268 := (publicBatchWrapper86_copies1727 a h).2.2.2.2.1
  have e_899_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row899 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_899_1
  simp only [← c55266, ← c55267, ← c55268] at e_899_1
  have hr := e_899_1
  linear_combination hr

theorem publicBatchWrapper86_f17625 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 899 11) = a (.wire 39 7) * a (.virt 7572) := by
  have c55269 := (publicBatchWrapper86_copies1727 a h).2.2.2.2.2.1
  have c55270 := (publicBatchWrapper86_copies1727 a h).2.2.2.2.2.2.1
  have c55271 := (publicBatchWrapper86_copies1727 a h).2.2.2.2.2.2.2.1
  have e_899_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row899 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_899_2
  simp only [← c55269, ← c55270, ← c55271] at e_899_2
  have hr := e_899_2
  linear_combination hr

theorem publicBatchWrapper86_f17626 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 899 15) = a (.wire 39 7) * a (.virt 7573) := by
  have c55272 := (publicBatchWrapper86_copies1727 a h).2.2.2.2.2.2.2.2.1
  have c55273 := (publicBatchWrapper86_copies1727 a h).2.2.2.2.2.2.2.2.2.1
  have c55274 := (publicBatchWrapper86_copies1727 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_899_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row899 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_899_3
  simp only [← c55272, ← c55273, ← c55274] at e_899_3
  have hr := e_899_3
  linear_combination hr

theorem publicBatchWrapper86_f17627 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 899 19) = a (.wire 39 7) * a (.virt 7574) := by
  have c55275 := (publicBatchWrapper86_copies1727 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c55276 := (publicBatchWrapper86_copies1727 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55277 := (publicBatchWrapper86_copies1727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_899_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row899 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_899_4
  simp only [← c55275, ← c55276, ← c55277] at e_899_4
  have hr := e_899_4
  linear_combination hr

theorem publicBatchWrapper86_f17628 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 899 23) = a (.wire 39 7) * a (.virt 7575) := by
  have c55278 := (publicBatchWrapper86_copies1727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55279 := (publicBatchWrapper86_copies1727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55280 := (publicBatchWrapper86_copies1727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_899_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row899 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_899_5
  simp only [← c55278, ← c55279, ← c55280] at e_899_5
  have hr := e_899_5
  linear_combination hr

theorem publicBatchWrapper86_f17629 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 899 27) = a (.wire 39 7) * a (.virt 7576) := by
  have c55281 := (publicBatchWrapper86_copies1727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55282 := (publicBatchWrapper86_copies1727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55283 := (publicBatchWrapper86_copies1727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_899_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row899 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_899_6
  simp only [← c55281, ← c55282, ← c55283] at e_899_6
  have hr := e_899_6
  linear_combination hr

theorem publicBatchWrapper86_f17630 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 899 31) = a (.wire 39 7) * a (.virt 7577) := by
  have c55284 := (publicBatchWrapper86_copies1727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55285 := (publicBatchWrapper86_copies1727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55286 := (publicBatchWrapper86_copies1727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_899_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row899 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_899_7
  simp only [← c55284, ← c55285, ← c55286] at e_899_7
  have hr := e_899_7
  linear_combination hr

theorem publicBatchWrapper86_f17631 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 899 35) = a (.wire 39 7) * a (.virt 7578) := by
  have c55287 := (publicBatchWrapper86_copies1727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55288 := (publicBatchWrapper86_copies1727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55289 := (publicBatchWrapper86_copies1727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_899_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row899 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_899_8
  simp only [← c55287, ← c55288, ← c55289] at e_899_8
  have hr := e_899_8
  linear_combination hr

theorem publicBatchWrapper86_f17632 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 899 39) = a (.wire 39 7) * a (.virt 7579) := by
  have c55290 := (publicBatchWrapper86_copies1727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55291 := (publicBatchWrapper86_copies1727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55292 := (publicBatchWrapper86_copies1727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_899_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row899 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_899_9
  simp only [← c55290, ← c55291, ← c55292] at e_899_9
  have hr := e_899_9
  linear_combination hr

theorem publicBatchWrapper86_f17633 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 899 43) = a (.wire 39 7) * a (.virt 7580) := by
  have c55293 := (publicBatchWrapper86_copies1727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55294 := (publicBatchWrapper86_copies1727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55295 := (publicBatchWrapper86_copies1727 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_899_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row899 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_899_10
  simp only [← c55293, ← c55294, ← c55295] at e_899_10
  have hr := e_899_10
  linear_combination hr

theorem publicBatchWrapper86_f17634 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 899 47) = a (.wire 39 7) * a (.virt 7581) := by
  have c55296 := (publicBatchWrapper86_copies1728 a h).1
  have c55297 := (publicBatchWrapper86_copies1728 a h).2.1
  have c55298 := (publicBatchWrapper86_copies1728 a h).2.2.1
  have e_899_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row899 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_899_11
  simp only [← c55296, ← c55297, ← c55298] at e_899_11
  have hr := e_899_11
  linear_combination hr

theorem publicBatchWrapper86_f17635 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 899 51) = a (.wire 39 7) * a (.virt 7582) := by
  have c55299 := (publicBatchWrapper86_copies1728 a h).2.2.2.1
  have c55300 := (publicBatchWrapper86_copies1728 a h).2.2.2.2.1
  have c55301 := (publicBatchWrapper86_copies1728 a h).2.2.2.2.2.1
  have e_899_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row899 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_899_12
  simp only [← c55299, ← c55300, ← c55301] at e_899_12
  have hr := e_899_12
  linear_combination hr

theorem publicBatchWrapper86_f17636 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 899 55) = a (.wire 39 7) * a (.virt 7583) := by
  have c55302 := (publicBatchWrapper86_copies1728 a h).2.2.2.2.2.2.1
  have c55303 := (publicBatchWrapper86_copies1728 a h).2.2.2.2.2.2.2.1
  have c55304 := (publicBatchWrapper86_copies1728 a h).2.2.2.2.2.2.2.2.1
  have e_899_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row899 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_899_13
  simp only [← c55302, ← c55303, ← c55304] at e_899_13
  have hr := e_899_13
  linear_combination hr

theorem publicBatchWrapper86_f17637 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 899 59) = a (.wire 39 7) * a (.virt 7584) := by
  have c55305 := (publicBatchWrapper86_copies1728 a h).2.2.2.2.2.2.2.2.2.1
  have c55306 := (publicBatchWrapper86_copies1728 a h).2.2.2.2.2.2.2.2.2.2.1
  have c55307 := (publicBatchWrapper86_copies1728 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_899_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row899 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_899_14
  simp only [← c55305, ← c55306, ← c55307] at e_899_14
  have hr := e_899_14
  linear_combination hr

theorem publicBatchWrapper86_f17638 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 899 63) = a (.wire 39 7) * a (.virt 7585) := by
  have c55308 := (publicBatchWrapper86_copies1728 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55309 := (publicBatchWrapper86_copies1728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55310 := (publicBatchWrapper86_copies1728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_899_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row899 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_899_15
  simp only [← c55308, ← c55309, ← c55310] at e_899_15
  have hr := e_899_15
  linear_combination hr

theorem publicBatchWrapper86_f17639 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 899 67) = a (.wire 39 7) * a (.virt 7586) := by
  have c55311 := (publicBatchWrapper86_copies1728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55312 := (publicBatchWrapper86_copies1728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55313 := (publicBatchWrapper86_copies1728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_899_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row899 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_899_16
  simp only [← c55311, ← c55312, ← c55313] at e_899_16
  have hr := e_899_16
  linear_combination hr

theorem publicBatchWrapper86_f17640 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 899 71) = a (.wire 39 7) * a (.virt 7587) := by
  have c55314 := (publicBatchWrapper86_copies1728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55315 := (publicBatchWrapper86_copies1728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55316 := (publicBatchWrapper86_copies1728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_899_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row899 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_899_17
  simp only [← c55314, ← c55315, ← c55316] at e_899_17
  have hr := e_899_17
  linear_combination hr

theorem publicBatchWrapper86_f17641 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 899 75) = a (.wire 39 7) * a (.virt 7588) := by
  have c55317 := (publicBatchWrapper86_copies1728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55318 := (publicBatchWrapper86_copies1728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55319 := (publicBatchWrapper86_copies1728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_899_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row899 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_899_18
  simp only [← c55317, ← c55318, ← c55319] at e_899_18
  have hr := e_899_18
  linear_combination hr

theorem publicBatchWrapper86_f17642 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 899 79) = a (.wire 39 7) * a (.virt 7589) := by
  have c55320 := (publicBatchWrapper86_copies1728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55321 := (publicBatchWrapper86_copies1728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55322 := (publicBatchWrapper86_copies1728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_899_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row899 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_899_19
  simp only [← c55320, ← c55321, ← c55322] at e_899_19
  have hr := e_899_19
  linear_combination hr

theorem publicBatchWrapper86_f17643 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 900 3) = a (.wire 39 7) * a (.virt 7590) := by
  have c55323 := (publicBatchWrapper86_copies1728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55324 := (publicBatchWrapper86_copies1728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55325 := (publicBatchWrapper86_copies1728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_900_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row900 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_900_0
  simp only [← c55323, ← c55324, ← c55325] at e_900_0
  have hr := e_900_0
  linear_combination hr

theorem publicBatchWrapper86_f17644 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 900 7) = a (.wire 39 7) * a (.virt 7591) := by
  have c55326 := (publicBatchWrapper86_copies1728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55327 := (publicBatchWrapper86_copies1728 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c55328 := (publicBatchWrapper86_copies1729 a h).1
  have e_900_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row900 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_900_1
  simp only [← c55326, ← c55327, ← c55328] at e_900_1
  have hr := e_900_1
  linear_combination hr

theorem publicBatchWrapper86_f17645 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 900 11) = a (.wire 39 7) * a (.virt 7592) := by
  have c55329 := (publicBatchWrapper86_copies1729 a h).2.1
  have c55330 := (publicBatchWrapper86_copies1729 a h).2.2.1
  have c55331 := (publicBatchWrapper86_copies1729 a h).2.2.2.1
  have e_900_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row900 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_900_2
  simp only [← c55329, ← c55330, ← c55331] at e_900_2
  have hr := e_900_2
  linear_combination hr

theorem publicBatchWrapper86_f17646 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 900 15) = a (.wire 39 7) * a (.virt 7593) := by
  have c55332 := (publicBatchWrapper86_copies1729 a h).2.2.2.2.1
  have c55333 := (publicBatchWrapper86_copies1729 a h).2.2.2.2.2.1
  have c55334 := (publicBatchWrapper86_copies1729 a h).2.2.2.2.2.2.1
  have e_900_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row900 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_900_3
  simp only [← c55332, ← c55333, ← c55334] at e_900_3
  have hr := e_900_3
  linear_combination hr

theorem publicBatchWrapper86_f17647 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 900 19) = a (.wire 39 7) * a (.virt 7594) := by
  have c55335 := (publicBatchWrapper86_copies1729 a h).2.2.2.2.2.2.2.1
  have c55336 := (publicBatchWrapper86_copies1729 a h).2.2.2.2.2.2.2.2.1
  have c55337 := (publicBatchWrapper86_copies1729 a h).2.2.2.2.2.2.2.2.2.1
  have e_900_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row900 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_900_4
  simp only [← c55335, ← c55336, ← c55337] at e_900_4
  have hr := e_900_4
  linear_combination hr

theorem publicBatchWrapper86_f17648 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 900 23) = a (.wire 39 7) * a (.virt 7595) := by
  have c55338 := (publicBatchWrapper86_copies1729 a h).2.2.2.2.2.2.2.2.2.2.1
  have c55339 := (publicBatchWrapper86_copies1729 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c55340 := (publicBatchWrapper86_copies1729 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_900_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row900 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_900_5
  simp only [← c55338, ← c55339, ← c55340] at e_900_5
  have hr := e_900_5
  linear_combination hr

theorem publicBatchWrapper86_f17649 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 900 27) = a (.wire 39 7) * a (.virt 7596) := by
  have c55341 := (publicBatchWrapper86_copies1729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55342 := (publicBatchWrapper86_copies1729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55343 := (publicBatchWrapper86_copies1729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_900_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row900 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_900_6
  simp only [← c55341, ← c55342, ← c55343] at e_900_6
  have hr := e_900_6
  linear_combination hr

theorem publicBatchWrapper86_f17650 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 900 31) = a (.wire 39 7) * a (.virt 7597) := by
  have c55344 := (publicBatchWrapper86_copies1729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55345 := (publicBatchWrapper86_copies1729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55346 := (publicBatchWrapper86_copies1729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_900_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row900 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_900_7
  simp only [← c55344, ← c55345, ← c55346] at e_900_7
  have hr := e_900_7
  linear_combination hr

theorem publicBatchWrapper86_f17651 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 900 35) = a (.wire 39 7) * a (.virt 7598) := by
  have c55347 := (publicBatchWrapper86_copies1729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55348 := (publicBatchWrapper86_copies1729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55349 := (publicBatchWrapper86_copies1729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_900_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row900 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_900_8
  simp only [← c55347, ← c55348, ← c55349] at e_900_8
  have hr := e_900_8
  linear_combination hr

theorem publicBatchWrapper86_f17652 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 900 39) = a (.wire 39 7) * a (.virt 7599) := by
  have c55350 := (publicBatchWrapper86_copies1729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55351 := (publicBatchWrapper86_copies1729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55352 := (publicBatchWrapper86_copies1729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_900_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row900 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_900_9
  simp only [← c55350, ← c55351, ← c55352] at e_900_9
  have hr := e_900_9
  linear_combination hr

theorem publicBatchWrapper86_f17653 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 900 43) = a (.wire 39 7) * a (.virt 7600) := by
  have c55353 := (publicBatchWrapper86_copies1729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55354 := (publicBatchWrapper86_copies1729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55355 := (publicBatchWrapper86_copies1729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_900_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row900 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_900_10
  simp only [← c55353, ← c55354, ← c55355] at e_900_10
  have hr := e_900_10
  linear_combination hr

theorem publicBatchWrapper86_f17654 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 900 47) = a (.wire 39 7) * a (.virt 7601) := by
  have c55356 := (publicBatchWrapper86_copies1729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55357 := (publicBatchWrapper86_copies1729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55358 := (publicBatchWrapper86_copies1729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_900_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row900 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_900_11
  simp only [← c55356, ← c55357, ← c55358] at e_900_11
  have hr := e_900_11
  linear_combination hr

theorem publicBatchWrapper86_f17655 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 900 51) = a (.wire 39 43) * a (.virt 7770) := by
  have c55359 := (publicBatchWrapper86_copies1729 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c55360 := (publicBatchWrapper86_copies1730 a h).1
  have c55361 := (publicBatchWrapper86_copies1730 a h).2.1
  have e_900_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row900 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_900_12
  simp only [← c55359, ← c55360, ← c55361] at e_900_12
  have hr := e_900_12
  linear_combination hr

theorem publicBatchWrapper86_f17656 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 900 55) = a (.wire 39 43) * a (.virt 7771) := by
  have c55362 := (publicBatchWrapper86_copies1730 a h).2.2.1
  have c55363 := (publicBatchWrapper86_copies1730 a h).2.2.2.1
  have c55364 := (publicBatchWrapper86_copies1730 a h).2.2.2.2.1
  have e_900_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row900 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_900_13
  simp only [← c55362, ← c55363, ← c55364] at e_900_13
  have hr := e_900_13
  linear_combination hr

theorem publicBatchWrapper86_f17657 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 900 59) = a (.wire 39 43) * a (.virt 7772) := by
  have c55365 := (publicBatchWrapper86_copies1730 a h).2.2.2.2.2.1
  have c55366 := (publicBatchWrapper86_copies1730 a h).2.2.2.2.2.2.1
  have c55367 := (publicBatchWrapper86_copies1730 a h).2.2.2.2.2.2.2.1
  have e_900_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row900 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_900_14
  simp only [← c55365, ← c55366, ← c55367] at e_900_14
  have hr := e_900_14
  linear_combination hr

theorem publicBatchWrapper86_f17658 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 900 63) = a (.wire 39 43) * a (.virt 7773) := by
  have c55368 := (publicBatchWrapper86_copies1730 a h).2.2.2.2.2.2.2.2.1
  have c55369 := (publicBatchWrapper86_copies1730 a h).2.2.2.2.2.2.2.2.2.1
  have c55370 := (publicBatchWrapper86_copies1730 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_900_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row900 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_900_15
  simp only [← c55368, ← c55369, ← c55370] at e_900_15
  have hr := e_900_15
  linear_combination hr

theorem publicBatchWrapper86_f17659 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 900 67) = a (.wire 39 43) * a (.virt 7774) := by
  have c55371 := (publicBatchWrapper86_copies1730 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c55372 := (publicBatchWrapper86_copies1730 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55373 := (publicBatchWrapper86_copies1730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_900_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row900 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_900_16
  simp only [← c55371, ← c55372, ← c55373] at e_900_16
  have hr := e_900_16
  linear_combination hr

theorem publicBatchWrapper86_f17660 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 900 71) = a (.wire 39 43) * a (.virt 7775) := by
  have c55374 := (publicBatchWrapper86_copies1730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55375 := (publicBatchWrapper86_copies1730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55376 := (publicBatchWrapper86_copies1730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_900_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row900 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_900_17
  simp only [← c55374, ← c55375, ← c55376] at e_900_17
  have hr := e_900_17
  linear_combination hr

theorem publicBatchWrapper86_f17661 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 900 75) = a (.wire 39 43) * a (.virt 7776) := by
  have c55377 := (publicBatchWrapper86_copies1730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55378 := (publicBatchWrapper86_copies1730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55379 := (publicBatchWrapper86_copies1730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_900_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row900 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_900_18
  simp only [← c55377, ← c55378, ← c55379] at e_900_18
  have hr := e_900_18
  linear_combination hr

theorem publicBatchWrapper86_f17662 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 900 79) = a (.wire 39 43) * a (.virt 7777) := by
  have c55380 := (publicBatchWrapper86_copies1730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55381 := (publicBatchWrapper86_copies1730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55382 := (publicBatchWrapper86_copies1730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_900_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row900 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_900_19
  simp only [← c55380, ← c55381, ← c55382] at e_900_19
  have hr := e_900_19
  linear_combination hr

theorem publicBatchWrapper86_f17663 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 901 3) = a (.wire 39 43) * a (.virt 7778) := by
  have c55383 := (publicBatchWrapper86_copies1730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55384 := (publicBatchWrapper86_copies1730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55385 := (publicBatchWrapper86_copies1730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_901_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row901 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_901_0
  simp only [← c55383, ← c55384, ← c55385] at e_901_0
  have hr := e_901_0
  linear_combination hr

theorem publicBatchWrapper86_f17664 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 901 7) = a (.wire 39 43) * a (.virt 7779) := by
  have c55386 := (publicBatchWrapper86_copies1730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55387 := (publicBatchWrapper86_copies1730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55388 := (publicBatchWrapper86_copies1730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_901_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row901 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_901_1
  simp only [← c55386, ← c55387, ← c55388] at e_901_1
  have hr := e_901_1
  linear_combination hr

theorem publicBatchWrapper86_f17665 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 901 11) = a (.wire 39 43) * a (.virt 7780) := by
  have c55389 := (publicBatchWrapper86_copies1730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55390 := (publicBatchWrapper86_copies1730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55391 := (publicBatchWrapper86_copies1730 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_901_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row901 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_901_2
  simp only [← c55389, ← c55390, ← c55391] at e_901_2
  have hr := e_901_2
  linear_combination hr

theorem publicBatchWrapper86_f17666 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 901 15) = a (.wire 39 43) * a (.virt 7781) := by
  have c55392 := (publicBatchWrapper86_copies1731 a h).1
  have c55393 := (publicBatchWrapper86_copies1731 a h).2.1
  have c55394 := (publicBatchWrapper86_copies1731 a h).2.2.1
  have e_901_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row901 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_901_3
  simp only [← c55392, ← c55393, ← c55394] at e_901_3
  have hr := e_901_3
  linear_combination hr

theorem publicBatchWrapper86_f17667 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 901 19) = a (.wire 39 43) * a (.virt 7782) := by
  have c55395 := (publicBatchWrapper86_copies1731 a h).2.2.2.1
  have c55396 := (publicBatchWrapper86_copies1731 a h).2.2.2.2.1
  have c55397 := (publicBatchWrapper86_copies1731 a h).2.2.2.2.2.1
  have e_901_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row901 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_901_4
  simp only [← c55395, ← c55396, ← c55397] at e_901_4
  have hr := e_901_4
  linear_combination hr

theorem publicBatchWrapper86_f17668 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 901 23) = a (.wire 39 43) * a (.virt 7783) := by
  have c55398 := (publicBatchWrapper86_copies1731 a h).2.2.2.2.2.2.1
  have c55399 := (publicBatchWrapper86_copies1731 a h).2.2.2.2.2.2.2.1
  have c55400 := (publicBatchWrapper86_copies1731 a h).2.2.2.2.2.2.2.2.1
  have e_901_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row901 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_901_5
  simp only [← c55398, ← c55399, ← c55400] at e_901_5
  have hr := e_901_5
  linear_combination hr

theorem publicBatchWrapper86_f17669 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 901 27) = a (.wire 39 43) * a (.virt 7784) := by
  have c55401 := (publicBatchWrapper86_copies1731 a h).2.2.2.2.2.2.2.2.2.1
  have c55402 := (publicBatchWrapper86_copies1731 a h).2.2.2.2.2.2.2.2.2.2.1
  have c55403 := (publicBatchWrapper86_copies1731 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_901_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row901 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_901_6
  simp only [← c55401, ← c55402, ← c55403] at e_901_6
  have hr := e_901_6
  linear_combination hr

theorem publicBatchWrapper86_f17670 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 901 31) = a (.wire 39 43) * a (.virt 7785) := by
  have c55404 := (publicBatchWrapper86_copies1731 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55405 := (publicBatchWrapper86_copies1731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55406 := (publicBatchWrapper86_copies1731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_901_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row901 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_901_7
  simp only [← c55404, ← c55405, ← c55406] at e_901_7
  have hr := e_901_7
  linear_combination hr

theorem publicBatchWrapper86_f17671 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 901 35) = a (.wire 39 43) * a (.virt 7786) := by
  have c55407 := (publicBatchWrapper86_copies1731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55408 := (publicBatchWrapper86_copies1731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55409 := (publicBatchWrapper86_copies1731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_901_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row901 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_901_8
  simp only [← c55407, ← c55408, ← c55409] at e_901_8
  have hr := e_901_8
  linear_combination hr

theorem publicBatchWrapper86_f17672 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 901 39) = a (.wire 39 43) * a (.virt 7787) := by
  have c55410 := (publicBatchWrapper86_copies1731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55411 := (publicBatchWrapper86_copies1731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55412 := (publicBatchWrapper86_copies1731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_901_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row901 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_901_9
  simp only [← c55410, ← c55411, ← c55412] at e_901_9
  have hr := e_901_9
  linear_combination hr

theorem publicBatchWrapper86_f17673 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 901 43) = a (.wire 39 43) * a (.virt 7788) := by
  have c55413 := (publicBatchWrapper86_copies1731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55414 := (publicBatchWrapper86_copies1731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55415 := (publicBatchWrapper86_copies1731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_901_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row901 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_901_10
  simp only [← c55413, ← c55414, ← c55415] at e_901_10
  have hr := e_901_10
  linear_combination hr

theorem publicBatchWrapper86_f17674 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 901 47) = a (.wire 39 43) * a (.virt 7789) := by
  have c55416 := (publicBatchWrapper86_copies1731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55417 := (publicBatchWrapper86_copies1731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55418 := (publicBatchWrapper86_copies1731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_901_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row901 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_901_11
  simp only [← c55416, ← c55417, ← c55418] at e_901_11
  have hr := e_901_11
  linear_combination hr

theorem publicBatchWrapper86_f17675 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 901 51) = a (.wire 39 43) * a (.virt 7790) := by
  have c55419 := (publicBatchWrapper86_copies1731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55420 := (publicBatchWrapper86_copies1731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55421 := (publicBatchWrapper86_copies1731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_901_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row901 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_901_12
  simp only [← c55419, ← c55420, ← c55421] at e_901_12
  have hr := e_901_12
  linear_combination hr

theorem publicBatchWrapper86_f17676 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 901 55) = a (.wire 39 43) * a (.virt 7791) := by
  have c55422 := (publicBatchWrapper86_copies1731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55423 := (publicBatchWrapper86_copies1731 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c55424 := (publicBatchWrapper86_copies1732 a h).1
  have e_901_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row901 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_901_13
  simp only [← c55422, ← c55423, ← c55424] at e_901_13
  have hr := e_901_13
  linear_combination hr

theorem publicBatchWrapper86_f17677 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 901 59) = a (.wire 39 43) * a (.virt 7792) := by
  have c55425 := (publicBatchWrapper86_copies1732 a h).2.1
  have c55426 := (publicBatchWrapper86_copies1732 a h).2.2.1
  have c55427 := (publicBatchWrapper86_copies1732 a h).2.2.2.1
  have e_901_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row901 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_901_14
  simp only [← c55425, ← c55426, ← c55427] at e_901_14
  have hr := e_901_14
  linear_combination hr

theorem publicBatchWrapper86_f17678 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 901 63) = a (.wire 39 43) * a (.virt 7793) := by
  have c55428 := (publicBatchWrapper86_copies1732 a h).2.2.2.2.1
  have c55429 := (publicBatchWrapper86_copies1732 a h).2.2.2.2.2.1
  have c55430 := (publicBatchWrapper86_copies1732 a h).2.2.2.2.2.2.1
  have e_901_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row901 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_901_15
  simp only [← c55428, ← c55429, ← c55430] at e_901_15
  have hr := e_901_15
  linear_combination hr

theorem publicBatchWrapper86_f17679 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 901 67) = a (.wire 39 43) * a (.virt 7794) := by
  have c55431 := (publicBatchWrapper86_copies1732 a h).2.2.2.2.2.2.2.1
  have c55432 := (publicBatchWrapper86_copies1732 a h).2.2.2.2.2.2.2.2.1
  have c55433 := (publicBatchWrapper86_copies1732 a h).2.2.2.2.2.2.2.2.2.1
  have e_901_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row901 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_901_16
  simp only [← c55431, ← c55432, ← c55433] at e_901_16
  have hr := e_901_16
  linear_combination hr

theorem publicBatchWrapper86_f17680 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 901 71) = a (.wire 39 43) * a (.virt 7795) := by
  have c55434 := (publicBatchWrapper86_copies1732 a h).2.2.2.2.2.2.2.2.2.2.1
  have c55435 := (publicBatchWrapper86_copies1732 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c55436 := (publicBatchWrapper86_copies1732 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_901_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row901 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_901_17
  simp only [← c55434, ← c55435, ← c55436] at e_901_17
  have hr := e_901_17
  linear_combination hr

theorem publicBatchWrapper86_f17681 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 901 75) = a (.wire 39 43) * a (.virt 7796) := by
  have c55437 := (publicBatchWrapper86_copies1732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55438 := (publicBatchWrapper86_copies1732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55439 := (publicBatchWrapper86_copies1732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_901_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row901 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_901_18
  simp only [← c55437, ← c55438, ← c55439] at e_901_18
  have hr := e_901_18
  linear_combination hr

theorem publicBatchWrapper86_f17682 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 901 79) = a (.wire 39 43) * a (.virt 7797) := by
  have c55440 := (publicBatchWrapper86_copies1732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55441 := (publicBatchWrapper86_copies1732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55442 := (publicBatchWrapper86_copies1732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_901_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row901 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_901_19
  simp only [← c55440, ← c55441, ← c55442] at e_901_19
  have hr := e_901_19
  linear_combination hr

theorem publicBatchWrapper86_f17683 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 902 3) = a (.wire 39 43) * a (.virt 7798) := by
  have c55443 := (publicBatchWrapper86_copies1732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55444 := (publicBatchWrapper86_copies1732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55445 := (publicBatchWrapper86_copies1732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_902_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row902 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_902_0
  simp only [← c55443, ← c55444, ← c55445] at e_902_0
  have hr := e_902_0
  linear_combination hr

theorem publicBatchWrapper86_f17684 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 902 7) = a (.wire 39 43) * a (.virt 7799) := by
  have c55446 := (publicBatchWrapper86_copies1732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55447 := (publicBatchWrapper86_copies1732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55448 := (publicBatchWrapper86_copies1732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_902_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row902 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_902_1
  simp only [← c55446, ← c55447, ← c55448] at e_902_1
  have hr := e_902_1
  linear_combination hr

theorem publicBatchWrapper86_f17685 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 902 11) = a (.wire 39 43) * a (.virt 7800) := by
  have c55449 := (publicBatchWrapper86_copies1732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55450 := (publicBatchWrapper86_copies1732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55451 := (publicBatchWrapper86_copies1732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_902_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row902 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_902_2
  simp only [← c55449, ← c55450, ← c55451] at e_902_2
  have hr := e_902_2
  linear_combination hr

theorem publicBatchWrapper86_f17686 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 902 15) = a (.wire 39 43) * a (.virt 7801) := by
  have c55452 := (publicBatchWrapper86_copies1732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55453 := (publicBatchWrapper86_copies1732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55454 := (publicBatchWrapper86_copies1732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_902_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row902 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_902_3
  simp only [← c55452, ← c55453, ← c55454] at e_902_3
  have hr := e_902_3
  linear_combination hr

theorem publicBatchWrapper86_f17687 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 902 19) = a (.wire 39 79) * a (.virt 7970) := by
  have c55455 := (publicBatchWrapper86_copies1732 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c55456 := (publicBatchWrapper86_copies1733 a h).1
  have c55457 := (publicBatchWrapper86_copies1733 a h).2.1
  have e_902_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row902 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_902_4
  simp only [← c55455, ← c55456, ← c55457] at e_902_4
  have hr := e_902_4
  linear_combination hr

theorem publicBatchWrapper86_f17688 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 902 23) = a (.wire 39 79) * a (.virt 7971) := by
  have c55458 := (publicBatchWrapper86_copies1733 a h).2.2.1
  have c55459 := (publicBatchWrapper86_copies1733 a h).2.2.2.1
  have c55460 := (publicBatchWrapper86_copies1733 a h).2.2.2.2.1
  have e_902_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row902 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_902_5
  simp only [← c55458, ← c55459, ← c55460] at e_902_5
  have hr := e_902_5
  linear_combination hr

theorem publicBatchWrapper86_f17689 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 902 27) = a (.wire 39 79) * a (.virt 7972) := by
  have c55461 := (publicBatchWrapper86_copies1733 a h).2.2.2.2.2.1
  have c55462 := (publicBatchWrapper86_copies1733 a h).2.2.2.2.2.2.1
  have c55463 := (publicBatchWrapper86_copies1733 a h).2.2.2.2.2.2.2.1
  have e_902_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row902 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_902_6
  simp only [← c55461, ← c55462, ← c55463] at e_902_6
  have hr := e_902_6
  linear_combination hr

theorem publicBatchWrapper86_f17690 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 902 31) = a (.wire 39 79) * a (.virt 7973) := by
  have c55464 := (publicBatchWrapper86_copies1733 a h).2.2.2.2.2.2.2.2.1
  have c55465 := (publicBatchWrapper86_copies1733 a h).2.2.2.2.2.2.2.2.2.1
  have c55466 := (publicBatchWrapper86_copies1733 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_902_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row902 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_902_7
  simp only [← c55464, ← c55465, ← c55466] at e_902_7
  have hr := e_902_7
  linear_combination hr

theorem publicBatchWrapper86_f17691 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 902 35) = a (.wire 39 79) * a (.virt 7974) := by
  have c55467 := (publicBatchWrapper86_copies1733 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c55468 := (publicBatchWrapper86_copies1733 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55469 := (publicBatchWrapper86_copies1733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_902_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row902 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_902_8
  simp only [← c55467, ← c55468, ← c55469] at e_902_8
  have hr := e_902_8
  linear_combination hr

theorem publicBatchWrapper86_f17692 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 902 39) = a (.wire 39 79) * a (.virt 7975) := by
  have c55470 := (publicBatchWrapper86_copies1733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55471 := (publicBatchWrapper86_copies1733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55472 := (publicBatchWrapper86_copies1733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_902_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row902 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_902_9
  simp only [← c55470, ← c55471, ← c55472] at e_902_9
  have hr := e_902_9
  linear_combination hr

theorem publicBatchWrapper86_f17693 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 902 43) = a (.wire 39 79) * a (.virt 7976) := by
  have c55473 := (publicBatchWrapper86_copies1733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55474 := (publicBatchWrapper86_copies1733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55475 := (publicBatchWrapper86_copies1733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_902_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row902 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_902_10
  simp only [← c55473, ← c55474, ← c55475] at e_902_10
  have hr := e_902_10
  linear_combination hr

theorem publicBatchWrapper86_f17694 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 902 47) = a (.wire 39 79) * a (.virt 7977) := by
  have c55476 := (publicBatchWrapper86_copies1733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55477 := (publicBatchWrapper86_copies1733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55478 := (publicBatchWrapper86_copies1733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_902_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row902 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_902_11
  simp only [← c55476, ← c55477, ← c55478] at e_902_11
  have hr := e_902_11
  linear_combination hr

theorem publicBatchWrapper86_f17695 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 902 51) = a (.wire 39 79) * a (.virt 7978) := by
  have c55479 := (publicBatchWrapper86_copies1733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55480 := (publicBatchWrapper86_copies1733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55481 := (publicBatchWrapper86_copies1733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_902_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row902 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_902_12
  simp only [← c55479, ← c55480, ← c55481] at e_902_12
  have hr := e_902_12
  linear_combination hr

theorem publicBatchWrapper86_f17696 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 902 55) = a (.wire 39 79) * a (.virt 7979) := by
  have c55482 := (publicBatchWrapper86_copies1733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55483 := (publicBatchWrapper86_copies1733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55484 := (publicBatchWrapper86_copies1733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_902_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row902 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_902_13
  simp only [← c55482, ← c55483, ← c55484] at e_902_13
  have hr := e_902_13
  linear_combination hr

theorem publicBatchWrapper86_f17697 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 902 59) = a (.wire 39 79) * a (.virt 7980) := by
  have c55485 := (publicBatchWrapper86_copies1733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55486 := (publicBatchWrapper86_copies1733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55487 := (publicBatchWrapper86_copies1733 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_902_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row902 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_902_14
  simp only [← c55485, ← c55486, ← c55487] at e_902_14
  have hr := e_902_14
  linear_combination hr

theorem publicBatchWrapper86_f17698 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 902 63) = a (.wire 39 79) * a (.virt 7981) := by
  have c55488 := (publicBatchWrapper86_copies1734 a h).1
  have c55489 := (publicBatchWrapper86_copies1734 a h).2.1
  have c55490 := (publicBatchWrapper86_copies1734 a h).2.2.1
  have e_902_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row902 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_902_15
  simp only [← c55488, ← c55489, ← c55490] at e_902_15
  have hr := e_902_15
  linear_combination hr

theorem publicBatchWrapper86_f17699 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 902 67) = a (.wire 39 79) * a (.virt 7982) := by
  have c55491 := (publicBatchWrapper86_copies1734 a h).2.2.2.1
  have c55492 := (publicBatchWrapper86_copies1734 a h).2.2.2.2.1
  have c55493 := (publicBatchWrapper86_copies1734 a h).2.2.2.2.2.1
  have e_902_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row902 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_902_16
  simp only [← c55491, ← c55492, ← c55493] at e_902_16
  have hr := e_902_16
  linear_combination hr

theorem publicBatchWrapper86_f17700 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 902 71) = a (.wire 39 79) * a (.virt 7983) := by
  have c55494 := (publicBatchWrapper86_copies1734 a h).2.2.2.2.2.2.1
  have c55495 := (publicBatchWrapper86_copies1734 a h).2.2.2.2.2.2.2.1
  have c55496 := (publicBatchWrapper86_copies1734 a h).2.2.2.2.2.2.2.2.1
  have e_902_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row902 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_902_17
  simp only [← c55494, ← c55495, ← c55496] at e_902_17
  have hr := e_902_17
  linear_combination hr

theorem publicBatchWrapper86_f17701 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 902 75) = a (.wire 39 79) * a (.virt 7984) := by
  have c55497 := (publicBatchWrapper86_copies1734 a h).2.2.2.2.2.2.2.2.2.1
  have c55498 := (publicBatchWrapper86_copies1734 a h).2.2.2.2.2.2.2.2.2.2.1
  have c55499 := (publicBatchWrapper86_copies1734 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_902_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row902 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_902_18
  simp only [← c55497, ← c55498, ← c55499] at e_902_18
  have hr := e_902_18
  linear_combination hr

theorem publicBatchWrapper86_f17702 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 902 79) = a (.wire 39 79) * a (.virt 7985) := by
  have c55500 := (publicBatchWrapper86_copies1734 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55501 := (publicBatchWrapper86_copies1734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55502 := (publicBatchWrapper86_copies1734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_902_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row902 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_902_19
  simp only [← c55500, ← c55501, ← c55502] at e_902_19
  have hr := e_902_19
  linear_combination hr

theorem publicBatchWrapper86_f17703 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 903 3) = a (.wire 39 79) * a (.virt 7986) := by
  have c55503 := (publicBatchWrapper86_copies1734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55504 := (publicBatchWrapper86_copies1734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55505 := (publicBatchWrapper86_copies1734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_903_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row903 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_903_0
  simp only [← c55503, ← c55504, ← c55505] at e_903_0
  have hr := e_903_0
  linear_combination hr

theorem publicBatchWrapper86_f17704 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 903 7) = a (.wire 39 79) * a (.virt 7987) := by
  have c55506 := (publicBatchWrapper86_copies1734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55507 := (publicBatchWrapper86_copies1734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55508 := (publicBatchWrapper86_copies1734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_903_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row903 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_903_1
  simp only [← c55506, ← c55507, ← c55508] at e_903_1
  have hr := e_903_1
  linear_combination hr

theorem publicBatchWrapper86_f17705 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 903 11) = a (.wire 39 79) * a (.virt 7988) := by
  have c55509 := (publicBatchWrapper86_copies1734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55510 := (publicBatchWrapper86_copies1734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55511 := (publicBatchWrapper86_copies1734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_903_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row903 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_903_2
  simp only [← c55509, ← c55510, ← c55511] at e_903_2
  have hr := e_903_2
  linear_combination hr

theorem publicBatchWrapper86_f17706 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 903 15) = a (.wire 39 79) * a (.virt 7989) := by
  have c55512 := (publicBatchWrapper86_copies1734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55513 := (publicBatchWrapper86_copies1734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55514 := (publicBatchWrapper86_copies1734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_903_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row903 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_903_3
  simp only [← c55512, ← c55513, ← c55514] at e_903_3
  have hr := e_903_3
  linear_combination hr

theorem publicBatchWrapper86_f17707 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 903 19) = a (.wire 39 79) * a (.virt 7990) := by
  have c55515 := (publicBatchWrapper86_copies1734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55516 := (publicBatchWrapper86_copies1734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55517 := (publicBatchWrapper86_copies1734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_903_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row903 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_903_4
  simp only [← c55515, ← c55516, ← c55517] at e_903_4
  have hr := e_903_4
  linear_combination hr

theorem publicBatchWrapper86_f17708 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 903 23) = a (.wire 39 79) * a (.virt 7991) := by
  have c55518 := (publicBatchWrapper86_copies1734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c55519 := (publicBatchWrapper86_copies1734 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c55520 := (publicBatchWrapper86_copies1735 a h).1
  have e_903_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row903 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_903_5
  simp only [← c55518, ← c55519, ← c55520] at e_903_5
  have hr := e_903_5
  linear_combination hr

theorem publicBatchWrapper86_f17709 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 903 27) = a (.wire 39 79) * a (.virt 7992) := by
  have c55521 := (publicBatchWrapper86_copies1735 a h).2.1
  have c55522 := (publicBatchWrapper86_copies1735 a h).2.2.1
  have c55523 := (publicBatchWrapper86_copies1735 a h).2.2.2.1
  have e_903_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row903 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_903_6
  simp only [← c55521, ← c55522, ← c55523] at e_903_6
  have hr := e_903_6
  linear_combination hr

theorem publicBatchWrapper86_f17710 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 903 31) = a (.wire 39 79) * a (.virt 7993) := by
  have c55524 := (publicBatchWrapper86_copies1735 a h).2.2.2.2.1
  have c55525 := (publicBatchWrapper86_copies1735 a h).2.2.2.2.2.1
  have c55526 := (publicBatchWrapper86_copies1735 a h).2.2.2.2.2.2.1
  have e_903_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row903 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_903_7
  simp only [← c55524, ← c55525, ← c55526] at e_903_7
  have hr := e_903_7
  linear_combination hr

end Plonky2Spec.Generated
