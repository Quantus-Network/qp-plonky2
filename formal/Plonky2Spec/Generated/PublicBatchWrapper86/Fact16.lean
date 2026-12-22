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

theorem publicBatchWrapper86_f15711 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 803 35) = a (.wire 63 63) * a (.virt 12778) := by
  have c49527 := (publicBatchWrapper86_copies1547 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49528 := (publicBatchWrapper86_copies1547 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49529 := (publicBatchWrapper86_copies1547 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_803_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row803 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_803_8
  simp only [← c49527, ← c49528, ← c49529] at e_803_8
  have hr := e_803_8
  linear_combination hr

theorem publicBatchWrapper86_f15712 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 803 39) = a (.wire 63 63) * a (.virt 12779) := by
  have c49530 := (publicBatchWrapper86_copies1547 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49531 := (publicBatchWrapper86_copies1547 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49532 := (publicBatchWrapper86_copies1547 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_803_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row803 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_803_9
  simp only [← c49530, ← c49531, ← c49532] at e_803_9
  have hr := e_803_9
  linear_combination hr

theorem publicBatchWrapper86_f15713 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 803 43) = a (.wire 63 63) * a (.virt 12780) := by
  have c49533 := (publicBatchWrapper86_copies1547 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49534 := (publicBatchWrapper86_copies1547 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49535 := (publicBatchWrapper86_copies1547 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_803_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row803 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_803_10
  simp only [← c49533, ← c49534, ← c49535] at e_803_10
  have hr := e_803_10
  linear_combination hr

theorem publicBatchWrapper86_f15714 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 803 47) = a (.wire 63 63) * a (.virt 12781) := by
  have c49536 := (publicBatchWrapper86_copies1548 a h).1
  have c49537 := (publicBatchWrapper86_copies1548 a h).2.1
  have c49538 := (publicBatchWrapper86_copies1548 a h).2.2.1
  have e_803_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row803 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_803_11
  simp only [← c49536, ← c49537, ← c49538] at e_803_11
  have hr := e_803_11
  linear_combination hr

theorem publicBatchWrapper86_f15715 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 803 51) = a (.wire 63 63) * a (.virt 12782) := by
  have c49539 := (publicBatchWrapper86_copies1548 a h).2.2.2.1
  have c49540 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.1
  have c49541 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.1
  have e_803_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row803 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_803_12
  simp only [← c49539, ← c49540, ← c49541] at e_803_12
  have hr := e_803_12
  linear_combination hr

theorem publicBatchWrapper86_f15716 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 803 55) = a (.wire 63 63) * a (.virt 12783) := by
  have c49542 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.1
  have c49543 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.1
  have c49544 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.1
  have e_803_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row803 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_803_13
  simp only [← c49542, ← c49543, ← c49544] at e_803_13
  have hr := e_803_13
  linear_combination hr

theorem publicBatchWrapper86_f15717 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 803 59) = a (.wire 63 63) * a (.virt 12784) := by
  have c49545 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.2.1
  have c49546 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.2.2.1
  have c49547 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_803_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row803 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_803_14
  simp only [← c49545, ← c49546, ← c49547] at e_803_14
  have hr := e_803_14
  linear_combination hr

theorem publicBatchWrapper86_f15718 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 803 63) = a (.wire 63 63) * a (.virt 12785) := by
  have c49548 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49549 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49550 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_803_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row803 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_803_15
  simp only [← c49548, ← c49549, ← c49550] at e_803_15
  have hr := e_803_15
  linear_combination hr

theorem publicBatchWrapper86_f15719 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 803 67) = a (.wire 63 63) * a (.virt 12786) := by
  have c49551 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49552 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49553 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_803_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row803 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_803_16
  simp only [← c49551, ← c49552, ← c49553] at e_803_16
  have hr := e_803_16
  linear_combination hr

theorem publicBatchWrapper86_f15720 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 803 71) = a (.wire 63 63) * a (.virt 12787) := by
  have c49554 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49555 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49556 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_803_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row803 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_803_17
  simp only [← c49554, ← c49555, ← c49556] at e_803_17
  have hr := e_803_17
  linear_combination hr

theorem publicBatchWrapper86_f15721 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 803 75) = a (.wire 63 63) * a (.virt 12788) := by
  have c49557 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49558 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49559 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_803_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row803 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_803_18
  simp only [← c49557, ← c49558, ← c49559] at e_803_18
  have hr := e_803_18
  linear_combination hr

theorem publicBatchWrapper86_f15722 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 803 79) = a (.wire 63 63) * a (.virt 12789) := by
  have c49560 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49561 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49562 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_803_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row803 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_803_19
  simp only [← c49560, ← c49561, ← c49562] at e_803_19
  have hr := e_803_19
  linear_combination hr

theorem publicBatchWrapper86_f15723 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 804 3) = a (.wire 63 63) * a (.virt 12790) := by
  have c49563 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49564 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49565 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_804_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row804 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_804_0
  simp only [← c49563, ← c49564, ← c49565] at e_804_0
  have hr := e_804_0
  linear_combination hr

theorem publicBatchWrapper86_f15724 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 804 7) = a (.wire 63 63) * a (.virt 12791) := by
  have c49566 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49567 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c49568 := (publicBatchWrapper86_copies1549 a h).1
  have e_804_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row804 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_804_1
  simp only [← c49566, ← c49567, ← c49568] at e_804_1
  have hr := e_804_1
  linear_combination hr

theorem publicBatchWrapper86_f15725 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 804 11) = a (.wire 63 63) * a (.virt 12792) := by
  have c49569 := (publicBatchWrapper86_copies1549 a h).2.1
  have c49570 := (publicBatchWrapper86_copies1549 a h).2.2.1
  have c49571 := (publicBatchWrapper86_copies1549 a h).2.2.2.1
  have e_804_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row804 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_804_2
  simp only [← c49569, ← c49570, ← c49571] at e_804_2
  have hr := e_804_2
  linear_combination hr

theorem publicBatchWrapper86_f15726 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 804 15) = a (.wire 63 63) * a (.virt 12793) := by
  have c49572 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.1
  have c49573 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.1
  have c49574 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.1
  have e_804_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row804 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_804_3
  simp only [← c49572, ← c49573, ← c49574] at e_804_3
  have hr := e_804_3
  linear_combination hr

theorem publicBatchWrapper86_f15727 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 804 19) = a (.wire 63 63) * a (.virt 12794) := by
  have c49575 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.1
  have c49576 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.1
  have c49577 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.2.1
  have e_804_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row804 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_804_4
  simp only [← c49575, ← c49576, ← c49577] at e_804_4
  have hr := e_804_4
  linear_combination hr

theorem publicBatchWrapper86_f15728 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 804 23) = a (.wire 63 63) * a (.virt 12795) := by
  have c49578 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.2.2.1
  have c49579 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c49580 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_804_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row804 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_804_5
  simp only [← c49578, ← c49579, ← c49580] at e_804_5
  have hr := e_804_5
  linear_combination hr

theorem publicBatchWrapper86_f15729 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 804 27) = a (.wire 63 63) * a (.virt 12796) := by
  have c49581 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49582 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49583 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_804_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row804 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_804_6
  simp only [← c49581, ← c49582, ← c49583] at e_804_6
  have hr := e_804_6
  linear_combination hr

theorem publicBatchWrapper86_f15730 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 804 31) = a (.wire 63 63) * a (.virt 12797) := by
  have c49584 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49585 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49586 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_804_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row804 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_804_7
  simp only [← c49584, ← c49585, ← c49586] at e_804_7
  have hr := e_804_7
  linear_combination hr

theorem publicBatchWrapper86_f15731 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 804 35) = a (.wire 63 63) * a (.virt 12798) := by
  have c49587 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49588 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49589 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_804_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row804 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_804_8
  simp only [← c49587, ← c49588, ← c49589] at e_804_8
  have hr := e_804_8
  linear_combination hr

theorem publicBatchWrapper86_f15732 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 804 39) = a (.wire 63 63) * a (.virt 12799) := by
  have c49590 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49591 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49592 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_804_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row804 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_804_9
  simp only [← c49590, ← c49591, ← c49592] at e_804_9
  have hr := e_804_9
  linear_combination hr

theorem publicBatchWrapper86_f15733 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 804 43) = a (.wire 63 63) * a (.virt 12800) := by
  have c49593 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49594 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49595 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_804_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row804 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_804_10
  simp only [← c49593, ← c49594, ← c49595] at e_804_10
  have hr := e_804_10
  linear_combination hr

theorem publicBatchWrapper86_f15734 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 804 47) = a (.wire 63 63) * a (.virt 12801) := by
  have c49596 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49597 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49598 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_804_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row804 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_804_11
  simp only [← c49596, ← c49597, ← c49598] at e_804_11
  have hr := e_804_11
  linear_combination hr

theorem publicBatchWrapper86_f15735 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 804 51) = a (.wire 66 19) * a (.virt 12970) := by
  have c49599 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c49600 := (publicBatchWrapper86_copies1550 a h).1
  have c49601 := (publicBatchWrapper86_copies1550 a h).2.1
  have e_804_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row804 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_804_12
  simp only [← c49599, ← c49600, ← c49601] at e_804_12
  have hr := e_804_12
  linear_combination hr

theorem publicBatchWrapper86_f15736 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 804 55) = a (.wire 66 19) * a (.virt 12971) := by
  have c49602 := (publicBatchWrapper86_copies1550 a h).2.2.1
  have c49603 := (publicBatchWrapper86_copies1550 a h).2.2.2.1
  have c49604 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.1
  have e_804_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row804 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_804_13
  simp only [← c49602, ← c49603, ← c49604] at e_804_13
  have hr := e_804_13
  linear_combination hr

theorem publicBatchWrapper86_f15737 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 804 59) = a (.wire 66 19) * a (.virt 12972) := by
  have c49605 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.1
  have c49606 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.1
  have c49607 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.1
  have e_804_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row804 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_804_14
  simp only [← c49605, ← c49606, ← c49607] at e_804_14
  have hr := e_804_14
  linear_combination hr

theorem publicBatchWrapper86_f15738 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 804 63) = a (.wire 66 19) * a (.virt 12973) := by
  have c49608 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.1
  have c49609 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.2.1
  have c49610 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_804_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row804 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_804_15
  simp only [← c49608, ← c49609, ← c49610] at e_804_15
  have hr := e_804_15
  linear_combination hr

theorem publicBatchWrapper86_f15739 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 804 67) = a (.wire 66 19) * a (.virt 12974) := by
  have c49611 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c49612 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49613 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_804_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row804 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_804_16
  simp only [← c49611, ← c49612, ← c49613] at e_804_16
  have hr := e_804_16
  linear_combination hr

theorem publicBatchWrapper86_f15740 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 804 71) = a (.wire 66 19) * a (.virt 12975) := by
  have c49614 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49615 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49616 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_804_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row804 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_804_17
  simp only [← c49614, ← c49615, ← c49616] at e_804_17
  have hr := e_804_17
  linear_combination hr

theorem publicBatchWrapper86_f15741 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 804 75) = a (.wire 66 19) * a (.virt 12976) := by
  have c49617 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49618 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49619 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_804_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row804 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_804_18
  simp only [← c49617, ← c49618, ← c49619] at e_804_18
  have hr := e_804_18
  linear_combination hr

theorem publicBatchWrapper86_f15742 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 804 79) = a (.wire 66 19) * a (.virt 12977) := by
  have c49620 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49621 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49622 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_804_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row804 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_804_19
  simp only [← c49620, ← c49621, ← c49622] at e_804_19
  have hr := e_804_19
  linear_combination hr

theorem publicBatchWrapper86_f15743 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 805 3) = a (.wire 66 19) * a (.virt 12978) := by
  have c49623 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49624 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49625 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_805_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row805 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_805_0
  simp only [← c49623, ← c49624, ← c49625] at e_805_0
  have hr := e_805_0
  linear_combination hr

theorem publicBatchWrapper86_f15744 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 805 7) = a (.wire 66 19) * a (.virt 12979) := by
  have c49626 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49627 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49628 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_805_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row805 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_805_1
  simp only [← c49626, ← c49627, ← c49628] at e_805_1
  have hr := e_805_1
  linear_combination hr

theorem publicBatchWrapper86_f15745 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 805 11) = a (.wire 66 19) * a (.virt 12980) := by
  have c49629 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49630 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49631 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_805_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row805 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_805_2
  simp only [← c49629, ← c49630, ← c49631] at e_805_2
  have hr := e_805_2
  linear_combination hr

theorem publicBatchWrapper86_f15746 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 805 15) = a (.wire 66 19) * a (.virt 12981) := by
  have c49632 := (publicBatchWrapper86_copies1551 a h).1
  have c49633 := (publicBatchWrapper86_copies1551 a h).2.1
  have c49634 := (publicBatchWrapper86_copies1551 a h).2.2.1
  have e_805_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row805 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_805_3
  simp only [← c49632, ← c49633, ← c49634] at e_805_3
  have hr := e_805_3
  linear_combination hr

theorem publicBatchWrapper86_f15747 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 805 19) = a (.wire 66 19) * a (.virt 12982) := by
  have c49635 := (publicBatchWrapper86_copies1551 a h).2.2.2.1
  have c49636 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.1
  have c49637 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.1
  have e_805_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row805 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_805_4
  simp only [← c49635, ← c49636, ← c49637] at e_805_4
  have hr := e_805_4
  linear_combination hr

theorem publicBatchWrapper86_f15748 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 805 23) = a (.wire 66 19) * a (.virt 12983) := by
  have c49638 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.1
  have c49639 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.1
  have c49640 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.1
  have e_805_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row805 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_805_5
  simp only [← c49638, ← c49639, ← c49640] at e_805_5
  have hr := e_805_5
  linear_combination hr

theorem publicBatchWrapper86_f15749 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 805 27) = a (.wire 66 19) * a (.virt 12984) := by
  have c49641 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.2.1
  have c49642 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.2.2.1
  have c49643 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_805_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row805 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_805_6
  simp only [← c49641, ← c49642, ← c49643] at e_805_6
  have hr := e_805_6
  linear_combination hr

theorem publicBatchWrapper86_f15750 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 805 31) = a (.wire 66 19) * a (.virt 12985) := by
  have c49644 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49645 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49646 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_805_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row805 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_805_7
  simp only [← c49644, ← c49645, ← c49646] at e_805_7
  have hr := e_805_7
  linear_combination hr

theorem publicBatchWrapper86_f15751 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 805 35) = a (.wire 66 19) * a (.virt 12986) := by
  have c49647 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49648 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49649 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_805_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row805 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_805_8
  simp only [← c49647, ← c49648, ← c49649] at e_805_8
  have hr := e_805_8
  linear_combination hr

theorem publicBatchWrapper86_f15752 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 805 39) = a (.wire 66 19) * a (.virt 12987) := by
  have c49650 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49651 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49652 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_805_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row805 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_805_9
  simp only [← c49650, ← c49651, ← c49652] at e_805_9
  have hr := e_805_9
  linear_combination hr

theorem publicBatchWrapper86_f15753 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 805 43) = a (.wire 66 19) * a (.virt 12988) := by
  have c49653 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49654 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49655 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_805_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row805 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_805_10
  simp only [← c49653, ← c49654, ← c49655] at e_805_10
  have hr := e_805_10
  linear_combination hr

theorem publicBatchWrapper86_f15754 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 805 47) = a (.wire 66 19) * a (.virt 12989) := by
  have c49656 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49657 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49658 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_805_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row805 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_805_11
  simp only [← c49656, ← c49657, ← c49658] at e_805_11
  have hr := e_805_11
  linear_combination hr

theorem publicBatchWrapper86_f15755 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 805 51) = a (.wire 66 19) * a (.virt 12990) := by
  have c49659 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49660 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49661 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_805_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row805 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_805_12
  simp only [← c49659, ← c49660, ← c49661] at e_805_12
  have hr := e_805_12
  linear_combination hr

theorem publicBatchWrapper86_f15756 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 805 55) = a (.wire 66 19) * a (.virt 12991) := by
  have c49662 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49663 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c49664 := (publicBatchWrapper86_copies1552 a h).1
  have e_805_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row805 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_805_13
  simp only [← c49662, ← c49663, ← c49664] at e_805_13
  have hr := e_805_13
  linear_combination hr

theorem publicBatchWrapper86_f15757 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 805 59) = a (.wire 66 19) * a (.virt 12992) := by
  have c49665 := (publicBatchWrapper86_copies1552 a h).2.1
  have c49666 := (publicBatchWrapper86_copies1552 a h).2.2.1
  have c49667 := (publicBatchWrapper86_copies1552 a h).2.2.2.1
  have e_805_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row805 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_805_14
  simp only [← c49665, ← c49666, ← c49667] at e_805_14
  have hr := e_805_14
  linear_combination hr

theorem publicBatchWrapper86_f15758 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 805 63) = a (.wire 66 19) * a (.virt 12993) := by
  have c49668 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.1
  have c49669 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.1
  have c49670 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.1
  have e_805_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row805 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_805_15
  simp only [← c49668, ← c49669, ← c49670] at e_805_15
  have hr := e_805_15
  linear_combination hr

theorem publicBatchWrapper86_f15759 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 805 67) = a (.wire 66 19) * a (.virt 12994) := by
  have c49671 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.1
  have c49672 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.1
  have c49673 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.2.1
  have e_805_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row805 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_805_16
  simp only [← c49671, ← c49672, ← c49673] at e_805_16
  have hr := e_805_16
  linear_combination hr

theorem publicBatchWrapper86_f15760 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 805 71) = a (.wire 66 19) * a (.virt 12995) := by
  have c49674 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.2.2.1
  have c49675 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c49676 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_805_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row805 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_805_17
  simp only [← c49674, ← c49675, ← c49676] at e_805_17
  have hr := e_805_17
  linear_combination hr

theorem publicBatchWrapper86_f15761 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 805 75) = a (.wire 66 19) * a (.virt 12996) := by
  have c49677 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49678 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49679 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_805_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row805 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_805_18
  simp only [← c49677, ← c49678, ← c49679] at e_805_18
  have hr := e_805_18
  linear_combination hr

theorem publicBatchWrapper86_f15762 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 805 79) = a (.wire 66 19) * a (.virt 12997) := by
  have c49680 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49681 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49682 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_805_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row805 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_805_19
  simp only [← c49680, ← c49681, ← c49682] at e_805_19
  have hr := e_805_19
  linear_combination hr

theorem publicBatchWrapper86_f15763 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 806 3) = a (.wire 66 19) * a (.virt 12998) := by
  have c49683 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49684 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49685 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_806_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row806 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_806_0
  simp only [← c49683, ← c49684, ← c49685] at e_806_0
  have hr := e_806_0
  linear_combination hr

theorem publicBatchWrapper86_f15764 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 806 7) = a (.wire 66 19) * a (.virt 12999) := by
  have c49686 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49687 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49688 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_806_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row806 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_806_1
  simp only [← c49686, ← c49687, ← c49688] at e_806_1
  have hr := e_806_1
  linear_combination hr

theorem publicBatchWrapper86_f15765 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 806 11) = a (.wire 66 19) * a (.virt 13000) := by
  have c49689 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49690 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49691 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_806_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row806 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_806_2
  simp only [← c49689, ← c49690, ← c49691] at e_806_2
  have hr := e_806_2
  linear_combination hr

theorem publicBatchWrapper86_f15766 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 806 15) = a (.wire 66 19) * a (.virt 13001) := by
  have c49692 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49693 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49694 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_806_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row806 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_806_3
  simp only [← c49692, ← c49693, ← c49694] at e_806_3
  have hr := e_806_3
  linear_combination hr

theorem publicBatchWrapper86_f15767 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 806 19) = a (.wire 66 55) * a (.virt 13170) := by
  have c49695 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c49696 := (publicBatchWrapper86_copies1553 a h).1
  have c49697 := (publicBatchWrapper86_copies1553 a h).2.1
  have e_806_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row806 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_806_4
  simp only [← c49695, ← c49696, ← c49697] at e_806_4
  have hr := e_806_4
  linear_combination hr

theorem publicBatchWrapper86_f15768 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 806 23) = a (.wire 66 55) * a (.virt 13171) := by
  have c49698 := (publicBatchWrapper86_copies1553 a h).2.2.1
  have c49699 := (publicBatchWrapper86_copies1553 a h).2.2.2.1
  have c49700 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.1
  have e_806_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row806 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_806_5
  simp only [← c49698, ← c49699, ← c49700] at e_806_5
  have hr := e_806_5
  linear_combination hr

theorem publicBatchWrapper86_f15769 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 806 27) = a (.wire 66 55) * a (.virt 13172) := by
  have c49701 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.1
  have c49702 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.1
  have c49703 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.1
  have e_806_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row806 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_806_6
  simp only [← c49701, ← c49702, ← c49703] at e_806_6
  have hr := e_806_6
  linear_combination hr

theorem publicBatchWrapper86_f15770 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 806 31) = a (.wire 66 55) * a (.virt 13173) := by
  have c49704 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.1
  have c49705 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.2.1
  have c49706 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_806_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row806 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_806_7
  simp only [← c49704, ← c49705, ← c49706] at e_806_7
  have hr := e_806_7
  linear_combination hr

theorem publicBatchWrapper86_f15771 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 806 35) = a (.wire 66 55) * a (.virt 13174) := by
  have c49707 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c49708 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49709 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_806_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row806 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_806_8
  simp only [← c49707, ← c49708, ← c49709] at e_806_8
  have hr := e_806_8
  linear_combination hr

theorem publicBatchWrapper86_f15772 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 806 39) = a (.wire 66 55) * a (.virt 13175) := by
  have c49710 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49711 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49712 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_806_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row806 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_806_9
  simp only [← c49710, ← c49711, ← c49712] at e_806_9
  have hr := e_806_9
  linear_combination hr

theorem publicBatchWrapper86_f15773 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 806 43) = a (.wire 66 55) * a (.virt 13176) := by
  have c49713 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49714 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49715 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_806_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row806 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_806_10
  simp only [← c49713, ← c49714, ← c49715] at e_806_10
  have hr := e_806_10
  linear_combination hr

theorem publicBatchWrapper86_f15774 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 806 47) = a (.wire 66 55) * a (.virt 13177) := by
  have c49716 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49717 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49718 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_806_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row806 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_806_11
  simp only [← c49716, ← c49717, ← c49718] at e_806_11
  have hr := e_806_11
  linear_combination hr

theorem publicBatchWrapper86_f15775 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 806 51) = a (.wire 66 55) * a (.virt 13178) := by
  have c49719 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49720 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49721 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_806_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row806 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_806_12
  simp only [← c49719, ← c49720, ← c49721] at e_806_12
  have hr := e_806_12
  linear_combination hr

theorem publicBatchWrapper86_f15776 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 806 55) = a (.wire 66 55) * a (.virt 13179) := by
  have c49722 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49723 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49724 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_806_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row806 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_806_13
  simp only [← c49722, ← c49723, ← c49724] at e_806_13
  have hr := e_806_13
  linear_combination hr

theorem publicBatchWrapper86_f15777 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 806 59) = a (.wire 66 55) * a (.virt 13180) := by
  have c49725 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49726 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49727 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_806_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row806 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_806_14
  simp only [← c49725, ← c49726, ← c49727] at e_806_14
  have hr := e_806_14
  linear_combination hr

theorem publicBatchWrapper86_f15778 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 806 63) = a (.wire 66 55) * a (.virt 13181) := by
  have c49728 := (publicBatchWrapper86_copies1554 a h).1
  have c49729 := (publicBatchWrapper86_copies1554 a h).2.1
  have c49730 := (publicBatchWrapper86_copies1554 a h).2.2.1
  have e_806_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row806 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_806_15
  simp only [← c49728, ← c49729, ← c49730] at e_806_15
  have hr := e_806_15
  linear_combination hr

theorem publicBatchWrapper86_f15779 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 806 67) = a (.wire 66 55) * a (.virt 13182) := by
  have c49731 := (publicBatchWrapper86_copies1554 a h).2.2.2.1
  have c49732 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.1
  have c49733 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.1
  have e_806_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row806 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_806_16
  simp only [← c49731, ← c49732, ← c49733] at e_806_16
  have hr := e_806_16
  linear_combination hr

theorem publicBatchWrapper86_f15780 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 806 71) = a (.wire 66 55) * a (.virt 13183) := by
  have c49734 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.1
  have c49735 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.1
  have c49736 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.1
  have e_806_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row806 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_806_17
  simp only [← c49734, ← c49735, ← c49736] at e_806_17
  have hr := e_806_17
  linear_combination hr

theorem publicBatchWrapper86_f15781 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 806 75) = a (.wire 66 55) * a (.virt 13184) := by
  have c49737 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.2.1
  have c49738 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.2.2.1
  have c49739 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_806_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row806 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_806_18
  simp only [← c49737, ← c49738, ← c49739] at e_806_18
  have hr := e_806_18
  linear_combination hr

theorem publicBatchWrapper86_f15782 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 806 79) = a (.wire 66 55) * a (.virt 13185) := by
  have c49740 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49741 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49742 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_806_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row806 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_806_19
  simp only [← c49740, ← c49741, ← c49742] at e_806_19
  have hr := e_806_19
  linear_combination hr

theorem publicBatchWrapper86_f15783 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 807 3) = a (.wire 66 55) * a (.virt 13186) := by
  have c49743 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49744 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49745 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_807_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row807 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_807_0
  simp only [← c49743, ← c49744, ← c49745] at e_807_0
  have hr := e_807_0
  linear_combination hr

theorem publicBatchWrapper86_f15784 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 807 7) = a (.wire 66 55) * a (.virt 13187) := by
  have c49746 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49747 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49748 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_807_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row807 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_807_1
  simp only [← c49746, ← c49747, ← c49748] at e_807_1
  have hr := e_807_1
  linear_combination hr

theorem publicBatchWrapper86_f15785 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 807 11) = a (.wire 66 55) * a (.virt 13188) := by
  have c49749 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49750 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49751 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_807_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row807 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_807_2
  simp only [← c49749, ← c49750, ← c49751] at e_807_2
  have hr := e_807_2
  linear_combination hr

theorem publicBatchWrapper86_f15786 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 807 15) = a (.wire 66 55) * a (.virt 13189) := by
  have c49752 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49753 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49754 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_807_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row807 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_807_3
  simp only [← c49752, ← c49753, ← c49754] at e_807_3
  have hr := e_807_3
  linear_combination hr

theorem publicBatchWrapper86_f15787 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 807 19) = a (.wire 66 55) * a (.virt 13190) := by
  have c49755 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49756 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49757 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_807_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row807 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_807_4
  simp only [← c49755, ← c49756, ← c49757] at e_807_4
  have hr := e_807_4
  linear_combination hr

theorem publicBatchWrapper86_f15788 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 807 23) = a (.wire 66 55) * a (.virt 13191) := by
  have c49758 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49759 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c49760 := (publicBatchWrapper86_copies1555 a h).1
  have e_807_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row807 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_807_5
  simp only [← c49758, ← c49759, ← c49760] at e_807_5
  have hr := e_807_5
  linear_combination hr

theorem publicBatchWrapper86_f15789 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 807 27) = a (.wire 66 55) * a (.virt 13192) := by
  have c49761 := (publicBatchWrapper86_copies1555 a h).2.1
  have c49762 := (publicBatchWrapper86_copies1555 a h).2.2.1
  have c49763 := (publicBatchWrapper86_copies1555 a h).2.2.2.1
  have e_807_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row807 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_807_6
  simp only [← c49761, ← c49762, ← c49763] at e_807_6
  have hr := e_807_6
  linear_combination hr

theorem publicBatchWrapper86_f15790 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 807 31) = a (.wire 66 55) * a (.virt 13193) := by
  have c49764 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.1
  have c49765 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.1
  have c49766 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.1
  have e_807_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row807 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_807_7
  simp only [← c49764, ← c49765, ← c49766] at e_807_7
  have hr := e_807_7
  linear_combination hr

theorem publicBatchWrapper86_f15791 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 807 35) = a (.wire 66 55) * a (.virt 13194) := by
  have c49767 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.1
  have c49768 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.1
  have c49769 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.2.1
  have e_807_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row807 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_807_8
  simp only [← c49767, ← c49768, ← c49769] at e_807_8
  have hr := e_807_8
  linear_combination hr

theorem publicBatchWrapper86_f15792 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 807 39) = a (.wire 66 55) * a (.virt 13195) := by
  have c49770 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.2.2.1
  have c49771 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c49772 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_807_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row807 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_807_9
  simp only [← c49770, ← c49771, ← c49772] at e_807_9
  have hr := e_807_9
  linear_combination hr

theorem publicBatchWrapper86_f15793 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 807 43) = a (.wire 66 55) * a (.virt 13196) := by
  have c49773 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49774 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49775 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_807_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row807 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_807_10
  simp only [← c49773, ← c49774, ← c49775] at e_807_10
  have hr := e_807_10
  linear_combination hr

theorem publicBatchWrapper86_f15794 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 807 47) = a (.wire 66 55) * a (.virt 13197) := by
  have c49776 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49777 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49778 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_807_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row807 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_807_11
  simp only [← c49776, ← c49777, ← c49778] at e_807_11
  have hr := e_807_11
  linear_combination hr

theorem publicBatchWrapper86_f15795 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 807 51) = a (.wire 66 55) * a (.virt 13198) := by
  have c49779 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49780 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49781 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_807_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row807 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_807_12
  simp only [← c49779, ← c49780, ← c49781] at e_807_12
  have hr := e_807_12
  linear_combination hr

theorem publicBatchWrapper86_f15796 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 807 55) = a (.wire 66 55) * a (.virt 13199) := by
  have c49782 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49783 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49784 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_807_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row807 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_807_13
  simp only [← c49782, ← c49783, ← c49784] at e_807_13
  have hr := e_807_13
  linear_combination hr

theorem publicBatchWrapper86_f15797 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 807 59) = a (.wire 66 55) * a (.virt 13200) := by
  have c49785 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49786 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49787 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_807_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row807 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_807_14
  simp only [← c49785, ← c49786, ← c49787] at e_807_14
  have hr := e_807_14
  linear_combination hr

theorem publicBatchWrapper86_f15798 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 807 63) = a (.wire 66 55) * a (.virt 13201) := by
  have c49788 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49789 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49790 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_807_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row807 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_807_15
  simp only [← c49788, ← c49789, ← c49790] at e_807_15
  have hr := e_807_15
  linear_combination hr

theorem publicBatchWrapper86_f15799 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 807 67) = a (.wire 68 11) * a (.virt 13370) := by
  have c49791 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c49792 := (publicBatchWrapper86_copies1556 a h).1
  have c49793 := (publicBatchWrapper86_copies1556 a h).2.1
  have e_807_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row807 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_807_16
  simp only [← c49791, ← c49792, ← c49793] at e_807_16
  have hr := e_807_16
  linear_combination hr

theorem publicBatchWrapper86_f15800 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 807 71) = a (.wire 68 11) * a (.virt 13371) := by
  have c49794 := (publicBatchWrapper86_copies1556 a h).2.2.1
  have c49795 := (publicBatchWrapper86_copies1556 a h).2.2.2.1
  have c49796 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.1
  have e_807_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row807 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_807_17
  simp only [← c49794, ← c49795, ← c49796] at e_807_17
  have hr := e_807_17
  linear_combination hr

theorem publicBatchWrapper86_f15801 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 807 75) = a (.wire 68 11) * a (.virt 13372) := by
  have c49797 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.1
  have c49798 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.1
  have c49799 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.1
  have e_807_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row807 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_807_18
  simp only [← c49797, ← c49798, ← c49799] at e_807_18
  have hr := e_807_18
  linear_combination hr

theorem publicBatchWrapper86_f15802 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 807 79) = a (.wire 68 11) * a (.virt 13373) := by
  have c49800 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.1
  have c49801 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.2.1
  have c49802 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_807_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row807 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_807_19
  simp only [← c49800, ← c49801, ← c49802] at e_807_19
  have hr := e_807_19
  linear_combination hr

theorem publicBatchWrapper86_f15803 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 808 3) = a (.wire 68 11) * a (.virt 13374) := by
  have c49803 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c49804 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49805 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_808_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row808 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_808_0
  simp only [← c49803, ← c49804, ← c49805] at e_808_0
  have hr := e_808_0
  linear_combination hr

theorem publicBatchWrapper86_f15804 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 808 7) = a (.wire 68 11) * a (.virt 13375) := by
  have c49806 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49807 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49808 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_808_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row808 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_808_1
  simp only [← c49806, ← c49807, ← c49808] at e_808_1
  have hr := e_808_1
  linear_combination hr

theorem publicBatchWrapper86_f15805 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 808 11) = a (.wire 68 11) * a (.virt 13376) := by
  have c49809 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49810 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49811 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_808_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row808 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_808_2
  simp only [← c49809, ← c49810, ← c49811] at e_808_2
  have hr := e_808_2
  linear_combination hr

theorem publicBatchWrapper86_f15806 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 808 15) = a (.wire 68 11) * a (.virt 13377) := by
  have c49812 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49813 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49814 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_808_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row808 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_808_3
  simp only [← c49812, ← c49813, ← c49814] at e_808_3
  have hr := e_808_3
  linear_combination hr

theorem publicBatchWrapper86_f15807 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 808 19) = a (.wire 68 11) * a (.virt 13378) := by
  have c49815 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49816 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49817 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_808_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row808 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_808_4
  simp only [← c49815, ← c49816, ← c49817] at e_808_4
  have hr := e_808_4
  linear_combination hr

theorem publicBatchWrapper86_f15808 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 808 23) = a (.wire 68 11) * a (.virt 13379) := by
  have c49818 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49819 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49820 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_808_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row808 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_808_5
  simp only [← c49818, ← c49819, ← c49820] at e_808_5
  have hr := e_808_5
  linear_combination hr

theorem publicBatchWrapper86_f15809 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 808 27) = a (.wire 68 11) * a (.virt 13380) := by
  have c49821 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49822 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49823 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_808_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row808 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_808_6
  simp only [← c49821, ← c49822, ← c49823] at e_808_6
  have hr := e_808_6
  linear_combination hr

theorem publicBatchWrapper86_f15810 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 808 31) = a (.wire 68 11) * a (.virt 13381) := by
  have c49824 := (publicBatchWrapper86_copies1557 a h).1
  have c49825 := (publicBatchWrapper86_copies1557 a h).2.1
  have c49826 := (publicBatchWrapper86_copies1557 a h).2.2.1
  have e_808_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row808 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_808_7
  simp only [← c49824, ← c49825, ← c49826] at e_808_7
  have hr := e_808_7
  linear_combination hr

theorem publicBatchWrapper86_f15811 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 808 35) = a (.wire 68 11) * a (.virt 13382) := by
  have c49827 := (publicBatchWrapper86_copies1557 a h).2.2.2.1
  have c49828 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.1
  have c49829 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.1
  have e_808_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row808 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_808_8
  simp only [← c49827, ← c49828, ← c49829] at e_808_8
  have hr := e_808_8
  linear_combination hr

theorem publicBatchWrapper86_f15812 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 808 39) = a (.wire 68 11) * a (.virt 13383) := by
  have c49830 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.1
  have c49831 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.1
  have c49832 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.1
  have e_808_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row808 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_808_9
  simp only [← c49830, ← c49831, ← c49832] at e_808_9
  have hr := e_808_9
  linear_combination hr

theorem publicBatchWrapper86_f15813 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 808 43) = a (.wire 68 11) * a (.virt 13384) := by
  have c49833 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.2.1
  have c49834 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.2.2.1
  have c49835 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_808_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row808 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_808_10
  simp only [← c49833, ← c49834, ← c49835] at e_808_10
  have hr := e_808_10
  linear_combination hr

theorem publicBatchWrapper86_f15814 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 808 47) = a (.wire 68 11) * a (.virt 13385) := by
  have c49836 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49837 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49838 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_808_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row808 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_808_11
  simp only [← c49836, ← c49837, ← c49838] at e_808_11
  have hr := e_808_11
  linear_combination hr

theorem publicBatchWrapper86_f15815 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 808 51) = a (.wire 68 11) * a (.virt 13386) := by
  have c49839 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49840 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49841 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_808_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row808 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_808_12
  simp only [← c49839, ← c49840, ← c49841] at e_808_12
  have hr := e_808_12
  linear_combination hr

theorem publicBatchWrapper86_f15816 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 808 55) = a (.wire 68 11) * a (.virt 13387) := by
  have c49842 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49843 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49844 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_808_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row808 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_808_13
  simp only [← c49842, ← c49843, ← c49844] at e_808_13
  have hr := e_808_13
  linear_combination hr

theorem publicBatchWrapper86_f15817 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 808 59) = a (.wire 68 11) * a (.virt 13388) := by
  have c49845 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49846 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49847 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_808_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row808 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_808_14
  simp only [← c49845, ← c49846, ← c49847] at e_808_14
  have hr := e_808_14
  linear_combination hr

theorem publicBatchWrapper86_f15818 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 808 63) = a (.wire 68 11) * a (.virt 13389) := by
  have c49848 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49849 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49850 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_808_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row808 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_808_15
  simp only [← c49848, ← c49849, ← c49850] at e_808_15
  have hr := e_808_15
  linear_combination hr

theorem publicBatchWrapper86_f15819 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 808 67) = a (.wire 68 11) * a (.virt 13390) := by
  have c49851 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49852 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49853 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_808_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row808 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_808_16
  simp only [← c49851, ← c49852, ← c49853] at e_808_16
  have hr := e_808_16
  linear_combination hr

theorem publicBatchWrapper86_f15820 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 808 71) = a (.wire 68 11) * a (.virt 13391) := by
  have c49854 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49855 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c49856 := (publicBatchWrapper86_copies1558 a h).1
  have e_808_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row808 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_808_17
  simp only [← c49854, ← c49855, ← c49856] at e_808_17
  have hr := e_808_17
  linear_combination hr

theorem publicBatchWrapper86_f15821 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 808 75) = a (.wire 68 11) * a (.virt 13392) := by
  have c49857 := (publicBatchWrapper86_copies1558 a h).2.1
  have c49858 := (publicBatchWrapper86_copies1558 a h).2.2.1
  have c49859 := (publicBatchWrapper86_copies1558 a h).2.2.2.1
  have e_808_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row808 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_808_18
  simp only [← c49857, ← c49858, ← c49859] at e_808_18
  have hr := e_808_18
  linear_combination hr

theorem publicBatchWrapper86_f15822 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 808 79) = a (.wire 68 11) * a (.virt 13393) := by
  have c49860 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.1
  have c49861 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.1
  have c49862 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.1
  have e_808_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row808 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_808_19
  simp only [← c49860, ← c49861, ← c49862] at e_808_19
  have hr := e_808_19
  linear_combination hr

theorem publicBatchWrapper86_f15823 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 809 3) = a (.wire 68 11) * a (.virt 13394) := by
  have c49863 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.1
  have c49864 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.1
  have c49865 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.2.1
  have e_809_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row809 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_809_0
  simp only [← c49863, ← c49864, ← c49865] at e_809_0
  have hr := e_809_0
  linear_combination hr

theorem publicBatchWrapper86_f15824 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 809 7) = a (.wire 68 11) * a (.virt 13395) := by
  have c49866 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.2.2.1
  have c49867 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c49868 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_809_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row809 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_809_1
  simp only [← c49866, ← c49867, ← c49868] at e_809_1
  have hr := e_809_1
  linear_combination hr

theorem publicBatchWrapper86_f15825 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 809 11) = a (.wire 68 11) * a (.virt 13396) := by
  have c49869 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49870 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49871 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_809_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row809 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_809_2
  simp only [← c49869, ← c49870, ← c49871] at e_809_2
  have hr := e_809_2
  linear_combination hr

theorem publicBatchWrapper86_f15826 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 809 15) = a (.wire 68 11) * a (.virt 13397) := by
  have c49872 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49873 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49874 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_809_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row809 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_809_3
  simp only [← c49872, ← c49873, ← c49874] at e_809_3
  have hr := e_809_3
  linear_combination hr

theorem publicBatchWrapper86_f15827 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 809 19) = a (.wire 68 11) * a (.virt 13398) := by
  have c49875 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49876 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49877 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_809_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row809 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_809_4
  simp only [← c49875, ← c49876, ← c49877] at e_809_4
  have hr := e_809_4
  linear_combination hr

theorem publicBatchWrapper86_f15828 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 809 23) = a (.wire 68 11) * a (.virt 13399) := by
  have c49878 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49879 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49880 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_809_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row809 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_809_5
  simp only [← c49878, ← c49879, ← c49880] at e_809_5
  have hr := e_809_5
  linear_combination hr

theorem publicBatchWrapper86_f15829 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 809 27) = a (.wire 68 11) * a (.virt 13400) := by
  have c49881 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49882 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49883 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_809_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row809 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_809_6
  simp only [← c49881, ← c49882, ← c49883] at e_809_6
  have hr := e_809_6
  linear_combination hr

theorem publicBatchWrapper86_f15830 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 809 31) = a (.wire 68 11) * a (.virt 13401) := by
  have c49884 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49885 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49886 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_809_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row809 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_809_7
  simp only [← c49884, ← c49885, ← c49886] at e_809_7
  have hr := e_809_7
  linear_combination hr

theorem publicBatchWrapper86_f15831 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 809 35) = a (.wire 68 47) * a (.virt 13570) := by
  have c49887 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c49888 := (publicBatchWrapper86_copies1559 a h).1
  have c49889 := (publicBatchWrapper86_copies1559 a h).2.1
  have e_809_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row809 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_809_8
  simp only [← c49887, ← c49888, ← c49889] at e_809_8
  have hr := e_809_8
  linear_combination hr

theorem publicBatchWrapper86_f15832 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 809 39) = a (.wire 68 47) * a (.virt 13571) := by
  have c49890 := (publicBatchWrapper86_copies1559 a h).2.2.1
  have c49891 := (publicBatchWrapper86_copies1559 a h).2.2.2.1
  have c49892 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.1
  have e_809_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row809 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_809_9
  simp only [← c49890, ← c49891, ← c49892] at e_809_9
  have hr := e_809_9
  linear_combination hr

theorem publicBatchWrapper86_f15833 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 809 43) = a (.wire 68 47) * a (.virt 13572) := by
  have c49893 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.1
  have c49894 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.1
  have c49895 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.1
  have e_809_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row809 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_809_10
  simp only [← c49893, ← c49894, ← c49895] at e_809_10
  have hr := e_809_10
  linear_combination hr

theorem publicBatchWrapper86_f15834 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 809 47) = a (.wire 68 47) * a (.virt 13573) := by
  have c49896 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.1
  have c49897 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.2.1
  have c49898 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_809_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row809 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_809_11
  simp only [← c49896, ← c49897, ← c49898] at e_809_11
  have hr := e_809_11
  linear_combination hr

theorem publicBatchWrapper86_f15835 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 809 51) = a (.wire 68 47) * a (.virt 13574) := by
  have c49899 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c49900 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49901 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_809_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row809 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_809_12
  simp only [← c49899, ← c49900, ← c49901] at e_809_12
  have hr := e_809_12
  linear_combination hr

theorem publicBatchWrapper86_f15836 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 809 55) = a (.wire 68 47) * a (.virt 13575) := by
  have c49902 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49903 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49904 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_809_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row809 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_809_13
  simp only [← c49902, ← c49903, ← c49904] at e_809_13
  have hr := e_809_13
  linear_combination hr

theorem publicBatchWrapper86_f15837 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 809 59) = a (.wire 68 47) * a (.virt 13576) := by
  have c49905 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49906 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49907 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_809_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row809 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_809_14
  simp only [← c49905, ← c49906, ← c49907] at e_809_14
  have hr := e_809_14
  linear_combination hr

theorem publicBatchWrapper86_f15838 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 809 63) = a (.wire 68 47) * a (.virt 13577) := by
  have c49908 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49909 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49910 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_809_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row809 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_809_15
  simp only [← c49908, ← c49909, ← c49910] at e_809_15
  have hr := e_809_15
  linear_combination hr

theorem publicBatchWrapper86_f15839 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 809 67) = a (.wire 68 47) * a (.virt 13578) := by
  have c49911 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49912 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49913 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_809_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row809 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_809_16
  simp only [← c49911, ← c49912, ← c49913] at e_809_16
  have hr := e_809_16
  linear_combination hr

theorem publicBatchWrapper86_f15840 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 809 71) = a (.wire 68 47) * a (.virt 13579) := by
  have c49914 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49915 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49916 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_809_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row809 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_809_17
  simp only [← c49914, ← c49915, ← c49916] at e_809_17
  have hr := e_809_17
  linear_combination hr

theorem publicBatchWrapper86_f15841 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 809 75) = a (.wire 68 47) * a (.virt 13580) := by
  have c49917 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49918 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49919 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_809_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row809 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_809_18
  simp only [← c49917, ← c49918, ← c49919] at e_809_18
  have hr := e_809_18
  linear_combination hr

theorem publicBatchWrapper86_f15842 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 809 79) = a (.wire 68 47) * a (.virt 13581) := by
  have c49920 := (publicBatchWrapper86_copies1560 a h).1
  have c49921 := (publicBatchWrapper86_copies1560 a h).2.1
  have c49922 := (publicBatchWrapper86_copies1560 a h).2.2.1
  have e_809_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row809 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_809_19
  simp only [← c49920, ← c49921, ← c49922] at e_809_19
  have hr := e_809_19
  linear_combination hr

theorem publicBatchWrapper86_f15843 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 810 3) = a (.wire 68 47) * a (.virt 13582) := by
  have c49923 := (publicBatchWrapper86_copies1560 a h).2.2.2.1
  have c49924 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.1
  have c49925 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.1
  have e_810_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row810 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_810_0
  simp only [← c49923, ← c49924, ← c49925] at e_810_0
  have hr := e_810_0
  linear_combination hr

theorem publicBatchWrapper86_f15844 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 810 7) = a (.wire 68 47) * a (.virt 13583) := by
  have c49926 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.1
  have c49927 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.1
  have c49928 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.1
  have e_810_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row810 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_810_1
  simp only [← c49926, ← c49927, ← c49928] at e_810_1
  have hr := e_810_1
  linear_combination hr

theorem publicBatchWrapper86_f15845 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 810 11) = a (.wire 68 47) * a (.virt 13584) := by
  have c49929 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.2.1
  have c49930 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.2.2.1
  have c49931 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_810_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row810 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_810_2
  simp only [← c49929, ← c49930, ← c49931] at e_810_2
  have hr := e_810_2
  linear_combination hr

theorem publicBatchWrapper86_f15846 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 810 15) = a (.wire 68 47) * a (.virt 13585) := by
  have c49932 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49933 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49934 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_810_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row810 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_810_3
  simp only [← c49932, ← c49933, ← c49934] at e_810_3
  have hr := e_810_3
  linear_combination hr

theorem publicBatchWrapper86_f15847 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 810 19) = a (.wire 68 47) * a (.virt 13586) := by
  have c49935 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49936 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49937 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_810_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row810 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_810_4
  simp only [← c49935, ← c49936, ← c49937] at e_810_4
  have hr := e_810_4
  linear_combination hr

theorem publicBatchWrapper86_f15848 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 810 23) = a (.wire 68 47) * a (.virt 13587) := by
  have c49938 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49939 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49940 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_810_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row810 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_810_5
  simp only [← c49938, ← c49939, ← c49940] at e_810_5
  have hr := e_810_5
  linear_combination hr

theorem publicBatchWrapper86_f15849 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 810 27) = a (.wire 68 47) * a (.virt 13588) := by
  have c49941 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49942 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49943 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_810_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row810 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_810_6
  simp only [← c49941, ← c49942, ← c49943] at e_810_6
  have hr := e_810_6
  linear_combination hr

theorem publicBatchWrapper86_f15850 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 810 31) = a (.wire 68 47) * a (.virt 13589) := by
  have c49944 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49945 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49946 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_810_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row810 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_810_7
  simp only [← c49944, ← c49945, ← c49946] at e_810_7
  have hr := e_810_7
  linear_combination hr

theorem publicBatchWrapper86_f15851 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 810 35) = a (.wire 68 47) * a (.virt 13590) := by
  have c49947 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49948 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49949 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_810_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row810 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_810_8
  simp only [← c49947, ← c49948, ← c49949] at e_810_8
  have hr := e_810_8
  linear_combination hr

theorem publicBatchWrapper86_f15852 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 810 39) = a (.wire 68 47) * a (.virt 13591) := by
  have c49950 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49951 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c49952 := (publicBatchWrapper86_copies1561 a h).1
  have e_810_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row810 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_810_9
  simp only [← c49950, ← c49951, ← c49952] at e_810_9
  have hr := e_810_9
  linear_combination hr

theorem publicBatchWrapper86_f15853 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 810 43) = a (.wire 68 47) * a (.virt 13592) := by
  have c49953 := (publicBatchWrapper86_copies1561 a h).2.1
  have c49954 := (publicBatchWrapper86_copies1561 a h).2.2.1
  have c49955 := (publicBatchWrapper86_copies1561 a h).2.2.2.1
  have e_810_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row810 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_810_10
  simp only [← c49953, ← c49954, ← c49955] at e_810_10
  have hr := e_810_10
  linear_combination hr

theorem publicBatchWrapper86_f15854 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 810 47) = a (.wire 68 47) * a (.virt 13593) := by
  have c49956 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.1
  have c49957 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.1
  have c49958 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.1
  have e_810_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row810 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_810_11
  simp only [← c49956, ← c49957, ← c49958] at e_810_11
  have hr := e_810_11
  linear_combination hr

theorem publicBatchWrapper86_f15855 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 810 51) = a (.wire 68 47) * a (.virt 13594) := by
  have c49959 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.1
  have c49960 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.1
  have c49961 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.2.1
  have e_810_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row810 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_810_12
  simp only [← c49959, ← c49960, ← c49961] at e_810_12
  have hr := e_810_12
  linear_combination hr

theorem publicBatchWrapper86_f15856 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 810 55) = a (.wire 68 47) * a (.virt 13595) := by
  have c49962 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.2.2.1
  have c49963 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c49964 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_810_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row810 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_810_13
  simp only [← c49962, ← c49963, ← c49964] at e_810_13
  have hr := e_810_13
  linear_combination hr

theorem publicBatchWrapper86_f15857 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 810 59) = a (.wire 68 47) * a (.virt 13596) := by
  have c49965 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49966 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49967 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_810_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row810 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_810_14
  simp only [← c49965, ← c49966, ← c49967] at e_810_14
  have hr := e_810_14
  linear_combination hr

theorem publicBatchWrapper86_f15858 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 810 63) = a (.wire 68 47) * a (.virt 13597) := by
  have c49968 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49969 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49970 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_810_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row810 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_810_15
  simp only [← c49968, ← c49969, ← c49970] at e_810_15
  have hr := e_810_15
  linear_combination hr

theorem publicBatchWrapper86_f15859 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 810 67) = a (.wire 68 47) * a (.virt 13598) := by
  have c49971 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49972 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49973 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_810_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row810 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_810_16
  simp only [← c49971, ← c49972, ← c49973] at e_810_16
  have hr := e_810_16
  linear_combination hr

theorem publicBatchWrapper86_f15860 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 810 71) = a (.wire 68 47) * a (.virt 13599) := by
  have c49974 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49975 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49976 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_810_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row810 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_810_17
  simp only [← c49974, ← c49975, ← c49976] at e_810_17
  have hr := e_810_17
  linear_combination hr

theorem publicBatchWrapper86_f15861 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 810 75) = a (.wire 68 47) * a (.virt 13600) := by
  have c49977 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49978 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49979 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_810_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row810 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_810_18
  simp only [← c49977, ← c49978, ← c49979] at e_810_18
  have hr := e_810_18
  linear_combination hr

theorem publicBatchWrapper86_f15862 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 810 79) = a (.wire 68 47) * a (.virt 13601) := by
  have c49980 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49981 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49982 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_810_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row810 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_810_19
  simp only [← c49980, ← c49981, ← c49982] at e_810_19
  have hr := e_810_19
  linear_combination hr

theorem publicBatchWrapper86_f15863 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 811 3) = a (.wire 70 3) * a (.virt 13770) := by
  have c49983 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c49984 := (publicBatchWrapper86_copies1562 a h).1
  have c49985 := (publicBatchWrapper86_copies1562 a h).2.1
  have e_811_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row811 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_811_0
  simp only [← c49983, ← c49984, ← c49985] at e_811_0
  have hr := e_811_0
  linear_combination hr

theorem publicBatchWrapper86_f15864 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 811 7) = a (.wire 70 3) * a (.virt 13771) := by
  have c49986 := (publicBatchWrapper86_copies1562 a h).2.2.1
  have c49987 := (publicBatchWrapper86_copies1562 a h).2.2.2.1
  have c49988 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.1
  have e_811_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row811 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_811_1
  simp only [← c49986, ← c49987, ← c49988] at e_811_1
  have hr := e_811_1
  linear_combination hr

theorem publicBatchWrapper86_f15865 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 811 11) = a (.wire 70 3) * a (.virt 13772) := by
  have c49989 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.1
  have c49990 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.1
  have c49991 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.1
  have e_811_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row811 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_811_2
  simp only [← c49989, ← c49990, ← c49991] at e_811_2
  have hr := e_811_2
  linear_combination hr

theorem publicBatchWrapper86_f15866 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 811 15) = a (.wire 70 3) * a (.virt 13773) := by
  have c49992 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.1
  have c49993 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.2.1
  have c49994 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_811_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row811 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_811_3
  simp only [← c49992, ← c49993, ← c49994] at e_811_3
  have hr := e_811_3
  linear_combination hr

theorem publicBatchWrapper86_f15867 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 811 19) = a (.wire 70 3) * a (.virt 13774) := by
  have c49995 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c49996 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49997 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_811_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row811 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_811_4
  simp only [← c49995, ← c49996, ← c49997] at e_811_4
  have hr := e_811_4
  linear_combination hr

theorem publicBatchWrapper86_f15868 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 811 23) = a (.wire 70 3) * a (.virt 13775) := by
  have c49998 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49999 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50000 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_811_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row811 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_811_5
  simp only [← c49998, ← c49999, ← c50000] at e_811_5
  have hr := e_811_5
  linear_combination hr

theorem publicBatchWrapper86_f15869 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 811 27) = a (.wire 70 3) * a (.virt 13776) := by
  have c50001 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50002 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50003 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_811_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row811 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_811_6
  simp only [← c50001, ← c50002, ← c50003] at e_811_6
  have hr := e_811_6
  linear_combination hr

theorem publicBatchWrapper86_f15870 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 811 31) = a (.wire 70 3) * a (.virt 13777) := by
  have c50004 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50005 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50006 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_811_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row811 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_811_7
  simp only [← c50004, ← c50005, ← c50006] at e_811_7
  have hr := e_811_7
  linear_combination hr

theorem publicBatchWrapper86_f15871 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 811 35) = a (.wire 70 3) * a (.virt 13778) := by
  have c50007 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50008 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50009 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_811_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row811 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_811_8
  simp only [← c50007, ← c50008, ← c50009] at e_811_8
  have hr := e_811_8
  linear_combination hr

theorem publicBatchWrapper86_f15872 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 811 39) = a (.wire 70 3) * a (.virt 13779) := by
  have c50010 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50011 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50012 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_811_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row811 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_811_9
  simp only [← c50010, ← c50011, ← c50012] at e_811_9
  have hr := e_811_9
  linear_combination hr

theorem publicBatchWrapper86_f15873 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 811 43) = a (.wire 70 3) * a (.virt 13780) := by
  have c50013 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50014 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50015 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_811_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row811 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_811_10
  simp only [← c50013, ← c50014, ← c50015] at e_811_10
  have hr := e_811_10
  linear_combination hr

theorem publicBatchWrapper86_f15874 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 811 47) = a (.wire 70 3) * a (.virt 13781) := by
  have c50016 := (publicBatchWrapper86_copies1563 a h).1
  have c50017 := (publicBatchWrapper86_copies1563 a h).2.1
  have c50018 := (publicBatchWrapper86_copies1563 a h).2.2.1
  have e_811_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row811 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_811_11
  simp only [← c50016, ← c50017, ← c50018] at e_811_11
  have hr := e_811_11
  linear_combination hr

theorem publicBatchWrapper86_f15875 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 811 51) = a (.wire 70 3) * a (.virt 13782) := by
  have c50019 := (publicBatchWrapper86_copies1563 a h).2.2.2.1
  have c50020 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.1
  have c50021 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.1
  have e_811_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row811 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_811_12
  simp only [← c50019, ← c50020, ← c50021] at e_811_12
  have hr := e_811_12
  linear_combination hr

theorem publicBatchWrapper86_f15876 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 811 55) = a (.wire 70 3) * a (.virt 13783) := by
  have c50022 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.1
  have c50023 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.1
  have c50024 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.1
  have e_811_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row811 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_811_13
  simp only [← c50022, ← c50023, ← c50024] at e_811_13
  have hr := e_811_13
  linear_combination hr

theorem publicBatchWrapper86_f15877 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 811 59) = a (.wire 70 3) * a (.virt 13784) := by
  have c50025 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.2.1
  have c50026 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.2.2.1
  have c50027 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_811_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row811 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_811_14
  simp only [← c50025, ← c50026, ← c50027] at e_811_14
  have hr := e_811_14
  linear_combination hr

theorem publicBatchWrapper86_f15878 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 811 63) = a (.wire 70 3) * a (.virt 13785) := by
  have c50028 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50029 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50030 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_811_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row811 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_811_15
  simp only [← c50028, ← c50029, ← c50030] at e_811_15
  have hr := e_811_15
  linear_combination hr

theorem publicBatchWrapper86_f15879 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 811 67) = a (.wire 70 3) * a (.virt 13786) := by
  have c50031 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50032 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50033 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_811_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row811 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_811_16
  simp only [← c50031, ← c50032, ← c50033] at e_811_16
  have hr := e_811_16
  linear_combination hr

theorem publicBatchWrapper86_f15880 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 811 71) = a (.wire 70 3) * a (.virt 13787) := by
  have c50034 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50035 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50036 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_811_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row811 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_811_17
  simp only [← c50034, ← c50035, ← c50036] at e_811_17
  have hr := e_811_17
  linear_combination hr

theorem publicBatchWrapper86_f15881 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 811 75) = a (.wire 70 3) * a (.virt 13788) := by
  have c50037 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50038 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50039 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_811_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row811 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_811_18
  simp only [← c50037, ← c50038, ← c50039] at e_811_18
  have hr := e_811_18
  linear_combination hr

theorem publicBatchWrapper86_f15882 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 811 79) = a (.wire 70 3) * a (.virt 13789) := by
  have c50040 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50041 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50042 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_811_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row811 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_811_19
  simp only [← c50040, ← c50041, ← c50042] at e_811_19
  have hr := e_811_19
  linear_combination hr

theorem publicBatchWrapper86_f15883 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 812 3) = a (.wire 70 3) * a (.virt 13790) := by
  have c50043 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50044 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50045 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_812_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row812 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_812_0
  simp only [← c50043, ← c50044, ← c50045] at e_812_0
  have hr := e_812_0
  linear_combination hr

theorem publicBatchWrapper86_f15884 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 812 7) = a (.wire 70 3) * a (.virt 13791) := by
  have c50046 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50047 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c50048 := (publicBatchWrapper86_copies1564 a h).1
  have e_812_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row812 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_812_1
  simp only [← c50046, ← c50047, ← c50048] at e_812_1
  have hr := e_812_1
  linear_combination hr

theorem publicBatchWrapper86_f15885 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 812 11) = a (.wire 70 3) * a (.virt 13792) := by
  have c50049 := (publicBatchWrapper86_copies1564 a h).2.1
  have c50050 := (publicBatchWrapper86_copies1564 a h).2.2.1
  have c50051 := (publicBatchWrapper86_copies1564 a h).2.2.2.1
  have e_812_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row812 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_812_2
  simp only [← c50049, ← c50050, ← c50051] at e_812_2
  have hr := e_812_2
  linear_combination hr

theorem publicBatchWrapper86_f15886 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 812 15) = a (.wire 70 3) * a (.virt 13793) := by
  have c50052 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.1
  have c50053 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.1
  have c50054 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.1
  have e_812_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row812 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_812_3
  simp only [← c50052, ← c50053, ← c50054] at e_812_3
  have hr := e_812_3
  linear_combination hr

theorem publicBatchWrapper86_f15887 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 812 19) = a (.wire 70 3) * a (.virt 13794) := by
  have c50055 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.1
  have c50056 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.1
  have c50057 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.2.1
  have e_812_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row812 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_812_4
  simp only [← c50055, ← c50056, ← c50057] at e_812_4
  have hr := e_812_4
  linear_combination hr

theorem publicBatchWrapper86_f15888 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 812 23) = a (.wire 70 3) * a (.virt 13795) := by
  have c50058 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.2.2.1
  have c50059 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c50060 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_812_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row812 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_812_5
  simp only [← c50058, ← c50059, ← c50060] at e_812_5
  have hr := e_812_5
  linear_combination hr

theorem publicBatchWrapper86_f15889 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 812 27) = a (.wire 70 3) * a (.virt 13796) := by
  have c50061 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50062 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50063 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_812_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row812 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_812_6
  simp only [← c50061, ← c50062, ← c50063] at e_812_6
  have hr := e_812_6
  linear_combination hr

theorem publicBatchWrapper86_f15890 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 812 31) = a (.wire 70 3) * a (.virt 13797) := by
  have c50064 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50065 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50066 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_812_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row812 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_812_7
  simp only [← c50064, ← c50065, ← c50066] at e_812_7
  have hr := e_812_7
  linear_combination hr

theorem publicBatchWrapper86_f15891 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 812 35) = a (.wire 70 3) * a (.virt 13798) := by
  have c50067 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50068 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50069 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_812_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row812 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_812_8
  simp only [← c50067, ← c50068, ← c50069] at e_812_8
  have hr := e_812_8
  linear_combination hr

theorem publicBatchWrapper86_f15892 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 812 39) = a (.wire 70 3) * a (.virt 13799) := by
  have c50070 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50071 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50072 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_812_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row812 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_812_9
  simp only [← c50070, ← c50071, ← c50072] at e_812_9
  have hr := e_812_9
  linear_combination hr

theorem publicBatchWrapper86_f15893 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 812 43) = a (.wire 70 3) * a (.virt 13800) := by
  have c50073 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50074 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50075 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_812_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row812 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_812_10
  simp only [← c50073, ← c50074, ← c50075] at e_812_10
  have hr := e_812_10
  linear_combination hr

theorem publicBatchWrapper86_f15894 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 812 47) = a (.wire 70 3) * a (.virt 13801) := by
  have c50076 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50077 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50078 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_812_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row812 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_812_11
  simp only [← c50076, ← c50077, ← c50078] at e_812_11
  have hr := e_812_11
  linear_combination hr

theorem publicBatchWrapper86_f15895 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 812 51) = a (.wire 70 39) * a (.virt 13970) := by
  have c50079 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c50080 := (publicBatchWrapper86_copies1565 a h).1
  have c50081 := (publicBatchWrapper86_copies1565 a h).2.1
  have e_812_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row812 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_812_12
  simp only [← c50079, ← c50080, ← c50081] at e_812_12
  have hr := e_812_12
  linear_combination hr

theorem publicBatchWrapper86_f15896 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 812 55) = a (.wire 70 39) * a (.virt 13971) := by
  have c50082 := (publicBatchWrapper86_copies1565 a h).2.2.1
  have c50083 := (publicBatchWrapper86_copies1565 a h).2.2.2.1
  have c50084 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.1
  have e_812_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row812 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_812_13
  simp only [← c50082, ← c50083, ← c50084] at e_812_13
  have hr := e_812_13
  linear_combination hr

theorem publicBatchWrapper86_f15897 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 812 59) = a (.wire 70 39) * a (.virt 13972) := by
  have c50085 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.1
  have c50086 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.1
  have c50087 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.1
  have e_812_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row812 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_812_14
  simp only [← c50085, ← c50086, ← c50087] at e_812_14
  have hr := e_812_14
  linear_combination hr

theorem publicBatchWrapper86_f15898 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 812 63) = a (.wire 70 39) * a (.virt 13973) := by
  have c50088 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.1
  have c50089 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.2.1
  have c50090 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_812_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row812 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_812_15
  simp only [← c50088, ← c50089, ← c50090] at e_812_15
  have hr := e_812_15
  linear_combination hr

theorem publicBatchWrapper86_f15899 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 812 67) = a (.wire 70 39) * a (.virt 13974) := by
  have c50091 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c50092 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50093 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_812_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row812 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_812_16
  simp only [← c50091, ← c50092, ← c50093] at e_812_16
  have hr := e_812_16
  linear_combination hr

theorem publicBatchWrapper86_f15900 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 812 71) = a (.wire 70 39) * a (.virt 13975) := by
  have c50094 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50095 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50096 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_812_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row812 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_812_17
  simp only [← c50094, ← c50095, ← c50096] at e_812_17
  have hr := e_812_17
  linear_combination hr

theorem publicBatchWrapper86_f15901 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 812 75) = a (.wire 70 39) * a (.virt 13976) := by
  have c50097 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50098 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50099 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_812_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row812 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_812_18
  simp only [← c50097, ← c50098, ← c50099] at e_812_18
  have hr := e_812_18
  linear_combination hr

theorem publicBatchWrapper86_f15902 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 812 79) = a (.wire 70 39) * a (.virt 13977) := by
  have c50100 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50101 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50102 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_812_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row812 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_812_19
  simp only [← c50100, ← c50101, ← c50102] at e_812_19
  have hr := e_812_19
  linear_combination hr

theorem publicBatchWrapper86_f15903 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 813 3) = a (.wire 70 39) * a (.virt 13978) := by
  have c50103 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50104 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50105 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_813_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row813 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_813_0
  simp only [← c50103, ← c50104, ← c50105] at e_813_0
  have hr := e_813_0
  linear_combination hr

theorem publicBatchWrapper86_f15904 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 813 7) = a (.wire 70 39) * a (.virt 13979) := by
  have c50106 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50107 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50108 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_813_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row813 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_813_1
  simp only [← c50106, ← c50107, ← c50108] at e_813_1
  have hr := e_813_1
  linear_combination hr

theorem publicBatchWrapper86_f15905 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 813 11) = a (.wire 70 39) * a (.virt 13980) := by
  have c50109 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50110 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50111 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_813_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row813 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_813_2
  simp only [← c50109, ← c50110, ← c50111] at e_813_2
  have hr := e_813_2
  linear_combination hr

theorem publicBatchWrapper86_f15906 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 813 15) = a (.wire 70 39) * a (.virt 13981) := by
  have c50112 := (publicBatchWrapper86_copies1566 a h).1
  have c50113 := (publicBatchWrapper86_copies1566 a h).2.1
  have c50114 := (publicBatchWrapper86_copies1566 a h).2.2.1
  have e_813_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row813 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_813_3
  simp only [← c50112, ← c50113, ← c50114] at e_813_3
  have hr := e_813_3
  linear_combination hr

theorem publicBatchWrapper86_f15907 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 813 19) = a (.wire 70 39) * a (.virt 13982) := by
  have c50115 := (publicBatchWrapper86_copies1566 a h).2.2.2.1
  have c50116 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.1
  have c50117 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.1
  have e_813_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row813 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_813_4
  simp only [← c50115, ← c50116, ← c50117] at e_813_4
  have hr := e_813_4
  linear_combination hr

theorem publicBatchWrapper86_f15908 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 813 23) = a (.wire 70 39) * a (.virt 13983) := by
  have c50118 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.1
  have c50119 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.1
  have c50120 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.1
  have e_813_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row813 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_813_5
  simp only [← c50118, ← c50119, ← c50120] at e_813_5
  have hr := e_813_5
  linear_combination hr

theorem publicBatchWrapper86_f15909 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 813 27) = a (.wire 70 39) * a (.virt 13984) := by
  have c50121 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.2.1
  have c50122 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.2.2.1
  have c50123 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_813_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row813 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_813_6
  simp only [← c50121, ← c50122, ← c50123] at e_813_6
  have hr := e_813_6
  linear_combination hr

theorem publicBatchWrapper86_f15910 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 813 31) = a (.wire 70 39) * a (.virt 13985) := by
  have c50124 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50125 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50126 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_813_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row813 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_813_7
  simp only [← c50124, ← c50125, ← c50126] at e_813_7
  have hr := e_813_7
  linear_combination hr

theorem publicBatchWrapper86_f15911 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 813 35) = a (.wire 70 39) * a (.virt 13986) := by
  have c50127 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50128 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50129 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_813_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row813 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_813_8
  simp only [← c50127, ← c50128, ← c50129] at e_813_8
  have hr := e_813_8
  linear_combination hr

theorem publicBatchWrapper86_f15912 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 813 39) = a (.wire 70 39) * a (.virt 13987) := by
  have c50130 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50131 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50132 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_813_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row813 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_813_9
  simp only [← c50130, ← c50131, ← c50132] at e_813_9
  have hr := e_813_9
  linear_combination hr

theorem publicBatchWrapper86_f15913 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 813 43) = a (.wire 70 39) * a (.virt 13988) := by
  have c50133 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50134 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50135 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_813_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row813 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_813_10
  simp only [← c50133, ← c50134, ← c50135] at e_813_10
  have hr := e_813_10
  linear_combination hr

theorem publicBatchWrapper86_f15914 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 813 47) = a (.wire 70 39) * a (.virt 13989) := by
  have c50136 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50137 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50138 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_813_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row813 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_813_11
  simp only [← c50136, ← c50137, ← c50138] at e_813_11
  have hr := e_813_11
  linear_combination hr

theorem publicBatchWrapper86_f15915 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 813 51) = a (.wire 70 39) * a (.virt 13990) := by
  have c50139 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50140 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50141 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_813_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row813 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_813_12
  simp only [← c50139, ← c50140, ← c50141] at e_813_12
  have hr := e_813_12
  linear_combination hr

theorem publicBatchWrapper86_f15916 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 813 55) = a (.wire 70 39) * a (.virt 13991) := by
  have c50142 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50143 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c50144 := (publicBatchWrapper86_copies1567 a h).1
  have e_813_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row813 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_813_13
  simp only [← c50142, ← c50143, ← c50144] at e_813_13
  have hr := e_813_13
  linear_combination hr

theorem publicBatchWrapper86_f15917 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 813 59) = a (.wire 70 39) * a (.virt 13992) := by
  have c50145 := (publicBatchWrapper86_copies1567 a h).2.1
  have c50146 := (publicBatchWrapper86_copies1567 a h).2.2.1
  have c50147 := (publicBatchWrapper86_copies1567 a h).2.2.2.1
  have e_813_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row813 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_813_14
  simp only [← c50145, ← c50146, ← c50147] at e_813_14
  have hr := e_813_14
  linear_combination hr

theorem publicBatchWrapper86_f15918 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 813 63) = a (.wire 70 39) * a (.virt 13993) := by
  have c50148 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.1
  have c50149 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.1
  have c50150 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.1
  have e_813_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row813 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_813_15
  simp only [← c50148, ← c50149, ← c50150] at e_813_15
  have hr := e_813_15
  linear_combination hr

theorem publicBatchWrapper86_f15919 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 813 67) = a (.wire 70 39) * a (.virt 13994) := by
  have c50151 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.1
  have c50152 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.1
  have c50153 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.2.1
  have e_813_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row813 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_813_16
  simp only [← c50151, ← c50152, ← c50153] at e_813_16
  have hr := e_813_16
  linear_combination hr

theorem publicBatchWrapper86_f15920 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 813 71) = a (.wire 70 39) * a (.virt 13995) := by
  have c50154 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.2.2.1
  have c50155 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c50156 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_813_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row813 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_813_17
  simp only [← c50154, ← c50155, ← c50156] at e_813_17
  have hr := e_813_17
  linear_combination hr

theorem publicBatchWrapper86_f15921 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 813 75) = a (.wire 70 39) * a (.virt 13996) := by
  have c50157 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50158 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50159 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_813_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row813 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_813_18
  simp only [← c50157, ← c50158, ← c50159] at e_813_18
  have hr := e_813_18
  linear_combination hr

theorem publicBatchWrapper86_f15922 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 813 79) = a (.wire 70 39) * a (.virt 13997) := by
  have c50160 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50161 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50162 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_813_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row813 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_813_19
  simp only [← c50160, ← c50161, ← c50162] at e_813_19
  have hr := e_813_19
  linear_combination hr

theorem publicBatchWrapper86_f15923 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 814 3) = a (.wire 70 39) * a (.virt 13998) := by
  have c50163 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50164 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50165 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_814_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row814 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_814_0
  simp only [← c50163, ← c50164, ← c50165] at e_814_0
  have hr := e_814_0
  linear_combination hr

theorem publicBatchWrapper86_f15924 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 814 7) = a (.wire 70 39) * a (.virt 13999) := by
  have c50166 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50167 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50168 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_814_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row814 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_814_1
  simp only [← c50166, ← c50167, ← c50168] at e_814_1
  have hr := e_814_1
  linear_combination hr

theorem publicBatchWrapper86_f15925 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 814 11) = a (.wire 70 39) * a (.virt 14000) := by
  have c50169 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50170 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50171 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_814_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row814 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_814_2
  simp only [← c50169, ← c50170, ← c50171] at e_814_2
  have hr := e_814_2
  linear_combination hr

theorem publicBatchWrapper86_f15926 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 814 15) = a (.wire 70 39) * a (.virt 14001) := by
  have c50172 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50173 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50174 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_814_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row814 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_814_3
  simp only [← c50172, ← c50173, ← c50174] at e_814_3
  have hr := e_814_3
  linear_combination hr

theorem publicBatchWrapper86_f15927 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 814 19) = a (.wire 70 75) * a (.virt 14170) := by
  have c50175 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c50176 := (publicBatchWrapper86_copies1568 a h).1
  have c50177 := (publicBatchWrapper86_copies1568 a h).2.1
  have e_814_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row814 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_814_4
  simp only [← c50175, ← c50176, ← c50177] at e_814_4
  have hr := e_814_4
  linear_combination hr

theorem publicBatchWrapper86_f15928 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 814 23) = a (.wire 70 75) * a (.virt 14171) := by
  have c50178 := (publicBatchWrapper86_copies1568 a h).2.2.1
  have c50179 := (publicBatchWrapper86_copies1568 a h).2.2.2.1
  have c50180 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.1
  have e_814_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row814 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_814_5
  simp only [← c50178, ← c50179, ← c50180] at e_814_5
  have hr := e_814_5
  linear_combination hr

theorem publicBatchWrapper86_f15929 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 814 27) = a (.wire 70 75) * a (.virt 14172) := by
  have c50181 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.1
  have c50182 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.1
  have c50183 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.1
  have e_814_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row814 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_814_6
  simp only [← c50181, ← c50182, ← c50183] at e_814_6
  have hr := e_814_6
  linear_combination hr

theorem publicBatchWrapper86_f15930 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 814 31) = a (.wire 70 75) * a (.virt 14173) := by
  have c50184 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.1
  have c50185 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.2.1
  have c50186 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_814_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row814 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_814_7
  simp only [← c50184, ← c50185, ← c50186] at e_814_7
  have hr := e_814_7
  linear_combination hr

theorem publicBatchWrapper86_f15931 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 814 35) = a (.wire 70 75) * a (.virt 14174) := by
  have c50187 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c50188 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50189 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_814_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row814 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_814_8
  simp only [← c50187, ← c50188, ← c50189] at e_814_8
  have hr := e_814_8
  linear_combination hr

theorem publicBatchWrapper86_f15932 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 814 39) = a (.wire 70 75) * a (.virt 14175) := by
  have c50190 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50191 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50192 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_814_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row814 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_814_9
  simp only [← c50190, ← c50191, ← c50192] at e_814_9
  have hr := e_814_9
  linear_combination hr

theorem publicBatchWrapper86_f15933 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 814 43) = a (.wire 70 75) * a (.virt 14176) := by
  have c50193 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50194 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50195 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_814_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row814 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_814_10
  simp only [← c50193, ← c50194, ← c50195] at e_814_10
  have hr := e_814_10
  linear_combination hr

theorem publicBatchWrapper86_f15934 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 814 47) = a (.wire 70 75) * a (.virt 14177) := by
  have c50196 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50197 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50198 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_814_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row814 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_814_11
  simp only [← c50196, ← c50197, ← c50198] at e_814_11
  have hr := e_814_11
  linear_combination hr

theorem publicBatchWrapper86_f15935 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 814 51) = a (.wire 70 75) * a (.virt 14178) := by
  have c50199 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50200 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50201 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_814_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row814 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_814_12
  simp only [← c50199, ← c50200, ← c50201] at e_814_12
  have hr := e_814_12
  linear_combination hr

theorem publicBatchWrapper86_f15936 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 814 55) = a (.wire 70 75) * a (.virt 14179) := by
  have c50202 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50203 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50204 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_814_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row814 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_814_13
  simp only [← c50202, ← c50203, ← c50204] at e_814_13
  have hr := e_814_13
  linear_combination hr

theorem publicBatchWrapper86_f15937 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 814 59) = a (.wire 70 75) * a (.virt 14180) := by
  have c50205 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50206 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50207 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_814_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row814 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_814_14
  simp only [← c50205, ← c50206, ← c50207] at e_814_14
  have hr := e_814_14
  linear_combination hr

theorem publicBatchWrapper86_f15938 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 814 63) = a (.wire 70 75) * a (.virt 14181) := by
  have c50208 := (publicBatchWrapper86_copies1569 a h).1
  have c50209 := (publicBatchWrapper86_copies1569 a h).2.1
  have c50210 := (publicBatchWrapper86_copies1569 a h).2.2.1
  have e_814_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row814 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_814_15
  simp only [← c50208, ← c50209, ← c50210] at e_814_15
  have hr := e_814_15
  linear_combination hr

theorem publicBatchWrapper86_f15939 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 814 67) = a (.wire 70 75) * a (.virt 14182) := by
  have c50211 := (publicBatchWrapper86_copies1569 a h).2.2.2.1
  have c50212 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.1
  have c50213 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.1
  have e_814_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row814 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_814_16
  simp only [← c50211, ← c50212, ← c50213] at e_814_16
  have hr := e_814_16
  linear_combination hr

theorem publicBatchWrapper86_f15940 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 814 71) = a (.wire 70 75) * a (.virt 14183) := by
  have c50214 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.1
  have c50215 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.1
  have c50216 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.1
  have e_814_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row814 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_814_17
  simp only [← c50214, ← c50215, ← c50216] at e_814_17
  have hr := e_814_17
  linear_combination hr

theorem publicBatchWrapper86_f15941 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 814 75) = a (.wire 70 75) * a (.virt 14184) := by
  have c50217 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.2.1
  have c50218 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.2.2.1
  have c50219 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_814_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row814 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_814_18
  simp only [← c50217, ← c50218, ← c50219] at e_814_18
  have hr := e_814_18
  linear_combination hr

theorem publicBatchWrapper86_f15942 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 814 79) = a (.wire 70 75) * a (.virt 14185) := by
  have c50220 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50221 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50222 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_814_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row814 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_814_19
  simp only [← c50220, ← c50221, ← c50222] at e_814_19
  have hr := e_814_19
  linear_combination hr

theorem publicBatchWrapper86_f15943 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 815 3) = a (.wire 70 75) * a (.virt 14186) := by
  have c50223 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50224 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50225 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_815_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row815 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_815_0
  simp only [← c50223, ← c50224, ← c50225] at e_815_0
  have hr := e_815_0
  linear_combination hr

theorem publicBatchWrapper86_f15944 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 815 7) = a (.wire 70 75) * a (.virt 14187) := by
  have c50226 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50227 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50228 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_815_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row815 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_815_1
  simp only [← c50226, ← c50227, ← c50228] at e_815_1
  have hr := e_815_1
  linear_combination hr

theorem publicBatchWrapper86_f15945 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 815 11) = a (.wire 70 75) * a (.virt 14188) := by
  have c50229 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50230 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50231 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_815_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row815 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_815_2
  simp only [← c50229, ← c50230, ← c50231] at e_815_2
  have hr := e_815_2
  linear_combination hr

theorem publicBatchWrapper86_f15946 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 815 15) = a (.wire 70 75) * a (.virt 14189) := by
  have c50232 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50233 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50234 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_815_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row815 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_815_3
  simp only [← c50232, ← c50233, ← c50234] at e_815_3
  have hr := e_815_3
  linear_combination hr

theorem publicBatchWrapper86_f15947 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 815 19) = a (.wire 70 75) * a (.virt 14190) := by
  have c50235 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50236 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50237 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_815_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row815 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_815_4
  simp only [← c50235, ← c50236, ← c50237] at e_815_4
  have hr := e_815_4
  linear_combination hr

theorem publicBatchWrapper86_f15948 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 815 23) = a (.wire 70 75) * a (.virt 14191) := by
  have c50238 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50239 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c50240 := (publicBatchWrapper86_copies1570 a h).1
  have e_815_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row815 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_815_5
  simp only [← c50238, ← c50239, ← c50240] at e_815_5
  have hr := e_815_5
  linear_combination hr

theorem publicBatchWrapper86_f15949 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 815 27) = a (.wire 70 75) * a (.virt 14192) := by
  have c50241 := (publicBatchWrapper86_copies1570 a h).2.1
  have c50242 := (publicBatchWrapper86_copies1570 a h).2.2.1
  have c50243 := (publicBatchWrapper86_copies1570 a h).2.2.2.1
  have e_815_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row815 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_815_6
  simp only [← c50241, ← c50242, ← c50243] at e_815_6
  have hr := e_815_6
  linear_combination hr

theorem publicBatchWrapper86_f15950 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 815 31) = a (.wire 70 75) * a (.virt 14193) := by
  have c50244 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.1
  have c50245 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.1
  have c50246 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.1
  have e_815_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row815 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_815_7
  simp only [← c50244, ← c50245, ← c50246] at e_815_7
  have hr := e_815_7
  linear_combination hr

theorem publicBatchWrapper86_f15951 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 815 35) = a (.wire 70 75) * a (.virt 14194) := by
  have c50247 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.1
  have c50248 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.1
  have c50249 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.2.1
  have e_815_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row815 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_815_8
  simp only [← c50247, ← c50248, ← c50249] at e_815_8
  have hr := e_815_8
  linear_combination hr

theorem publicBatchWrapper86_f15952 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 815 39) = a (.wire 70 75) * a (.virt 14195) := by
  have c50250 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.2.2.1
  have c50251 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c50252 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_815_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row815 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_815_9
  simp only [← c50250, ← c50251, ← c50252] at e_815_9
  have hr := e_815_9
  linear_combination hr

theorem publicBatchWrapper86_f15953 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 815 43) = a (.wire 70 75) * a (.virt 14196) := by
  have c50253 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50254 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50255 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_815_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row815 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_815_10
  simp only [← c50253, ← c50254, ← c50255] at e_815_10
  have hr := e_815_10
  linear_combination hr

theorem publicBatchWrapper86_f15954 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 815 47) = a (.wire 70 75) * a (.virt 14197) := by
  have c50256 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50257 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50258 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_815_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row815 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_815_11
  simp only [← c50256, ← c50257, ← c50258] at e_815_11
  have hr := e_815_11
  linear_combination hr

theorem publicBatchWrapper86_f15955 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 815 51) = a (.wire 70 75) * a (.virt 14198) := by
  have c50259 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50260 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50261 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_815_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row815 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_815_12
  simp only [← c50259, ← c50260, ← c50261] at e_815_12
  have hr := e_815_12
  linear_combination hr

theorem publicBatchWrapper86_f15956 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 815 55) = a (.wire 70 75) * a (.virt 14199) := by
  have c50262 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50263 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50264 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_815_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row815 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_815_13
  simp only [← c50262, ← c50263, ← c50264] at e_815_13
  have hr := e_815_13
  linear_combination hr

theorem publicBatchWrapper86_f15957 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 815 59) = a (.wire 70 75) * a (.virt 14200) := by
  have c50265 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50266 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50267 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_815_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row815 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_815_14
  simp only [← c50265, ← c50266, ← c50267] at e_815_14
  have hr := e_815_14
  linear_combination hr

theorem publicBatchWrapper86_f15958 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 815 63) = a (.wire 70 75) * a (.virt 14201) := by
  have c50268 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50269 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50270 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_815_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row815 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_815_15
  simp only [← c50268, ← c50269, ← c50270] at e_815_15
  have hr := e_815_15
  linear_combination hr

theorem publicBatchWrapper86_f15959 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 815 67) = a (.wire 72 31) * a (.virt 14370) := by
  have c50271 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c50272 := (publicBatchWrapper86_copies1571 a h).1
  have c50273 := (publicBatchWrapper86_copies1571 a h).2.1
  have e_815_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row815 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_815_16
  simp only [← c50271, ← c50272, ← c50273] at e_815_16
  have hr := e_815_16
  linear_combination hr

theorem publicBatchWrapper86_f15960 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 815 71) = a (.wire 72 31) * a (.virt 14371) := by
  have c50274 := (publicBatchWrapper86_copies1571 a h).2.2.1
  have c50275 := (publicBatchWrapper86_copies1571 a h).2.2.2.1
  have c50276 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.1
  have e_815_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row815 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_815_17
  simp only [← c50274, ← c50275, ← c50276] at e_815_17
  have hr := e_815_17
  linear_combination hr

theorem publicBatchWrapper86_f15961 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 815 75) = a (.wire 72 31) * a (.virt 14372) := by
  have c50277 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.1
  have c50278 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.1
  have c50279 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.1
  have e_815_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row815 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_815_18
  simp only [← c50277, ← c50278, ← c50279] at e_815_18
  have hr := e_815_18
  linear_combination hr

theorem publicBatchWrapper86_f15962 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 815 79) = a (.wire 72 31) * a (.virt 14373) := by
  have c50280 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.1
  have c50281 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.2.1
  have c50282 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_815_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row815 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_815_19
  simp only [← c50280, ← c50281, ← c50282] at e_815_19
  have hr := e_815_19
  linear_combination hr

theorem publicBatchWrapper86_f15963 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 816 3) = a (.wire 72 31) * a (.virt 14374) := by
  have c50283 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c50284 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50285 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_816_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row816 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_816_0
  simp only [← c50283, ← c50284, ← c50285] at e_816_0
  have hr := e_816_0
  linear_combination hr

theorem publicBatchWrapper86_f15964 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 816 7) = a (.wire 72 31) * a (.virt 14375) := by
  have c50286 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50287 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50288 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_816_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row816 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_816_1
  simp only [← c50286, ← c50287, ← c50288] at e_816_1
  have hr := e_816_1
  linear_combination hr

theorem publicBatchWrapper86_f15965 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 816 11) = a (.wire 72 31) * a (.virt 14376) := by
  have c50289 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50290 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50291 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_816_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row816 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_816_2
  simp only [← c50289, ← c50290, ← c50291] at e_816_2
  have hr := e_816_2
  linear_combination hr

theorem publicBatchWrapper86_f15966 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 816 15) = a (.wire 72 31) * a (.virt 14377) := by
  have c50292 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50293 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50294 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_816_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row816 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_816_3
  simp only [← c50292, ← c50293, ← c50294] at e_816_3
  have hr := e_816_3
  linear_combination hr

theorem publicBatchWrapper86_f15967 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 816 19) = a (.wire 72 31) * a (.virt 14378) := by
  have c50295 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50296 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50297 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_816_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row816 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_816_4
  simp only [← c50295, ← c50296, ← c50297] at e_816_4
  have hr := e_816_4
  linear_combination hr

theorem publicBatchWrapper86_f15968 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 816 23) = a (.wire 72 31) * a (.virt 14379) := by
  have c50298 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50299 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50300 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_816_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row816 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_816_5
  simp only [← c50298, ← c50299, ← c50300] at e_816_5
  have hr := e_816_5
  linear_combination hr

theorem publicBatchWrapper86_f15969 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 816 27) = a (.wire 72 31) * a (.virt 14380) := by
  have c50301 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50302 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50303 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_816_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row816 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_816_6
  simp only [← c50301, ← c50302, ← c50303] at e_816_6
  have hr := e_816_6
  linear_combination hr

theorem publicBatchWrapper86_f15970 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 816 31) = a (.wire 72 31) * a (.virt 14381) := by
  have c50304 := (publicBatchWrapper86_copies1572 a h).1
  have c50305 := (publicBatchWrapper86_copies1572 a h).2.1
  have c50306 := (publicBatchWrapper86_copies1572 a h).2.2.1
  have e_816_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row816 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_816_7
  simp only [← c50304, ← c50305, ← c50306] at e_816_7
  have hr := e_816_7
  linear_combination hr

theorem publicBatchWrapper86_f15971 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 816 35) = a (.wire 72 31) * a (.virt 14382) := by
  have c50307 := (publicBatchWrapper86_copies1572 a h).2.2.2.1
  have c50308 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.1
  have c50309 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.1
  have e_816_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row816 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_816_8
  simp only [← c50307, ← c50308, ← c50309] at e_816_8
  have hr := e_816_8
  linear_combination hr

theorem publicBatchWrapper86_f15972 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 816 39) = a (.wire 72 31) * a (.virt 14383) := by
  have c50310 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.1
  have c50311 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.1
  have c50312 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.1
  have e_816_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row816 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_816_9
  simp only [← c50310, ← c50311, ← c50312] at e_816_9
  have hr := e_816_9
  linear_combination hr

theorem publicBatchWrapper86_f15973 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 816 43) = a (.wire 72 31) * a (.virt 14384) := by
  have c50313 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.2.1
  have c50314 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.2.2.1
  have c50315 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_816_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row816 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_816_10
  simp only [← c50313, ← c50314, ← c50315] at e_816_10
  have hr := e_816_10
  linear_combination hr

theorem publicBatchWrapper86_f15974 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 816 47) = a (.wire 72 31) * a (.virt 14385) := by
  have c50316 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50317 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50318 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_816_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row816 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_816_11
  simp only [← c50316, ← c50317, ← c50318] at e_816_11
  have hr := e_816_11
  linear_combination hr

theorem publicBatchWrapper86_f15975 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 816 51) = a (.wire 72 31) * a (.virt 14386) := by
  have c50319 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50320 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50321 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_816_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row816 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_816_12
  simp only [← c50319, ← c50320, ← c50321] at e_816_12
  have hr := e_816_12
  linear_combination hr

theorem publicBatchWrapper86_f15976 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 816 55) = a (.wire 72 31) * a (.virt 14387) := by
  have c50322 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50323 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50324 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_816_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row816 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_816_13
  simp only [← c50322, ← c50323, ← c50324] at e_816_13
  have hr := e_816_13
  linear_combination hr

theorem publicBatchWrapper86_f15977 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 816 59) = a (.wire 72 31) * a (.virt 14388) := by
  have c50325 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50326 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50327 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_816_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row816 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_816_14
  simp only [← c50325, ← c50326, ← c50327] at e_816_14
  have hr := e_816_14
  linear_combination hr

theorem publicBatchWrapper86_f15978 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 816 63) = a (.wire 72 31) * a (.virt 14389) := by
  have c50328 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50329 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50330 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_816_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row816 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_816_15
  simp only [← c50328, ← c50329, ← c50330] at e_816_15
  have hr := e_816_15
  linear_combination hr

theorem publicBatchWrapper86_f15979 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 816 67) = a (.wire 72 31) * a (.virt 14390) := by
  have c50331 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50332 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50333 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_816_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row816 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_816_16
  simp only [← c50331, ← c50332, ← c50333] at e_816_16
  have hr := e_816_16
  linear_combination hr

theorem publicBatchWrapper86_f15980 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 816 71) = a (.wire 72 31) * a (.virt 14391) := by
  have c50334 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50335 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c50336 := (publicBatchWrapper86_copies1573 a h).1
  have e_816_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row816 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_816_17
  simp only [← c50334, ← c50335, ← c50336] at e_816_17
  have hr := e_816_17
  linear_combination hr

theorem publicBatchWrapper86_f15981 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 816 75) = a (.wire 72 31) * a (.virt 14392) := by
  have c50337 := (publicBatchWrapper86_copies1573 a h).2.1
  have c50338 := (publicBatchWrapper86_copies1573 a h).2.2.1
  have c50339 := (publicBatchWrapper86_copies1573 a h).2.2.2.1
  have e_816_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row816 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_816_18
  simp only [← c50337, ← c50338, ← c50339] at e_816_18
  have hr := e_816_18
  linear_combination hr

theorem publicBatchWrapper86_f15982 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 816 79) = a (.wire 72 31) * a (.virt 14393) := by
  have c50340 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.1
  have c50341 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.1
  have c50342 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.1
  have e_816_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row816 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_816_19
  simp only [← c50340, ← c50341, ← c50342] at e_816_19
  have hr := e_816_19
  linear_combination hr

theorem publicBatchWrapper86_f15983 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 817 3) = a (.wire 72 31) * a (.virt 14394) := by
  have c50343 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.1
  have c50344 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.1
  have c50345 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.2.1
  have e_817_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row817 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_817_0
  simp only [← c50343, ← c50344, ← c50345] at e_817_0
  have hr := e_817_0
  linear_combination hr

theorem publicBatchWrapper86_f15984 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 817 7) = a (.wire 72 31) * a (.virt 14395) := by
  have c50346 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.2.2.1
  have c50347 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c50348 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_817_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row817 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_817_1
  simp only [← c50346, ← c50347, ← c50348] at e_817_1
  have hr := e_817_1
  linear_combination hr

theorem publicBatchWrapper86_f15985 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 817 11) = a (.wire 72 31) * a (.virt 14396) := by
  have c50349 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50350 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50351 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_817_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row817 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_817_2
  simp only [← c50349, ← c50350, ← c50351] at e_817_2
  have hr := e_817_2
  linear_combination hr

theorem publicBatchWrapper86_f15986 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 817 15) = a (.wire 72 31) * a (.virt 14397) := by
  have c50352 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50353 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50354 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_817_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row817 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_817_3
  simp only [← c50352, ← c50353, ← c50354] at e_817_3
  have hr := e_817_3
  linear_combination hr

theorem publicBatchWrapper86_f15987 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 817 19) = a (.wire 72 31) * a (.virt 14398) := by
  have c50355 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50356 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50357 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_817_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row817 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_817_4
  simp only [← c50355, ← c50356, ← c50357] at e_817_4
  have hr := e_817_4
  linear_combination hr

theorem publicBatchWrapper86_f15988 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 817 23) = a (.wire 72 31) * a (.virt 14399) := by
  have c50358 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50359 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50360 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_817_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row817 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_817_5
  simp only [← c50358, ← c50359, ← c50360] at e_817_5
  have hr := e_817_5
  linear_combination hr

theorem publicBatchWrapper86_f15989 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 817 27) = a (.wire 72 31) * a (.virt 14400) := by
  have c50361 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50362 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50363 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_817_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row817 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_817_6
  simp only [← c50361, ← c50362, ← c50363] at e_817_6
  have hr := e_817_6
  linear_combination hr

theorem publicBatchWrapper86_f15990 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 817 31) = a (.wire 72 31) * a (.virt 14401) := by
  have c50364 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50365 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50366 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_817_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row817 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_817_7
  simp only [← c50364, ← c50365, ← c50366] at e_817_7
  have hr := e_817_7
  linear_combination hr

theorem publicBatchWrapper86_f15991 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 817 35) = a (.wire 72 67) * a (.virt 14570) := by
  have c50367 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c50368 := (publicBatchWrapper86_copies1574 a h).1
  have c50369 := (publicBatchWrapper86_copies1574 a h).2.1
  have e_817_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row817 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_817_8
  simp only [← c50367, ← c50368, ← c50369] at e_817_8
  have hr := e_817_8
  linear_combination hr

theorem publicBatchWrapper86_f15992 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 817 39) = a (.wire 72 67) * a (.virt 14571) := by
  have c50370 := (publicBatchWrapper86_copies1574 a h).2.2.1
  have c50371 := (publicBatchWrapper86_copies1574 a h).2.2.2.1
  have c50372 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.1
  have e_817_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row817 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_817_9
  simp only [← c50370, ← c50371, ← c50372] at e_817_9
  have hr := e_817_9
  linear_combination hr

theorem publicBatchWrapper86_f15993 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 817 43) = a (.wire 72 67) * a (.virt 14572) := by
  have c50373 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.1
  have c50374 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.1
  have c50375 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.1
  have e_817_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row817 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_817_10
  simp only [← c50373, ← c50374, ← c50375] at e_817_10
  have hr := e_817_10
  linear_combination hr

theorem publicBatchWrapper86_f15994 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 817 47) = a (.wire 72 67) * a (.virt 14573) := by
  have c50376 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.1
  have c50377 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.2.1
  have c50378 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_817_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row817 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_817_11
  simp only [← c50376, ← c50377, ← c50378] at e_817_11
  have hr := e_817_11
  linear_combination hr

theorem publicBatchWrapper86_f15995 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 817 51) = a (.wire 72 67) * a (.virt 14574) := by
  have c50379 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c50380 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50381 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_817_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row817 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_817_12
  simp only [← c50379, ← c50380, ← c50381] at e_817_12
  have hr := e_817_12
  linear_combination hr

theorem publicBatchWrapper86_f15996 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 817 55) = a (.wire 72 67) * a (.virt 14575) := by
  have c50382 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50383 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50384 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_817_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row817 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_817_13
  simp only [← c50382, ← c50383, ← c50384] at e_817_13
  have hr := e_817_13
  linear_combination hr

theorem publicBatchWrapper86_f15997 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 817 59) = a (.wire 72 67) * a (.virt 14576) := by
  have c50385 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50386 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50387 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_817_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row817 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_817_14
  simp only [← c50385, ← c50386, ← c50387] at e_817_14
  have hr := e_817_14
  linear_combination hr

theorem publicBatchWrapper86_f15998 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 817 63) = a (.wire 72 67) * a (.virt 14577) := by
  have c50388 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50389 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50390 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_817_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row817 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_817_15
  simp only [← c50388, ← c50389, ← c50390] at e_817_15
  have hr := e_817_15
  linear_combination hr

theorem publicBatchWrapper86_f15999 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 817 67) = a (.wire 72 67) * a (.virt 14578) := by
  have c50391 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50392 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50393 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_817_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row817 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_817_16
  simp only [← c50391, ← c50392, ← c50393] at e_817_16
  have hr := e_817_16
  linear_combination hr

theorem publicBatchWrapper86_f16000 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 817 71) = a (.wire 72 67) * a (.virt 14579) := by
  have c50394 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50395 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50396 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_817_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row817 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_817_17
  simp only [← c50394, ← c50395, ← c50396] at e_817_17
  have hr := e_817_17
  linear_combination hr

theorem publicBatchWrapper86_f16001 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 817 75) = a (.wire 72 67) * a (.virt 14580) := by
  have c50397 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50398 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50399 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_817_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row817 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_817_18
  simp only [← c50397, ← c50398, ← c50399] at e_817_18
  have hr := e_817_18
  linear_combination hr

theorem publicBatchWrapper86_f16002 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 817 79) = a (.wire 72 67) * a (.virt 14581) := by
  have c50400 := (publicBatchWrapper86_copies1575 a h).1
  have c50401 := (publicBatchWrapper86_copies1575 a h).2.1
  have c50402 := (publicBatchWrapper86_copies1575 a h).2.2.1
  have e_817_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row817 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_817_19
  simp only [← c50400, ← c50401, ← c50402] at e_817_19
  have hr := e_817_19
  linear_combination hr

theorem publicBatchWrapper86_f16003 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 818 3) = a (.wire 72 67) * a (.virt 14582) := by
  have c50403 := (publicBatchWrapper86_copies1575 a h).2.2.2.1
  have c50404 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.1
  have c50405 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.1
  have e_818_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row818 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_818_0
  simp only [← c50403, ← c50404, ← c50405] at e_818_0
  have hr := e_818_0
  linear_combination hr

theorem publicBatchWrapper86_f16004 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 818 7) = a (.wire 72 67) * a (.virt 14583) := by
  have c50406 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.1
  have c50407 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.1
  have c50408 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.1
  have e_818_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row818 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_818_1
  simp only [← c50406, ← c50407, ← c50408] at e_818_1
  have hr := e_818_1
  linear_combination hr

theorem publicBatchWrapper86_f16005 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 818 11) = a (.wire 72 67) * a (.virt 14584) := by
  have c50409 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.2.1
  have c50410 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.2.2.1
  have c50411 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_818_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row818 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_818_2
  simp only [← c50409, ← c50410, ← c50411] at e_818_2
  have hr := e_818_2
  linear_combination hr

theorem publicBatchWrapper86_f16006 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 818 15) = a (.wire 72 67) * a (.virt 14585) := by
  have c50412 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50413 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50414 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_818_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row818 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_818_3
  simp only [← c50412, ← c50413, ← c50414] at e_818_3
  have hr := e_818_3
  linear_combination hr

theorem publicBatchWrapper86_f16007 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 818 19) = a (.wire 72 67) * a (.virt 14586) := by
  have c50415 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50416 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50417 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_818_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row818 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_818_4
  simp only [← c50415, ← c50416, ← c50417] at e_818_4
  have hr := e_818_4
  linear_combination hr

theorem publicBatchWrapper86_f16008 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 818 23) = a (.wire 72 67) * a (.virt 14587) := by
  have c50418 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50419 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50420 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_818_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row818 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_818_5
  simp only [← c50418, ← c50419, ← c50420] at e_818_5
  have hr := e_818_5
  linear_combination hr

theorem publicBatchWrapper86_f16009 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 818 27) = a (.wire 72 67) * a (.virt 14588) := by
  have c50421 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50422 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50423 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_818_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row818 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_818_6
  simp only [← c50421, ← c50422, ← c50423] at e_818_6
  have hr := e_818_6
  linear_combination hr

theorem publicBatchWrapper86_f16010 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 818 31) = a (.wire 72 67) * a (.virt 14589) := by
  have c50424 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50425 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50426 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_818_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row818 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_818_7
  simp only [← c50424, ← c50425, ← c50426] at e_818_7
  have hr := e_818_7
  linear_combination hr

theorem publicBatchWrapper86_f16011 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 818 35) = a (.wire 72 67) * a (.virt 14590) := by
  have c50427 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50428 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50429 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_818_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row818 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_818_8
  simp only [← c50427, ← c50428, ← c50429] at e_818_8
  have hr := e_818_8
  linear_combination hr

theorem publicBatchWrapper86_f16012 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 818 39) = a (.wire 72 67) * a (.virt 14591) := by
  have c50430 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50431 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c50432 := (publicBatchWrapper86_copies1576 a h).1
  have e_818_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row818 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_818_9
  simp only [← c50430, ← c50431, ← c50432] at e_818_9
  have hr := e_818_9
  linear_combination hr

theorem publicBatchWrapper86_f16013 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 818 43) = a (.wire 72 67) * a (.virt 14592) := by
  have c50433 := (publicBatchWrapper86_copies1576 a h).2.1
  have c50434 := (publicBatchWrapper86_copies1576 a h).2.2.1
  have c50435 := (publicBatchWrapper86_copies1576 a h).2.2.2.1
  have e_818_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row818 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_818_10
  simp only [← c50433, ← c50434, ← c50435] at e_818_10
  have hr := e_818_10
  linear_combination hr

theorem publicBatchWrapper86_f16014 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 818 47) = a (.wire 72 67) * a (.virt 14593) := by
  have c50436 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.1
  have c50437 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.1
  have c50438 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.1
  have e_818_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row818 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_818_11
  simp only [← c50436, ← c50437, ← c50438] at e_818_11
  have hr := e_818_11
  linear_combination hr

theorem publicBatchWrapper86_f16015 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 818 51) = a (.wire 72 67) * a (.virt 14594) := by
  have c50439 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.1
  have c50440 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.1
  have c50441 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.2.1
  have e_818_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row818 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_818_12
  simp only [← c50439, ← c50440, ← c50441] at e_818_12
  have hr := e_818_12
  linear_combination hr

theorem publicBatchWrapper86_f16016 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 818 55) = a (.wire 72 67) * a (.virt 14595) := by
  have c50442 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.2.2.1
  have c50443 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c50444 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_818_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row818 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_818_13
  simp only [← c50442, ← c50443, ← c50444] at e_818_13
  have hr := e_818_13
  linear_combination hr

theorem publicBatchWrapper86_f16017 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 818 59) = a (.wire 72 67) * a (.virt 14596) := by
  have c50445 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50446 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50447 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_818_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row818 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_818_14
  simp only [← c50445, ← c50446, ← c50447] at e_818_14
  have hr := e_818_14
  linear_combination hr

theorem publicBatchWrapper86_f16018 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 818 63) = a (.wire 72 67) * a (.virt 14597) := by
  have c50448 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50449 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50450 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_818_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row818 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_818_15
  simp only [← c50448, ← c50449, ← c50450] at e_818_15
  have hr := e_818_15
  linear_combination hr

theorem publicBatchWrapper86_f16019 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 818 67) = a (.wire 72 67) * a (.virt 14598) := by
  have c50451 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50452 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50453 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_818_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row818 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_818_16
  simp only [← c50451, ← c50452, ← c50453] at e_818_16
  have hr := e_818_16
  linear_combination hr

theorem publicBatchWrapper86_f16020 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 818 71) = a (.wire 72 67) * a (.virt 14599) := by
  have c50454 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50455 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50456 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_818_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row818 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_818_17
  simp only [← c50454, ← c50455, ← c50456] at e_818_17
  have hr := e_818_17
  linear_combination hr

theorem publicBatchWrapper86_f16021 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 818 75) = a (.wire 72 67) * a (.virt 14600) := by
  have c50457 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50458 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50459 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_818_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row818 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_818_18
  simp only [← c50457, ← c50458, ← c50459] at e_818_18
  have hr := e_818_18
  linear_combination hr

theorem publicBatchWrapper86_f16022 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 818 79) = a (.wire 72 67) * a (.virt 14601) := by
  have c50460 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50461 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50462 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_818_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row818 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_818_19
  simp only [← c50460, ← c50461, ← c50462] at e_818_19
  have hr := e_818_19
  linear_combination hr

theorem publicBatchWrapper86_f16023 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 819 3) = a (.wire 75 23) * a (.virt 14770) := by
  have c50463 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c50464 := (publicBatchWrapper86_copies1577 a h).1
  have c50465 := (publicBatchWrapper86_copies1577 a h).2.1
  have e_819_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row819 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_819_0
  simp only [← c50463, ← c50464, ← c50465] at e_819_0
  have hr := e_819_0
  linear_combination hr

theorem publicBatchWrapper86_f16024 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 819 7) = a (.wire 75 23) * a (.virt 14771) := by
  have c50466 := (publicBatchWrapper86_copies1577 a h).2.2.1
  have c50467 := (publicBatchWrapper86_copies1577 a h).2.2.2.1
  have c50468 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.1
  have e_819_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row819 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_819_1
  simp only [← c50466, ← c50467, ← c50468] at e_819_1
  have hr := e_819_1
  linear_combination hr

theorem publicBatchWrapper86_f16025 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 819 11) = a (.wire 75 23) * a (.virt 14772) := by
  have c50469 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.1
  have c50470 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.1
  have c50471 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.1
  have e_819_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row819 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_819_2
  simp only [← c50469, ← c50470, ← c50471] at e_819_2
  have hr := e_819_2
  linear_combination hr

theorem publicBatchWrapper86_f16026 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 819 15) = a (.wire 75 23) * a (.virt 14773) := by
  have c50472 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.1
  have c50473 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.2.1
  have c50474 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_819_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row819 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_819_3
  simp only [← c50472, ← c50473, ← c50474] at e_819_3
  have hr := e_819_3
  linear_combination hr

theorem publicBatchWrapper86_f16027 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 819 19) = a (.wire 75 23) * a (.virt 14774) := by
  have c50475 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c50476 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50477 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_819_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row819 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_819_4
  simp only [← c50475, ← c50476, ← c50477] at e_819_4
  have hr := e_819_4
  linear_combination hr

theorem publicBatchWrapper86_f16028 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 819 23) = a (.wire 75 23) * a (.virt 14775) := by
  have c50478 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50479 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50480 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_819_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row819 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_819_5
  simp only [← c50478, ← c50479, ← c50480] at e_819_5
  have hr := e_819_5
  linear_combination hr

theorem publicBatchWrapper86_f16029 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 819 27) = a (.wire 75 23) * a (.virt 14776) := by
  have c50481 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50482 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50483 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_819_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row819 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_819_6
  simp only [← c50481, ← c50482, ← c50483] at e_819_6
  have hr := e_819_6
  linear_combination hr

theorem publicBatchWrapper86_f16030 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 819 31) = a (.wire 75 23) * a (.virt 14777) := by
  have c50484 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50485 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50486 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_819_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row819 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_819_7
  simp only [← c50484, ← c50485, ← c50486] at e_819_7
  have hr := e_819_7
  linear_combination hr

theorem publicBatchWrapper86_f16031 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 819 35) = a (.wire 75 23) * a (.virt 14778) := by
  have c50487 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50488 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50489 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_819_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row819 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_819_8
  simp only [← c50487, ← c50488, ← c50489] at e_819_8
  have hr := e_819_8
  linear_combination hr

theorem publicBatchWrapper86_f16032 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 819 39) = a (.wire 75 23) * a (.virt 14779) := by
  have c50490 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50491 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50492 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_819_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row819 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_819_9
  simp only [← c50490, ← c50491, ← c50492] at e_819_9
  have hr := e_819_9
  linear_combination hr

theorem publicBatchWrapper86_f16033 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 819 43) = a (.wire 75 23) * a (.virt 14780) := by
  have c50493 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50494 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50495 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_819_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row819 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_819_10
  simp only [← c50493, ← c50494, ← c50495] at e_819_10
  have hr := e_819_10
  linear_combination hr

theorem publicBatchWrapper86_f16034 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 819 47) = a (.wire 75 23) * a (.virt 14781) := by
  have c50496 := (publicBatchWrapper86_copies1578 a h).1
  have c50497 := (publicBatchWrapper86_copies1578 a h).2.1
  have c50498 := (publicBatchWrapper86_copies1578 a h).2.2.1
  have e_819_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row819 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_819_11
  simp only [← c50496, ← c50497, ← c50498] at e_819_11
  have hr := e_819_11
  linear_combination hr

theorem publicBatchWrapper86_f16035 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 819 51) = a (.wire 75 23) * a (.virt 14782) := by
  have c50499 := (publicBatchWrapper86_copies1578 a h).2.2.2.1
  have c50500 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.1
  have c50501 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.1
  have e_819_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row819 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_819_12
  simp only [← c50499, ← c50500, ← c50501] at e_819_12
  have hr := e_819_12
  linear_combination hr

theorem publicBatchWrapper86_f16036 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 819 55) = a (.wire 75 23) * a (.virt 14783) := by
  have c50502 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.1
  have c50503 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.1
  have c50504 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.1
  have e_819_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row819 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_819_13
  simp only [← c50502, ← c50503, ← c50504] at e_819_13
  have hr := e_819_13
  linear_combination hr

theorem publicBatchWrapper86_f16037 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 819 59) = a (.wire 75 23) * a (.virt 14784) := by
  have c50505 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.2.1
  have c50506 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.2.2.1
  have c50507 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_819_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row819 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_819_14
  simp only [← c50505, ← c50506, ← c50507] at e_819_14
  have hr := e_819_14
  linear_combination hr

theorem publicBatchWrapper86_f16038 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 819 63) = a (.wire 75 23) * a (.virt 14785) := by
  have c50508 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50509 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50510 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_819_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row819 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_819_15
  simp only [← c50508, ← c50509, ← c50510] at e_819_15
  have hr := e_819_15
  linear_combination hr

theorem publicBatchWrapper86_f16039 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 819 67) = a (.wire 75 23) * a (.virt 14786) := by
  have c50511 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50512 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50513 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_819_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row819 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_819_16
  simp only [← c50511, ← c50512, ← c50513] at e_819_16
  have hr := e_819_16
  linear_combination hr

theorem publicBatchWrapper86_f16040 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 819 71) = a (.wire 75 23) * a (.virt 14787) := by
  have c50514 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50515 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50516 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_819_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row819 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_819_17
  simp only [← c50514, ← c50515, ← c50516] at e_819_17
  have hr := e_819_17
  linear_combination hr

theorem publicBatchWrapper86_f16041 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 819 75) = a (.wire 75 23) * a (.virt 14788) := by
  have c50517 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50518 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50519 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_819_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row819 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_819_18
  simp only [← c50517, ← c50518, ← c50519] at e_819_18
  have hr := e_819_18
  linear_combination hr

theorem publicBatchWrapper86_f16042 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 819 79) = a (.wire 75 23) * a (.virt 14789) := by
  have c50520 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50521 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50522 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_819_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row819 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_819_19
  simp only [← c50520, ← c50521, ← c50522] at e_819_19
  have hr := e_819_19
  linear_combination hr

theorem publicBatchWrapper86_f16043 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 820 3) = a (.wire 75 23) * a (.virt 14790) := by
  have c50523 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50524 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50525 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_820_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row820 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_820_0
  simp only [← c50523, ← c50524, ← c50525] at e_820_0
  have hr := e_820_0
  linear_combination hr

theorem publicBatchWrapper86_f16044 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 820 7) = a (.wire 75 23) * a (.virt 14791) := by
  have c50526 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50527 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c50528 := (publicBatchWrapper86_copies1579 a h).1
  have e_820_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row820 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_820_1
  simp only [← c50526, ← c50527, ← c50528] at e_820_1
  have hr := e_820_1
  linear_combination hr

theorem publicBatchWrapper86_f16045 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 820 11) = a (.wire 75 23) * a (.virt 14792) := by
  have c50529 := (publicBatchWrapper86_copies1579 a h).2.1
  have c50530 := (publicBatchWrapper86_copies1579 a h).2.2.1
  have c50531 := (publicBatchWrapper86_copies1579 a h).2.2.2.1
  have e_820_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row820 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_820_2
  simp only [← c50529, ← c50530, ← c50531] at e_820_2
  have hr := e_820_2
  linear_combination hr

theorem publicBatchWrapper86_f16046 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 820 15) = a (.wire 75 23) * a (.virt 14793) := by
  have c50532 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.1
  have c50533 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.1
  have c50534 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.1
  have e_820_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row820 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_820_3
  simp only [← c50532, ← c50533, ← c50534] at e_820_3
  have hr := e_820_3
  linear_combination hr

theorem publicBatchWrapper86_f16047 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 820 19) = a (.wire 75 23) * a (.virt 14794) := by
  have c50535 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.1
  have c50536 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.1
  have c50537 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.2.1
  have e_820_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row820 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_820_4
  simp only [← c50535, ← c50536, ← c50537] at e_820_4
  have hr := e_820_4
  linear_combination hr

theorem publicBatchWrapper86_f16048 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 820 23) = a (.wire 75 23) * a (.virt 14795) := by
  have c50538 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.2.2.1
  have c50539 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c50540 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_820_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row820 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_820_5
  simp only [← c50538, ← c50539, ← c50540] at e_820_5
  have hr := e_820_5
  linear_combination hr

theorem publicBatchWrapper86_f16049 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 820 27) = a (.wire 75 23) * a (.virt 14796) := by
  have c50541 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50542 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50543 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_820_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row820 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_820_6
  simp only [← c50541, ← c50542, ← c50543] at e_820_6
  have hr := e_820_6
  linear_combination hr

theorem publicBatchWrapper86_f16050 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 820 31) = a (.wire 75 23) * a (.virt 14797) := by
  have c50544 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50545 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50546 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_820_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row820 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_820_7
  simp only [← c50544, ← c50545, ← c50546] at e_820_7
  have hr := e_820_7
  linear_combination hr

theorem publicBatchWrapper86_f16051 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 820 35) = a (.wire 75 23) * a (.virt 14798) := by
  have c50547 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50548 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50549 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_820_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row820 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_820_8
  simp only [← c50547, ← c50548, ← c50549] at e_820_8
  have hr := e_820_8
  linear_combination hr

theorem publicBatchWrapper86_f16052 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 820 39) = a (.wire 75 23) * a (.virt 14799) := by
  have c50550 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50551 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50552 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_820_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row820 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_820_9
  simp only [← c50550, ← c50551, ← c50552] at e_820_9
  have hr := e_820_9
  linear_combination hr

theorem publicBatchWrapper86_f16053 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 820 43) = a (.wire 75 23) * a (.virt 14800) := by
  have c50553 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50554 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50555 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_820_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row820 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_820_10
  simp only [← c50553, ← c50554, ← c50555] at e_820_10
  have hr := e_820_10
  linear_combination hr

theorem publicBatchWrapper86_f16054 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 820 47) = a (.wire 75 23) * a (.virt 14801) := by
  have c50556 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50557 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50558 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_820_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row820 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_820_11
  simp only [← c50556, ← c50557, ← c50558] at e_820_11
  have hr := e_820_11
  linear_combination hr

theorem publicBatchWrapper86_f16055 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 820 51) = a (.wire 75 59) * a (.virt 14970) := by
  have c50559 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c50560 := (publicBatchWrapper86_copies1580 a h).1
  have c50561 := (publicBatchWrapper86_copies1580 a h).2.1
  have e_820_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row820 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_820_12
  simp only [← c50559, ← c50560, ← c50561] at e_820_12
  have hr := e_820_12
  linear_combination hr

theorem publicBatchWrapper86_f16056 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 820 55) = a (.wire 75 59) * a (.virt 14971) := by
  have c50562 := (publicBatchWrapper86_copies1580 a h).2.2.1
  have c50563 := (publicBatchWrapper86_copies1580 a h).2.2.2.1
  have c50564 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.1
  have e_820_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row820 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_820_13
  simp only [← c50562, ← c50563, ← c50564] at e_820_13
  have hr := e_820_13
  linear_combination hr

theorem publicBatchWrapper86_f16057 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 820 59) = a (.wire 75 59) * a (.virt 14972) := by
  have c50565 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.1
  have c50566 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.1
  have c50567 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.1
  have e_820_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row820 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_820_14
  simp only [← c50565, ← c50566, ← c50567] at e_820_14
  have hr := e_820_14
  linear_combination hr

theorem publicBatchWrapper86_f16058 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 820 63) = a (.wire 75 59) * a (.virt 14973) := by
  have c50568 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.1
  have c50569 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.2.1
  have c50570 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_820_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row820 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_820_15
  simp only [← c50568, ← c50569, ← c50570] at e_820_15
  have hr := e_820_15
  linear_combination hr

theorem publicBatchWrapper86_f16059 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 820 67) = a (.wire 75 59) * a (.virt 14974) := by
  have c50571 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c50572 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50573 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_820_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row820 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_820_16
  simp only [← c50571, ← c50572, ← c50573] at e_820_16
  have hr := e_820_16
  linear_combination hr

theorem publicBatchWrapper86_f16060 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 820 71) = a (.wire 75 59) * a (.virt 14975) := by
  have c50574 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50575 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50576 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_820_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row820 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_820_17
  simp only [← c50574, ← c50575, ← c50576] at e_820_17
  have hr := e_820_17
  linear_combination hr

theorem publicBatchWrapper86_f16061 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 820 75) = a (.wire 75 59) * a (.virt 14976) := by
  have c50577 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50578 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50579 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_820_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row820 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_820_18
  simp only [← c50577, ← c50578, ← c50579] at e_820_18
  have hr := e_820_18
  linear_combination hr

theorem publicBatchWrapper86_f16062 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 820 79) = a (.wire 75 59) * a (.virt 14977) := by
  have c50580 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50581 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50582 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_820_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row820 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_820_19
  simp only [← c50580, ← c50581, ← c50582] at e_820_19
  have hr := e_820_19
  linear_combination hr

theorem publicBatchWrapper86_f16063 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 821 3) = a (.wire 75 59) * a (.virt 14978) := by
  have c50583 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50584 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50585 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_821_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row821 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_821_0
  simp only [← c50583, ← c50584, ← c50585] at e_821_0
  have hr := e_821_0
  linear_combination hr

theorem publicBatchWrapper86_f16064 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 821 7) = a (.wire 75 59) * a (.virt 14979) := by
  have c50586 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50587 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50588 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_821_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row821 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_821_1
  simp only [← c50586, ← c50587, ← c50588] at e_821_1
  have hr := e_821_1
  linear_combination hr

theorem publicBatchWrapper86_f16065 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 821 11) = a (.wire 75 59) * a (.virt 14980) := by
  have c50589 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50590 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50591 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_821_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row821 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_821_2
  simp only [← c50589, ← c50590, ← c50591] at e_821_2
  have hr := e_821_2
  linear_combination hr

theorem publicBatchWrapper86_f16066 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 821 15) = a (.wire 75 59) * a (.virt 14981) := by
  have c50592 := (publicBatchWrapper86_copies1581 a h).1
  have c50593 := (publicBatchWrapper86_copies1581 a h).2.1
  have c50594 := (publicBatchWrapper86_copies1581 a h).2.2.1
  have e_821_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row821 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_821_3
  simp only [← c50592, ← c50593, ← c50594] at e_821_3
  have hr := e_821_3
  linear_combination hr

theorem publicBatchWrapper86_f16067 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 821 19) = a (.wire 75 59) * a (.virt 14982) := by
  have c50595 := (publicBatchWrapper86_copies1581 a h).2.2.2.1
  have c50596 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.1
  have c50597 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.1
  have e_821_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row821 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_821_4
  simp only [← c50595, ← c50596, ← c50597] at e_821_4
  have hr := e_821_4
  linear_combination hr

theorem publicBatchWrapper86_f16068 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 821 23) = a (.wire 75 59) * a (.virt 14983) := by
  have c50598 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.1
  have c50599 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.1
  have c50600 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.1
  have e_821_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row821 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_821_5
  simp only [← c50598, ← c50599, ← c50600] at e_821_5
  have hr := e_821_5
  linear_combination hr

theorem publicBatchWrapper86_f16069 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 821 27) = a (.wire 75 59) * a (.virt 14984) := by
  have c50601 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.2.1
  have c50602 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.2.2.1
  have c50603 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_821_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row821 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_821_6
  simp only [← c50601, ← c50602, ← c50603] at e_821_6
  have hr := e_821_6
  linear_combination hr

theorem publicBatchWrapper86_f16070 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 821 31) = a (.wire 75 59) * a (.virt 14985) := by
  have c50604 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50605 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50606 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_821_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row821 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_821_7
  simp only [← c50604, ← c50605, ← c50606] at e_821_7
  have hr := e_821_7
  linear_combination hr

theorem publicBatchWrapper86_f16071 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 821 35) = a (.wire 75 59) * a (.virt 14986) := by
  have c50607 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50608 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50609 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_821_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row821 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_821_8
  simp only [← c50607, ← c50608, ← c50609] at e_821_8
  have hr := e_821_8
  linear_combination hr

theorem publicBatchWrapper86_f16072 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 821 39) = a (.wire 75 59) * a (.virt 14987) := by
  have c50610 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50611 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50612 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_821_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row821 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_821_9
  simp only [← c50610, ← c50611, ← c50612] at e_821_9
  have hr := e_821_9
  linear_combination hr

theorem publicBatchWrapper86_f16073 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 821 43) = a (.wire 75 59) * a (.virt 14988) := by
  have c50613 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50614 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50615 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_821_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row821 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_821_10
  simp only [← c50613, ← c50614, ← c50615] at e_821_10
  have hr := e_821_10
  linear_combination hr

theorem publicBatchWrapper86_f16074 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 821 47) = a (.wire 75 59) * a (.virt 14989) := by
  have c50616 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50617 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50618 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_821_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row821 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_821_11
  simp only [← c50616, ← c50617, ← c50618] at e_821_11
  have hr := e_821_11
  linear_combination hr

theorem publicBatchWrapper86_f16075 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 821 51) = a (.wire 75 59) * a (.virt 14990) := by
  have c50619 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50620 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50621 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_821_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row821 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_821_12
  simp only [← c50619, ← c50620, ← c50621] at e_821_12
  have hr := e_821_12
  linear_combination hr

theorem publicBatchWrapper86_f16076 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 821 55) = a (.wire 75 59) * a (.virt 14991) := by
  have c50622 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50623 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c50624 := (publicBatchWrapper86_copies1582 a h).1
  have e_821_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row821 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_821_13
  simp only [← c50622, ← c50623, ← c50624] at e_821_13
  have hr := e_821_13
  linear_combination hr

theorem publicBatchWrapper86_f16077 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 821 59) = a (.wire 75 59) * a (.virt 14992) := by
  have c50625 := (publicBatchWrapper86_copies1582 a h).2.1
  have c50626 := (publicBatchWrapper86_copies1582 a h).2.2.1
  have c50627 := (publicBatchWrapper86_copies1582 a h).2.2.2.1
  have e_821_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row821 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_821_14
  simp only [← c50625, ← c50626, ← c50627] at e_821_14
  have hr := e_821_14
  linear_combination hr

theorem publicBatchWrapper86_f16078 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 821 63) = a (.wire 75 59) * a (.virt 14993) := by
  have c50628 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.1
  have c50629 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.1
  have c50630 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.1
  have e_821_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row821 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_821_15
  simp only [← c50628, ← c50629, ← c50630] at e_821_15
  have hr := e_821_15
  linear_combination hr

theorem publicBatchWrapper86_f16079 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 821 67) = a (.wire 75 59) * a (.virt 14994) := by
  have c50631 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.1
  have c50632 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.1
  have c50633 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.2.1
  have e_821_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row821 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_821_16
  simp only [← c50631, ← c50632, ← c50633] at e_821_16
  have hr := e_821_16
  linear_combination hr

theorem publicBatchWrapper86_f16080 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 821 71) = a (.wire 75 59) * a (.virt 14995) := by
  have c50634 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.2.2.1
  have c50635 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c50636 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_821_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row821 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_821_17
  simp only [← c50634, ← c50635, ← c50636] at e_821_17
  have hr := e_821_17
  linear_combination hr

theorem publicBatchWrapper86_f16081 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 821 75) = a (.wire 75 59) * a (.virt 14996) := by
  have c50637 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50638 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50639 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_821_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row821 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_821_18
  simp only [← c50637, ← c50638, ← c50639] at e_821_18
  have hr := e_821_18
  linear_combination hr

theorem publicBatchWrapper86_f16082 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 821 79) = a (.wire 75 59) * a (.virt 14997) := by
  have c50640 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50641 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50642 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_821_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row821 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_821_19
  simp only [← c50640, ← c50641, ← c50642] at e_821_19
  have hr := e_821_19
  linear_combination hr

theorem publicBatchWrapper86_f16083 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 822 3) = a (.wire 75 59) * a (.virt 14998) := by
  have c50643 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50644 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50645 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_822_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row822 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_822_0
  simp only [← c50643, ← c50644, ← c50645] at e_822_0
  have hr := e_822_0
  linear_combination hr

theorem publicBatchWrapper86_f16084 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 822 7) = a (.wire 75 59) * a (.virt 14999) := by
  have c50646 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50647 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50648 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_822_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row822 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_822_1
  simp only [← c50646, ← c50647, ← c50648] at e_822_1
  have hr := e_822_1
  linear_combination hr

theorem publicBatchWrapper86_f16085 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 822 11) = a (.wire 75 59) * a (.virt 15000) := by
  have c50649 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50650 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50651 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_822_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row822 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_822_2
  simp only [← c50649, ← c50650, ← c50651] at e_822_2
  have hr := e_822_2
  linear_combination hr

theorem publicBatchWrapper86_f16086 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 822 15) = a (.wire 75 59) * a (.virt 15001) := by
  have c50652 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50653 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50654 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_822_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row822 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_822_3
  simp only [← c50652, ← c50653, ← c50654] at e_822_3
  have hr := e_822_3
  linear_combination hr

theorem publicBatchWrapper86_f16087 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 822 19) = a (.wire 77 15) * a (.virt 15170) := by
  have c50655 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c50656 := (publicBatchWrapper86_copies1583 a h).1
  have c50657 := (publicBatchWrapper86_copies1583 a h).2.1
  have e_822_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row822 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_822_4
  simp only [← c50655, ← c50656, ← c50657] at e_822_4
  have hr := e_822_4
  linear_combination hr

theorem publicBatchWrapper86_f16088 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 822 23) = a (.wire 77 15) * a (.virt 15171) := by
  have c50658 := (publicBatchWrapper86_copies1583 a h).2.2.1
  have c50659 := (publicBatchWrapper86_copies1583 a h).2.2.2.1
  have c50660 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.1
  have e_822_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row822 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_822_5
  simp only [← c50658, ← c50659, ← c50660] at e_822_5
  have hr := e_822_5
  linear_combination hr

theorem publicBatchWrapper86_f16089 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 822 27) = a (.wire 77 15) * a (.virt 15172) := by
  have c50661 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.1
  have c50662 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.1
  have c50663 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.1
  have e_822_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row822 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_822_6
  simp only [← c50661, ← c50662, ← c50663] at e_822_6
  have hr := e_822_6
  linear_combination hr

theorem publicBatchWrapper86_f16090 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 822 31) = a (.wire 77 15) * a (.virt 15173) := by
  have c50664 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.1
  have c50665 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.2.1
  have c50666 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_822_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row822 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_822_7
  simp only [← c50664, ← c50665, ← c50666] at e_822_7
  have hr := e_822_7
  linear_combination hr

theorem publicBatchWrapper86_f16091 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 822 35) = a (.wire 77 15) * a (.virt 15174) := by
  have c50667 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c50668 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50669 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_822_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row822 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_822_8
  simp only [← c50667, ← c50668, ← c50669] at e_822_8
  have hr := e_822_8
  linear_combination hr

theorem publicBatchWrapper86_f16092 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 822 39) = a (.wire 77 15) * a (.virt 15175) := by
  have c50670 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50671 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50672 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_822_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row822 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_822_9
  simp only [← c50670, ← c50671, ← c50672] at e_822_9
  have hr := e_822_9
  linear_combination hr

theorem publicBatchWrapper86_f16093 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 822 43) = a (.wire 77 15) * a (.virt 15176) := by
  have c50673 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50674 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50675 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_822_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row822 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_822_10
  simp only [← c50673, ← c50674, ← c50675] at e_822_10
  have hr := e_822_10
  linear_combination hr

theorem publicBatchWrapper86_f16094 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 822 47) = a (.wire 77 15) * a (.virt 15177) := by
  have c50676 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50677 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50678 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_822_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row822 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_822_11
  simp only [← c50676, ← c50677, ← c50678] at e_822_11
  have hr := e_822_11
  linear_combination hr

theorem publicBatchWrapper86_f16095 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 822 51) = a (.wire 77 15) * a (.virt 15178) := by
  have c50679 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50680 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50681 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_822_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row822 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_822_12
  simp only [← c50679, ← c50680, ← c50681] at e_822_12
  have hr := e_822_12
  linear_combination hr

theorem publicBatchWrapper86_f16096 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 822 55) = a (.wire 77 15) * a (.virt 15179) := by
  have c50682 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50683 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50684 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_822_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row822 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_822_13
  simp only [← c50682, ← c50683, ← c50684] at e_822_13
  have hr := e_822_13
  linear_combination hr

theorem publicBatchWrapper86_f16097 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 822 59) = a (.wire 77 15) * a (.virt 15180) := by
  have c50685 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50686 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50687 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_822_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row822 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_822_14
  simp only [← c50685, ← c50686, ← c50687] at e_822_14
  have hr := e_822_14
  linear_combination hr

theorem publicBatchWrapper86_f16098 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 822 63) = a (.wire 77 15) * a (.virt 15181) := by
  have c50688 := (publicBatchWrapper86_copies1584 a h).1
  have c50689 := (publicBatchWrapper86_copies1584 a h).2.1
  have c50690 := (publicBatchWrapper86_copies1584 a h).2.2.1
  have e_822_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row822 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_822_15
  simp only [← c50688, ← c50689, ← c50690] at e_822_15
  have hr := e_822_15
  linear_combination hr

theorem publicBatchWrapper86_f16099 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 822 67) = a (.wire 77 15) * a (.virt 15182) := by
  have c50691 := (publicBatchWrapper86_copies1584 a h).2.2.2.1
  have c50692 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.1
  have c50693 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.1
  have e_822_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row822 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_822_16
  simp only [← c50691, ← c50692, ← c50693] at e_822_16
  have hr := e_822_16
  linear_combination hr

theorem publicBatchWrapper86_f16100 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 822 71) = a (.wire 77 15) * a (.virt 15183) := by
  have c50694 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.1
  have c50695 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.1
  have c50696 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.1
  have e_822_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row822 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_822_17
  simp only [← c50694, ← c50695, ← c50696] at e_822_17
  have hr := e_822_17
  linear_combination hr

theorem publicBatchWrapper86_f16101 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 822 75) = a (.wire 77 15) * a (.virt 15184) := by
  have c50697 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.2.1
  have c50698 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.2.2.1
  have c50699 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_822_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row822 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_822_18
  simp only [← c50697, ← c50698, ← c50699] at e_822_18
  have hr := e_822_18
  linear_combination hr

theorem publicBatchWrapper86_f16102 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 822 79) = a (.wire 77 15) * a (.virt 15185) := by
  have c50700 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50701 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50702 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_822_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row822 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_822_19
  simp only [← c50700, ← c50701, ← c50702] at e_822_19
  have hr := e_822_19
  linear_combination hr

theorem publicBatchWrapper86_f16103 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 823 3) = a (.wire 77 15) * a (.virt 15186) := by
  have c50703 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50704 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50705 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_823_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row823 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_823_0
  simp only [← c50703, ← c50704, ← c50705] at e_823_0
  have hr := e_823_0
  linear_combination hr

theorem publicBatchWrapper86_f16104 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 823 7) = a (.wire 77 15) * a (.virt 15187) := by
  have c50706 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50707 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50708 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_823_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row823 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_823_1
  simp only [← c50706, ← c50707, ← c50708] at e_823_1
  have hr := e_823_1
  linear_combination hr

theorem publicBatchWrapper86_f16105 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 823 11) = a (.wire 77 15) * a (.virt 15188) := by
  have c50709 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50710 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50711 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_823_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row823 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_823_2
  simp only [← c50709, ← c50710, ← c50711] at e_823_2
  have hr := e_823_2
  linear_combination hr

theorem publicBatchWrapper86_f16106 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 823 15) = a (.wire 77 15) * a (.virt 15189) := by
  have c50712 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50713 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50714 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_823_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row823 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_823_3
  simp only [← c50712, ← c50713, ← c50714] at e_823_3
  have hr := e_823_3
  linear_combination hr

theorem publicBatchWrapper86_f16107 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 823 19) = a (.wire 77 15) * a (.virt 15190) := by
  have c50715 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50716 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50717 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_823_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row823 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_823_4
  simp only [← c50715, ← c50716, ← c50717] at e_823_4
  have hr := e_823_4
  linear_combination hr

theorem publicBatchWrapper86_f16108 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 823 23) = a (.wire 77 15) * a (.virt 15191) := by
  have c50718 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50719 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c50720 := (publicBatchWrapper86_copies1585 a h).1
  have e_823_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row823 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_823_5
  simp only [← c50718, ← c50719, ← c50720] at e_823_5
  have hr := e_823_5
  linear_combination hr

theorem publicBatchWrapper86_f16109 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 823 27) = a (.wire 77 15) * a (.virt 15192) := by
  have c50721 := (publicBatchWrapper86_copies1585 a h).2.1
  have c50722 := (publicBatchWrapper86_copies1585 a h).2.2.1
  have c50723 := (publicBatchWrapper86_copies1585 a h).2.2.2.1
  have e_823_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row823 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_823_6
  simp only [← c50721, ← c50722, ← c50723] at e_823_6
  have hr := e_823_6
  linear_combination hr

theorem publicBatchWrapper86_f16110 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 823 31) = a (.wire 77 15) * a (.virt 15193) := by
  have c50724 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.1
  have c50725 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.1
  have c50726 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.1
  have e_823_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row823 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_823_7
  simp only [← c50724, ← c50725, ← c50726] at e_823_7
  have hr := e_823_7
  linear_combination hr

theorem publicBatchWrapper86_f16111 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 823 35) = a (.wire 77 15) * a (.virt 15194) := by
  have c50727 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.1
  have c50728 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.1
  have c50729 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.2.1
  have e_823_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row823 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_823_8
  simp only [← c50727, ← c50728, ← c50729] at e_823_8
  have hr := e_823_8
  linear_combination hr

theorem publicBatchWrapper86_f16112 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 823 39) = a (.wire 77 15) * a (.virt 15195) := by
  have c50730 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.2.2.1
  have c50731 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c50732 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_823_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row823 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_823_9
  simp only [← c50730, ← c50731, ← c50732] at e_823_9
  have hr := e_823_9
  linear_combination hr

theorem publicBatchWrapper86_f16113 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 823 43) = a (.wire 77 15) * a (.virt 15196) := by
  have c50733 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50734 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50735 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_823_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row823 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_823_10
  simp only [← c50733, ← c50734, ← c50735] at e_823_10
  have hr := e_823_10
  linear_combination hr

theorem publicBatchWrapper86_f16114 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 823 47) = a (.wire 77 15) * a (.virt 15197) := by
  have c50736 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50737 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50738 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_823_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row823 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_823_11
  simp only [← c50736, ← c50737, ← c50738] at e_823_11
  have hr := e_823_11
  linear_combination hr

theorem publicBatchWrapper86_f16115 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 823 51) = a (.wire 77 15) * a (.virt 15198) := by
  have c50739 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50740 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50741 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_823_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row823 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_823_12
  simp only [← c50739, ← c50740, ← c50741] at e_823_12
  have hr := e_823_12
  linear_combination hr

theorem publicBatchWrapper86_f16116 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 823 55) = a (.wire 77 15) * a (.virt 15199) := by
  have c50742 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50743 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50744 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_823_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row823 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_823_13
  simp only [← c50742, ← c50743, ← c50744] at e_823_13
  have hr := e_823_13
  linear_combination hr

theorem publicBatchWrapper86_f16117 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 823 59) = a (.wire 77 15) * a (.virt 15200) := by
  have c50745 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50746 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50747 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_823_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row823 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_823_14
  simp only [← c50745, ← c50746, ← c50747] at e_823_14
  have hr := e_823_14
  linear_combination hr

theorem publicBatchWrapper86_f16118 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 823 63) = a (.wire 77 15) * a (.virt 15201) := by
  have c50748 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50749 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50750 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_823_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row823 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_823_15
  simp only [← c50748, ← c50749, ← c50750] at e_823_15
  have hr := e_823_15
  linear_combination hr

theorem publicBatchWrapper86_f16119 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 823 67) = a (.wire 77 51) * a (.virt 15370) := by
  have c50751 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c50752 := (publicBatchWrapper86_copies1586 a h).1
  have c50753 := (publicBatchWrapper86_copies1586 a h).2.1
  have e_823_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row823 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_823_16
  simp only [← c50751, ← c50752, ← c50753] at e_823_16
  have hr := e_823_16
  linear_combination hr

theorem publicBatchWrapper86_f16120 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 823 71) = a (.wire 77 51) * a (.virt 15371) := by
  have c50754 := (publicBatchWrapper86_copies1586 a h).2.2.1
  have c50755 := (publicBatchWrapper86_copies1586 a h).2.2.2.1
  have c50756 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.1
  have e_823_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row823 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_823_17
  simp only [← c50754, ← c50755, ← c50756] at e_823_17
  have hr := e_823_17
  linear_combination hr

theorem publicBatchWrapper86_f16121 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 823 75) = a (.wire 77 51) * a (.virt 15372) := by
  have c50757 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.1
  have c50758 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.1
  have c50759 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.1
  have e_823_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row823 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_823_18
  simp only [← c50757, ← c50758, ← c50759] at e_823_18
  have hr := e_823_18
  linear_combination hr

theorem publicBatchWrapper86_f16122 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 823 79) = a (.wire 77 51) * a (.virt 15373) := by
  have c50760 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.1
  have c50761 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.2.1
  have c50762 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_823_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row823 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_823_19
  simp only [← c50760, ← c50761, ← c50762] at e_823_19
  have hr := e_823_19
  linear_combination hr

theorem publicBatchWrapper86_f16123 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 824 3) = a (.wire 77 51) * a (.virt 15374) := by
  have c50763 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c50764 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50765 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_824_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row824 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_824_0
  simp only [← c50763, ← c50764, ← c50765] at e_824_0
  have hr := e_824_0
  linear_combination hr

theorem publicBatchWrapper86_f16124 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 824 7) = a (.wire 77 51) * a (.virt 15375) := by
  have c50766 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50767 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50768 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_824_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row824 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_824_1
  simp only [← c50766, ← c50767, ← c50768] at e_824_1
  have hr := e_824_1
  linear_combination hr

theorem publicBatchWrapper86_f16125 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 824 11) = a (.wire 77 51) * a (.virt 15376) := by
  have c50769 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50770 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50771 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_824_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row824 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_824_2
  simp only [← c50769, ← c50770, ← c50771] at e_824_2
  have hr := e_824_2
  linear_combination hr

theorem publicBatchWrapper86_f16126 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 824 15) = a (.wire 77 51) * a (.virt 15377) := by
  have c50772 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50773 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50774 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_824_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row824 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_824_3
  simp only [← c50772, ← c50773, ← c50774] at e_824_3
  have hr := e_824_3
  linear_combination hr

theorem publicBatchWrapper86_f16127 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 824 19) = a (.wire 77 51) * a (.virt 15378) := by
  have c50775 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50776 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50777 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_824_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row824 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_824_4
  simp only [← c50775, ← c50776, ← c50777] at e_824_4
  have hr := e_824_4
  linear_combination hr

theorem publicBatchWrapper86_f16128 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 824 23) = a (.wire 77 51) * a (.virt 15379) := by
  have c50778 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50779 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50780 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_824_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row824 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_824_5
  simp only [← c50778, ← c50779, ← c50780] at e_824_5
  have hr := e_824_5
  linear_combination hr

theorem publicBatchWrapper86_f16129 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 824 27) = a (.wire 77 51) * a (.virt 15380) := by
  have c50781 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50782 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50783 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_824_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row824 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_824_6
  simp only [← c50781, ← c50782, ← c50783] at e_824_6
  have hr := e_824_6
  linear_combination hr

theorem publicBatchWrapper86_f16130 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 824 31) = a (.wire 77 51) * a (.virt 15381) := by
  have c50784 := (publicBatchWrapper86_copies1587 a h).1
  have c50785 := (publicBatchWrapper86_copies1587 a h).2.1
  have c50786 := (publicBatchWrapper86_copies1587 a h).2.2.1
  have e_824_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row824 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_824_7
  simp only [← c50784, ← c50785, ← c50786] at e_824_7
  have hr := e_824_7
  linear_combination hr

theorem publicBatchWrapper86_f16131 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 824 35) = a (.wire 77 51) * a (.virt 15382) := by
  have c50787 := (publicBatchWrapper86_copies1587 a h).2.2.2.1
  have c50788 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.1
  have c50789 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.1
  have e_824_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row824 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_824_8
  simp only [← c50787, ← c50788, ← c50789] at e_824_8
  have hr := e_824_8
  linear_combination hr

theorem publicBatchWrapper86_f16132 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 824 39) = a (.wire 77 51) * a (.virt 15383) := by
  have c50790 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.1
  have c50791 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.1
  have c50792 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.1
  have e_824_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row824 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_824_9
  simp only [← c50790, ← c50791, ← c50792] at e_824_9
  have hr := e_824_9
  linear_combination hr

theorem publicBatchWrapper86_f16133 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 824 43) = a (.wire 77 51) * a (.virt 15384) := by
  have c50793 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.2.1
  have c50794 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.2.2.1
  have c50795 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_824_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row824 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_824_10
  simp only [← c50793, ← c50794, ← c50795] at e_824_10
  have hr := e_824_10
  linear_combination hr

theorem publicBatchWrapper86_f16134 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 824 47) = a (.wire 77 51) * a (.virt 15385) := by
  have c50796 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50797 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50798 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_824_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row824 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_824_11
  simp only [← c50796, ← c50797, ← c50798] at e_824_11
  have hr := e_824_11
  linear_combination hr

theorem publicBatchWrapper86_f16135 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 824 51) = a (.wire 77 51) * a (.virt 15386) := by
  have c50799 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50800 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50801 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_824_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row824 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_824_12
  simp only [← c50799, ← c50800, ← c50801] at e_824_12
  have hr := e_824_12
  linear_combination hr

theorem publicBatchWrapper86_f16136 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 824 55) = a (.wire 77 51) * a (.virt 15387) := by
  have c50802 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50803 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50804 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_824_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row824 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_824_13
  simp only [← c50802, ← c50803, ← c50804] at e_824_13
  have hr := e_824_13
  linear_combination hr

theorem publicBatchWrapper86_f16137 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 824 59) = a (.wire 77 51) * a (.virt 15388) := by
  have c50805 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50806 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50807 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_824_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row824 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_824_14
  simp only [← c50805, ← c50806, ← c50807] at e_824_14
  have hr := e_824_14
  linear_combination hr

theorem publicBatchWrapper86_f16138 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 824 63) = a (.wire 77 51) * a (.virt 15389) := by
  have c50808 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50809 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50810 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_824_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row824 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_824_15
  simp only [← c50808, ← c50809, ← c50810] at e_824_15
  have hr := e_824_15
  linear_combination hr

theorem publicBatchWrapper86_f16139 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 824 67) = a (.wire 77 51) * a (.virt 15390) := by
  have c50811 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50812 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50813 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_824_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row824 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_824_16
  simp only [← c50811, ← c50812, ← c50813] at e_824_16
  have hr := e_824_16
  linear_combination hr

theorem publicBatchWrapper86_f16140 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 824 71) = a (.wire 77 51) * a (.virt 15391) := by
  have c50814 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50815 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c50816 := (publicBatchWrapper86_copies1588 a h).1
  have e_824_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row824 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_824_17
  simp only [← c50814, ← c50815, ← c50816] at e_824_17
  have hr := e_824_17
  linear_combination hr

theorem publicBatchWrapper86_f16141 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 824 75) = a (.wire 77 51) * a (.virt 15392) := by
  have c50817 := (publicBatchWrapper86_copies1588 a h).2.1
  have c50818 := (publicBatchWrapper86_copies1588 a h).2.2.1
  have c50819 := (publicBatchWrapper86_copies1588 a h).2.2.2.1
  have e_824_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row824 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_824_18
  simp only [← c50817, ← c50818, ← c50819] at e_824_18
  have hr := e_824_18
  linear_combination hr

theorem publicBatchWrapper86_f16142 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 824 79) = a (.wire 77 51) * a (.virt 15393) := by
  have c50820 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.1
  have c50821 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.1
  have c50822 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.1
  have e_824_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row824 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_824_19
  simp only [← c50820, ← c50821, ← c50822] at e_824_19
  have hr := e_824_19
  linear_combination hr

theorem publicBatchWrapper86_f16143 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 825 3) = a (.wire 77 51) * a (.virt 15394) := by
  have c50823 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.1
  have c50824 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.1
  have c50825 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.2.1
  have e_825_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row825 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_825_0
  simp only [← c50823, ← c50824, ← c50825] at e_825_0
  have hr := e_825_0
  linear_combination hr

theorem publicBatchWrapper86_f16144 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 825 7) = a (.wire 77 51) * a (.virt 15395) := by
  have c50826 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.2.2.1
  have c50827 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c50828 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_825_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row825 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_825_1
  simp only [← c50826, ← c50827, ← c50828] at e_825_1
  have hr := e_825_1
  linear_combination hr

theorem publicBatchWrapper86_f16145 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 825 11) = a (.wire 77 51) * a (.virt 15396) := by
  have c50829 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50830 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50831 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_825_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row825 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_825_2
  simp only [← c50829, ← c50830, ← c50831] at e_825_2
  have hr := e_825_2
  linear_combination hr

theorem publicBatchWrapper86_f16146 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 825 15) = a (.wire 77 51) * a (.virt 15397) := by
  have c50832 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50833 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50834 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_825_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row825 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_825_3
  simp only [← c50832, ← c50833, ← c50834] at e_825_3
  have hr := e_825_3
  linear_combination hr

theorem publicBatchWrapper86_f16147 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 825 19) = a (.wire 77 51) * a (.virt 15398) := by
  have c50835 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50836 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50837 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_825_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row825 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_825_4
  simp only [← c50835, ← c50836, ← c50837] at e_825_4
  have hr := e_825_4
  linear_combination hr

theorem publicBatchWrapper86_f16148 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 825 23) = a (.wire 77 51) * a (.virt 15399) := by
  have c50838 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50839 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50840 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_825_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row825 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_825_5
  simp only [← c50838, ← c50839, ← c50840] at e_825_5
  have hr := e_825_5
  linear_combination hr

theorem publicBatchWrapper86_f16149 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 825 27) = a (.wire 77 51) * a (.virt 15400) := by
  have c50841 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50842 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50843 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_825_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row825 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_825_6
  simp only [← c50841, ← c50842, ← c50843] at e_825_6
  have hr := e_825_6
  linear_combination hr

theorem publicBatchWrapper86_f16150 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 825 31) = a (.wire 77 51) * a (.virt 15401) := by
  have c50844 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50845 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50846 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_825_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row825 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_825_7
  simp only [← c50844, ← c50845, ← c50846] at e_825_7
  have hr := e_825_7
  linear_combination hr

theorem publicBatchWrapper86_f16151 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 825 35) = a (.wire 79 7) * a (.virt 15570) := by
  have c50847 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c50848 := (publicBatchWrapper86_copies1589 a h).1
  have c50849 := (publicBatchWrapper86_copies1589 a h).2.1
  have e_825_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row825 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_825_8
  simp only [← c50847, ← c50848, ← c50849] at e_825_8
  have hr := e_825_8
  linear_combination hr

theorem publicBatchWrapper86_f16152 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 825 39) = a (.wire 79 7) * a (.virt 15571) := by
  have c50850 := (publicBatchWrapper86_copies1589 a h).2.2.1
  have c50851 := (publicBatchWrapper86_copies1589 a h).2.2.2.1
  have c50852 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.1
  have e_825_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row825 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_825_9
  simp only [← c50850, ← c50851, ← c50852] at e_825_9
  have hr := e_825_9
  linear_combination hr

theorem publicBatchWrapper86_f16153 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 825 43) = a (.wire 79 7) * a (.virt 15572) := by
  have c50853 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.1
  have c50854 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.1
  have c50855 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.1
  have e_825_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row825 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_825_10
  simp only [← c50853, ← c50854, ← c50855] at e_825_10
  have hr := e_825_10
  linear_combination hr

theorem publicBatchWrapper86_f16154 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 825 47) = a (.wire 79 7) * a (.virt 15573) := by
  have c50856 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.1
  have c50857 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.2.1
  have c50858 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_825_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row825 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_825_11
  simp only [← c50856, ← c50857, ← c50858] at e_825_11
  have hr := e_825_11
  linear_combination hr

theorem publicBatchWrapper86_f16155 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 825 51) = a (.wire 79 7) * a (.virt 15574) := by
  have c50859 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c50860 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50861 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_825_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row825 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_825_12
  simp only [← c50859, ← c50860, ← c50861] at e_825_12
  have hr := e_825_12
  linear_combination hr

theorem publicBatchWrapper86_f16156 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 825 55) = a (.wire 79 7) * a (.virt 15575) := by
  have c50862 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50863 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50864 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_825_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row825 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_825_13
  simp only [← c50862, ← c50863, ← c50864] at e_825_13
  have hr := e_825_13
  linear_combination hr

theorem publicBatchWrapper86_f16157 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 825 59) = a (.wire 79 7) * a (.virt 15576) := by
  have c50865 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50866 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50867 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_825_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row825 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_825_14
  simp only [← c50865, ← c50866, ← c50867] at e_825_14
  have hr := e_825_14
  linear_combination hr

theorem publicBatchWrapper86_f16158 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 825 63) = a (.wire 79 7) * a (.virt 15577) := by
  have c50868 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50869 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50870 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_825_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row825 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_825_15
  simp only [← c50868, ← c50869, ← c50870] at e_825_15
  have hr := e_825_15
  linear_combination hr

theorem publicBatchWrapper86_f16159 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 825 67) = a (.wire 79 7) * a (.virt 15578) := by
  have c50871 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50872 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50873 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_825_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row825 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_825_16
  simp only [← c50871, ← c50872, ← c50873] at e_825_16
  have hr := e_825_16
  linear_combination hr

theorem publicBatchWrapper86_f16160 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 825 71) = a (.wire 79 7) * a (.virt 15579) := by
  have c50874 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50875 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50876 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_825_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row825 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_825_17
  simp only [← c50874, ← c50875, ← c50876] at e_825_17
  have hr := e_825_17
  linear_combination hr

theorem publicBatchWrapper86_f16161 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 825 75) = a (.wire 79 7) * a (.virt 15580) := by
  have c50877 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50878 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50879 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_825_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row825 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_825_18
  simp only [← c50877, ← c50878, ← c50879] at e_825_18
  have hr := e_825_18
  linear_combination hr

theorem publicBatchWrapper86_f16162 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 825 79) = a (.wire 79 7) * a (.virt 15581) := by
  have c50880 := (publicBatchWrapper86_copies1590 a h).1
  have c50881 := (publicBatchWrapper86_copies1590 a h).2.1
  have c50882 := (publicBatchWrapper86_copies1590 a h).2.2.1
  have e_825_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row825 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_825_19
  simp only [← c50880, ← c50881, ← c50882] at e_825_19
  have hr := e_825_19
  linear_combination hr

theorem publicBatchWrapper86_f16163 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 826 3) = a (.wire 79 7) * a (.virt 15582) := by
  have c50883 := (publicBatchWrapper86_copies1590 a h).2.2.2.1
  have c50884 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.1
  have c50885 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.1
  have e_826_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row826 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_826_0
  simp only [← c50883, ← c50884, ← c50885] at e_826_0
  have hr := e_826_0
  linear_combination hr

theorem publicBatchWrapper86_f16164 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 826 7) = a (.wire 79 7) * a (.virt 15583) := by
  have c50886 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.1
  have c50887 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.1
  have c50888 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.1
  have e_826_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row826 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_826_1
  simp only [← c50886, ← c50887, ← c50888] at e_826_1
  have hr := e_826_1
  linear_combination hr

theorem publicBatchWrapper86_f16165 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 826 11) = a (.wire 79 7) * a (.virt 15584) := by
  have c50889 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.2.1
  have c50890 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.2.2.1
  have c50891 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_826_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row826 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_826_2
  simp only [← c50889, ← c50890, ← c50891] at e_826_2
  have hr := e_826_2
  linear_combination hr

theorem publicBatchWrapper86_f16166 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 826 15) = a (.wire 79 7) * a (.virt 15585) := by
  have c50892 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50893 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50894 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_826_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row826 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_826_3
  simp only [← c50892, ← c50893, ← c50894] at e_826_3
  have hr := e_826_3
  linear_combination hr

theorem publicBatchWrapper86_f16167 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 826 19) = a (.wire 79 7) * a (.virt 15586) := by
  have c50895 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50896 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50897 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_826_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row826 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_826_4
  simp only [← c50895, ← c50896, ← c50897] at e_826_4
  have hr := e_826_4
  linear_combination hr

theorem publicBatchWrapper86_f16168 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 826 23) = a (.wire 79 7) * a (.virt 15587) := by
  have c50898 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50899 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50900 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_826_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row826 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_826_5
  simp only [← c50898, ← c50899, ← c50900] at e_826_5
  have hr := e_826_5
  linear_combination hr

theorem publicBatchWrapper86_f16169 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 826 27) = a (.wire 79 7) * a (.virt 15588) := by
  have c50901 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50902 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50903 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_826_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row826 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_826_6
  simp only [← c50901, ← c50902, ← c50903] at e_826_6
  have hr := e_826_6
  linear_combination hr

theorem publicBatchWrapper86_f16170 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 826 31) = a (.wire 79 7) * a (.virt 15589) := by
  have c50904 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50905 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50906 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_826_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row826 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_826_7
  simp only [← c50904, ← c50905, ← c50906] at e_826_7
  have hr := e_826_7
  linear_combination hr

theorem publicBatchWrapper86_f16171 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 826 35) = a (.wire 79 7) * a (.virt 15590) := by
  have c50907 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50908 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50909 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_826_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row826 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_826_8
  simp only [← c50907, ← c50908, ← c50909] at e_826_8
  have hr := e_826_8
  linear_combination hr

theorem publicBatchWrapper86_f16172 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 826 39) = a (.wire 79 7) * a (.virt 15591) := by
  have c50910 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50911 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c50912 := (publicBatchWrapper86_copies1591 a h).1
  have e_826_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row826 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_826_9
  simp only [← c50910, ← c50911, ← c50912] at e_826_9
  have hr := e_826_9
  linear_combination hr

theorem publicBatchWrapper86_f16173 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 826 43) = a (.wire 79 7) * a (.virt 15592) := by
  have c50913 := (publicBatchWrapper86_copies1591 a h).2.1
  have c50914 := (publicBatchWrapper86_copies1591 a h).2.2.1
  have c50915 := (publicBatchWrapper86_copies1591 a h).2.2.2.1
  have e_826_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row826 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_826_10
  simp only [← c50913, ← c50914, ← c50915] at e_826_10
  have hr := e_826_10
  linear_combination hr

theorem publicBatchWrapper86_f16174 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 826 47) = a (.wire 79 7) * a (.virt 15593) := by
  have c50916 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.1
  have c50917 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.1
  have c50918 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.1
  have e_826_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row826 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_826_11
  simp only [← c50916, ← c50917, ← c50918] at e_826_11
  have hr := e_826_11
  linear_combination hr

theorem publicBatchWrapper86_f16175 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 826 51) = a (.wire 79 7) * a (.virt 15594) := by
  have c50919 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.1
  have c50920 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.1
  have c50921 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.2.1
  have e_826_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row826 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_826_12
  simp only [← c50919, ← c50920, ← c50921] at e_826_12
  have hr := e_826_12
  linear_combination hr

theorem publicBatchWrapper86_f16176 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 826 55) = a (.wire 79 7) * a (.virt 15595) := by
  have c50922 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.2.2.1
  have c50923 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c50924 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_826_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row826 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_826_13
  simp only [← c50922, ← c50923, ← c50924] at e_826_13
  have hr := e_826_13
  linear_combination hr

theorem publicBatchWrapper86_f16177 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 826 59) = a (.wire 79 7) * a (.virt 15596) := by
  have c50925 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50926 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50927 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_826_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row826 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_826_14
  simp only [← c50925, ← c50926, ← c50927] at e_826_14
  have hr := e_826_14
  linear_combination hr

theorem publicBatchWrapper86_f16178 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 826 63) = a (.wire 79 7) * a (.virt 15597) := by
  have c50928 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50929 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50930 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_826_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row826 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_826_15
  simp only [← c50928, ← c50929, ← c50930] at e_826_15
  have hr := e_826_15
  linear_combination hr

theorem publicBatchWrapper86_f16179 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 826 67) = a (.wire 79 7) * a (.virt 15598) := by
  have c50931 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50932 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50933 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_826_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row826 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_826_16
  simp only [← c50931, ← c50932, ← c50933] at e_826_16
  have hr := e_826_16
  linear_combination hr

theorem publicBatchWrapper86_f16180 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 826 71) = a (.wire 79 7) * a (.virt 15599) := by
  have c50934 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50935 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50936 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_826_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row826 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_826_17
  simp only [← c50934, ← c50935, ← c50936] at e_826_17
  have hr := e_826_17
  linear_combination hr

theorem publicBatchWrapper86_f16181 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 826 75) = a (.wire 79 7) * a (.virt 15600) := by
  have c50937 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50938 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50939 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_826_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row826 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_826_18
  simp only [← c50937, ← c50938, ← c50939] at e_826_18
  have hr := e_826_18
  linear_combination hr

theorem publicBatchWrapper86_f16182 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 826 79) = a (.wire 79 7) * a (.virt 15601) := by
  have c50940 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50941 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50942 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_826_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row826 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_826_19
  simp only [← c50940, ← c50941, ← c50942] at e_826_19
  have hr := e_826_19
  linear_combination hr

theorem publicBatchWrapper86_f16183 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 827 3) = a (.wire 79 43) * a (.virt 15770) := by
  have c50943 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c50944 := (publicBatchWrapper86_copies1592 a h).1
  have c50945 := (publicBatchWrapper86_copies1592 a h).2.1
  have e_827_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row827 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_827_0
  simp only [← c50943, ← c50944, ← c50945] at e_827_0
  have hr := e_827_0
  linear_combination hr

theorem publicBatchWrapper86_f16184 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 827 7) = a (.wire 79 43) * a (.virt 15771) := by
  have c50946 := (publicBatchWrapper86_copies1592 a h).2.2.1
  have c50947 := (publicBatchWrapper86_copies1592 a h).2.2.2.1
  have c50948 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.1
  have e_827_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row827 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_827_1
  simp only [← c50946, ← c50947, ← c50948] at e_827_1
  have hr := e_827_1
  linear_combination hr

theorem publicBatchWrapper86_f16185 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 827 11) = a (.wire 79 43) * a (.virt 15772) := by
  have c50949 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.1
  have c50950 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.1
  have c50951 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.1
  have e_827_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row827 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_827_2
  simp only [← c50949, ← c50950, ← c50951] at e_827_2
  have hr := e_827_2
  linear_combination hr

theorem publicBatchWrapper86_f16186 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 827 15) = a (.wire 79 43) * a (.virt 15773) := by
  have c50952 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.1
  have c50953 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.2.1
  have c50954 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_827_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row827 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_827_3
  simp only [← c50952, ← c50953, ← c50954] at e_827_3
  have hr := e_827_3
  linear_combination hr

theorem publicBatchWrapper86_f16187 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 827 19) = a (.wire 79 43) * a (.virt 15774) := by
  have c50955 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c50956 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50957 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_827_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row827 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_827_4
  simp only [← c50955, ← c50956, ← c50957] at e_827_4
  have hr := e_827_4
  linear_combination hr

theorem publicBatchWrapper86_f16188 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 827 23) = a (.wire 79 43) * a (.virt 15775) := by
  have c50958 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50959 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50960 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_827_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row827 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_827_5
  simp only [← c50958, ← c50959, ← c50960] at e_827_5
  have hr := e_827_5
  linear_combination hr

theorem publicBatchWrapper86_f16189 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 827 27) = a (.wire 79 43) * a (.virt 15776) := by
  have c50961 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50962 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50963 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_827_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row827 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_827_6
  simp only [← c50961, ← c50962, ← c50963] at e_827_6
  have hr := e_827_6
  linear_combination hr

theorem publicBatchWrapper86_f16190 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 827 31) = a (.wire 79 43) * a (.virt 15777) := by
  have c50964 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50965 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50966 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_827_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row827 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_827_7
  simp only [← c50964, ← c50965, ← c50966] at e_827_7
  have hr := e_827_7
  linear_combination hr

theorem publicBatchWrapper86_f16191 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 827 35) = a (.wire 79 43) * a (.virt 15778) := by
  have c50967 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50968 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50969 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_827_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row827 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_827_8
  simp only [← c50967, ← c50968, ← c50969] at e_827_8
  have hr := e_827_8
  linear_combination hr

theorem publicBatchWrapper86_f16192 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 827 39) = a (.wire 79 43) * a (.virt 15779) := by
  have c50970 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50971 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50972 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_827_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row827 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_827_9
  simp only [← c50970, ← c50971, ← c50972] at e_827_9
  have hr := e_827_9
  linear_combination hr

theorem publicBatchWrapper86_f16193 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 827 43) = a (.wire 79 43) * a (.virt 15780) := by
  have c50973 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50974 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50975 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_827_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row827 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_827_10
  simp only [← c50973, ← c50974, ← c50975] at e_827_10
  have hr := e_827_10
  linear_combination hr

theorem publicBatchWrapper86_f16194 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 827 47) = a (.wire 79 43) * a (.virt 15781) := by
  have c50976 := (publicBatchWrapper86_copies1593 a h).1
  have c50977 := (publicBatchWrapper86_copies1593 a h).2.1
  have c50978 := (publicBatchWrapper86_copies1593 a h).2.2.1
  have e_827_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row827 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_827_11
  simp only [← c50976, ← c50977, ← c50978] at e_827_11
  have hr := e_827_11
  linear_combination hr

theorem publicBatchWrapper86_f16195 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 827 51) = a (.wire 79 43) * a (.virt 15782) := by
  have c50979 := (publicBatchWrapper86_copies1593 a h).2.2.2.1
  have c50980 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.1
  have c50981 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.1
  have e_827_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row827 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_827_12
  simp only [← c50979, ← c50980, ← c50981] at e_827_12
  have hr := e_827_12
  linear_combination hr

theorem publicBatchWrapper86_f16196 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 827 55) = a (.wire 79 43) * a (.virt 15783) := by
  have c50982 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.1
  have c50983 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.1
  have c50984 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.1
  have e_827_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row827 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_827_13
  simp only [← c50982, ← c50983, ← c50984] at e_827_13
  have hr := e_827_13
  linear_combination hr

theorem publicBatchWrapper86_f16197 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 827 59) = a (.wire 79 43) * a (.virt 15784) := by
  have c50985 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.2.1
  have c50986 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.2.2.1
  have c50987 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_827_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row827 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_827_14
  simp only [← c50985, ← c50986, ← c50987] at e_827_14
  have hr := e_827_14
  linear_combination hr

theorem publicBatchWrapper86_f16198 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 827 63) = a (.wire 79 43) * a (.virt 15785) := by
  have c50988 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50989 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50990 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_827_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row827 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_827_15
  simp only [← c50988, ← c50989, ← c50990] at e_827_15
  have hr := e_827_15
  linear_combination hr

theorem publicBatchWrapper86_f16199 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 827 67) = a (.wire 79 43) * a (.virt 15786) := by
  have c50991 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50992 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50993 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_827_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row827 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_827_16
  simp only [← c50991, ← c50992, ← c50993] at e_827_16
  have hr := e_827_16
  linear_combination hr

theorem publicBatchWrapper86_f16200 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 827 71) = a (.wire 79 43) * a (.virt 15787) := by
  have c50994 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50995 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50996 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_827_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row827 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_827_17
  simp only [← c50994, ← c50995, ← c50996] at e_827_17
  have hr := e_827_17
  linear_combination hr

theorem publicBatchWrapper86_f16201 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 827 75) = a (.wire 79 43) * a (.virt 15788) := by
  have c50997 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50998 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50999 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_827_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row827 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_827_18
  simp only [← c50997, ← c50998, ← c50999] at e_827_18
  have hr := e_827_18
  linear_combination hr

theorem publicBatchWrapper86_f16202 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 827 79) = a (.wire 79 43) * a (.virt 15789) := by
  have c51000 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51001 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51002 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_827_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row827 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_827_19
  simp only [← c51000, ← c51001, ← c51002] at e_827_19
  have hr := e_827_19
  linear_combination hr

theorem publicBatchWrapper86_f16203 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 828 3) = a (.wire 79 43) * a (.virt 15790) := by
  have c51003 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51004 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51005 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_828_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row828 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_828_0
  simp only [← c51003, ← c51004, ← c51005] at e_828_0
  have hr := e_828_0
  linear_combination hr

theorem publicBatchWrapper86_f16204 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 828 7) = a (.wire 79 43) * a (.virt 15791) := by
  have c51006 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51007 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c51008 := (publicBatchWrapper86_copies1594 a h).1
  have e_828_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row828 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_828_1
  simp only [← c51006, ← c51007, ← c51008] at e_828_1
  have hr := e_828_1
  linear_combination hr

theorem publicBatchWrapper86_f16205 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 828 11) = a (.wire 79 43) * a (.virt 15792) := by
  have c51009 := (publicBatchWrapper86_copies1594 a h).2.1
  have c51010 := (publicBatchWrapper86_copies1594 a h).2.2.1
  have c51011 := (publicBatchWrapper86_copies1594 a h).2.2.2.1
  have e_828_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row828 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_828_2
  simp only [← c51009, ← c51010, ← c51011] at e_828_2
  have hr := e_828_2
  linear_combination hr

theorem publicBatchWrapper86_f16206 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 828 15) = a (.wire 79 43) * a (.virt 15793) := by
  have c51012 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.1
  have c51013 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.1
  have c51014 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.1
  have e_828_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row828 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_828_3
  simp only [← c51012, ← c51013, ← c51014] at e_828_3
  have hr := e_828_3
  linear_combination hr

theorem publicBatchWrapper86_f16207 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 828 19) = a (.wire 79 43) * a (.virt 15794) := by
  have c51015 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.1
  have c51016 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.1
  have c51017 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.2.1
  have e_828_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row828 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_828_4
  simp only [← c51015, ← c51016, ← c51017] at e_828_4
  have hr := e_828_4
  linear_combination hr

theorem publicBatchWrapper86_f16208 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 828 23) = a (.wire 79 43) * a (.virt 15795) := by
  have c51018 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.2.2.1
  have c51019 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c51020 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_828_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row828 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_828_5
  simp only [← c51018, ← c51019, ← c51020] at e_828_5
  have hr := e_828_5
  linear_combination hr

theorem publicBatchWrapper86_f16209 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 828 27) = a (.wire 79 43) * a (.virt 15796) := by
  have c51021 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51022 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51023 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_828_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row828 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_828_6
  simp only [← c51021, ← c51022, ← c51023] at e_828_6
  have hr := e_828_6
  linear_combination hr

theorem publicBatchWrapper86_f16210 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 828 31) = a (.wire 79 43) * a (.virt 15797) := by
  have c51024 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51025 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51026 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_828_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row828 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_828_7
  simp only [← c51024, ← c51025, ← c51026] at e_828_7
  have hr := e_828_7
  linear_combination hr

theorem publicBatchWrapper86_f16211 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 828 35) = a (.wire 79 43) * a (.virt 15798) := by
  have c51027 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51028 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51029 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_828_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row828 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_828_8
  simp only [← c51027, ← c51028, ← c51029] at e_828_8
  have hr := e_828_8
  linear_combination hr

theorem publicBatchWrapper86_f16212 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 828 39) = a (.wire 79 43) * a (.virt 15799) := by
  have c51030 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51031 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51032 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_828_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row828 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_828_9
  simp only [← c51030, ← c51031, ← c51032] at e_828_9
  have hr := e_828_9
  linear_combination hr

theorem publicBatchWrapper86_f16213 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 828 43) = a (.wire 79 43) * a (.virt 15800) := by
  have c51033 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51034 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51035 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_828_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row828 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_828_10
  simp only [← c51033, ← c51034, ← c51035] at e_828_10
  have hr := e_828_10
  linear_combination hr

theorem publicBatchWrapper86_f16214 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 828 47) = a (.wire 79 43) * a (.virt 15801) := by
  have c51036 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51037 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51038 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_828_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row828 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_828_11
  simp only [← c51036, ← c51037, ← c51038] at e_828_11
  have hr := e_828_11
  linear_combination hr

theorem publicBatchWrapper86_f16215 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 828 51) = a (.wire 79 79) * a (.virt 15970) := by
  have c51039 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c51040 := (publicBatchWrapper86_copies1595 a h).1
  have c51041 := (publicBatchWrapper86_copies1595 a h).2.1
  have e_828_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row828 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_828_12
  simp only [← c51039, ← c51040, ← c51041] at e_828_12
  have hr := e_828_12
  linear_combination hr

theorem publicBatchWrapper86_f16216 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 828 55) = a (.wire 79 79) * a (.virt 15971) := by
  have c51042 := (publicBatchWrapper86_copies1595 a h).2.2.1
  have c51043 := (publicBatchWrapper86_copies1595 a h).2.2.2.1
  have c51044 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.1
  have e_828_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row828 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_828_13
  simp only [← c51042, ← c51043, ← c51044] at e_828_13
  have hr := e_828_13
  linear_combination hr

theorem publicBatchWrapper86_f16217 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 828 59) = a (.wire 79 79) * a (.virt 15972) := by
  have c51045 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.1
  have c51046 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.1
  have c51047 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.1
  have e_828_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row828 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_828_14
  simp only [← c51045, ← c51046, ← c51047] at e_828_14
  have hr := e_828_14
  linear_combination hr

theorem publicBatchWrapper86_f16218 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 828 63) = a (.wire 79 79) * a (.virt 15973) := by
  have c51048 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.1
  have c51049 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.2.1
  have c51050 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_828_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row828 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_828_15
  simp only [← c51048, ← c51049, ← c51050] at e_828_15
  have hr := e_828_15
  linear_combination hr

theorem publicBatchWrapper86_f16219 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 828 67) = a (.wire 79 79) * a (.virt 15974) := by
  have c51051 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c51052 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51053 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_828_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row828 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_828_16
  simp only [← c51051, ← c51052, ← c51053] at e_828_16
  have hr := e_828_16
  linear_combination hr

theorem publicBatchWrapper86_f16220 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 828 71) = a (.wire 79 79) * a (.virt 15975) := by
  have c51054 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51055 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51056 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_828_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row828 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_828_17
  simp only [← c51054, ← c51055, ← c51056] at e_828_17
  have hr := e_828_17
  linear_combination hr

theorem publicBatchWrapper86_f16221 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 828 75) = a (.wire 79 79) * a (.virt 15976) := by
  have c51057 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51058 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51059 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_828_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row828 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_828_18
  simp only [← c51057, ← c51058, ← c51059] at e_828_18
  have hr := e_828_18
  linear_combination hr

theorem publicBatchWrapper86_f16222 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 828 79) = a (.wire 79 79) * a (.virt 15977) := by
  have c51060 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51061 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51062 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_828_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row828 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_828_19
  simp only [← c51060, ← c51061, ← c51062] at e_828_19
  have hr := e_828_19
  linear_combination hr

theorem publicBatchWrapper86_f16223 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 829 3) = a (.wire 79 79) * a (.virt 15978) := by
  have c51063 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51064 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51065 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_829_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row829 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_829_0
  simp only [← c51063, ← c51064, ← c51065] at e_829_0
  have hr := e_829_0
  linear_combination hr

theorem publicBatchWrapper86_f16224 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 829 7) = a (.wire 79 79) * a (.virt 15979) := by
  have c51066 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51067 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51068 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_829_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row829 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_829_1
  simp only [← c51066, ← c51067, ← c51068] at e_829_1
  have hr := e_829_1
  linear_combination hr

theorem publicBatchWrapper86_f16225 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 829 11) = a (.wire 79 79) * a (.virt 15980) := by
  have c51069 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51070 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51071 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_829_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row829 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_829_2
  simp only [← c51069, ← c51070, ← c51071] at e_829_2
  have hr := e_829_2
  linear_combination hr

theorem publicBatchWrapper86_f16226 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 829 15) = a (.wire 79 79) * a (.virt 15981) := by
  have c51072 := (publicBatchWrapper86_copies1596 a h).1
  have c51073 := (publicBatchWrapper86_copies1596 a h).2.1
  have c51074 := (publicBatchWrapper86_copies1596 a h).2.2.1
  have e_829_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row829 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_829_3
  simp only [← c51072, ← c51073, ← c51074] at e_829_3
  have hr := e_829_3
  linear_combination hr

theorem publicBatchWrapper86_f16227 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 829 19) = a (.wire 79 79) * a (.virt 15982) := by
  have c51075 := (publicBatchWrapper86_copies1596 a h).2.2.2.1
  have c51076 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.1
  have c51077 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.1
  have e_829_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row829 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_829_4
  simp only [← c51075, ← c51076, ← c51077] at e_829_4
  have hr := e_829_4
  linear_combination hr

theorem publicBatchWrapper86_f16228 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 829 23) = a (.wire 79 79) * a (.virt 15983) := by
  have c51078 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.1
  have c51079 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.1
  have c51080 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.1
  have e_829_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row829 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_829_5
  simp only [← c51078, ← c51079, ← c51080] at e_829_5
  have hr := e_829_5
  linear_combination hr

theorem publicBatchWrapper86_f16229 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 829 27) = a (.wire 79 79) * a (.virt 15984) := by
  have c51081 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.2.1
  have c51082 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.2.2.1
  have c51083 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_829_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row829 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_829_6
  simp only [← c51081, ← c51082, ← c51083] at e_829_6
  have hr := e_829_6
  linear_combination hr

theorem publicBatchWrapper86_f16230 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 829 31) = a (.wire 79 79) * a (.virt 15985) := by
  have c51084 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51085 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51086 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_829_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row829 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_829_7
  simp only [← c51084, ← c51085, ← c51086] at e_829_7
  have hr := e_829_7
  linear_combination hr

theorem publicBatchWrapper86_f16231 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 829 35) = a (.wire 79 79) * a (.virt 15986) := by
  have c51087 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51088 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51089 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_829_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row829 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_829_8
  simp only [← c51087, ← c51088, ← c51089] at e_829_8
  have hr := e_829_8
  linear_combination hr

theorem publicBatchWrapper86_f16232 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 829 39) = a (.wire 79 79) * a (.virt 15987) := by
  have c51090 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51091 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51092 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_829_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row829 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_829_9
  simp only [← c51090, ← c51091, ← c51092] at e_829_9
  have hr := e_829_9
  linear_combination hr

theorem publicBatchWrapper86_f16233 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 829 43) = a (.wire 79 79) * a (.virt 15988) := by
  have c51093 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51094 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51095 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_829_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row829 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_829_10
  simp only [← c51093, ← c51094, ← c51095] at e_829_10
  have hr := e_829_10
  linear_combination hr

theorem publicBatchWrapper86_f16234 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 829 47) = a (.wire 79 79) * a (.virt 15989) := by
  have c51096 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51097 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51098 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_829_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row829 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_829_11
  simp only [← c51096, ← c51097, ← c51098] at e_829_11
  have hr := e_829_11
  linear_combination hr

theorem publicBatchWrapper86_f16235 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 829 51) = a (.wire 79 79) * a (.virt 15990) := by
  have c51099 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51100 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51101 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_829_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row829 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_829_12
  simp only [← c51099, ← c51100, ← c51101] at e_829_12
  have hr := e_829_12
  linear_combination hr

theorem publicBatchWrapper86_f16236 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 829 55) = a (.wire 79 79) * a (.virt 15991) := by
  have c51102 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51103 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c51104 := (publicBatchWrapper86_copies1597 a h).1
  have e_829_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row829 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_829_13
  simp only [← c51102, ← c51103, ← c51104] at e_829_13
  have hr := e_829_13
  linear_combination hr

theorem publicBatchWrapper86_f16237 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 829 59) = a (.wire 79 79) * a (.virt 15992) := by
  have c51105 := (publicBatchWrapper86_copies1597 a h).2.1
  have c51106 := (publicBatchWrapper86_copies1597 a h).2.2.1
  have c51107 := (publicBatchWrapper86_copies1597 a h).2.2.2.1
  have e_829_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row829 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_829_14
  simp only [← c51105, ← c51106, ← c51107] at e_829_14
  have hr := e_829_14
  linear_combination hr

theorem publicBatchWrapper86_f16238 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 829 63) = a (.wire 79 79) * a (.virt 15993) := by
  have c51108 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.1
  have c51109 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.1
  have c51110 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.1
  have e_829_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row829 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_829_15
  simp only [← c51108, ← c51109, ← c51110] at e_829_15
  have hr := e_829_15
  linear_combination hr

theorem publicBatchWrapper86_f16239 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 829 67) = a (.wire 79 79) * a (.virt 15994) := by
  have c51111 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.1
  have c51112 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.1
  have c51113 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.2.1
  have e_829_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row829 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_829_16
  simp only [← c51111, ← c51112, ← c51113] at e_829_16
  have hr := e_829_16
  linear_combination hr

theorem publicBatchWrapper86_f16240 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 829 71) = a (.wire 79 79) * a (.virt 15995) := by
  have c51114 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.2.2.1
  have c51115 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c51116 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_829_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row829 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_829_17
  simp only [← c51114, ← c51115, ← c51116] at e_829_17
  have hr := e_829_17
  linear_combination hr

theorem publicBatchWrapper86_f16241 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 829 75) = a (.wire 79 79) * a (.virt 15996) := by
  have c51117 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51118 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51119 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_829_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row829 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_829_18
  simp only [← c51117, ← c51118, ← c51119] at e_829_18
  have hr := e_829_18
  linear_combination hr

theorem publicBatchWrapper86_f16242 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 829 79) = a (.wire 79 79) * a (.virt 15997) := by
  have c51120 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51121 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51122 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_829_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row829 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_829_19
  simp only [← c51120, ← c51121, ← c51122] at e_829_19
  have hr := e_829_19
  linear_combination hr

theorem publicBatchWrapper86_f16243 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 830 3) = a (.wire 79 79) * a (.virt 15998) := by
  have c51123 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51124 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51125 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_830_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row830 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_830_0
  simp only [← c51123, ← c51124, ← c51125] at e_830_0
  have hr := e_830_0
  linear_combination hr

theorem publicBatchWrapper86_f16244 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 830 7) = a (.wire 79 79) * a (.virt 15999) := by
  have c51126 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51127 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51128 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_830_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row830 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_830_1
  simp only [← c51126, ← c51127, ← c51128] at e_830_1
  have hr := e_830_1
  linear_combination hr

theorem publicBatchWrapper86_f16245 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 830 11) = a (.wire 79 79) * a (.virt 16000) := by
  have c51129 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51130 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51131 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_830_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row830 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_830_2
  simp only [← c51129, ← c51130, ← c51131] at e_830_2
  have hr := e_830_2
  linear_combination hr

theorem publicBatchWrapper86_f16246 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 830 15) = a (.wire 79 79) * a (.virt 16001) := by
  have c51132 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51133 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51134 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_830_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row830 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_830_3
  simp only [← c51132, ← c51133, ← c51134] at e_830_3
  have hr := e_830_3
  linear_combination hr

theorem publicBatchWrapper86_f16247 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 830 19) = a (.wire 81 35) * a (.virt 16170) := by
  have c51135 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c51136 := (publicBatchWrapper86_copies1598 a h).1
  have c51137 := (publicBatchWrapper86_copies1598 a h).2.1
  have e_830_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row830 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_830_4
  simp only [← c51135, ← c51136, ← c51137] at e_830_4
  have hr := e_830_4
  linear_combination hr

theorem publicBatchWrapper86_f16248 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 830 23) = a (.wire 81 35) * a (.virt 16171) := by
  have c51138 := (publicBatchWrapper86_copies1598 a h).2.2.1
  have c51139 := (publicBatchWrapper86_copies1598 a h).2.2.2.1
  have c51140 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.1
  have e_830_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row830 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_830_5
  simp only [← c51138, ← c51139, ← c51140] at e_830_5
  have hr := e_830_5
  linear_combination hr

theorem publicBatchWrapper86_f16249 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 830 27) = a (.wire 81 35) * a (.virt 16172) := by
  have c51141 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.1
  have c51142 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.1
  have c51143 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.1
  have e_830_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row830 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_830_6
  simp only [← c51141, ← c51142, ← c51143] at e_830_6
  have hr := e_830_6
  linear_combination hr

theorem publicBatchWrapper86_f16250 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 830 31) = a (.wire 81 35) * a (.virt 16173) := by
  have c51144 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.1
  have c51145 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.2.1
  have c51146 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_830_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row830 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_830_7
  simp only [← c51144, ← c51145, ← c51146] at e_830_7
  have hr := e_830_7
  linear_combination hr

theorem publicBatchWrapper86_f16251 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 830 35) = a (.wire 81 35) * a (.virt 16174) := by
  have c51147 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c51148 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51149 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_830_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row830 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_830_8
  simp only [← c51147, ← c51148, ← c51149] at e_830_8
  have hr := e_830_8
  linear_combination hr

theorem publicBatchWrapper86_f16252 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 830 39) = a (.wire 81 35) * a (.virt 16175) := by
  have c51150 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51151 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51152 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_830_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row830 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_830_9
  simp only [← c51150, ← c51151, ← c51152] at e_830_9
  have hr := e_830_9
  linear_combination hr

theorem publicBatchWrapper86_f16253 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 830 43) = a (.wire 81 35) * a (.virt 16176) := by
  have c51153 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51154 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51155 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_830_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row830 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_830_10
  simp only [← c51153, ← c51154, ← c51155] at e_830_10
  have hr := e_830_10
  linear_combination hr

theorem publicBatchWrapper86_f16254 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 830 47) = a (.wire 81 35) * a (.virt 16177) := by
  have c51156 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51157 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51158 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_830_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row830 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_830_11
  simp only [← c51156, ← c51157, ← c51158] at e_830_11
  have hr := e_830_11
  linear_combination hr

theorem publicBatchWrapper86_f16255 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 830 51) = a (.wire 81 35) * a (.virt 16178) := by
  have c51159 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51160 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51161 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_830_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row830 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_830_12
  simp only [← c51159, ← c51160, ← c51161] at e_830_12
  have hr := e_830_12
  linear_combination hr

theorem publicBatchWrapper86_f16256 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 830 55) = a (.wire 81 35) * a (.virt 16179) := by
  have c51162 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51163 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51164 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_830_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row830 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_830_13
  simp only [← c51162, ← c51163, ← c51164] at e_830_13
  have hr := e_830_13
  linear_combination hr

theorem publicBatchWrapper86_f16257 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 830 59) = a (.wire 81 35) * a (.virt 16180) := by
  have c51165 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51166 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51167 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_830_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row830 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_830_14
  simp only [← c51165, ← c51166, ← c51167] at e_830_14
  have hr := e_830_14
  linear_combination hr

theorem publicBatchWrapper86_f16258 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 830 63) = a (.wire 81 35) * a (.virt 16181) := by
  have c51168 := (publicBatchWrapper86_copies1599 a h).1
  have c51169 := (publicBatchWrapper86_copies1599 a h).2.1
  have c51170 := (publicBatchWrapper86_copies1599 a h).2.2.1
  have e_830_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row830 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_830_15
  simp only [← c51168, ← c51169, ← c51170] at e_830_15
  have hr := e_830_15
  linear_combination hr

theorem publicBatchWrapper86_f16259 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 830 67) = a (.wire 81 35) * a (.virt 16182) := by
  have c51171 := (publicBatchWrapper86_copies1599 a h).2.2.2.1
  have c51172 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.1
  have c51173 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.1
  have e_830_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row830 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_830_16
  simp only [← c51171, ← c51172, ← c51173] at e_830_16
  have hr := e_830_16
  linear_combination hr

theorem publicBatchWrapper86_f16260 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 830 71) = a (.wire 81 35) * a (.virt 16183) := by
  have c51174 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.1
  have c51175 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.1
  have c51176 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.1
  have e_830_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row830 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_830_17
  simp only [← c51174, ← c51175, ← c51176] at e_830_17
  have hr := e_830_17
  linear_combination hr

theorem publicBatchWrapper86_f16261 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 830 75) = a (.wire 81 35) * a (.virt 16184) := by
  have c51177 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.2.1
  have c51178 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.2.2.1
  have c51179 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_830_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row830 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_830_18
  simp only [← c51177, ← c51178, ← c51179] at e_830_18
  have hr := e_830_18
  linear_combination hr

theorem publicBatchWrapper86_f16262 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 830 79) = a (.wire 81 35) * a (.virt 16185) := by
  have c51180 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51181 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51182 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_830_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row830 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_830_19
  simp only [← c51180, ← c51181, ← c51182] at e_830_19
  have hr := e_830_19
  linear_combination hr

theorem publicBatchWrapper86_f16263 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 831 3) = a (.wire 81 35) * a (.virt 16186) := by
  have c51183 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51184 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51185 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_831_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row831 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_831_0
  simp only [← c51183, ← c51184, ← c51185] at e_831_0
  have hr := e_831_0
  linear_combination hr

theorem publicBatchWrapper86_f16264 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 831 7) = a (.wire 81 35) * a (.virt 16187) := by
  have c51186 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51187 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51188 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_831_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row831 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_831_1
  simp only [← c51186, ← c51187, ← c51188] at e_831_1
  have hr := e_831_1
  linear_combination hr

theorem publicBatchWrapper86_f16265 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 831 11) = a (.wire 81 35) * a (.virt 16188) := by
  have c51189 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51190 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51191 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_831_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row831 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_831_2
  simp only [← c51189, ← c51190, ← c51191] at e_831_2
  have hr := e_831_2
  linear_combination hr

theorem publicBatchWrapper86_f16266 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 831 15) = a (.wire 81 35) * a (.virt 16189) := by
  have c51192 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51193 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51194 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_831_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row831 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_831_3
  simp only [← c51192, ← c51193, ← c51194] at e_831_3
  have hr := e_831_3
  linear_combination hr

theorem publicBatchWrapper86_f16267 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 831 19) = a (.wire 81 35) * a (.virt 16190) := by
  have c51195 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51196 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51197 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_831_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row831 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_831_4
  simp only [← c51195, ← c51196, ← c51197] at e_831_4
  have hr := e_831_4
  linear_combination hr

theorem publicBatchWrapper86_f16268 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 831 23) = a (.wire 81 35) * a (.virt 16191) := by
  have c51198 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51199 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c51200 := (publicBatchWrapper86_copies1600 a h).1
  have e_831_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row831 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_831_5
  simp only [← c51198, ← c51199, ← c51200] at e_831_5
  have hr := e_831_5
  linear_combination hr

theorem publicBatchWrapper86_f16269 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 831 27) = a (.wire 81 35) * a (.virt 16192) := by
  have c51201 := (publicBatchWrapper86_copies1600 a h).2.1
  have c51202 := (publicBatchWrapper86_copies1600 a h).2.2.1
  have c51203 := (publicBatchWrapper86_copies1600 a h).2.2.2.1
  have e_831_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row831 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_831_6
  simp only [← c51201, ← c51202, ← c51203] at e_831_6
  have hr := e_831_6
  linear_combination hr

theorem publicBatchWrapper86_f16270 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 831 31) = a (.wire 81 35) * a (.virt 16193) := by
  have c51204 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.1
  have c51205 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.1
  have c51206 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.1
  have e_831_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row831 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_831_7
  simp only [← c51204, ← c51205, ← c51206] at e_831_7
  have hr := e_831_7
  linear_combination hr

theorem publicBatchWrapper86_f16271 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 831 35) = a (.wire 81 35) * a (.virt 16194) := by
  have c51207 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.1
  have c51208 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.1
  have c51209 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.2.1
  have e_831_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row831 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_831_8
  simp only [← c51207, ← c51208, ← c51209] at e_831_8
  have hr := e_831_8
  linear_combination hr

theorem publicBatchWrapper86_f16272 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 831 39) = a (.wire 81 35) * a (.virt 16195) := by
  have c51210 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.2.2.1
  have c51211 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c51212 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_831_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row831 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_831_9
  simp only [← c51210, ← c51211, ← c51212] at e_831_9
  have hr := e_831_9
  linear_combination hr

theorem publicBatchWrapper86_f16273 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 831 43) = a (.wire 81 35) * a (.virt 16196) := by
  have c51213 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51214 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51215 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_831_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row831 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_831_10
  simp only [← c51213, ← c51214, ← c51215] at e_831_10
  have hr := e_831_10
  linear_combination hr

theorem publicBatchWrapper86_f16274 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 831 47) = a (.wire 81 35) * a (.virt 16197) := by
  have c51216 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51217 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51218 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_831_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row831 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_831_11
  simp only [← c51216, ← c51217, ← c51218] at e_831_11
  have hr := e_831_11
  linear_combination hr

theorem publicBatchWrapper86_f16275 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 831 51) = a (.wire 81 35) * a (.virt 16198) := by
  have c51219 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51220 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51221 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_831_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row831 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_831_12
  simp only [← c51219, ← c51220, ← c51221] at e_831_12
  have hr := e_831_12
  linear_combination hr

theorem publicBatchWrapper86_f16276 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 831 55) = a (.wire 81 35) * a (.virt 16199) := by
  have c51222 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51223 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51224 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_831_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row831 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_831_13
  simp only [← c51222, ← c51223, ← c51224] at e_831_13
  have hr := e_831_13
  linear_combination hr

theorem publicBatchWrapper86_f16277 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 831 59) = a (.wire 81 35) * a (.virt 16200) := by
  have c51225 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51226 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51227 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_831_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row831 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_831_14
  simp only [← c51225, ← c51226, ← c51227] at e_831_14
  have hr := e_831_14
  linear_combination hr

theorem publicBatchWrapper86_f16278 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 831 63) = a (.wire 81 35) * a (.virt 16201) := by
  have c51228 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51229 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51230 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_831_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row831 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_831_15
  simp only [← c51228, ← c51229, ← c51230] at e_831_15
  have hr := e_831_15
  linear_combination hr

theorem publicBatchWrapper86_f16279 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 831 67) = a (.wire 81 71) * a (.virt 16370) := by
  have c51231 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c51232 := (publicBatchWrapper86_copies1601 a h).1
  have c51233 := (publicBatchWrapper86_copies1601 a h).2.1
  have e_831_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row831 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_831_16
  simp only [← c51231, ← c51232, ← c51233] at e_831_16
  have hr := e_831_16
  linear_combination hr

theorem publicBatchWrapper86_f16280 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 831 71) = a (.wire 81 71) * a (.virt 16371) := by
  have c51234 := (publicBatchWrapper86_copies1601 a h).2.2.1
  have c51235 := (publicBatchWrapper86_copies1601 a h).2.2.2.1
  have c51236 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.1
  have e_831_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row831 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_831_17
  simp only [← c51234, ← c51235, ← c51236] at e_831_17
  have hr := e_831_17
  linear_combination hr

theorem publicBatchWrapper86_f16281 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 831 75) = a (.wire 81 71) * a (.virt 16372) := by
  have c51237 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.1
  have c51238 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.1
  have c51239 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.1
  have e_831_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row831 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_831_18
  simp only [← c51237, ← c51238, ← c51239] at e_831_18
  have hr := e_831_18
  linear_combination hr

theorem publicBatchWrapper86_f16282 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 831 79) = a (.wire 81 71) * a (.virt 16373) := by
  have c51240 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.1
  have c51241 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.2.1
  have c51242 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_831_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row831 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_831_19
  simp only [← c51240, ← c51241, ← c51242] at e_831_19
  have hr := e_831_19
  linear_combination hr

theorem publicBatchWrapper86_f16283 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 832 3) = a (.wire 81 71) * a (.virt 16374) := by
  have c51243 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c51244 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51245 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_832_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row832 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_832_0
  simp only [← c51243, ← c51244, ← c51245] at e_832_0
  have hr := e_832_0
  linear_combination hr

theorem publicBatchWrapper86_f16284 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 832 7) = a (.wire 81 71) * a (.virt 16375) := by
  have c51246 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51247 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51248 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_832_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row832 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_832_1
  simp only [← c51246, ← c51247, ← c51248] at e_832_1
  have hr := e_832_1
  linear_combination hr

theorem publicBatchWrapper86_f16285 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 832 11) = a (.wire 81 71) * a (.virt 16376) := by
  have c51249 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51250 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51251 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_832_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row832 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_832_2
  simp only [← c51249, ← c51250, ← c51251] at e_832_2
  have hr := e_832_2
  linear_combination hr

theorem publicBatchWrapper86_f16286 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 832 15) = a (.wire 81 71) * a (.virt 16377) := by
  have c51252 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51253 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51254 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_832_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row832 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_832_3
  simp only [← c51252, ← c51253, ← c51254] at e_832_3
  have hr := e_832_3
  linear_combination hr

theorem publicBatchWrapper86_f16287 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 832 19) = a (.wire 81 71) * a (.virt 16378) := by
  have c51255 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51256 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51257 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_832_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row832 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_832_4
  simp only [← c51255, ← c51256, ← c51257] at e_832_4
  have hr := e_832_4
  linear_combination hr

theorem publicBatchWrapper86_f16288 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 832 23) = a (.wire 81 71) * a (.virt 16379) := by
  have c51258 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51259 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51260 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_832_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row832 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_832_5
  simp only [← c51258, ← c51259, ← c51260] at e_832_5
  have hr := e_832_5
  linear_combination hr

theorem publicBatchWrapper86_f16289 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 832 27) = a (.wire 81 71) * a (.virt 16380) := by
  have c51261 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51262 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51263 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_832_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row832 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_832_6
  simp only [← c51261, ← c51262, ← c51263] at e_832_6
  have hr := e_832_6
  linear_combination hr

theorem publicBatchWrapper86_f16290 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 832 31) = a (.wire 81 71) * a (.virt 16381) := by
  have c51264 := (publicBatchWrapper86_copies1602 a h).1
  have c51265 := (publicBatchWrapper86_copies1602 a h).2.1
  have c51266 := (publicBatchWrapper86_copies1602 a h).2.2.1
  have e_832_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row832 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_832_7
  simp only [← c51264, ← c51265, ← c51266] at e_832_7
  have hr := e_832_7
  linear_combination hr

theorem publicBatchWrapper86_f16291 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 832 35) = a (.wire 81 71) * a (.virt 16382) := by
  have c51267 := (publicBatchWrapper86_copies1602 a h).2.2.2.1
  have c51268 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.1
  have c51269 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.1
  have e_832_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row832 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_832_8
  simp only [← c51267, ← c51268, ← c51269] at e_832_8
  have hr := e_832_8
  linear_combination hr

theorem publicBatchWrapper86_f16292 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 832 39) = a (.wire 81 71) * a (.virt 16383) := by
  have c51270 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.1
  have c51271 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.1
  have c51272 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.1
  have e_832_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row832 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_832_9
  simp only [← c51270, ← c51271, ← c51272] at e_832_9
  have hr := e_832_9
  linear_combination hr

theorem publicBatchWrapper86_f16293 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 832 43) = a (.wire 81 71) * a (.virt 16384) := by
  have c51273 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.2.1
  have c51274 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.2.2.1
  have c51275 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_832_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row832 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_832_10
  simp only [← c51273, ← c51274, ← c51275] at e_832_10
  have hr := e_832_10
  linear_combination hr

theorem publicBatchWrapper86_f16294 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 832 47) = a (.wire 81 71) * a (.virt 16385) := by
  have c51276 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51277 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51278 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_832_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row832 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_832_11
  simp only [← c51276, ← c51277, ← c51278] at e_832_11
  have hr := e_832_11
  linear_combination hr

theorem publicBatchWrapper86_f16295 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 832 51) = a (.wire 81 71) * a (.virt 16386) := by
  have c51279 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51280 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51281 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_832_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row832 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_832_12
  simp only [← c51279, ← c51280, ← c51281] at e_832_12
  have hr := e_832_12
  linear_combination hr

theorem publicBatchWrapper86_f16296 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 832 55) = a (.wire 81 71) * a (.virt 16387) := by
  have c51282 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51283 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51284 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_832_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row832 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_832_13
  simp only [← c51282, ← c51283, ← c51284] at e_832_13
  have hr := e_832_13
  linear_combination hr

theorem publicBatchWrapper86_f16297 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 832 59) = a (.wire 81 71) * a (.virt 16388) := by
  have c51285 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51286 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51287 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_832_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row832 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_832_14
  simp only [← c51285, ← c51286, ← c51287] at e_832_14
  have hr := e_832_14
  linear_combination hr

theorem publicBatchWrapper86_f16298 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 832 63) = a (.wire 81 71) * a (.virt 16389) := by
  have c51288 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51289 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51290 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_832_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row832 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_832_15
  simp only [← c51288, ← c51289, ← c51290] at e_832_15
  have hr := e_832_15
  linear_combination hr

theorem publicBatchWrapper86_f16299 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 832 67) = a (.wire 81 71) * a (.virt 16390) := by
  have c51291 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51292 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51293 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_832_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row832 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_832_16
  simp only [← c51291, ← c51292, ← c51293] at e_832_16
  have hr := e_832_16
  linear_combination hr

theorem publicBatchWrapper86_f16300 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 832 71) = a (.wire 81 71) * a (.virt 16391) := by
  have c51294 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51295 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c51296 := (publicBatchWrapper86_copies1603 a h).1
  have e_832_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row832 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_832_17
  simp only [← c51294, ← c51295, ← c51296] at e_832_17
  have hr := e_832_17
  linear_combination hr

theorem publicBatchWrapper86_f16301 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 832 75) = a (.wire 81 71) * a (.virt 16392) := by
  have c51297 := (publicBatchWrapper86_copies1603 a h).2.1
  have c51298 := (publicBatchWrapper86_copies1603 a h).2.2.1
  have c51299 := (publicBatchWrapper86_copies1603 a h).2.2.2.1
  have e_832_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row832 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_832_18
  simp only [← c51297, ← c51298, ← c51299] at e_832_18
  have hr := e_832_18
  linear_combination hr

theorem publicBatchWrapper86_f16302 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 832 79) = a (.wire 81 71) * a (.virt 16393) := by
  have c51300 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.1
  have c51301 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.1
  have c51302 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.1
  have e_832_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row832 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_832_19
  simp only [← c51300, ← c51301, ← c51302] at e_832_19
  have hr := e_832_19
  linear_combination hr

theorem publicBatchWrapper86_f16303 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 833 3) = a (.wire 81 71) * a (.virt 16394) := by
  have c51303 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.1
  have c51304 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.1
  have c51305 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.2.1
  have e_833_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row833 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_833_0
  simp only [← c51303, ← c51304, ← c51305] at e_833_0
  have hr := e_833_0
  linear_combination hr

theorem publicBatchWrapper86_f16304 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 833 7) = a (.wire 81 71) * a (.virt 16395) := by
  have c51306 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.2.2.1
  have c51307 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c51308 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_833_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row833 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_833_1
  simp only [← c51306, ← c51307, ← c51308] at e_833_1
  have hr := e_833_1
  linear_combination hr

theorem publicBatchWrapper86_f16305 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 833 11) = a (.wire 81 71) * a (.virt 16396) := by
  have c51309 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51310 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51311 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_833_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row833 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_833_2
  simp only [← c51309, ← c51310, ← c51311] at e_833_2
  have hr := e_833_2
  linear_combination hr

theorem publicBatchWrapper86_f16306 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 833 15) = a (.wire 81 71) * a (.virt 16397) := by
  have c51312 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51313 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51314 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_833_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row833 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_833_3
  simp only [← c51312, ← c51313, ← c51314] at e_833_3
  have hr := e_833_3
  linear_combination hr

theorem publicBatchWrapper86_f16307 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 833 19) = a (.wire 81 71) * a (.virt 16398) := by
  have c51315 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51316 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51317 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_833_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row833 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_833_4
  simp only [← c51315, ← c51316, ← c51317] at e_833_4
  have hr := e_833_4
  linear_combination hr

theorem publicBatchWrapper86_f16308 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 833 23) = a (.wire 81 71) * a (.virt 16399) := by
  have c51318 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51319 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51320 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_833_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row833 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_833_5
  simp only [← c51318, ← c51319, ← c51320] at e_833_5
  have hr := e_833_5
  linear_combination hr

theorem publicBatchWrapper86_f16309 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 833 27) = a (.wire 81 71) * a (.virt 16400) := by
  have c51321 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51322 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51323 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_833_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row833 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_833_6
  simp only [← c51321, ← c51322, ← c51323] at e_833_6
  have hr := e_833_6
  linear_combination hr

theorem publicBatchWrapper86_f16310 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 833 31) = a (.wire 81 71) * a (.virt 16401) := by
  have c51324 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51325 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51326 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_833_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row833 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_833_7
  simp only [← c51324, ← c51325, ← c51326] at e_833_7
  have hr := e_833_7
  linear_combination hr

theorem publicBatchWrapper86_f16311 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 833 35) = a (.wire 83 27) * a (.virt 16570) := by
  have c51327 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c51328 := (publicBatchWrapper86_copies1604 a h).1
  have c51329 := (publicBatchWrapper86_copies1604 a h).2.1
  have e_833_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row833 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_833_8
  simp only [← c51327, ← c51328, ← c51329] at e_833_8
  have hr := e_833_8
  linear_combination hr

theorem publicBatchWrapper86_f16312 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 833 39) = a (.wire 83 27) * a (.virt 16571) := by
  have c51330 := (publicBatchWrapper86_copies1604 a h).2.2.1
  have c51331 := (publicBatchWrapper86_copies1604 a h).2.2.2.1
  have c51332 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.1
  have e_833_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row833 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_833_9
  simp only [← c51330, ← c51331, ← c51332] at e_833_9
  have hr := e_833_9
  linear_combination hr

theorem publicBatchWrapper86_f16313 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 833 43) = a (.wire 83 27) * a (.virt 16572) := by
  have c51333 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.1
  have c51334 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.1
  have c51335 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.1
  have e_833_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row833 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_833_10
  simp only [← c51333, ← c51334, ← c51335] at e_833_10
  have hr := e_833_10
  linear_combination hr

theorem publicBatchWrapper86_f16314 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 833 47) = a (.wire 83 27) * a (.virt 16573) := by
  have c51336 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.1
  have c51337 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.2.1
  have c51338 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_833_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row833 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_833_11
  simp only [← c51336, ← c51337, ← c51338] at e_833_11
  have hr := e_833_11
  linear_combination hr

theorem publicBatchWrapper86_f16315 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 833 51) = a (.wire 83 27) * a (.virt 16574) := by
  have c51339 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c51340 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51341 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_833_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row833 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_833_12
  simp only [← c51339, ← c51340, ← c51341] at e_833_12
  have hr := e_833_12
  linear_combination hr

theorem publicBatchWrapper86_f16316 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 833 55) = a (.wire 83 27) * a (.virt 16575) := by
  have c51342 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51343 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51344 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_833_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row833 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_833_13
  simp only [← c51342, ← c51343, ← c51344] at e_833_13
  have hr := e_833_13
  linear_combination hr

theorem publicBatchWrapper86_f16317 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 833 59) = a (.wire 83 27) * a (.virt 16576) := by
  have c51345 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51346 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51347 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_833_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row833 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_833_14
  simp only [← c51345, ← c51346, ← c51347] at e_833_14
  have hr := e_833_14
  linear_combination hr

theorem publicBatchWrapper86_f16318 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 833 63) = a (.wire 83 27) * a (.virt 16577) := by
  have c51348 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51349 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51350 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_833_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row833 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_833_15
  simp only [← c51348, ← c51349, ← c51350] at e_833_15
  have hr := e_833_15
  linear_combination hr

theorem publicBatchWrapper86_f16319 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 833 67) = a (.wire 83 27) * a (.virt 16578) := by
  have c51351 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51352 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51353 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_833_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row833 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_833_16
  simp only [← c51351, ← c51352, ← c51353] at e_833_16
  have hr := e_833_16
  linear_combination hr

theorem publicBatchWrapper86_f16320 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 833 71) = a (.wire 83 27) * a (.virt 16579) := by
  have c51354 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51355 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51356 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_833_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row833 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_833_17
  simp only [← c51354, ← c51355, ← c51356] at e_833_17
  have hr := e_833_17
  linear_combination hr

theorem publicBatchWrapper86_f16321 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 833 75) = a (.wire 83 27) * a (.virt 16580) := by
  have c51357 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51358 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51359 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_833_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row833 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_833_18
  simp only [← c51357, ← c51358, ← c51359] at e_833_18
  have hr := e_833_18
  linear_combination hr

theorem publicBatchWrapper86_f16322 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 833 79) = a (.wire 83 27) * a (.virt 16581) := by
  have c51360 := (publicBatchWrapper86_copies1605 a h).1
  have c51361 := (publicBatchWrapper86_copies1605 a h).2.1
  have c51362 := (publicBatchWrapper86_copies1605 a h).2.2.1
  have e_833_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row833 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_833_19
  simp only [← c51360, ← c51361, ← c51362] at e_833_19
  have hr := e_833_19
  linear_combination hr

theorem publicBatchWrapper86_f16323 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 834 3) = a (.wire 83 27) * a (.virt 16582) := by
  have c51363 := (publicBatchWrapper86_copies1605 a h).2.2.2.1
  have c51364 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.1
  have c51365 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.1
  have e_834_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row834 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_834_0
  simp only [← c51363, ← c51364, ← c51365] at e_834_0
  have hr := e_834_0
  linear_combination hr

theorem publicBatchWrapper86_f16324 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 834 7) = a (.wire 83 27) * a (.virt 16583) := by
  have c51366 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.1
  have c51367 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.1
  have c51368 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.1
  have e_834_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row834 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_834_1
  simp only [← c51366, ← c51367, ← c51368] at e_834_1
  have hr := e_834_1
  linear_combination hr

theorem publicBatchWrapper86_f16325 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 834 11) = a (.wire 83 27) * a (.virt 16584) := by
  have c51369 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.2.1
  have c51370 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.2.2.1
  have c51371 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_834_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row834 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_834_2
  simp only [← c51369, ← c51370, ← c51371] at e_834_2
  have hr := e_834_2
  linear_combination hr

theorem publicBatchWrapper86_f16326 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 834 15) = a (.wire 83 27) * a (.virt 16585) := by
  have c51372 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51373 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51374 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_834_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row834 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_834_3
  simp only [← c51372, ← c51373, ← c51374] at e_834_3
  have hr := e_834_3
  linear_combination hr

theorem publicBatchWrapper86_f16327 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 834 19) = a (.wire 83 27) * a (.virt 16586) := by
  have c51375 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51376 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51377 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_834_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row834 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_834_4
  simp only [← c51375, ← c51376, ← c51377] at e_834_4
  have hr := e_834_4
  linear_combination hr

theorem publicBatchWrapper86_f16328 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 834 23) = a (.wire 83 27) * a (.virt 16587) := by
  have c51378 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51379 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51380 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_834_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row834 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_834_5
  simp only [← c51378, ← c51379, ← c51380] at e_834_5
  have hr := e_834_5
  linear_combination hr

theorem publicBatchWrapper86_f16329 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 834 27) = a (.wire 83 27) * a (.virt 16588) := by
  have c51381 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51382 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51383 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_834_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row834 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_834_6
  simp only [← c51381, ← c51382, ← c51383] at e_834_6
  have hr := e_834_6
  linear_combination hr

theorem publicBatchWrapper86_f16330 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 834 31) = a (.wire 83 27) * a (.virt 16589) := by
  have c51384 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51385 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51386 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_834_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row834 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_834_7
  simp only [← c51384, ← c51385, ← c51386] at e_834_7
  have hr := e_834_7
  linear_combination hr

theorem publicBatchWrapper86_f16331 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 834 35) = a (.wire 83 27) * a (.virt 16590) := by
  have c51387 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51388 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51389 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_834_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row834 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_834_8
  simp only [← c51387, ← c51388, ← c51389] at e_834_8
  have hr := e_834_8
  linear_combination hr

theorem publicBatchWrapper86_f16332 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 834 39) = a (.wire 83 27) * a (.virt 16591) := by
  have c51390 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51391 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c51392 := (publicBatchWrapper86_copies1606 a h).1
  have e_834_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row834 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_834_9
  simp only [← c51390, ← c51391, ← c51392] at e_834_9
  have hr := e_834_9
  linear_combination hr

theorem publicBatchWrapper86_f16333 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 834 43) = a (.wire 83 27) * a (.virt 16592) := by
  have c51393 := (publicBatchWrapper86_copies1606 a h).2.1
  have c51394 := (publicBatchWrapper86_copies1606 a h).2.2.1
  have c51395 := (publicBatchWrapper86_copies1606 a h).2.2.2.1
  have e_834_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row834 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_834_10
  simp only [← c51393, ← c51394, ← c51395] at e_834_10
  have hr := e_834_10
  linear_combination hr

theorem publicBatchWrapper86_f16334 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 834 47) = a (.wire 83 27) * a (.virt 16593) := by
  have c51396 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.1
  have c51397 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.1
  have c51398 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.1
  have e_834_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row834 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_834_11
  simp only [← c51396, ← c51397, ← c51398] at e_834_11
  have hr := e_834_11
  linear_combination hr

theorem publicBatchWrapper86_f16335 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 834 51) = a (.wire 83 27) * a (.virt 16594) := by
  have c51399 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.1
  have c51400 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.1
  have c51401 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.2.1
  have e_834_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row834 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_834_12
  simp only [← c51399, ← c51400, ← c51401] at e_834_12
  have hr := e_834_12
  linear_combination hr

theorem publicBatchWrapper86_f16336 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 834 55) = a (.wire 83 27) * a (.virt 16595) := by
  have c51402 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.2.2.1
  have c51403 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c51404 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_834_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row834 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_834_13
  simp only [← c51402, ← c51403, ← c51404] at e_834_13
  have hr := e_834_13
  linear_combination hr

theorem publicBatchWrapper86_f16337 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 834 59) = a (.wire 83 27) * a (.virt 16596) := by
  have c51405 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51406 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51407 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_834_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row834 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_834_14
  simp only [← c51405, ← c51406, ← c51407] at e_834_14
  have hr := e_834_14
  linear_combination hr

theorem publicBatchWrapper86_f16338 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 834 63) = a (.wire 83 27) * a (.virt 16597) := by
  have c51408 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51409 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51410 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_834_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row834 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_834_15
  simp only [← c51408, ← c51409, ← c51410] at e_834_15
  have hr := e_834_15
  linear_combination hr

theorem publicBatchWrapper86_f16339 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 834 67) = a (.wire 83 27) * a (.virt 16598) := by
  have c51411 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51412 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51413 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_834_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row834 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_834_16
  simp only [← c51411, ← c51412, ← c51413] at e_834_16
  have hr := e_834_16
  linear_combination hr

theorem publicBatchWrapper86_f16340 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 834 71) = a (.wire 83 27) * a (.virt 16599) := by
  have c51414 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51415 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51416 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_834_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row834 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_834_17
  simp only [← c51414, ← c51415, ← c51416] at e_834_17
  have hr := e_834_17
  linear_combination hr

theorem publicBatchWrapper86_f16341 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 834 75) = a (.wire 83 27) * a (.virt 16600) := by
  have c51417 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51418 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51419 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_834_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row834 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_834_18
  simp only [← c51417, ← c51418, ← c51419] at e_834_18
  have hr := e_834_18
  linear_combination hr

theorem publicBatchWrapper86_f16342 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 834 79) = a (.wire 83 27) * a (.virt 16601) := by
  have c51420 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51421 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51422 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_834_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row834 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_834_19
  simp only [← c51420, ← c51421, ← c51422] at e_834_19
  have hr := e_834_19
  linear_combination hr

theorem publicBatchWrapper86_f16343 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 835 3) = a (.wire 83 63) * a (.virt 16770) := by
  have c51423 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c51424 := (publicBatchWrapper86_copies1607 a h).1
  have c51425 := (publicBatchWrapper86_copies1607 a h).2.1
  have e_835_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row835 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_835_0
  simp only [← c51423, ← c51424, ← c51425] at e_835_0
  have hr := e_835_0
  linear_combination hr

theorem publicBatchWrapper86_f16344 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 835 7) = a (.wire 83 63) * a (.virt 16771) := by
  have c51426 := (publicBatchWrapper86_copies1607 a h).2.2.1
  have c51427 := (publicBatchWrapper86_copies1607 a h).2.2.2.1
  have c51428 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.1
  have e_835_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row835 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_835_1
  simp only [← c51426, ← c51427, ← c51428] at e_835_1
  have hr := e_835_1
  linear_combination hr

theorem publicBatchWrapper86_f16345 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 835 11) = a (.wire 83 63) * a (.virt 16772) := by
  have c51429 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.1
  have c51430 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.1
  have c51431 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.1
  have e_835_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row835 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_835_2
  simp only [← c51429, ← c51430, ← c51431] at e_835_2
  have hr := e_835_2
  linear_combination hr

theorem publicBatchWrapper86_f16346 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 835 15) = a (.wire 83 63) * a (.virt 16773) := by
  have c51432 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.1
  have c51433 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.2.1
  have c51434 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_835_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row835 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_835_3
  simp only [← c51432, ← c51433, ← c51434] at e_835_3
  have hr := e_835_3
  linear_combination hr

theorem publicBatchWrapper86_f16347 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 835 19) = a (.wire 83 63) * a (.virt 16774) := by
  have c51435 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c51436 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51437 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_835_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row835 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_835_4
  simp only [← c51435, ← c51436, ← c51437] at e_835_4
  have hr := e_835_4
  linear_combination hr

theorem publicBatchWrapper86_f16348 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 835 23) = a (.wire 83 63) * a (.virt 16775) := by
  have c51438 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51439 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51440 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_835_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row835 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_835_5
  simp only [← c51438, ← c51439, ← c51440] at e_835_5
  have hr := e_835_5
  linear_combination hr

theorem publicBatchWrapper86_f16349 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 835 27) = a (.wire 83 63) * a (.virt 16776) := by
  have c51441 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51442 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51443 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_835_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row835 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_835_6
  simp only [← c51441, ← c51442, ← c51443] at e_835_6
  have hr := e_835_6
  linear_combination hr

theorem publicBatchWrapper86_f16350 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 835 31) = a (.wire 83 63) * a (.virt 16777) := by
  have c51444 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51445 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51446 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_835_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row835 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_835_7
  simp only [← c51444, ← c51445, ← c51446] at e_835_7
  have hr := e_835_7
  linear_combination hr

theorem publicBatchWrapper86_f16351 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 835 35) = a (.wire 83 63) * a (.virt 16778) := by
  have c51447 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51448 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51449 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_835_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row835 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_835_8
  simp only [← c51447, ← c51448, ← c51449] at e_835_8
  have hr := e_835_8
  linear_combination hr

theorem publicBatchWrapper86_f16352 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 835 39) = a (.wire 83 63) * a (.virt 16779) := by
  have c51450 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51451 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51452 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_835_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row835 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_835_9
  simp only [← c51450, ← c51451, ← c51452] at e_835_9
  have hr := e_835_9
  linear_combination hr

theorem publicBatchWrapper86_f16353 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 835 43) = a (.wire 83 63) * a (.virt 16780) := by
  have c51453 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51454 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51455 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_835_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row835 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_835_10
  simp only [← c51453, ← c51454, ← c51455] at e_835_10
  have hr := e_835_10
  linear_combination hr

theorem publicBatchWrapper86_f16354 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 835 47) = a (.wire 83 63) * a (.virt 16781) := by
  have c51456 := (publicBatchWrapper86_copies1608 a h).1
  have c51457 := (publicBatchWrapper86_copies1608 a h).2.1
  have c51458 := (publicBatchWrapper86_copies1608 a h).2.2.1
  have e_835_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row835 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_835_11
  simp only [← c51456, ← c51457, ← c51458] at e_835_11
  have hr := e_835_11
  linear_combination hr

theorem publicBatchWrapper86_f16355 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 835 51) = a (.wire 83 63) * a (.virt 16782) := by
  have c51459 := (publicBatchWrapper86_copies1608 a h).2.2.2.1
  have c51460 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.1
  have c51461 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.1
  have e_835_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row835 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_835_12
  simp only [← c51459, ← c51460, ← c51461] at e_835_12
  have hr := e_835_12
  linear_combination hr

theorem publicBatchWrapper86_f16356 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 835 55) = a (.wire 83 63) * a (.virt 16783) := by
  have c51462 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.1
  have c51463 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.1
  have c51464 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.1
  have e_835_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row835 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_835_13
  simp only [← c51462, ← c51463, ← c51464] at e_835_13
  have hr := e_835_13
  linear_combination hr

theorem publicBatchWrapper86_f16357 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 835 59) = a (.wire 83 63) * a (.virt 16784) := by
  have c51465 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.2.1
  have c51466 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.2.2.1
  have c51467 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_835_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row835 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_835_14
  simp only [← c51465, ← c51466, ← c51467] at e_835_14
  have hr := e_835_14
  linear_combination hr

theorem publicBatchWrapper86_f16358 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 835 63) = a (.wire 83 63) * a (.virt 16785) := by
  have c51468 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51469 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51470 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_835_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row835 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_835_15
  simp only [← c51468, ← c51469, ← c51470] at e_835_15
  have hr := e_835_15
  linear_combination hr

theorem publicBatchWrapper86_f16359 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 835 67) = a (.wire 83 63) * a (.virt 16786) := by
  have c51471 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51472 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51473 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_835_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row835 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_835_16
  simp only [← c51471, ← c51472, ← c51473] at e_835_16
  have hr := e_835_16
  linear_combination hr

theorem publicBatchWrapper86_f16360 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 835 71) = a (.wire 83 63) * a (.virt 16787) := by
  have c51474 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51475 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51476 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_835_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row835 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_835_17
  simp only [← c51474, ← c51475, ← c51476] at e_835_17
  have hr := e_835_17
  linear_combination hr

theorem publicBatchWrapper86_f16361 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 835 75) = a (.wire 83 63) * a (.virt 16788) := by
  have c51477 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51478 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51479 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_835_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row835 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_835_18
  simp only [← c51477, ← c51478, ← c51479] at e_835_18
  have hr := e_835_18
  linear_combination hr

theorem publicBatchWrapper86_f16362 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 835 79) = a (.wire 83 63) * a (.virt 16789) := by
  have c51480 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51481 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51482 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_835_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row835 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_835_19
  simp only [← c51480, ← c51481, ← c51482] at e_835_19
  have hr := e_835_19
  linear_combination hr

theorem publicBatchWrapper86_f16363 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 836 3) = a (.wire 83 63) * a (.virt 16790) := by
  have c51483 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51484 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51485 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_836_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row836 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_836_0
  simp only [← c51483, ← c51484, ← c51485] at e_836_0
  have hr := e_836_0
  linear_combination hr

theorem publicBatchWrapper86_f16364 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 836 7) = a (.wire 83 63) * a (.virt 16791) := by
  have c51486 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51487 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c51488 := (publicBatchWrapper86_copies1609 a h).1
  have e_836_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row836 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_836_1
  simp only [← c51486, ← c51487, ← c51488] at e_836_1
  have hr := e_836_1
  linear_combination hr

theorem publicBatchWrapper86_f16365 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 836 11) = a (.wire 83 63) * a (.virt 16792) := by
  have c51489 := (publicBatchWrapper86_copies1609 a h).2.1
  have c51490 := (publicBatchWrapper86_copies1609 a h).2.2.1
  have c51491 := (publicBatchWrapper86_copies1609 a h).2.2.2.1
  have e_836_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row836 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_836_2
  simp only [← c51489, ← c51490, ← c51491] at e_836_2
  have hr := e_836_2
  linear_combination hr

theorem publicBatchWrapper86_f16366 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 836 15) = a (.wire 83 63) * a (.virt 16793) := by
  have c51492 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.1
  have c51493 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.1
  have c51494 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.1
  have e_836_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row836 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_836_3
  simp only [← c51492, ← c51493, ← c51494] at e_836_3
  have hr := e_836_3
  linear_combination hr

theorem publicBatchWrapper86_f16367 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 836 19) = a (.wire 83 63) * a (.virt 16794) := by
  have c51495 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.1
  have c51496 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.1
  have c51497 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.2.1
  have e_836_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row836 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_836_4
  simp only [← c51495, ← c51496, ← c51497] at e_836_4
  have hr := e_836_4
  linear_combination hr

theorem publicBatchWrapper86_f16368 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 836 23) = a (.wire 83 63) * a (.virt 16795) := by
  have c51498 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.2.2.1
  have c51499 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c51500 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_836_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row836 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_836_5
  simp only [← c51498, ← c51499, ← c51500] at e_836_5
  have hr := e_836_5
  linear_combination hr

theorem publicBatchWrapper86_f16369 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 836 27) = a (.wire 83 63) * a (.virt 16796) := by
  have c51501 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51502 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51503 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_836_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row836 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_836_6
  simp only [← c51501, ← c51502, ← c51503] at e_836_6
  have hr := e_836_6
  linear_combination hr

theorem publicBatchWrapper86_f16370 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 836 31) = a (.wire 83 63) * a (.virt 16797) := by
  have c51504 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51505 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51506 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_836_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row836 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_836_7
  simp only [← c51504, ← c51505, ← c51506] at e_836_7
  have hr := e_836_7
  linear_combination hr

theorem publicBatchWrapper86_f16371 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 836 35) = a (.wire 83 63) * a (.virt 16798) := by
  have c51507 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51508 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51509 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_836_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row836 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_836_8
  simp only [← c51507, ← c51508, ← c51509] at e_836_8
  have hr := e_836_8
  linear_combination hr

theorem publicBatchWrapper86_f16372 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 836 39) = a (.wire 83 63) * a (.virt 16799) := by
  have c51510 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51511 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51512 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_836_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row836 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_836_9
  simp only [← c51510, ← c51511, ← c51512] at e_836_9
  have hr := e_836_9
  linear_combination hr

theorem publicBatchWrapper86_f16373 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 836 43) = a (.wire 83 63) * a (.virt 16800) := by
  have c51513 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51514 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51515 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_836_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row836 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_836_10
  simp only [← c51513, ← c51514, ← c51515] at e_836_10
  have hr := e_836_10
  linear_combination hr

theorem publicBatchWrapper86_f16374 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 836 47) = a (.wire 83 63) * a (.virt 16801) := by
  have c51516 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51517 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51518 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_836_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row836 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_836_11
  simp only [← c51516, ← c51517, ← c51518] at e_836_11
  have hr := e_836_11
  linear_combination hr

theorem publicBatchWrapper86_f16375 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 836 51) = a (.wire 86 19) * a (.virt 16970) := by
  have c51519 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c51520 := (publicBatchWrapper86_copies1610 a h).1
  have c51521 := (publicBatchWrapper86_copies1610 a h).2.1
  have e_836_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row836 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_836_12
  simp only [← c51519, ← c51520, ← c51521] at e_836_12
  have hr := e_836_12
  linear_combination hr

theorem publicBatchWrapper86_f16376 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 836 55) = a (.wire 86 19) * a (.virt 16971) := by
  have c51522 := (publicBatchWrapper86_copies1610 a h).2.2.1
  have c51523 := (publicBatchWrapper86_copies1610 a h).2.2.2.1
  have c51524 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.1
  have e_836_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row836 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_836_13
  simp only [← c51522, ← c51523, ← c51524] at e_836_13
  have hr := e_836_13
  linear_combination hr

theorem publicBatchWrapper86_f16377 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 836 59) = a (.wire 86 19) * a (.virt 16972) := by
  have c51525 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.1
  have c51526 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.1
  have c51527 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.1
  have e_836_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row836 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_836_14
  simp only [← c51525, ← c51526, ← c51527] at e_836_14
  have hr := e_836_14
  linear_combination hr

theorem publicBatchWrapper86_f16378 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 836 63) = a (.wire 86 19) * a (.virt 16973) := by
  have c51528 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.1
  have c51529 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.2.1
  have c51530 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_836_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row836 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_836_15
  simp only [← c51528, ← c51529, ← c51530] at e_836_15
  have hr := e_836_15
  linear_combination hr

theorem publicBatchWrapper86_f16379 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 836 67) = a (.wire 86 19) * a (.virt 16974) := by
  have c51531 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c51532 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51533 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_836_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row836 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_836_16
  simp only [← c51531, ← c51532, ← c51533] at e_836_16
  have hr := e_836_16
  linear_combination hr

theorem publicBatchWrapper86_f16380 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 836 71) = a (.wire 86 19) * a (.virt 16975) := by
  have c51534 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51535 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51536 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_836_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row836 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_836_17
  simp only [← c51534, ← c51535, ← c51536] at e_836_17
  have hr := e_836_17
  linear_combination hr

theorem publicBatchWrapper86_f16381 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 836 75) = a (.wire 86 19) * a (.virt 16976) := by
  have c51537 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51538 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51539 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_836_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row836 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_836_18
  simp only [← c51537, ← c51538, ← c51539] at e_836_18
  have hr := e_836_18
  linear_combination hr

theorem publicBatchWrapper86_f16382 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 836 79) = a (.wire 86 19) * a (.virt 16977) := by
  have c51540 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51541 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51542 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_836_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row836 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_836_19
  simp only [← c51540, ← c51541, ← c51542] at e_836_19
  have hr := e_836_19
  linear_combination hr

theorem publicBatchWrapper86_f16383 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 837 3) = a (.wire 86 19) * a (.virt 16978) := by
  have c51543 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51544 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51545 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_837_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row837 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_837_0
  simp only [← c51543, ← c51544, ← c51545] at e_837_0
  have hr := e_837_0
  linear_combination hr

theorem publicBatchWrapper86_f16384 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 837 7) = a (.wire 86 19) * a (.virt 16979) := by
  have c51546 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51547 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51548 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_837_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row837 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_837_1
  simp only [← c51546, ← c51547, ← c51548] at e_837_1
  have hr := e_837_1
  linear_combination hr

theorem publicBatchWrapper86_f16385 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 837 11) = a (.wire 86 19) * a (.virt 16980) := by
  have c51549 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51550 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51551 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_837_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row837 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_837_2
  simp only [← c51549, ← c51550, ← c51551] at e_837_2
  have hr := e_837_2
  linear_combination hr

theorem publicBatchWrapper86_f16386 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 837 15) = a (.wire 86 19) * a (.virt 16981) := by
  have c51552 := (publicBatchWrapper86_copies1611 a h).1
  have c51553 := (publicBatchWrapper86_copies1611 a h).2.1
  have c51554 := (publicBatchWrapper86_copies1611 a h).2.2.1
  have e_837_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row837 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_837_3
  simp only [← c51552, ← c51553, ← c51554] at e_837_3
  have hr := e_837_3
  linear_combination hr

theorem publicBatchWrapper86_f16387 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 837 19) = a (.wire 86 19) * a (.virt 16982) := by
  have c51555 := (publicBatchWrapper86_copies1611 a h).2.2.2.1
  have c51556 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.1
  have c51557 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.1
  have e_837_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row837 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_837_4
  simp only [← c51555, ← c51556, ← c51557] at e_837_4
  have hr := e_837_4
  linear_combination hr

theorem publicBatchWrapper86_f16388 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 837 23) = a (.wire 86 19) * a (.virt 16983) := by
  have c51558 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.1
  have c51559 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.1
  have c51560 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.1
  have e_837_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row837 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_837_5
  simp only [← c51558, ← c51559, ← c51560] at e_837_5
  have hr := e_837_5
  linear_combination hr

theorem publicBatchWrapper86_f16389 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 837 27) = a (.wire 86 19) * a (.virt 16984) := by
  have c51561 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.2.1
  have c51562 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.2.2.1
  have c51563 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_837_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row837 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_837_6
  simp only [← c51561, ← c51562, ← c51563] at e_837_6
  have hr := e_837_6
  linear_combination hr

theorem publicBatchWrapper86_f16390 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 837 31) = a (.wire 86 19) * a (.virt 16985) := by
  have c51564 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51565 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51566 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_837_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row837 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_837_7
  simp only [← c51564, ← c51565, ← c51566] at e_837_7
  have hr := e_837_7
  linear_combination hr

theorem publicBatchWrapper86_f16391 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 837 35) = a (.wire 86 19) * a (.virt 16986) := by
  have c51567 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51568 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51569 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_837_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row837 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_837_8
  simp only [← c51567, ← c51568, ← c51569] at e_837_8
  have hr := e_837_8
  linear_combination hr

theorem publicBatchWrapper86_f16392 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 837 39) = a (.wire 86 19) * a (.virt 16987) := by
  have c51570 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51571 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51572 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_837_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row837 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_837_9
  simp only [← c51570, ← c51571, ← c51572] at e_837_9
  have hr := e_837_9
  linear_combination hr

theorem publicBatchWrapper86_f16393 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 837 43) = a (.wire 86 19) * a (.virt 16988) := by
  have c51573 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51574 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51575 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_837_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row837 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_837_10
  simp only [← c51573, ← c51574, ← c51575] at e_837_10
  have hr := e_837_10
  linear_combination hr

theorem publicBatchWrapper86_f16394 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 837 47) = a (.wire 86 19) * a (.virt 16989) := by
  have c51576 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51577 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51578 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_837_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row837 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_837_11
  simp only [← c51576, ← c51577, ← c51578] at e_837_11
  have hr := e_837_11
  linear_combination hr

theorem publicBatchWrapper86_f16395 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 837 51) = a (.wire 86 19) * a (.virt 16990) := by
  have c51579 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51580 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51581 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_837_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row837 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_837_12
  simp only [← c51579, ← c51580, ← c51581] at e_837_12
  have hr := e_837_12
  linear_combination hr

theorem publicBatchWrapper86_f16396 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 837 55) = a (.wire 86 19) * a (.virt 16991) := by
  have c51582 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51583 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c51584 := (publicBatchWrapper86_copies1612 a h).1
  have e_837_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row837 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_837_13
  simp only [← c51582, ← c51583, ← c51584] at e_837_13
  have hr := e_837_13
  linear_combination hr

theorem publicBatchWrapper86_f16397 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 837 59) = a (.wire 86 19) * a (.virt 16992) := by
  have c51585 := (publicBatchWrapper86_copies1612 a h).2.1
  have c51586 := (publicBatchWrapper86_copies1612 a h).2.2.1
  have c51587 := (publicBatchWrapper86_copies1612 a h).2.2.2.1
  have e_837_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row837 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_837_14
  simp only [← c51585, ← c51586, ← c51587] at e_837_14
  have hr := e_837_14
  linear_combination hr

theorem publicBatchWrapper86_f16398 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 837 63) = a (.wire 86 19) * a (.virt 16993) := by
  have c51588 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.1
  have c51589 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.1
  have c51590 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.1
  have e_837_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row837 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_837_15
  simp only [← c51588, ← c51589, ← c51590] at e_837_15
  have hr := e_837_15
  linear_combination hr

theorem publicBatchWrapper86_f16399 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 837 67) = a (.wire 86 19) * a (.virt 16994) := by
  have c51591 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.1
  have c51592 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.1
  have c51593 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.2.1
  have e_837_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row837 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_837_16
  simp only [← c51591, ← c51592, ← c51593] at e_837_16
  have hr := e_837_16
  linear_combination hr

theorem publicBatchWrapper86_f16400 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 837 71) = a (.wire 86 19) * a (.virt 16995) := by
  have c51594 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.2.2.1
  have c51595 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c51596 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_837_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row837 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_837_17
  simp only [← c51594, ← c51595, ← c51596] at e_837_17
  have hr := e_837_17
  linear_combination hr

theorem publicBatchWrapper86_f16401 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 837 75) = a (.wire 86 19) * a (.virt 16996) := by
  have c51597 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51598 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51599 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_837_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row837 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_837_18
  simp only [← c51597, ← c51598, ← c51599] at e_837_18
  have hr := e_837_18
  linear_combination hr

theorem publicBatchWrapper86_f16402 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 837 79) = a (.wire 86 19) * a (.virt 16997) := by
  have c51600 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51601 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51602 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_837_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row837 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_837_19
  simp only [← c51600, ← c51601, ← c51602] at e_837_19
  have hr := e_837_19
  linear_combination hr

theorem publicBatchWrapper86_f16403 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 838 3) = a (.wire 86 19) * a (.virt 16998) := by
  have c51603 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51604 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51605 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_838_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row838 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_838_0
  simp only [← c51603, ← c51604, ← c51605] at e_838_0
  have hr := e_838_0
  linear_combination hr

theorem publicBatchWrapper86_f16404 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 838 7) = a (.wire 86 19) * a (.virt 16999) := by
  have c51606 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51607 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51608 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_838_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row838 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_838_1
  simp only [← c51606, ← c51607, ← c51608] at e_838_1
  have hr := e_838_1
  linear_combination hr

theorem publicBatchWrapper86_f16405 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 838 11) = a (.wire 86 19) * a (.virt 17000) := by
  have c51609 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51610 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51611 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_838_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row838 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_838_2
  simp only [← c51609, ← c51610, ← c51611] at e_838_2
  have hr := e_838_2
  linear_combination hr

theorem publicBatchWrapper86_f16406 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 838 15) = a (.wire 86 19) * a (.virt 17001) := by
  have c51612 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51613 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51614 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_838_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row838 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_838_3
  simp only [← c51612, ← c51613, ← c51614] at e_838_3
  have hr := e_838_3
  linear_combination hr

theorem publicBatchWrapper86_f16407 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 838 19) = a (.wire 86 55) * a (.virt 17170) := by
  have c51615 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c51616 := (publicBatchWrapper86_copies1613 a h).1
  have c51617 := (publicBatchWrapper86_copies1613 a h).2.1
  have e_838_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row838 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_838_4
  simp only [← c51615, ← c51616, ← c51617] at e_838_4
  have hr := e_838_4
  linear_combination hr

theorem publicBatchWrapper86_f16408 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 838 23) = a (.wire 86 55) * a (.virt 17171) := by
  have c51618 := (publicBatchWrapper86_copies1613 a h).2.2.1
  have c51619 := (publicBatchWrapper86_copies1613 a h).2.2.2.1
  have c51620 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.1
  have e_838_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row838 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_838_5
  simp only [← c51618, ← c51619, ← c51620] at e_838_5
  have hr := e_838_5
  linear_combination hr

theorem publicBatchWrapper86_f16409 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 838 27) = a (.wire 86 55) * a (.virt 17172) := by
  have c51621 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.1
  have c51622 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.1
  have c51623 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.1
  have e_838_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row838 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_838_6
  simp only [← c51621, ← c51622, ← c51623] at e_838_6
  have hr := e_838_6
  linear_combination hr

theorem publicBatchWrapper86_f16410 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 838 31) = a (.wire 86 55) * a (.virt 17173) := by
  have c51624 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.1
  have c51625 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.2.1
  have c51626 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_838_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row838 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_838_7
  simp only [← c51624, ← c51625, ← c51626] at e_838_7
  have hr := e_838_7
  linear_combination hr

theorem publicBatchWrapper86_f16411 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 838 35) = a (.wire 86 55) * a (.virt 17174) := by
  have c51627 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c51628 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51629 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_838_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row838 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_838_8
  simp only [← c51627, ← c51628, ← c51629] at e_838_8
  have hr := e_838_8
  linear_combination hr

theorem publicBatchWrapper86_f16412 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 838 39) = a (.wire 86 55) * a (.virt 17175) := by
  have c51630 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51631 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51632 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_838_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row838 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_838_9
  simp only [← c51630, ← c51631, ← c51632] at e_838_9
  have hr := e_838_9
  linear_combination hr

theorem publicBatchWrapper86_f16413 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 838 43) = a (.wire 86 55) * a (.virt 17176) := by
  have c51633 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51634 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51635 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_838_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row838 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_838_10
  simp only [← c51633, ← c51634, ← c51635] at e_838_10
  have hr := e_838_10
  linear_combination hr

theorem publicBatchWrapper86_f16414 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 838 47) = a (.wire 86 55) * a (.virt 17177) := by
  have c51636 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51637 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51638 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_838_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row838 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_838_11
  simp only [← c51636, ← c51637, ← c51638] at e_838_11
  have hr := e_838_11
  linear_combination hr

theorem publicBatchWrapper86_f16415 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 838 51) = a (.wire 86 55) * a (.virt 17178) := by
  have c51639 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51640 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51641 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_838_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row838 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_838_12
  simp only [← c51639, ← c51640, ← c51641] at e_838_12
  have hr := e_838_12
  linear_combination hr

theorem publicBatchWrapper86_f16416 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 838 55) = a (.wire 86 55) * a (.virt 17179) := by
  have c51642 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51643 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51644 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_838_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row838 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_838_13
  simp only [← c51642, ← c51643, ← c51644] at e_838_13
  have hr := e_838_13
  linear_combination hr

theorem publicBatchWrapper86_f16417 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 838 59) = a (.wire 86 55) * a (.virt 17180) := by
  have c51645 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51646 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51647 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_838_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row838 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_838_14
  simp only [← c51645, ← c51646, ← c51647] at e_838_14
  have hr := e_838_14
  linear_combination hr

theorem publicBatchWrapper86_f16418 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 838 63) = a (.wire 86 55) * a (.virt 17181) := by
  have c51648 := (publicBatchWrapper86_copies1614 a h).1
  have c51649 := (publicBatchWrapper86_copies1614 a h).2.1
  have c51650 := (publicBatchWrapper86_copies1614 a h).2.2.1
  have e_838_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row838 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_838_15
  simp only [← c51648, ← c51649, ← c51650] at e_838_15
  have hr := e_838_15
  linear_combination hr

theorem publicBatchWrapper86_f16419 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 838 67) = a (.wire 86 55) * a (.virt 17182) := by
  have c51651 := (publicBatchWrapper86_copies1614 a h).2.2.2.1
  have c51652 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.1
  have c51653 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.1
  have e_838_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row838 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_838_16
  simp only [← c51651, ← c51652, ← c51653] at e_838_16
  have hr := e_838_16
  linear_combination hr

theorem publicBatchWrapper86_f16420 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 838 71) = a (.wire 86 55) * a (.virt 17183) := by
  have c51654 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.1
  have c51655 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.1
  have c51656 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.1
  have e_838_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row838 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_838_17
  simp only [← c51654, ← c51655, ← c51656] at e_838_17
  have hr := e_838_17
  linear_combination hr

theorem publicBatchWrapper86_f16421 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 838 75) = a (.wire 86 55) * a (.virt 17184) := by
  have c51657 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.2.1
  have c51658 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.2.2.1
  have c51659 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_838_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row838 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_838_18
  simp only [← c51657, ← c51658, ← c51659] at e_838_18
  have hr := e_838_18
  linear_combination hr

theorem publicBatchWrapper86_f16422 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 838 79) = a (.wire 86 55) * a (.virt 17185) := by
  have c51660 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51661 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51662 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_838_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row838 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_838_19
  simp only [← c51660, ← c51661, ← c51662] at e_838_19
  have hr := e_838_19
  linear_combination hr

theorem publicBatchWrapper86_f16423 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 839 3) = a (.wire 86 55) * a (.virt 17186) := by
  have c51663 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51664 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51665 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_839_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row839 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_839_0
  simp only [← c51663, ← c51664, ← c51665] at e_839_0
  have hr := e_839_0
  linear_combination hr

theorem publicBatchWrapper86_f16424 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 839 7) = a (.wire 86 55) * a (.virt 17187) := by
  have c51666 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51667 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51668 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_839_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row839 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_839_1
  simp only [← c51666, ← c51667, ← c51668] at e_839_1
  have hr := e_839_1
  linear_combination hr

theorem publicBatchWrapper86_f16425 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 839 11) = a (.wire 86 55) * a (.virt 17188) := by
  have c51669 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51670 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51671 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_839_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row839 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_839_2
  simp only [← c51669, ← c51670, ← c51671] at e_839_2
  have hr := e_839_2
  linear_combination hr

theorem publicBatchWrapper86_f16426 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 839 15) = a (.wire 86 55) * a (.virt 17189) := by
  have c51672 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51673 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51674 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_839_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row839 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_839_3
  simp only [← c51672, ← c51673, ← c51674] at e_839_3
  have hr := e_839_3
  linear_combination hr

theorem publicBatchWrapper86_f16427 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 839 19) = a (.wire 86 55) * a (.virt 17190) := by
  have c51675 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51676 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51677 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_839_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row839 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_839_4
  simp only [← c51675, ← c51676, ← c51677] at e_839_4
  have hr := e_839_4
  linear_combination hr

theorem publicBatchWrapper86_f16428 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 839 23) = a (.wire 86 55) * a (.virt 17191) := by
  have c51678 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51679 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c51680 := (publicBatchWrapper86_copies1615 a h).1
  have e_839_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row839 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_839_5
  simp only [← c51678, ← c51679, ← c51680] at e_839_5
  have hr := e_839_5
  linear_combination hr

theorem publicBatchWrapper86_f16429 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 839 27) = a (.wire 86 55) * a (.virt 17192) := by
  have c51681 := (publicBatchWrapper86_copies1615 a h).2.1
  have c51682 := (publicBatchWrapper86_copies1615 a h).2.2.1
  have c51683 := (publicBatchWrapper86_copies1615 a h).2.2.2.1
  have e_839_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row839 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_839_6
  simp only [← c51681, ← c51682, ← c51683] at e_839_6
  have hr := e_839_6
  linear_combination hr

theorem publicBatchWrapper86_f16430 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 839 31) = a (.wire 86 55) * a (.virt 17193) := by
  have c51684 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.1
  have c51685 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.1
  have c51686 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.1
  have e_839_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row839 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_839_7
  simp only [← c51684, ← c51685, ← c51686] at e_839_7
  have hr := e_839_7
  linear_combination hr

theorem publicBatchWrapper86_f16431 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 839 35) = a (.wire 86 55) * a (.virt 17194) := by
  have c51687 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.1
  have c51688 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.1
  have c51689 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.2.1
  have e_839_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row839 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_839_8
  simp only [← c51687, ← c51688, ← c51689] at e_839_8
  have hr := e_839_8
  linear_combination hr

theorem publicBatchWrapper86_f16432 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 839 39) = a (.wire 86 55) * a (.virt 17195) := by
  have c51690 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.2.2.1
  have c51691 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c51692 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_839_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row839 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_839_9
  simp only [← c51690, ← c51691, ← c51692] at e_839_9
  have hr := e_839_9
  linear_combination hr

theorem publicBatchWrapper86_f16433 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 839 43) = a (.wire 86 55) * a (.virt 17196) := by
  have c51693 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51694 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51695 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_839_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row839 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_839_10
  simp only [← c51693, ← c51694, ← c51695] at e_839_10
  have hr := e_839_10
  linear_combination hr

theorem publicBatchWrapper86_f16434 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 839 47) = a (.wire 86 55) * a (.virt 17197) := by
  have c51696 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51697 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51698 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_839_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row839 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_839_11
  simp only [← c51696, ← c51697, ← c51698] at e_839_11
  have hr := e_839_11
  linear_combination hr

theorem publicBatchWrapper86_f16435 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 839 51) = a (.wire 86 55) * a (.virt 17198) := by
  have c51699 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51700 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51701 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_839_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row839 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_839_12
  simp only [← c51699, ← c51700, ← c51701] at e_839_12
  have hr := e_839_12
  linear_combination hr

theorem publicBatchWrapper86_f16436 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 839 55) = a (.wire 86 55) * a (.virt 17199) := by
  have c51702 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51703 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51704 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_839_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row839 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_839_13
  simp only [← c51702, ← c51703, ← c51704] at e_839_13
  have hr := e_839_13
  linear_combination hr

theorem publicBatchWrapper86_f16437 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 839 59) = a (.wire 86 55) * a (.virt 17200) := by
  have c51705 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51706 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51707 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_839_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row839 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_839_14
  simp only [← c51705, ← c51706, ← c51707] at e_839_14
  have hr := e_839_14
  linear_combination hr

theorem publicBatchWrapper86_f16438 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 839 63) = a (.wire 86 55) * a (.virt 17201) := by
  have c51708 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51709 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51710 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_839_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row839 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_839_15
  simp only [← c51708, ← c51709, ← c51710] at e_839_15
  have hr := e_839_15
  linear_combination hr

end Plonky2Spec.Generated
