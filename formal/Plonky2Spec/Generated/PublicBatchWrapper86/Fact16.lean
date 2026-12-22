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
    a (.wire 803 35) = a (.wire 81 71) * a (.virt 16282) := by
  have c49527 := (publicBatchWrapper86_copies1547 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49528 := (publicBatchWrapper86_copies1547 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49529 := (publicBatchWrapper86_copies1547 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_803_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row803 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_803_8
  simp only [← c49527, ← c49528, ← c49529] at e_803_8
  have hr := e_803_8
  linear_combination hr

theorem publicBatchWrapper86_f15712 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 803 39) = a (.wire 81 71) * a (.virt 16283) := by
  have c49530 := (publicBatchWrapper86_copies1547 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49531 := (publicBatchWrapper86_copies1547 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49532 := (publicBatchWrapper86_copies1547 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_803_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row803 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_803_9
  simp only [← c49530, ← c49531, ← c49532] at e_803_9
  have hr := e_803_9
  linear_combination hr

theorem publicBatchWrapper86_f15713 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 803 43) = a (.wire 81 71) * a (.virt 16284) := by
  have c49533 := (publicBatchWrapper86_copies1547 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49534 := (publicBatchWrapper86_copies1547 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49535 := (publicBatchWrapper86_copies1547 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_803_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row803 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_803_10
  simp only [← c49533, ← c49534, ← c49535] at e_803_10
  have hr := e_803_10
  linear_combination hr

theorem publicBatchWrapper86_f15714 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 803 47) = a (.wire 81 71) * a (.virt 16285) := by
  have c49536 := (publicBatchWrapper86_copies1548 a h).1
  have c49537 := (publicBatchWrapper86_copies1548 a h).2.1
  have c49538 := (publicBatchWrapper86_copies1548 a h).2.2.1
  have e_803_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row803 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_803_11
  simp only [← c49536, ← c49537, ← c49538] at e_803_11
  have hr := e_803_11
  linear_combination hr

theorem publicBatchWrapper86_f15715 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 803 51) = a (.wire 81 71) * a (.virt 16286) := by
  have c49539 := (publicBatchWrapper86_copies1548 a h).2.2.2.1
  have c49540 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.1
  have c49541 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.1
  have e_803_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row803 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_803_12
  simp only [← c49539, ← c49540, ← c49541] at e_803_12
  have hr := e_803_12
  linear_combination hr

theorem publicBatchWrapper86_f15716 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 803 55) = a (.wire 81 71) * a (.virt 16287) := by
  have c49542 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.1
  have c49543 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.1
  have c49544 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.1
  have e_803_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row803 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_803_13
  simp only [← c49542, ← c49543, ← c49544] at e_803_13
  have hr := e_803_13
  linear_combination hr

theorem publicBatchWrapper86_f15717 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 803 59) = a (.wire 81 71) * a (.virt 16288) := by
  have c49545 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.2.1
  have c49546 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.2.2.1
  have c49547 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_803_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row803 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_803_14
  simp only [← c49545, ← c49546, ← c49547] at e_803_14
  have hr := e_803_14
  linear_combination hr

theorem publicBatchWrapper86_f15718 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 803 63) = a (.wire 81 71) * a (.virt 16289) := by
  have c49548 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49549 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49550 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_803_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row803 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_803_15
  simp only [← c49548, ← c49549, ← c49550] at e_803_15
  have hr := e_803_15
  linear_combination hr

theorem publicBatchWrapper86_f15719 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 803 67) = a (.wire 81 71) * a (.virt 16290) := by
  have c49551 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49552 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49553 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_803_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row803 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_803_16
  simp only [← c49551, ← c49552, ← c49553] at e_803_16
  have hr := e_803_16
  linear_combination hr

theorem publicBatchWrapper86_f15720 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 803 71) = a (.wire 81 71) * a (.virt 16291) := by
  have c49554 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49555 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49556 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_803_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row803 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_803_17
  simp only [← c49554, ← c49555, ← c49556] at e_803_17
  have hr := e_803_17
  linear_combination hr

theorem publicBatchWrapper86_f15721 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 803 75) = a (.wire 81 71) * a (.virt 16292) := by
  have c49557 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49558 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49559 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_803_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row803 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_803_18
  simp only [← c49557, ← c49558, ← c49559] at e_803_18
  have hr := e_803_18
  linear_combination hr

theorem publicBatchWrapper86_f15722 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 803 79) = a (.wire 81 71) * a (.virt 16293) := by
  have c49560 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49561 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49562 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_803_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row803 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_803_19
  simp only [← c49560, ← c49561, ← c49562] at e_803_19
  have hr := e_803_19
  linear_combination hr

theorem publicBatchWrapper86_f15723 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 804 3) = a (.wire 81 71) * a (.virt 16294) := by
  have c49563 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49564 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49565 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_804_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row804 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_804_0
  simp only [← c49563, ← c49564, ← c49565] at e_804_0
  have hr := e_804_0
  linear_combination hr

theorem publicBatchWrapper86_f15724 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 804 7) = a (.wire 81 71) * a (.virt 16295) := by
  have c49566 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49567 := (publicBatchWrapper86_copies1548 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c49568 := (publicBatchWrapper86_copies1549 a h).1
  have e_804_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row804 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_804_1
  simp only [← c49566, ← c49567, ← c49568] at e_804_1
  have hr := e_804_1
  linear_combination hr

theorem publicBatchWrapper86_f15725 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 804 11) = a (.wire 81 71) * a (.virt 16296) := by
  have c49569 := (publicBatchWrapper86_copies1549 a h).2.1
  have c49570 := (publicBatchWrapper86_copies1549 a h).2.2.1
  have c49571 := (publicBatchWrapper86_copies1549 a h).2.2.2.1
  have e_804_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row804 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_804_2
  simp only [← c49569, ← c49570, ← c49571] at e_804_2
  have hr := e_804_2
  linear_combination hr

theorem publicBatchWrapper86_f15726 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 804 15) = a (.wire 81 71) * a (.virt 16297) := by
  have c49572 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.1
  have c49573 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.1
  have c49574 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.1
  have e_804_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row804 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_804_3
  simp only [← c49572, ← c49573, ← c49574] at e_804_3
  have hr := e_804_3
  linear_combination hr

theorem publicBatchWrapper86_f15727 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 804 19) = a (.wire 81 71) * a (.virt 16298) := by
  have c49575 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.1
  have c49576 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.1
  have c49577 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.2.1
  have e_804_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row804 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_804_4
  simp only [← c49575, ← c49576, ← c49577] at e_804_4
  have hr := e_804_4
  linear_combination hr

theorem publicBatchWrapper86_f15728 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 804 23) = a (.wire 81 71) * a (.virt 16299) := by
  have c49578 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.2.2.1
  have c49579 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c49580 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_804_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row804 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_804_5
  simp only [← c49578, ← c49579, ← c49580] at e_804_5
  have hr := e_804_5
  linear_combination hr

theorem publicBatchWrapper86_f15729 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 804 27) = a (.wire 81 71) * a (.virt 16300) := by
  have c49581 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49582 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49583 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_804_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row804 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_804_6
  simp only [← c49581, ← c49582, ← c49583] at e_804_6
  have hr := e_804_6
  linear_combination hr

theorem publicBatchWrapper86_f15730 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 804 31) = a (.wire 81 71) * a (.virt 16301) := by
  have c49584 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49585 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49586 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_804_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row804 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_804_7
  simp only [← c49584, ← c49585, ← c49586] at e_804_7
  have hr := e_804_7
  linear_combination hr

theorem publicBatchWrapper86_f15731 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 804 35) = a (.wire 81 71) * a (.virt 16302) := by
  have c49587 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49588 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49589 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_804_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row804 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_804_8
  simp only [← c49587, ← c49588, ← c49589] at e_804_8
  have hr := e_804_8
  linear_combination hr

theorem publicBatchWrapper86_f15732 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 804 39) = a (.wire 81 71) * a (.virt 16303) := by
  have c49590 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49591 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49592 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_804_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row804 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_804_9
  simp only [← c49590, ← c49591, ← c49592] at e_804_9
  have hr := e_804_9
  linear_combination hr

theorem publicBatchWrapper86_f15733 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 804 43) = a (.wire 81 71) * a (.virt 16304) := by
  have c49593 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49594 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49595 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_804_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row804 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_804_10
  simp only [← c49593, ← c49594, ← c49595] at e_804_10
  have hr := e_804_10
  linear_combination hr

theorem publicBatchWrapper86_f15734 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 804 47) = a (.wire 81 71) * a (.virt 16305) := by
  have c49596 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49597 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49598 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_804_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row804 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_804_11
  simp only [← c49596, ← c49597, ← c49598] at e_804_11
  have hr := e_804_11
  linear_combination hr

theorem publicBatchWrapper86_f15735 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 804 51) = a (.wire 81 71) * a (.virt 16306) := by
  have c49599 := (publicBatchWrapper86_copies1549 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c49600 := (publicBatchWrapper86_copies1550 a h).1
  have c49601 := (publicBatchWrapper86_copies1550 a h).2.1
  have e_804_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row804 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_804_12
  simp only [← c49599, ← c49600, ← c49601] at e_804_12
  have hr := e_804_12
  linear_combination hr

theorem publicBatchWrapper86_f15736 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 804 55) = a (.wire 81 71) * a (.virt 16307) := by
  have c49602 := (publicBatchWrapper86_copies1550 a h).2.2.1
  have c49603 := (publicBatchWrapper86_copies1550 a h).2.2.2.1
  have c49604 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.1
  have e_804_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row804 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_804_13
  simp only [← c49602, ← c49603, ← c49604] at e_804_13
  have hr := e_804_13
  linear_combination hr

theorem publicBatchWrapper86_f15737 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 804 59) = a (.wire 81 71) * a (.virt 16308) := by
  have c49605 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.1
  have c49606 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.1
  have c49607 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.1
  have e_804_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row804 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_804_14
  simp only [← c49605, ← c49606, ← c49607] at e_804_14
  have hr := e_804_14
  linear_combination hr

theorem publicBatchWrapper86_f15738 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 804 63) = a (.wire 81 71) * a (.virt 16309) := by
  have c49608 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.1
  have c49609 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.2.1
  have c49610 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_804_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row804 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_804_15
  simp only [← c49608, ← c49609, ← c49610] at e_804_15
  have hr := e_804_15
  linear_combination hr

theorem publicBatchWrapper86_f15739 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 804 67) = a (.wire 81 71) * a (.virt 16310) := by
  have c49611 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c49612 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49613 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_804_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row804 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_804_16
  simp only [← c49611, ← c49612, ← c49613] at e_804_16
  have hr := e_804_16
  linear_combination hr

theorem publicBatchWrapper86_f15740 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 804 71) = a (.wire 81 71) * a (.virt 16311) := by
  have c49614 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49615 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49616 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_804_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row804 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_804_17
  simp only [← c49614, ← c49615, ← c49616] at e_804_17
  have hr := e_804_17
  linear_combination hr

theorem publicBatchWrapper86_f15741 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 804 75) = a (.wire 81 71) * a (.virt 16312) := by
  have c49617 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49618 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49619 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_804_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row804 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_804_18
  simp only [← c49617, ← c49618, ← c49619] at e_804_18
  have hr := e_804_18
  linear_combination hr

theorem publicBatchWrapper86_f15742 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 804 79) = a (.wire 81 71) * a (.virt 16313) := by
  have c49620 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49621 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49622 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_804_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row804 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_804_19
  simp only [← c49620, ← c49621, ← c49622] at e_804_19
  have hr := e_804_19
  linear_combination hr

theorem publicBatchWrapper86_f15743 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 805 3) = a (.wire 81 71) * a (.virt 16314) := by
  have c49623 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49624 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49625 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_805_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row805 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_805_0
  simp only [← c49623, ← c49624, ← c49625] at e_805_0
  have hr := e_805_0
  linear_combination hr

theorem publicBatchWrapper86_f15744 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 805 7) = a (.wire 81 71) * a (.virt 16315) := by
  have c49626 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49627 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49628 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_805_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row805 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_805_1
  simp only [← c49626, ← c49627, ← c49628] at e_805_1
  have hr := e_805_1
  linear_combination hr

theorem publicBatchWrapper86_f15745 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 805 11) = a (.wire 81 71) * a (.virt 16316) := by
  have c49629 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49630 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49631 := (publicBatchWrapper86_copies1550 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_805_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row805 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_805_2
  simp only [← c49629, ← c49630, ← c49631] at e_805_2
  have hr := e_805_2
  linear_combination hr

theorem publicBatchWrapper86_f15746 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 805 15) = a (.wire 81 71) * a (.virt 16317) := by
  have c49632 := (publicBatchWrapper86_copies1551 a h).1
  have c49633 := (publicBatchWrapper86_copies1551 a h).2.1
  have c49634 := (publicBatchWrapper86_copies1551 a h).2.2.1
  have e_805_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row805 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_805_3
  simp only [← c49632, ← c49633, ← c49634] at e_805_3
  have hr := e_805_3
  linear_combination hr

theorem publicBatchWrapper86_f15747 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 805 19) = a (.wire 81 71) * a (.virt 16318) := by
  have c49635 := (publicBatchWrapper86_copies1551 a h).2.2.2.1
  have c49636 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.1
  have c49637 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.1
  have e_805_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row805 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_805_4
  simp only [← c49635, ← c49636, ← c49637] at e_805_4
  have hr := e_805_4
  linear_combination hr

theorem publicBatchWrapper86_f15748 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 805 23) = a (.wire 81 71) * a (.virt 16319) := by
  have c49638 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.1
  have c49639 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.1
  have c49640 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.1
  have e_805_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row805 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_805_5
  simp only [← c49638, ← c49639, ← c49640] at e_805_5
  have hr := e_805_5
  linear_combination hr

theorem publicBatchWrapper86_f15749 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 805 27) = a (.wire 81 71) * a (.virt 16320) := by
  have c49641 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.2.1
  have c49642 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.2.2.1
  have c49643 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_805_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row805 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_805_6
  simp only [← c49641, ← c49642, ← c49643] at e_805_6
  have hr := e_805_6
  linear_combination hr

theorem publicBatchWrapper86_f15750 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 805 31) = a (.wire 81 71) * a (.virt 16321) := by
  have c49644 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49645 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49646 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_805_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row805 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_805_7
  simp only [← c49644, ← c49645, ← c49646] at e_805_7
  have hr := e_805_7
  linear_combination hr

theorem publicBatchWrapper86_f15751 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 805 35) = a (.wire 81 71) * a (.virt 16322) := by
  have c49647 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49648 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49649 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_805_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row805 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_805_8
  simp only [← c49647, ← c49648, ← c49649] at e_805_8
  have hr := e_805_8
  linear_combination hr

theorem publicBatchWrapper86_f15752 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 805 39) = a (.wire 81 71) * a (.virt 16323) := by
  have c49650 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49651 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49652 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_805_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row805 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_805_9
  simp only [← c49650, ← c49651, ← c49652] at e_805_9
  have hr := e_805_9
  linear_combination hr

theorem publicBatchWrapper86_f15753 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 805 43) = a (.wire 81 71) * a (.virt 16324) := by
  have c49653 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49654 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49655 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_805_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row805 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_805_10
  simp only [← c49653, ← c49654, ← c49655] at e_805_10
  have hr := e_805_10
  linear_combination hr

theorem publicBatchWrapper86_f15754 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 805 47) = a (.wire 81 71) * a (.virt 16325) := by
  have c49656 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49657 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49658 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_805_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row805 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_805_11
  simp only [← c49656, ← c49657, ← c49658] at e_805_11
  have hr := e_805_11
  linear_combination hr

theorem publicBatchWrapper86_f15755 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 805 51) = a (.wire 81 71) * a (.virt 16326) := by
  have c49659 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49660 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49661 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_805_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row805 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_805_12
  simp only [← c49659, ← c49660, ← c49661] at e_805_12
  have hr := e_805_12
  linear_combination hr

theorem publicBatchWrapper86_f15756 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 805 55) = a (.wire 81 71) * a (.virt 16327) := by
  have c49662 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49663 := (publicBatchWrapper86_copies1551 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c49664 := (publicBatchWrapper86_copies1552 a h).1
  have e_805_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row805 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_805_13
  simp only [← c49662, ← c49663, ← c49664] at e_805_13
  have hr := e_805_13
  linear_combination hr

theorem publicBatchWrapper86_f15757 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 805 59) = a (.wire 81 71) * a (.virt 16328) := by
  have c49665 := (publicBatchWrapper86_copies1552 a h).2.1
  have c49666 := (publicBatchWrapper86_copies1552 a h).2.2.1
  have c49667 := (publicBatchWrapper86_copies1552 a h).2.2.2.1
  have e_805_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row805 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_805_14
  simp only [← c49665, ← c49666, ← c49667] at e_805_14
  have hr := e_805_14
  linear_combination hr

theorem publicBatchWrapper86_f15758 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 805 63) = a (.wire 81 71) * a (.virt 16329) := by
  have c49668 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.1
  have c49669 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.1
  have c49670 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.1
  have e_805_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row805 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_805_15
  simp only [← c49668, ← c49669, ← c49670] at e_805_15
  have hr := e_805_15
  linear_combination hr

theorem publicBatchWrapper86_f15759 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 805 67) = a (.wire 81 71) * a (.virt 16330) := by
  have c49671 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.1
  have c49672 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.1
  have c49673 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.2.1
  have e_805_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row805 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_805_16
  simp only [← c49671, ← c49672, ← c49673] at e_805_16
  have hr := e_805_16
  linear_combination hr

theorem publicBatchWrapper86_f15760 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 805 71) = a (.wire 81 71) * a (.virt 16331) := by
  have c49674 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.2.2.1
  have c49675 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c49676 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_805_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row805 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_805_17
  simp only [← c49674, ← c49675, ← c49676] at e_805_17
  have hr := e_805_17
  linear_combination hr

theorem publicBatchWrapper86_f15761 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 805 75) = a (.wire 81 71) * a (.virt 16332) := by
  have c49677 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49678 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49679 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_805_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row805 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_805_18
  simp only [← c49677, ← c49678, ← c49679] at e_805_18
  have hr := e_805_18
  linear_combination hr

theorem publicBatchWrapper86_f15762 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 805 79) = a (.wire 81 71) * a (.virt 16333) := by
  have c49680 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49681 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49682 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_805_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row805 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_805_19
  simp only [← c49680, ← c49681, ← c49682] at e_805_19
  have hr := e_805_19
  linear_combination hr

theorem publicBatchWrapper86_f15763 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 806 3) = a (.wire 81 71) * a (.virt 16334) := by
  have c49683 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49684 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49685 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_806_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row806 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_806_0
  simp only [← c49683, ← c49684, ← c49685] at e_806_0
  have hr := e_806_0
  linear_combination hr

theorem publicBatchWrapper86_f15764 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 806 7) = a (.wire 81 71) * a (.virt 16335) := by
  have c49686 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49687 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49688 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_806_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row806 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_806_1
  simp only [← c49686, ← c49687, ← c49688] at e_806_1
  have hr := e_806_1
  linear_combination hr

theorem publicBatchWrapper86_f15765 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 806 11) = a (.wire 81 71) * a (.virt 16336) := by
  have c49689 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49690 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49691 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_806_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row806 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_806_2
  simp only [← c49689, ← c49690, ← c49691] at e_806_2
  have hr := e_806_2
  linear_combination hr

theorem publicBatchWrapper86_f15766 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 806 15) = a (.wire 81 71) * a (.virt 16337) := by
  have c49692 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49693 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49694 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_806_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row806 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_806_3
  simp only [← c49692, ← c49693, ← c49694] at e_806_3
  have hr := e_806_3
  linear_combination hr

theorem publicBatchWrapper86_f15767 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 806 19) = a (.wire 81 71) * a (.virt 16338) := by
  have c49695 := (publicBatchWrapper86_copies1552 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c49696 := (publicBatchWrapper86_copies1553 a h).1
  have c49697 := (publicBatchWrapper86_copies1553 a h).2.1
  have e_806_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row806 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_806_4
  simp only [← c49695, ← c49696, ← c49697] at e_806_4
  have hr := e_806_4
  linear_combination hr

theorem publicBatchWrapper86_f15768 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 806 23) = a (.wire 81 71) * a (.virt 16339) := by
  have c49698 := (publicBatchWrapper86_copies1553 a h).2.2.1
  have c49699 := (publicBatchWrapper86_copies1553 a h).2.2.2.1
  have c49700 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.1
  have e_806_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row806 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_806_5
  simp only [← c49698, ← c49699, ← c49700] at e_806_5
  have hr := e_806_5
  linear_combination hr

theorem publicBatchWrapper86_f15769 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 806 27) = a (.wire 81 71) * a (.virt 16340) := by
  have c49701 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.1
  have c49702 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.1
  have c49703 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.1
  have e_806_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row806 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_806_6
  simp only [← c49701, ← c49702, ← c49703] at e_806_6
  have hr := e_806_6
  linear_combination hr

theorem publicBatchWrapper86_f15770 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 806 31) = a (.wire 81 71) * a (.virt 16341) := by
  have c49704 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.1
  have c49705 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.2.1
  have c49706 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_806_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row806 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_806_7
  simp only [← c49704, ← c49705, ← c49706] at e_806_7
  have hr := e_806_7
  linear_combination hr

theorem publicBatchWrapper86_f15771 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 806 35) = a (.wire 81 71) * a (.virt 16342) := by
  have c49707 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c49708 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49709 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_806_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row806 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_806_8
  simp only [← c49707, ← c49708, ← c49709] at e_806_8
  have hr := e_806_8
  linear_combination hr

theorem publicBatchWrapper86_f15772 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 806 39) = a (.wire 81 71) * a (.virt 16343) := by
  have c49710 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49711 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49712 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_806_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row806 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_806_9
  simp only [← c49710, ← c49711, ← c49712] at e_806_9
  have hr := e_806_9
  linear_combination hr

theorem publicBatchWrapper86_f15773 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 806 43) = a (.wire 81 71) * a (.virt 16344) := by
  have c49713 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49714 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49715 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_806_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row806 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_806_10
  simp only [← c49713, ← c49714, ← c49715] at e_806_10
  have hr := e_806_10
  linear_combination hr

theorem publicBatchWrapper86_f15774 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 806 47) = a (.wire 81 71) * a (.virt 16345) := by
  have c49716 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49717 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49718 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_806_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row806 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_806_11
  simp only [← c49716, ← c49717, ← c49718] at e_806_11
  have hr := e_806_11
  linear_combination hr

theorem publicBatchWrapper86_f15775 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 806 51) = a (.wire 81 71) * a (.virt 16346) := by
  have c49719 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49720 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49721 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_806_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row806 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_806_12
  simp only [← c49719, ← c49720, ← c49721] at e_806_12
  have hr := e_806_12
  linear_combination hr

theorem publicBatchWrapper86_f15776 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 806 55) = a (.wire 81 71) * a (.virt 16347) := by
  have c49722 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49723 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49724 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_806_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row806 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_806_13
  simp only [← c49722, ← c49723, ← c49724] at e_806_13
  have hr := e_806_13
  linear_combination hr

theorem publicBatchWrapper86_f15777 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 806 59) = a (.wire 81 71) * a (.virt 16348) := by
  have c49725 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49726 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49727 := (publicBatchWrapper86_copies1553 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_806_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row806 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_806_14
  simp only [← c49725, ← c49726, ← c49727] at e_806_14
  have hr := e_806_14
  linear_combination hr

theorem publicBatchWrapper86_f15778 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 806 63) = a (.wire 81 71) * a (.virt 16349) := by
  have c49728 := (publicBatchWrapper86_copies1554 a h).1
  have c49729 := (publicBatchWrapper86_copies1554 a h).2.1
  have c49730 := (publicBatchWrapper86_copies1554 a h).2.2.1
  have e_806_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row806 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_806_15
  simp only [← c49728, ← c49729, ← c49730] at e_806_15
  have hr := e_806_15
  linear_combination hr

theorem publicBatchWrapper86_f15779 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 806 67) = a (.wire 81 71) * a (.virt 16350) := by
  have c49731 := (publicBatchWrapper86_copies1554 a h).2.2.2.1
  have c49732 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.1
  have c49733 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.1
  have e_806_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row806 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_806_16
  simp only [← c49731, ← c49732, ← c49733] at e_806_16
  have hr := e_806_16
  linear_combination hr

theorem publicBatchWrapper86_f15780 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 806 71) = a (.wire 81 71) * a (.virt 16351) := by
  have c49734 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.1
  have c49735 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.1
  have c49736 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.1
  have e_806_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row806 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_806_17
  simp only [← c49734, ← c49735, ← c49736] at e_806_17
  have hr := e_806_17
  linear_combination hr

theorem publicBatchWrapper86_f15781 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 806 75) = a (.wire 81 71) * a (.virt 16352) := by
  have c49737 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.2.1
  have c49738 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.2.2.1
  have c49739 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_806_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row806 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_806_18
  simp only [← c49737, ← c49738, ← c49739] at e_806_18
  have hr := e_806_18
  linear_combination hr

theorem publicBatchWrapper86_f15782 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 806 79) = a (.wire 81 71) * a (.virt 16353) := by
  have c49740 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49741 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49742 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_806_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row806 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_806_19
  simp only [← c49740, ← c49741, ← c49742] at e_806_19
  have hr := e_806_19
  linear_combination hr

theorem publicBatchWrapper86_f15783 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 807 3) = a (.wire 81 71) * a (.virt 16354) := by
  have c49743 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49744 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49745 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_807_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row807 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_807_0
  simp only [← c49743, ← c49744, ← c49745] at e_807_0
  have hr := e_807_0
  linear_combination hr

theorem publicBatchWrapper86_f15784 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 807 7) = a (.wire 81 71) * a (.virt 16355) := by
  have c49746 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49747 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49748 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_807_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row807 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_807_1
  simp only [← c49746, ← c49747, ← c49748] at e_807_1
  have hr := e_807_1
  linear_combination hr

theorem publicBatchWrapper86_f15785 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 807 11) = a (.wire 81 71) * a (.virt 16356) := by
  have c49749 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49750 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49751 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_807_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row807 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_807_2
  simp only [← c49749, ← c49750, ← c49751] at e_807_2
  have hr := e_807_2
  linear_combination hr

theorem publicBatchWrapper86_f15786 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 807 15) = a (.wire 81 71) * a (.virt 16357) := by
  have c49752 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49753 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49754 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_807_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row807 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_807_3
  simp only [← c49752, ← c49753, ← c49754] at e_807_3
  have hr := e_807_3
  linear_combination hr

theorem publicBatchWrapper86_f15787 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 807 19) = a (.wire 81 71) * a (.virt 16358) := by
  have c49755 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49756 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49757 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_807_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row807 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_807_4
  simp only [← c49755, ← c49756, ← c49757] at e_807_4
  have hr := e_807_4
  linear_combination hr

theorem publicBatchWrapper86_f15788 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 807 23) = a (.wire 81 71) * a (.virt 16359) := by
  have c49758 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49759 := (publicBatchWrapper86_copies1554 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c49760 := (publicBatchWrapper86_copies1555 a h).1
  have e_807_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row807 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_807_5
  simp only [← c49758, ← c49759, ← c49760] at e_807_5
  have hr := e_807_5
  linear_combination hr

theorem publicBatchWrapper86_f15789 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 807 27) = a (.wire 81 71) * a (.virt 16360) := by
  have c49761 := (publicBatchWrapper86_copies1555 a h).2.1
  have c49762 := (publicBatchWrapper86_copies1555 a h).2.2.1
  have c49763 := (publicBatchWrapper86_copies1555 a h).2.2.2.1
  have e_807_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row807 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_807_6
  simp only [← c49761, ← c49762, ← c49763] at e_807_6
  have hr := e_807_6
  linear_combination hr

theorem publicBatchWrapper86_f15790 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 807 31) = a (.wire 81 71) * a (.virt 16361) := by
  have c49764 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.1
  have c49765 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.1
  have c49766 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.1
  have e_807_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row807 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_807_7
  simp only [← c49764, ← c49765, ← c49766] at e_807_7
  have hr := e_807_7
  linear_combination hr

theorem publicBatchWrapper86_f15791 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 807 35) = a (.wire 81 71) * a (.virt 16362) := by
  have c49767 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.1
  have c49768 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.1
  have c49769 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.2.1
  have e_807_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row807 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_807_8
  simp only [← c49767, ← c49768, ← c49769] at e_807_8
  have hr := e_807_8
  linear_combination hr

theorem publicBatchWrapper86_f15792 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 807 39) = a (.wire 81 71) * a (.virt 16363) := by
  have c49770 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.2.2.1
  have c49771 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c49772 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_807_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row807 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_807_9
  simp only [← c49770, ← c49771, ← c49772] at e_807_9
  have hr := e_807_9
  linear_combination hr

theorem publicBatchWrapper86_f15793 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 807 43) = a (.wire 81 71) * a (.virt 16364) := by
  have c49773 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49774 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49775 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_807_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row807 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_807_10
  simp only [← c49773, ← c49774, ← c49775] at e_807_10
  have hr := e_807_10
  linear_combination hr

theorem publicBatchWrapper86_f15794 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 807 47) = a (.wire 81 71) * a (.virt 16365) := by
  have c49776 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49777 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49778 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_807_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row807 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_807_11
  simp only [← c49776, ← c49777, ← c49778] at e_807_11
  have hr := e_807_11
  linear_combination hr

theorem publicBatchWrapper86_f15795 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 807 51) = a (.wire 81 71) * a (.virt 16366) := by
  have c49779 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49780 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49781 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_807_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row807 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_807_12
  simp only [← c49779, ← c49780, ← c49781] at e_807_12
  have hr := e_807_12
  linear_combination hr

theorem publicBatchWrapper86_f15796 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 807 55) = a (.wire 81 71) * a (.virt 16367) := by
  have c49782 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49783 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49784 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_807_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row807 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_807_13
  simp only [← c49782, ← c49783, ← c49784] at e_807_13
  have hr := e_807_13
  linear_combination hr

theorem publicBatchWrapper86_f15797 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 807 59) = a (.wire 81 71) * a (.virt 16368) := by
  have c49785 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49786 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49787 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_807_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row807 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_807_14
  simp only [← c49785, ← c49786, ← c49787] at e_807_14
  have hr := e_807_14
  linear_combination hr

theorem publicBatchWrapper86_f15798 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 807 63) = a (.wire 81 71) * a (.virt 16369) := by
  have c49788 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49789 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49790 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_807_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row807 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_807_15
  simp only [← c49788, ← c49789, ← c49790] at e_807_15
  have hr := e_807_15
  linear_combination hr

theorem publicBatchWrapper86_f15799 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 807 67) = a (.wire 83 27) * a (.virt 16410) := by
  have c49791 := (publicBatchWrapper86_copies1555 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c49792 := (publicBatchWrapper86_copies1556 a h).1
  have c49793 := (publicBatchWrapper86_copies1556 a h).2.1
  have e_807_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row807 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_807_16
  simp only [← c49791, ← c49792, ← c49793] at e_807_16
  have hr := e_807_16
  linear_combination hr

theorem publicBatchWrapper86_f15800 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 807 71) = a (.wire 83 27) * a (.virt 16411) := by
  have c49794 := (publicBatchWrapper86_copies1556 a h).2.2.1
  have c49795 := (publicBatchWrapper86_copies1556 a h).2.2.2.1
  have c49796 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.1
  have e_807_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row807 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_807_17
  simp only [← c49794, ← c49795, ← c49796] at e_807_17
  have hr := e_807_17
  linear_combination hr

theorem publicBatchWrapper86_f15801 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 807 75) = a (.wire 83 27) * a (.virt 16412) := by
  have c49797 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.1
  have c49798 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.1
  have c49799 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.1
  have e_807_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row807 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_807_18
  simp only [← c49797, ← c49798, ← c49799] at e_807_18
  have hr := e_807_18
  linear_combination hr

theorem publicBatchWrapper86_f15802 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 807 79) = a (.wire 83 27) * a (.virt 16413) := by
  have c49800 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.1
  have c49801 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.2.1
  have c49802 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_807_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row807 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_807_19
  simp only [← c49800, ← c49801, ← c49802] at e_807_19
  have hr := e_807_19
  linear_combination hr

theorem publicBatchWrapper86_f15803 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 808 3) = a (.wire 83 27) * a (.virt 16414) := by
  have c49803 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c49804 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49805 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_808_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row808 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_808_0
  simp only [← c49803, ← c49804, ← c49805] at e_808_0
  have hr := e_808_0
  linear_combination hr

theorem publicBatchWrapper86_f15804 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 808 7) = a (.wire 83 27) * a (.virt 16415) := by
  have c49806 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49807 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49808 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_808_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row808 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_808_1
  simp only [← c49806, ← c49807, ← c49808] at e_808_1
  have hr := e_808_1
  linear_combination hr

theorem publicBatchWrapper86_f15805 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 808 11) = a (.wire 83 27) * a (.virt 16416) := by
  have c49809 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49810 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49811 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_808_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row808 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_808_2
  simp only [← c49809, ← c49810, ← c49811] at e_808_2
  have hr := e_808_2
  linear_combination hr

theorem publicBatchWrapper86_f15806 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 808 15) = a (.wire 83 27) * a (.virt 16417) := by
  have c49812 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49813 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49814 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_808_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row808 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_808_3
  simp only [← c49812, ← c49813, ← c49814] at e_808_3
  have hr := e_808_3
  linear_combination hr

theorem publicBatchWrapper86_f15807 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 808 19) = a (.wire 83 27) * a (.virt 16418) := by
  have c49815 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49816 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49817 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_808_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row808 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_808_4
  simp only [← c49815, ← c49816, ← c49817] at e_808_4
  have hr := e_808_4
  linear_combination hr

theorem publicBatchWrapper86_f15808 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 808 23) = a (.wire 83 27) * a (.virt 16419) := by
  have c49818 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49819 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49820 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_808_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row808 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_808_5
  simp only [← c49818, ← c49819, ← c49820] at e_808_5
  have hr := e_808_5
  linear_combination hr

theorem publicBatchWrapper86_f15809 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 808 27) = a (.wire 83 27) * a (.virt 16420) := by
  have c49821 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49822 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49823 := (publicBatchWrapper86_copies1556 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_808_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row808 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_808_6
  simp only [← c49821, ← c49822, ← c49823] at e_808_6
  have hr := e_808_6
  linear_combination hr

theorem publicBatchWrapper86_f15810 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 808 31) = a (.wire 83 27) * a (.virt 16421) := by
  have c49824 := (publicBatchWrapper86_copies1557 a h).1
  have c49825 := (publicBatchWrapper86_copies1557 a h).2.1
  have c49826 := (publicBatchWrapper86_copies1557 a h).2.2.1
  have e_808_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row808 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_808_7
  simp only [← c49824, ← c49825, ← c49826] at e_808_7
  have hr := e_808_7
  linear_combination hr

theorem publicBatchWrapper86_f15811 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 808 35) = a (.wire 83 27) * a (.virt 16422) := by
  have c49827 := (publicBatchWrapper86_copies1557 a h).2.2.2.1
  have c49828 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.1
  have c49829 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.1
  have e_808_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row808 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_808_8
  simp only [← c49827, ← c49828, ← c49829] at e_808_8
  have hr := e_808_8
  linear_combination hr

theorem publicBatchWrapper86_f15812 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 808 39) = a (.wire 83 27) * a (.virt 16423) := by
  have c49830 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.1
  have c49831 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.1
  have c49832 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.1
  have e_808_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row808 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_808_9
  simp only [← c49830, ← c49831, ← c49832] at e_808_9
  have hr := e_808_9
  linear_combination hr

theorem publicBatchWrapper86_f15813 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 808 43) = a (.wire 83 27) * a (.virt 16424) := by
  have c49833 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.2.1
  have c49834 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.2.2.1
  have c49835 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_808_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row808 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_808_10
  simp only [← c49833, ← c49834, ← c49835] at e_808_10
  have hr := e_808_10
  linear_combination hr

theorem publicBatchWrapper86_f15814 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 808 47) = a (.wire 83 27) * a (.virt 16425) := by
  have c49836 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49837 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49838 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_808_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row808 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_808_11
  simp only [← c49836, ← c49837, ← c49838] at e_808_11
  have hr := e_808_11
  linear_combination hr

theorem publicBatchWrapper86_f15815 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 808 51) = a (.wire 83 27) * a (.virt 16426) := by
  have c49839 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49840 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49841 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_808_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row808 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_808_12
  simp only [← c49839, ← c49840, ← c49841] at e_808_12
  have hr := e_808_12
  linear_combination hr

theorem publicBatchWrapper86_f15816 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 808 55) = a (.wire 83 27) * a (.virt 16427) := by
  have c49842 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49843 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49844 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_808_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row808 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_808_13
  simp only [← c49842, ← c49843, ← c49844] at e_808_13
  have hr := e_808_13
  linear_combination hr

theorem publicBatchWrapper86_f15817 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 808 59) = a (.wire 83 27) * a (.virt 16428) := by
  have c49845 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49846 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49847 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_808_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row808 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_808_14
  simp only [← c49845, ← c49846, ← c49847] at e_808_14
  have hr := e_808_14
  linear_combination hr

theorem publicBatchWrapper86_f15818 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 808 63) = a (.wire 83 27) * a (.virt 16429) := by
  have c49848 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49849 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49850 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_808_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row808 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_808_15
  simp only [← c49848, ← c49849, ← c49850] at e_808_15
  have hr := e_808_15
  linear_combination hr

theorem publicBatchWrapper86_f15819 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 808 67) = a (.wire 83 27) * a (.virt 16430) := by
  have c49851 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49852 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49853 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_808_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row808 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_808_16
  simp only [← c49851, ← c49852, ← c49853] at e_808_16
  have hr := e_808_16
  linear_combination hr

theorem publicBatchWrapper86_f15820 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 808 71) = a (.wire 83 27) * a (.virt 16431) := by
  have c49854 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49855 := (publicBatchWrapper86_copies1557 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c49856 := (publicBatchWrapper86_copies1558 a h).1
  have e_808_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row808 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_808_17
  simp only [← c49854, ← c49855, ← c49856] at e_808_17
  have hr := e_808_17
  linear_combination hr

theorem publicBatchWrapper86_f15821 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 808 75) = a (.wire 83 27) * a (.virt 16432) := by
  have c49857 := (publicBatchWrapper86_copies1558 a h).2.1
  have c49858 := (publicBatchWrapper86_copies1558 a h).2.2.1
  have c49859 := (publicBatchWrapper86_copies1558 a h).2.2.2.1
  have e_808_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row808 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_808_18
  simp only [← c49857, ← c49858, ← c49859] at e_808_18
  have hr := e_808_18
  linear_combination hr

theorem publicBatchWrapper86_f15822 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 808 79) = a (.wire 83 27) * a (.virt 16433) := by
  have c49860 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.1
  have c49861 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.1
  have c49862 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.1
  have e_808_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row808 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_808_19
  simp only [← c49860, ← c49861, ← c49862] at e_808_19
  have hr := e_808_19
  linear_combination hr

theorem publicBatchWrapper86_f15823 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 809 3) = a (.wire 83 27) * a (.virt 16434) := by
  have c49863 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.1
  have c49864 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.1
  have c49865 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.2.1
  have e_809_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row809 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_809_0
  simp only [← c49863, ← c49864, ← c49865] at e_809_0
  have hr := e_809_0
  linear_combination hr

theorem publicBatchWrapper86_f15824 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 809 7) = a (.wire 83 27) * a (.virt 16435) := by
  have c49866 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.2.2.1
  have c49867 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c49868 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_809_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row809 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_809_1
  simp only [← c49866, ← c49867, ← c49868] at e_809_1
  have hr := e_809_1
  linear_combination hr

theorem publicBatchWrapper86_f15825 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 809 11) = a (.wire 83 27) * a (.virt 16436) := by
  have c49869 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49870 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49871 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_809_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row809 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_809_2
  simp only [← c49869, ← c49870, ← c49871] at e_809_2
  have hr := e_809_2
  linear_combination hr

theorem publicBatchWrapper86_f15826 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 809 15) = a (.wire 83 27) * a (.virt 16437) := by
  have c49872 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49873 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49874 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_809_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row809 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_809_3
  simp only [← c49872, ← c49873, ← c49874] at e_809_3
  have hr := e_809_3
  linear_combination hr

theorem publicBatchWrapper86_f15827 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 809 19) = a (.wire 83 27) * a (.virt 16438) := by
  have c49875 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49876 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49877 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_809_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row809 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_809_4
  simp only [← c49875, ← c49876, ← c49877] at e_809_4
  have hr := e_809_4
  linear_combination hr

theorem publicBatchWrapper86_f15828 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 809 23) = a (.wire 83 27) * a (.virt 16439) := by
  have c49878 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49879 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49880 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_809_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row809 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_809_5
  simp only [← c49878, ← c49879, ← c49880] at e_809_5
  have hr := e_809_5
  linear_combination hr

theorem publicBatchWrapper86_f15829 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 809 27) = a (.wire 83 27) * a (.virt 16440) := by
  have c49881 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49882 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49883 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_809_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row809 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_809_6
  simp only [← c49881, ← c49882, ← c49883] at e_809_6
  have hr := e_809_6
  linear_combination hr

theorem publicBatchWrapper86_f15830 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 809 31) = a (.wire 83 27) * a (.virt 16441) := by
  have c49884 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49885 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49886 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_809_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row809 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_809_7
  simp only [← c49884, ← c49885, ← c49886] at e_809_7
  have hr := e_809_7
  linear_combination hr

theorem publicBatchWrapper86_f15831 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 809 35) = a (.wire 83 27) * a (.virt 16442) := by
  have c49887 := (publicBatchWrapper86_copies1558 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c49888 := (publicBatchWrapper86_copies1559 a h).1
  have c49889 := (publicBatchWrapper86_copies1559 a h).2.1
  have e_809_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row809 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_809_8
  simp only [← c49887, ← c49888, ← c49889] at e_809_8
  have hr := e_809_8
  linear_combination hr

theorem publicBatchWrapper86_f15832 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 809 39) = a (.wire 83 27) * a (.virt 16443) := by
  have c49890 := (publicBatchWrapper86_copies1559 a h).2.2.1
  have c49891 := (publicBatchWrapper86_copies1559 a h).2.2.2.1
  have c49892 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.1
  have e_809_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row809 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_809_9
  simp only [← c49890, ← c49891, ← c49892] at e_809_9
  have hr := e_809_9
  linear_combination hr

theorem publicBatchWrapper86_f15833 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 809 43) = a (.wire 83 27) * a (.virt 16444) := by
  have c49893 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.1
  have c49894 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.1
  have c49895 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.1
  have e_809_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row809 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_809_10
  simp only [← c49893, ← c49894, ← c49895] at e_809_10
  have hr := e_809_10
  linear_combination hr

theorem publicBatchWrapper86_f15834 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 809 47) = a (.wire 83 27) * a (.virt 16445) := by
  have c49896 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.1
  have c49897 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.2.1
  have c49898 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_809_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row809 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_809_11
  simp only [← c49896, ← c49897, ← c49898] at e_809_11
  have hr := e_809_11
  linear_combination hr

theorem publicBatchWrapper86_f15835 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 809 51) = a (.wire 83 27) * a (.virt 16446) := by
  have c49899 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c49900 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49901 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_809_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row809 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_809_12
  simp only [← c49899, ← c49900, ← c49901] at e_809_12
  have hr := e_809_12
  linear_combination hr

theorem publicBatchWrapper86_f15836 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 809 55) = a (.wire 83 27) * a (.virt 16447) := by
  have c49902 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49903 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49904 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_809_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row809 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_809_13
  simp only [← c49902, ← c49903, ← c49904] at e_809_13
  have hr := e_809_13
  linear_combination hr

theorem publicBatchWrapper86_f15837 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 809 59) = a (.wire 83 27) * a (.virt 16448) := by
  have c49905 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49906 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49907 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_809_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row809 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_809_14
  simp only [← c49905, ← c49906, ← c49907] at e_809_14
  have hr := e_809_14
  linear_combination hr

theorem publicBatchWrapper86_f15838 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 809 63) = a (.wire 83 27) * a (.virt 16449) := by
  have c49908 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49909 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49910 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_809_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row809 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_809_15
  simp only [← c49908, ← c49909, ← c49910] at e_809_15
  have hr := e_809_15
  linear_combination hr

theorem publicBatchWrapper86_f15839 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 809 67) = a (.wire 83 27) * a (.virt 16450) := by
  have c49911 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49912 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49913 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_809_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row809 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_809_16
  simp only [← c49911, ← c49912, ← c49913] at e_809_16
  have hr := e_809_16
  linear_combination hr

theorem publicBatchWrapper86_f15840 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 809 71) = a (.wire 83 27) * a (.virt 16451) := by
  have c49914 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49915 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49916 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_809_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row809 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_809_17
  simp only [← c49914, ← c49915, ← c49916] at e_809_17
  have hr := e_809_17
  linear_combination hr

theorem publicBatchWrapper86_f15841 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 809 75) = a (.wire 83 27) * a (.virt 16452) := by
  have c49917 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49918 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49919 := (publicBatchWrapper86_copies1559 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_809_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row809 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_809_18
  simp only [← c49917, ← c49918, ← c49919] at e_809_18
  have hr := e_809_18
  linear_combination hr

theorem publicBatchWrapper86_f15842 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 809 79) = a (.wire 83 27) * a (.virt 16453) := by
  have c49920 := (publicBatchWrapper86_copies1560 a h).1
  have c49921 := (publicBatchWrapper86_copies1560 a h).2.1
  have c49922 := (publicBatchWrapper86_copies1560 a h).2.2.1
  have e_809_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row809 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_809_19
  simp only [← c49920, ← c49921, ← c49922] at e_809_19
  have hr := e_809_19
  linear_combination hr

theorem publicBatchWrapper86_f15843 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 810 3) = a (.wire 83 27) * a (.virt 16454) := by
  have c49923 := (publicBatchWrapper86_copies1560 a h).2.2.2.1
  have c49924 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.1
  have c49925 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.1
  have e_810_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row810 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_810_0
  simp only [← c49923, ← c49924, ← c49925] at e_810_0
  have hr := e_810_0
  linear_combination hr

theorem publicBatchWrapper86_f15844 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 810 7) = a (.wire 83 27) * a (.virt 16455) := by
  have c49926 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.1
  have c49927 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.1
  have c49928 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.1
  have e_810_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row810 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_810_1
  simp only [← c49926, ← c49927, ← c49928] at e_810_1
  have hr := e_810_1
  linear_combination hr

theorem publicBatchWrapper86_f15845 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 810 11) = a (.wire 83 27) * a (.virt 16456) := by
  have c49929 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.2.1
  have c49930 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.2.2.1
  have c49931 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_810_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row810 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_810_2
  simp only [← c49929, ← c49930, ← c49931] at e_810_2
  have hr := e_810_2
  linear_combination hr

theorem publicBatchWrapper86_f15846 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 810 15) = a (.wire 83 27) * a (.virt 16457) := by
  have c49932 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49933 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49934 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_810_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row810 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_810_3
  simp only [← c49932, ← c49933, ← c49934] at e_810_3
  have hr := e_810_3
  linear_combination hr

theorem publicBatchWrapper86_f15847 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 810 19) = a (.wire 83 27) * a (.virt 16458) := by
  have c49935 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49936 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49937 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_810_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row810 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_810_4
  simp only [← c49935, ← c49936, ← c49937] at e_810_4
  have hr := e_810_4
  linear_combination hr

theorem publicBatchWrapper86_f15848 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 810 23) = a (.wire 83 27) * a (.virt 16459) := by
  have c49938 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49939 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49940 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_810_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row810 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_810_5
  simp only [← c49938, ← c49939, ← c49940] at e_810_5
  have hr := e_810_5
  linear_combination hr

theorem publicBatchWrapper86_f15849 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 810 27) = a (.wire 83 27) * a (.virt 16460) := by
  have c49941 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49942 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49943 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_810_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row810 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_810_6
  simp only [← c49941, ← c49942, ← c49943] at e_810_6
  have hr := e_810_6
  linear_combination hr

theorem publicBatchWrapper86_f15850 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 810 31) = a (.wire 83 27) * a (.virt 16461) := by
  have c49944 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49945 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49946 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_810_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row810 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_810_7
  simp only [← c49944, ← c49945, ← c49946] at e_810_7
  have hr := e_810_7
  linear_combination hr

theorem publicBatchWrapper86_f15851 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 810 35) = a (.wire 83 27) * a (.virt 16462) := by
  have c49947 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49948 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49949 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_810_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row810 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_810_8
  simp only [← c49947, ← c49948, ← c49949] at e_810_8
  have hr := e_810_8
  linear_combination hr

theorem publicBatchWrapper86_f15852 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 810 39) = a (.wire 83 27) * a (.virt 16463) := by
  have c49950 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49951 := (publicBatchWrapper86_copies1560 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c49952 := (publicBatchWrapper86_copies1561 a h).1
  have e_810_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row810 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_810_9
  simp only [← c49950, ← c49951, ← c49952] at e_810_9
  have hr := e_810_9
  linear_combination hr

theorem publicBatchWrapper86_f15853 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 810 43) = a (.wire 83 27) * a (.virt 16464) := by
  have c49953 := (publicBatchWrapper86_copies1561 a h).2.1
  have c49954 := (publicBatchWrapper86_copies1561 a h).2.2.1
  have c49955 := (publicBatchWrapper86_copies1561 a h).2.2.2.1
  have e_810_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row810 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_810_10
  simp only [← c49953, ← c49954, ← c49955] at e_810_10
  have hr := e_810_10
  linear_combination hr

theorem publicBatchWrapper86_f15854 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 810 47) = a (.wire 83 27) * a (.virt 16465) := by
  have c49956 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.1
  have c49957 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.1
  have c49958 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.1
  have e_810_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row810 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_810_11
  simp only [← c49956, ← c49957, ← c49958] at e_810_11
  have hr := e_810_11
  linear_combination hr

theorem publicBatchWrapper86_f15855 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 810 51) = a (.wire 83 27) * a (.virt 16466) := by
  have c49959 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.1
  have c49960 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.1
  have c49961 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.2.1
  have e_810_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row810 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_810_12
  simp only [← c49959, ← c49960, ← c49961] at e_810_12
  have hr := e_810_12
  linear_combination hr

theorem publicBatchWrapper86_f15856 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 810 55) = a (.wire 83 27) * a (.virt 16467) := by
  have c49962 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.2.2.1
  have c49963 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c49964 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_810_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row810 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_810_13
  simp only [← c49962, ← c49963, ← c49964] at e_810_13
  have hr := e_810_13
  linear_combination hr

theorem publicBatchWrapper86_f15857 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 810 59) = a (.wire 83 27) * a (.virt 16468) := by
  have c49965 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49966 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49967 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_810_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row810 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_810_14
  simp only [← c49965, ← c49966, ← c49967] at e_810_14
  have hr := e_810_14
  linear_combination hr

theorem publicBatchWrapper86_f15858 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 810 63) = a (.wire 83 27) * a (.virt 16469) := by
  have c49968 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49969 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49970 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_810_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row810 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_810_15
  simp only [← c49968, ← c49969, ← c49970] at e_810_15
  have hr := e_810_15
  linear_combination hr

theorem publicBatchWrapper86_f15859 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 810 67) = a (.wire 83 27) * a (.virt 16470) := by
  have c49971 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49972 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49973 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_810_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row810 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_810_16
  simp only [← c49971, ← c49972, ← c49973] at e_810_16
  have hr := e_810_16
  linear_combination hr

theorem publicBatchWrapper86_f15860 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 810 71) = a (.wire 83 27) * a (.virt 16471) := by
  have c49974 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49975 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49976 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_810_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row810 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_810_17
  simp only [← c49974, ← c49975, ← c49976] at e_810_17
  have hr := e_810_17
  linear_combination hr

theorem publicBatchWrapper86_f15861 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 810 75) = a (.wire 83 27) * a (.virt 16472) := by
  have c49977 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49978 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49979 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_810_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row810 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_810_18
  simp only [← c49977, ← c49978, ← c49979] at e_810_18
  have hr := e_810_18
  linear_combination hr

theorem publicBatchWrapper86_f15862 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 810 79) = a (.wire 83 27) * a (.virt 16473) := by
  have c49980 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49981 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49982 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_810_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row810 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_810_19
  simp only [← c49980, ← c49981, ← c49982] at e_810_19
  have hr := e_810_19
  linear_combination hr

theorem publicBatchWrapper86_f15863 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 811 3) = a (.wire 83 27) * a (.virt 16474) := by
  have c49983 := (publicBatchWrapper86_copies1561 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c49984 := (publicBatchWrapper86_copies1562 a h).1
  have c49985 := (publicBatchWrapper86_copies1562 a h).2.1
  have e_811_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row811 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_811_0
  simp only [← c49983, ← c49984, ← c49985] at e_811_0
  have hr := e_811_0
  linear_combination hr

theorem publicBatchWrapper86_f15864 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 811 7) = a (.wire 83 27) * a (.virt 16475) := by
  have c49986 := (publicBatchWrapper86_copies1562 a h).2.2.1
  have c49987 := (publicBatchWrapper86_copies1562 a h).2.2.2.1
  have c49988 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.1
  have e_811_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row811 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_811_1
  simp only [← c49986, ← c49987, ← c49988] at e_811_1
  have hr := e_811_1
  linear_combination hr

theorem publicBatchWrapper86_f15865 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 811 11) = a (.wire 83 27) * a (.virt 16476) := by
  have c49989 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.1
  have c49990 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.1
  have c49991 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.1
  have e_811_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row811 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_811_2
  simp only [← c49989, ← c49990, ← c49991] at e_811_2
  have hr := e_811_2
  linear_combination hr

theorem publicBatchWrapper86_f15866 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 811 15) = a (.wire 83 27) * a (.virt 16477) := by
  have c49992 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.1
  have c49993 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.2.1
  have c49994 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_811_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row811 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_811_3
  simp only [← c49992, ← c49993, ← c49994] at e_811_3
  have hr := e_811_3
  linear_combination hr

theorem publicBatchWrapper86_f15867 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 811 19) = a (.wire 83 27) * a (.virt 16478) := by
  have c49995 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c49996 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49997 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_811_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row811 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_811_4
  simp only [← c49995, ← c49996, ← c49997] at e_811_4
  have hr := e_811_4
  linear_combination hr

theorem publicBatchWrapper86_f15868 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 811 23) = a (.wire 83 27) * a (.virt 16479) := by
  have c49998 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c49999 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50000 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_811_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row811 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_811_5
  simp only [← c49998, ← c49999, ← c50000] at e_811_5
  have hr := e_811_5
  linear_combination hr

theorem publicBatchWrapper86_f15869 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 811 27) = a (.wire 83 27) * a (.virt 16480) := by
  have c50001 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50002 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50003 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_811_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row811 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_811_6
  simp only [← c50001, ← c50002, ← c50003] at e_811_6
  have hr := e_811_6
  linear_combination hr

theorem publicBatchWrapper86_f15870 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 811 31) = a (.wire 83 27) * a (.virt 16481) := by
  have c50004 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50005 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50006 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_811_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row811 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_811_7
  simp only [← c50004, ← c50005, ← c50006] at e_811_7
  have hr := e_811_7
  linear_combination hr

theorem publicBatchWrapper86_f15871 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 811 35) = a (.wire 83 27) * a (.virt 16482) := by
  have c50007 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50008 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50009 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_811_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row811 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_811_8
  simp only [← c50007, ← c50008, ← c50009] at e_811_8
  have hr := e_811_8
  linear_combination hr

theorem publicBatchWrapper86_f15872 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 811 39) = a (.wire 83 27) * a (.virt 16483) := by
  have c50010 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50011 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50012 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_811_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row811 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_811_9
  simp only [← c50010, ← c50011, ← c50012] at e_811_9
  have hr := e_811_9
  linear_combination hr

theorem publicBatchWrapper86_f15873 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 811 43) = a (.wire 83 27) * a (.virt 16484) := by
  have c50013 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50014 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50015 := (publicBatchWrapper86_copies1562 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_811_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row811 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_811_10
  simp only [← c50013, ← c50014, ← c50015] at e_811_10
  have hr := e_811_10
  linear_combination hr

theorem publicBatchWrapper86_f15874 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 811 47) = a (.wire 83 27) * a (.virt 16485) := by
  have c50016 := (publicBatchWrapper86_copies1563 a h).1
  have c50017 := (publicBatchWrapper86_copies1563 a h).2.1
  have c50018 := (publicBatchWrapper86_copies1563 a h).2.2.1
  have e_811_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row811 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_811_11
  simp only [← c50016, ← c50017, ← c50018] at e_811_11
  have hr := e_811_11
  linear_combination hr

theorem publicBatchWrapper86_f15875 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 811 51) = a (.wire 83 27) * a (.virt 16486) := by
  have c50019 := (publicBatchWrapper86_copies1563 a h).2.2.2.1
  have c50020 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.1
  have c50021 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.1
  have e_811_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row811 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_811_12
  simp only [← c50019, ← c50020, ← c50021] at e_811_12
  have hr := e_811_12
  linear_combination hr

theorem publicBatchWrapper86_f15876 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 811 55) = a (.wire 83 27) * a (.virt 16487) := by
  have c50022 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.1
  have c50023 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.1
  have c50024 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.1
  have e_811_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row811 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_811_13
  simp only [← c50022, ← c50023, ← c50024] at e_811_13
  have hr := e_811_13
  linear_combination hr

theorem publicBatchWrapper86_f15877 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 811 59) = a (.wire 83 27) * a (.virt 16488) := by
  have c50025 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.2.1
  have c50026 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.2.2.1
  have c50027 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_811_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row811 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_811_14
  simp only [← c50025, ← c50026, ← c50027] at e_811_14
  have hr := e_811_14
  linear_combination hr

theorem publicBatchWrapper86_f15878 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 811 63) = a (.wire 83 27) * a (.virt 16489) := by
  have c50028 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50029 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50030 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_811_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row811 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_811_15
  simp only [← c50028, ← c50029, ← c50030] at e_811_15
  have hr := e_811_15
  linear_combination hr

theorem publicBatchWrapper86_f15879 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 811 67) = a (.wire 83 27) * a (.virt 16490) := by
  have c50031 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50032 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50033 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_811_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row811 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_811_16
  simp only [← c50031, ← c50032, ← c50033] at e_811_16
  have hr := e_811_16
  linear_combination hr

theorem publicBatchWrapper86_f15880 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 811 71) = a (.wire 83 27) * a (.virt 16491) := by
  have c50034 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50035 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50036 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_811_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row811 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_811_17
  simp only [← c50034, ← c50035, ← c50036] at e_811_17
  have hr := e_811_17
  linear_combination hr

theorem publicBatchWrapper86_f15881 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 811 75) = a (.wire 83 27) * a (.virt 16492) := by
  have c50037 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50038 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50039 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_811_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row811 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_811_18
  simp only [← c50037, ← c50038, ← c50039] at e_811_18
  have hr := e_811_18
  linear_combination hr

theorem publicBatchWrapper86_f15882 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 811 79) = a (.wire 83 27) * a (.virt 16493) := by
  have c50040 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50041 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50042 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_811_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row811 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_811_19
  simp only [← c50040, ← c50041, ← c50042] at e_811_19
  have hr := e_811_19
  linear_combination hr

theorem publicBatchWrapper86_f15883 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 812 3) = a (.wire 83 27) * a (.virt 16494) := by
  have c50043 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50044 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50045 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_812_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row812 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_812_0
  simp only [← c50043, ← c50044, ← c50045] at e_812_0
  have hr := e_812_0
  linear_combination hr

theorem publicBatchWrapper86_f15884 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 812 7) = a (.wire 83 27) * a (.virt 16495) := by
  have c50046 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50047 := (publicBatchWrapper86_copies1563 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c50048 := (publicBatchWrapper86_copies1564 a h).1
  have e_812_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row812 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_812_1
  simp only [← c50046, ← c50047, ← c50048] at e_812_1
  have hr := e_812_1
  linear_combination hr

theorem publicBatchWrapper86_f15885 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 812 11) = a (.wire 83 27) * a (.virt 16496) := by
  have c50049 := (publicBatchWrapper86_copies1564 a h).2.1
  have c50050 := (publicBatchWrapper86_copies1564 a h).2.2.1
  have c50051 := (publicBatchWrapper86_copies1564 a h).2.2.2.1
  have e_812_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row812 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_812_2
  simp only [← c50049, ← c50050, ← c50051] at e_812_2
  have hr := e_812_2
  linear_combination hr

theorem publicBatchWrapper86_f15886 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 812 15) = a (.wire 83 27) * a (.virt 16497) := by
  have c50052 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.1
  have c50053 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.1
  have c50054 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.1
  have e_812_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row812 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_812_3
  simp only [← c50052, ← c50053, ← c50054] at e_812_3
  have hr := e_812_3
  linear_combination hr

theorem publicBatchWrapper86_f15887 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 812 19) = a (.wire 83 27) * a (.virt 16498) := by
  have c50055 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.1
  have c50056 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.1
  have c50057 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.2.1
  have e_812_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row812 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_812_4
  simp only [← c50055, ← c50056, ← c50057] at e_812_4
  have hr := e_812_4
  linear_combination hr

theorem publicBatchWrapper86_f15888 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 812 23) = a (.wire 83 27) * a (.virt 16499) := by
  have c50058 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.2.2.1
  have c50059 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c50060 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_812_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row812 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_812_5
  simp only [← c50058, ← c50059, ← c50060] at e_812_5
  have hr := e_812_5
  linear_combination hr

theorem publicBatchWrapper86_f15889 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 812 27) = a (.wire 83 27) * a (.virt 16500) := by
  have c50061 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50062 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50063 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_812_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row812 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_812_6
  simp only [← c50061, ← c50062, ← c50063] at e_812_6
  have hr := e_812_6
  linear_combination hr

theorem publicBatchWrapper86_f15890 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 812 31) = a (.wire 83 27) * a (.virt 16501) := by
  have c50064 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50065 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50066 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_812_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row812 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_812_7
  simp only [← c50064, ← c50065, ← c50066] at e_812_7
  have hr := e_812_7
  linear_combination hr

theorem publicBatchWrapper86_f15891 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 812 35) = a (.wire 83 27) * a (.virt 16502) := by
  have c50067 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50068 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50069 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_812_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row812 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_812_8
  simp only [← c50067, ← c50068, ← c50069] at e_812_8
  have hr := e_812_8
  linear_combination hr

theorem publicBatchWrapper86_f15892 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 812 39) = a (.wire 83 27) * a (.virt 16503) := by
  have c50070 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50071 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50072 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_812_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row812 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_812_9
  simp only [← c50070, ← c50071, ← c50072] at e_812_9
  have hr := e_812_9
  linear_combination hr

theorem publicBatchWrapper86_f15893 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 812 43) = a (.wire 83 27) * a (.virt 16504) := by
  have c50073 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50074 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50075 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_812_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row812 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_812_10
  simp only [← c50073, ← c50074, ← c50075] at e_812_10
  have hr := e_812_10
  linear_combination hr

theorem publicBatchWrapper86_f15894 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 812 47) = a (.wire 83 27) * a (.virt 16505) := by
  have c50076 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50077 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50078 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_812_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row812 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_812_11
  simp only [← c50076, ← c50077, ← c50078] at e_812_11
  have hr := e_812_11
  linear_combination hr

theorem publicBatchWrapper86_f15895 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 812 51) = a (.wire 83 27) * a (.virt 16506) := by
  have c50079 := (publicBatchWrapper86_copies1564 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c50080 := (publicBatchWrapper86_copies1565 a h).1
  have c50081 := (publicBatchWrapper86_copies1565 a h).2.1
  have e_812_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row812 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_812_12
  simp only [← c50079, ← c50080, ← c50081] at e_812_12
  have hr := e_812_12
  linear_combination hr

theorem publicBatchWrapper86_f15896 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 812 55) = a (.wire 83 27) * a (.virt 16507) := by
  have c50082 := (publicBatchWrapper86_copies1565 a h).2.2.1
  have c50083 := (publicBatchWrapper86_copies1565 a h).2.2.2.1
  have c50084 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.1
  have e_812_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row812 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_812_13
  simp only [← c50082, ← c50083, ← c50084] at e_812_13
  have hr := e_812_13
  linear_combination hr

theorem publicBatchWrapper86_f15897 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 812 59) = a (.wire 83 27) * a (.virt 16508) := by
  have c50085 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.1
  have c50086 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.1
  have c50087 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.1
  have e_812_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row812 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_812_14
  simp only [← c50085, ← c50086, ← c50087] at e_812_14
  have hr := e_812_14
  linear_combination hr

theorem publicBatchWrapper86_f15898 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 812 63) = a (.wire 83 27) * a (.virt 16509) := by
  have c50088 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.1
  have c50089 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.2.1
  have c50090 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_812_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row812 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_812_15
  simp only [← c50088, ← c50089, ← c50090] at e_812_15
  have hr := e_812_15
  linear_combination hr

theorem publicBatchWrapper86_f15899 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 812 67) = a (.wire 83 27) * a (.virt 16510) := by
  have c50091 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c50092 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50093 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_812_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row812 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_812_16
  simp only [← c50091, ← c50092, ← c50093] at e_812_16
  have hr := e_812_16
  linear_combination hr

theorem publicBatchWrapper86_f15900 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 812 71) = a (.wire 83 27) * a (.virt 16511) := by
  have c50094 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50095 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50096 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_812_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row812 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_812_17
  simp only [← c50094, ← c50095, ← c50096] at e_812_17
  have hr := e_812_17
  linear_combination hr

theorem publicBatchWrapper86_f15901 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 812 75) = a (.wire 83 27) * a (.virt 16512) := by
  have c50097 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50098 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50099 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_812_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row812 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_812_18
  simp only [← c50097, ← c50098, ← c50099] at e_812_18
  have hr := e_812_18
  linear_combination hr

theorem publicBatchWrapper86_f15902 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 812 79) = a (.wire 83 27) * a (.virt 16513) := by
  have c50100 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50101 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50102 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_812_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row812 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_812_19
  simp only [← c50100, ← c50101, ← c50102] at e_812_19
  have hr := e_812_19
  linear_combination hr

theorem publicBatchWrapper86_f15903 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 813 3) = a (.wire 83 27) * a (.virt 16514) := by
  have c50103 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50104 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50105 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_813_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row813 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_813_0
  simp only [← c50103, ← c50104, ← c50105] at e_813_0
  have hr := e_813_0
  linear_combination hr

theorem publicBatchWrapper86_f15904 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 813 7) = a (.wire 83 27) * a (.virt 16515) := by
  have c50106 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50107 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50108 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_813_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row813 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_813_1
  simp only [← c50106, ← c50107, ← c50108] at e_813_1
  have hr := e_813_1
  linear_combination hr

theorem publicBatchWrapper86_f15905 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 813 11) = a (.wire 83 27) * a (.virt 16516) := by
  have c50109 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50110 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50111 := (publicBatchWrapper86_copies1565 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_813_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row813 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_813_2
  simp only [← c50109, ← c50110, ← c50111] at e_813_2
  have hr := e_813_2
  linear_combination hr

theorem publicBatchWrapper86_f15906 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 813 15) = a (.wire 83 27) * a (.virt 16517) := by
  have c50112 := (publicBatchWrapper86_copies1566 a h).1
  have c50113 := (publicBatchWrapper86_copies1566 a h).2.1
  have c50114 := (publicBatchWrapper86_copies1566 a h).2.2.1
  have e_813_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row813 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_813_3
  simp only [← c50112, ← c50113, ← c50114] at e_813_3
  have hr := e_813_3
  linear_combination hr

theorem publicBatchWrapper86_f15907 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 813 19) = a (.wire 83 27) * a (.virt 16518) := by
  have c50115 := (publicBatchWrapper86_copies1566 a h).2.2.2.1
  have c50116 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.1
  have c50117 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.1
  have e_813_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row813 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_813_4
  simp only [← c50115, ← c50116, ← c50117] at e_813_4
  have hr := e_813_4
  linear_combination hr

theorem publicBatchWrapper86_f15908 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 813 23) = a (.wire 83 27) * a (.virt 16519) := by
  have c50118 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.1
  have c50119 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.1
  have c50120 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.1
  have e_813_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row813 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_813_5
  simp only [← c50118, ← c50119, ← c50120] at e_813_5
  have hr := e_813_5
  linear_combination hr

theorem publicBatchWrapper86_f15909 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 813 27) = a (.wire 83 27) * a (.virt 16520) := by
  have c50121 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.2.1
  have c50122 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.2.2.1
  have c50123 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_813_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row813 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_813_6
  simp only [← c50121, ← c50122, ← c50123] at e_813_6
  have hr := e_813_6
  linear_combination hr

theorem publicBatchWrapper86_f15910 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 813 31) = a (.wire 83 27) * a (.virt 16521) := by
  have c50124 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50125 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50126 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_813_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row813 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_813_7
  simp only [← c50124, ← c50125, ← c50126] at e_813_7
  have hr := e_813_7
  linear_combination hr

theorem publicBatchWrapper86_f15911 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 813 35) = a (.wire 83 27) * a (.virt 16522) := by
  have c50127 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50128 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50129 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_813_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row813 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_813_8
  simp only [← c50127, ← c50128, ← c50129] at e_813_8
  have hr := e_813_8
  linear_combination hr

theorem publicBatchWrapper86_f15912 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 813 39) = a (.wire 83 27) * a (.virt 16523) := by
  have c50130 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50131 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50132 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_813_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row813 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_813_9
  simp only [← c50130, ← c50131, ← c50132] at e_813_9
  have hr := e_813_9
  linear_combination hr

theorem publicBatchWrapper86_f15913 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 813 43) = a (.wire 83 27) * a (.virt 16524) := by
  have c50133 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50134 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50135 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_813_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row813 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_813_10
  simp only [← c50133, ← c50134, ← c50135] at e_813_10
  have hr := e_813_10
  linear_combination hr

theorem publicBatchWrapper86_f15914 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 813 47) = a (.wire 83 27) * a (.virt 16525) := by
  have c50136 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50137 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50138 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_813_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row813 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_813_11
  simp only [← c50136, ← c50137, ← c50138] at e_813_11
  have hr := e_813_11
  linear_combination hr

theorem publicBatchWrapper86_f15915 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 813 51) = a (.wire 83 27) * a (.virt 16526) := by
  have c50139 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50140 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50141 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_813_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row813 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_813_12
  simp only [← c50139, ← c50140, ← c50141] at e_813_12
  have hr := e_813_12
  linear_combination hr

theorem publicBatchWrapper86_f15916 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 813 55) = a (.wire 83 27) * a (.virt 16527) := by
  have c50142 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50143 := (publicBatchWrapper86_copies1566 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c50144 := (publicBatchWrapper86_copies1567 a h).1
  have e_813_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row813 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_813_13
  simp only [← c50142, ← c50143, ← c50144] at e_813_13
  have hr := e_813_13
  linear_combination hr

theorem publicBatchWrapper86_f15917 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 813 59) = a (.wire 83 27) * a (.virt 16528) := by
  have c50145 := (publicBatchWrapper86_copies1567 a h).2.1
  have c50146 := (publicBatchWrapper86_copies1567 a h).2.2.1
  have c50147 := (publicBatchWrapper86_copies1567 a h).2.2.2.1
  have e_813_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row813 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_813_14
  simp only [← c50145, ← c50146, ← c50147] at e_813_14
  have hr := e_813_14
  linear_combination hr

theorem publicBatchWrapper86_f15918 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 813 63) = a (.wire 83 27) * a (.virt 16529) := by
  have c50148 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.1
  have c50149 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.1
  have c50150 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.1
  have e_813_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row813 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_813_15
  simp only [← c50148, ← c50149, ← c50150] at e_813_15
  have hr := e_813_15
  linear_combination hr

theorem publicBatchWrapper86_f15919 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 813 67) = a (.wire 83 27) * a (.virt 16530) := by
  have c50151 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.1
  have c50152 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.1
  have c50153 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.2.1
  have e_813_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row813 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_813_16
  simp only [← c50151, ← c50152, ← c50153] at e_813_16
  have hr := e_813_16
  linear_combination hr

theorem publicBatchWrapper86_f15920 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 813 71) = a (.wire 83 27) * a (.virt 16531) := by
  have c50154 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.2.2.1
  have c50155 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c50156 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_813_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row813 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_813_17
  simp only [← c50154, ← c50155, ← c50156] at e_813_17
  have hr := e_813_17
  linear_combination hr

theorem publicBatchWrapper86_f15921 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 813 75) = a (.wire 83 27) * a (.virt 16532) := by
  have c50157 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50158 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50159 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_813_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row813 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_813_18
  simp only [← c50157, ← c50158, ← c50159] at e_813_18
  have hr := e_813_18
  linear_combination hr

theorem publicBatchWrapper86_f15922 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 813 79) = a (.wire 83 27) * a (.virt 16533) := by
  have c50160 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50161 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50162 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_813_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row813 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_813_19
  simp only [← c50160, ← c50161, ← c50162] at e_813_19
  have hr := e_813_19
  linear_combination hr

theorem publicBatchWrapper86_f15923 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 814 3) = a (.wire 83 27) * a (.virt 16534) := by
  have c50163 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50164 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50165 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_814_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row814 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_814_0
  simp only [← c50163, ← c50164, ← c50165] at e_814_0
  have hr := e_814_0
  linear_combination hr

theorem publicBatchWrapper86_f15924 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 814 7) = a (.wire 83 27) * a (.virt 16535) := by
  have c50166 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50167 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50168 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_814_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row814 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_814_1
  simp only [← c50166, ← c50167, ← c50168] at e_814_1
  have hr := e_814_1
  linear_combination hr

theorem publicBatchWrapper86_f15925 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 814 11) = a (.wire 83 27) * a (.virt 16536) := by
  have c50169 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50170 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50171 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_814_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row814 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_814_2
  simp only [← c50169, ← c50170, ← c50171] at e_814_2
  have hr := e_814_2
  linear_combination hr

theorem publicBatchWrapper86_f15926 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 814 15) = a (.wire 83 27) * a (.virt 16537) := by
  have c50172 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50173 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50174 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_814_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row814 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_814_3
  simp only [← c50172, ← c50173, ← c50174] at e_814_3
  have hr := e_814_3
  linear_combination hr

theorem publicBatchWrapper86_f15927 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 814 19) = a (.wire 83 27) * a (.virt 16538) := by
  have c50175 := (publicBatchWrapper86_copies1567 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c50176 := (publicBatchWrapper86_copies1568 a h).1
  have c50177 := (publicBatchWrapper86_copies1568 a h).2.1
  have e_814_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row814 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_814_4
  simp only [← c50175, ← c50176, ← c50177] at e_814_4
  have hr := e_814_4
  linear_combination hr

theorem publicBatchWrapper86_f15928 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 814 23) = a (.wire 83 27) * a (.virt 16539) := by
  have c50178 := (publicBatchWrapper86_copies1568 a h).2.2.1
  have c50179 := (publicBatchWrapper86_copies1568 a h).2.2.2.1
  have c50180 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.1
  have e_814_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row814 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_814_5
  simp only [← c50178, ← c50179, ← c50180] at e_814_5
  have hr := e_814_5
  linear_combination hr

theorem publicBatchWrapper86_f15929 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 814 27) = a (.wire 83 27) * a (.virt 16540) := by
  have c50181 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.1
  have c50182 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.1
  have c50183 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.1
  have e_814_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row814 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_814_6
  simp only [← c50181, ← c50182, ← c50183] at e_814_6
  have hr := e_814_6
  linear_combination hr

theorem publicBatchWrapper86_f15930 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 814 31) = a (.wire 83 27) * a (.virt 16541) := by
  have c50184 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.1
  have c50185 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.2.1
  have c50186 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_814_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row814 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_814_7
  simp only [← c50184, ← c50185, ← c50186] at e_814_7
  have hr := e_814_7
  linear_combination hr

theorem publicBatchWrapper86_f15931 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 814 35) = a (.wire 83 27) * a (.virt 16542) := by
  have c50187 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c50188 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50189 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_814_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row814 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_814_8
  simp only [← c50187, ← c50188, ← c50189] at e_814_8
  have hr := e_814_8
  linear_combination hr

theorem publicBatchWrapper86_f15932 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 814 39) = a (.wire 83 27) * a (.virt 16543) := by
  have c50190 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50191 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50192 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_814_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row814 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_814_9
  simp only [← c50190, ← c50191, ← c50192] at e_814_9
  have hr := e_814_9
  linear_combination hr

theorem publicBatchWrapper86_f15933 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 814 43) = a (.wire 83 27) * a (.virt 16544) := by
  have c50193 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50194 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50195 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_814_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row814 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_814_10
  simp only [← c50193, ← c50194, ← c50195] at e_814_10
  have hr := e_814_10
  linear_combination hr

theorem publicBatchWrapper86_f15934 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 814 47) = a (.wire 83 27) * a (.virt 16545) := by
  have c50196 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50197 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50198 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_814_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row814 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_814_11
  simp only [← c50196, ← c50197, ← c50198] at e_814_11
  have hr := e_814_11
  linear_combination hr

theorem publicBatchWrapper86_f15935 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 814 51) = a (.wire 83 27) * a (.virt 16546) := by
  have c50199 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50200 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50201 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_814_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row814 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_814_12
  simp only [← c50199, ← c50200, ← c50201] at e_814_12
  have hr := e_814_12
  linear_combination hr

theorem publicBatchWrapper86_f15936 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 814 55) = a (.wire 83 27) * a (.virt 16547) := by
  have c50202 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50203 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50204 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_814_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row814 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_814_13
  simp only [← c50202, ← c50203, ← c50204] at e_814_13
  have hr := e_814_13
  linear_combination hr

theorem publicBatchWrapper86_f15937 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 814 59) = a (.wire 83 27) * a (.virt 16548) := by
  have c50205 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50206 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50207 := (publicBatchWrapper86_copies1568 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_814_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row814 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_814_14
  simp only [← c50205, ← c50206, ← c50207] at e_814_14
  have hr := e_814_14
  linear_combination hr

theorem publicBatchWrapper86_f15938 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 814 63) = a (.wire 83 27) * a (.virt 16549) := by
  have c50208 := (publicBatchWrapper86_copies1569 a h).1
  have c50209 := (publicBatchWrapper86_copies1569 a h).2.1
  have c50210 := (publicBatchWrapper86_copies1569 a h).2.2.1
  have e_814_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row814 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_814_15
  simp only [← c50208, ← c50209, ← c50210] at e_814_15
  have hr := e_814_15
  linear_combination hr

theorem publicBatchWrapper86_f15939 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 814 67) = a (.wire 83 27) * a (.virt 16550) := by
  have c50211 := (publicBatchWrapper86_copies1569 a h).2.2.2.1
  have c50212 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.1
  have c50213 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.1
  have e_814_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row814 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_814_16
  simp only [← c50211, ← c50212, ← c50213] at e_814_16
  have hr := e_814_16
  linear_combination hr

theorem publicBatchWrapper86_f15940 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 814 71) = a (.wire 83 27) * a (.virt 16551) := by
  have c50214 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.1
  have c50215 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.1
  have c50216 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.1
  have e_814_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row814 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_814_17
  simp only [← c50214, ← c50215, ← c50216] at e_814_17
  have hr := e_814_17
  linear_combination hr

theorem publicBatchWrapper86_f15941 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 814 75) = a (.wire 83 27) * a (.virt 16552) := by
  have c50217 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.2.1
  have c50218 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.2.2.1
  have c50219 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_814_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row814 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_814_18
  simp only [← c50217, ← c50218, ← c50219] at e_814_18
  have hr := e_814_18
  linear_combination hr

theorem publicBatchWrapper86_f15942 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 814 79) = a (.wire 83 27) * a (.virt 16553) := by
  have c50220 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50221 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50222 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_814_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row814 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_814_19
  simp only [← c50220, ← c50221, ← c50222] at e_814_19
  have hr := e_814_19
  linear_combination hr

theorem publicBatchWrapper86_f15943 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 815 3) = a (.wire 83 27) * a (.virt 16554) := by
  have c50223 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50224 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50225 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_815_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row815 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_815_0
  simp only [← c50223, ← c50224, ← c50225] at e_815_0
  have hr := e_815_0
  linear_combination hr

theorem publicBatchWrapper86_f15944 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 815 7) = a (.wire 83 27) * a (.virt 16555) := by
  have c50226 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50227 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50228 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_815_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row815 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_815_1
  simp only [← c50226, ← c50227, ← c50228] at e_815_1
  have hr := e_815_1
  linear_combination hr

theorem publicBatchWrapper86_f15945 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 815 11) = a (.wire 83 27) * a (.virt 16556) := by
  have c50229 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50230 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50231 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_815_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row815 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_815_2
  simp only [← c50229, ← c50230, ← c50231] at e_815_2
  have hr := e_815_2
  linear_combination hr

theorem publicBatchWrapper86_f15946 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 815 15) = a (.wire 83 27) * a (.virt 16557) := by
  have c50232 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50233 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50234 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_815_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row815 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_815_3
  simp only [← c50232, ← c50233, ← c50234] at e_815_3
  have hr := e_815_3
  linear_combination hr

theorem publicBatchWrapper86_f15947 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 815 19) = a (.wire 83 27) * a (.virt 16558) := by
  have c50235 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50236 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50237 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_815_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row815 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_815_4
  simp only [← c50235, ← c50236, ← c50237] at e_815_4
  have hr := e_815_4
  linear_combination hr

theorem publicBatchWrapper86_f15948 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 815 23) = a (.wire 83 27) * a (.virt 16559) := by
  have c50238 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50239 := (publicBatchWrapper86_copies1569 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c50240 := (publicBatchWrapper86_copies1570 a h).1
  have e_815_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row815 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_815_5
  simp only [← c50238, ← c50239, ← c50240] at e_815_5
  have hr := e_815_5
  linear_combination hr

theorem publicBatchWrapper86_f15949 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 815 27) = a (.wire 83 27) * a (.virt 16560) := by
  have c50241 := (publicBatchWrapper86_copies1570 a h).2.1
  have c50242 := (publicBatchWrapper86_copies1570 a h).2.2.1
  have c50243 := (publicBatchWrapper86_copies1570 a h).2.2.2.1
  have e_815_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row815 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_815_6
  simp only [← c50241, ← c50242, ← c50243] at e_815_6
  have hr := e_815_6
  linear_combination hr

theorem publicBatchWrapper86_f15950 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 815 31) = a (.wire 83 27) * a (.virt 16561) := by
  have c50244 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.1
  have c50245 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.1
  have c50246 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.1
  have e_815_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row815 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_815_7
  simp only [← c50244, ← c50245, ← c50246] at e_815_7
  have hr := e_815_7
  linear_combination hr

theorem publicBatchWrapper86_f15951 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 815 35) = a (.wire 83 27) * a (.virt 16562) := by
  have c50247 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.1
  have c50248 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.1
  have c50249 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.2.1
  have e_815_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row815 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_815_8
  simp only [← c50247, ← c50248, ← c50249] at e_815_8
  have hr := e_815_8
  linear_combination hr

theorem publicBatchWrapper86_f15952 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 815 39) = a (.wire 83 27) * a (.virt 16563) := by
  have c50250 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.2.2.1
  have c50251 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c50252 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_815_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row815 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_815_9
  simp only [← c50250, ← c50251, ← c50252] at e_815_9
  have hr := e_815_9
  linear_combination hr

theorem publicBatchWrapper86_f15953 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 815 43) = a (.wire 83 27) * a (.virt 16564) := by
  have c50253 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50254 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50255 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_815_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row815 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_815_10
  simp only [← c50253, ← c50254, ← c50255] at e_815_10
  have hr := e_815_10
  linear_combination hr

theorem publicBatchWrapper86_f15954 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 815 47) = a (.wire 83 27) * a (.virt 16565) := by
  have c50256 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50257 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50258 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_815_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row815 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_815_11
  simp only [← c50256, ← c50257, ← c50258] at e_815_11
  have hr := e_815_11
  linear_combination hr

theorem publicBatchWrapper86_f15955 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 815 51) = a (.wire 83 27) * a (.virt 16566) := by
  have c50259 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50260 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50261 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_815_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row815 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_815_12
  simp only [← c50259, ← c50260, ← c50261] at e_815_12
  have hr := e_815_12
  linear_combination hr

theorem publicBatchWrapper86_f15956 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 815 55) = a (.wire 83 27) * a (.virt 16567) := by
  have c50262 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50263 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50264 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_815_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row815 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_815_13
  simp only [← c50262, ← c50263, ← c50264] at e_815_13
  have hr := e_815_13
  linear_combination hr

theorem publicBatchWrapper86_f15957 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 815 59) = a (.wire 83 27) * a (.virt 16568) := by
  have c50265 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50266 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50267 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_815_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row815 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_815_14
  simp only [← c50265, ← c50266, ← c50267] at e_815_14
  have hr := e_815_14
  linear_combination hr

theorem publicBatchWrapper86_f15958 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 815 63) = a (.wire 83 27) * a (.virt 16569) := by
  have c50268 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50269 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50270 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_815_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row815 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_815_15
  simp only [← c50268, ← c50269, ← c50270] at e_815_15
  have hr := e_815_15
  linear_combination hr

theorem publicBatchWrapper86_f15959 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 815 67) = a (.wire 83 63) * a (.virt 16610) := by
  have c50271 := (publicBatchWrapper86_copies1570 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c50272 := (publicBatchWrapper86_copies1571 a h).1
  have c50273 := (publicBatchWrapper86_copies1571 a h).2.1
  have e_815_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row815 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_815_16
  simp only [← c50271, ← c50272, ← c50273] at e_815_16
  have hr := e_815_16
  linear_combination hr

theorem publicBatchWrapper86_f15960 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 815 71) = a (.wire 83 63) * a (.virt 16611) := by
  have c50274 := (publicBatchWrapper86_copies1571 a h).2.2.1
  have c50275 := (publicBatchWrapper86_copies1571 a h).2.2.2.1
  have c50276 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.1
  have e_815_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row815 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_815_17
  simp only [← c50274, ← c50275, ← c50276] at e_815_17
  have hr := e_815_17
  linear_combination hr

theorem publicBatchWrapper86_f15961 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 815 75) = a (.wire 83 63) * a (.virt 16612) := by
  have c50277 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.1
  have c50278 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.1
  have c50279 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.1
  have e_815_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row815 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_815_18
  simp only [← c50277, ← c50278, ← c50279] at e_815_18
  have hr := e_815_18
  linear_combination hr

theorem publicBatchWrapper86_f15962 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 815 79) = a (.wire 83 63) * a (.virt 16613) := by
  have c50280 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.1
  have c50281 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.2.1
  have c50282 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_815_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row815 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_815_19
  simp only [← c50280, ← c50281, ← c50282] at e_815_19
  have hr := e_815_19
  linear_combination hr

theorem publicBatchWrapper86_f15963 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 816 3) = a (.wire 83 63) * a (.virt 16614) := by
  have c50283 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c50284 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50285 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_816_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row816 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_816_0
  simp only [← c50283, ← c50284, ← c50285] at e_816_0
  have hr := e_816_0
  linear_combination hr

theorem publicBatchWrapper86_f15964 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 816 7) = a (.wire 83 63) * a (.virt 16615) := by
  have c50286 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50287 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50288 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_816_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row816 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_816_1
  simp only [← c50286, ← c50287, ← c50288] at e_816_1
  have hr := e_816_1
  linear_combination hr

theorem publicBatchWrapper86_f15965 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 816 11) = a (.wire 83 63) * a (.virt 16616) := by
  have c50289 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50290 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50291 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_816_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row816 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_816_2
  simp only [← c50289, ← c50290, ← c50291] at e_816_2
  have hr := e_816_2
  linear_combination hr

theorem publicBatchWrapper86_f15966 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 816 15) = a (.wire 83 63) * a (.virt 16617) := by
  have c50292 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50293 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50294 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_816_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row816 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_816_3
  simp only [← c50292, ← c50293, ← c50294] at e_816_3
  have hr := e_816_3
  linear_combination hr

theorem publicBatchWrapper86_f15967 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 816 19) = a (.wire 83 63) * a (.virt 16618) := by
  have c50295 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50296 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50297 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_816_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row816 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_816_4
  simp only [← c50295, ← c50296, ← c50297] at e_816_4
  have hr := e_816_4
  linear_combination hr

theorem publicBatchWrapper86_f15968 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 816 23) = a (.wire 83 63) * a (.virt 16619) := by
  have c50298 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50299 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50300 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_816_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row816 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_816_5
  simp only [← c50298, ← c50299, ← c50300] at e_816_5
  have hr := e_816_5
  linear_combination hr

theorem publicBatchWrapper86_f15969 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 816 27) = a (.wire 83 63) * a (.virt 16620) := by
  have c50301 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50302 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50303 := (publicBatchWrapper86_copies1571 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_816_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row816 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_816_6
  simp only [← c50301, ← c50302, ← c50303] at e_816_6
  have hr := e_816_6
  linear_combination hr

theorem publicBatchWrapper86_f15970 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 816 31) = a (.wire 83 63) * a (.virt 16621) := by
  have c50304 := (publicBatchWrapper86_copies1572 a h).1
  have c50305 := (publicBatchWrapper86_copies1572 a h).2.1
  have c50306 := (publicBatchWrapper86_copies1572 a h).2.2.1
  have e_816_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row816 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_816_7
  simp only [← c50304, ← c50305, ← c50306] at e_816_7
  have hr := e_816_7
  linear_combination hr

theorem publicBatchWrapper86_f15971 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 816 35) = a (.wire 83 63) * a (.virt 16622) := by
  have c50307 := (publicBatchWrapper86_copies1572 a h).2.2.2.1
  have c50308 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.1
  have c50309 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.1
  have e_816_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row816 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_816_8
  simp only [← c50307, ← c50308, ← c50309] at e_816_8
  have hr := e_816_8
  linear_combination hr

theorem publicBatchWrapper86_f15972 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 816 39) = a (.wire 83 63) * a (.virt 16623) := by
  have c50310 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.1
  have c50311 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.1
  have c50312 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.1
  have e_816_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row816 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_816_9
  simp only [← c50310, ← c50311, ← c50312] at e_816_9
  have hr := e_816_9
  linear_combination hr

theorem publicBatchWrapper86_f15973 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 816 43) = a (.wire 83 63) * a (.virt 16624) := by
  have c50313 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.2.1
  have c50314 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.2.2.1
  have c50315 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_816_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row816 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_816_10
  simp only [← c50313, ← c50314, ← c50315] at e_816_10
  have hr := e_816_10
  linear_combination hr

theorem publicBatchWrapper86_f15974 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 816 47) = a (.wire 83 63) * a (.virt 16625) := by
  have c50316 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50317 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50318 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_816_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row816 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_816_11
  simp only [← c50316, ← c50317, ← c50318] at e_816_11
  have hr := e_816_11
  linear_combination hr

theorem publicBatchWrapper86_f15975 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 816 51) = a (.wire 83 63) * a (.virt 16626) := by
  have c50319 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50320 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50321 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_816_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row816 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_816_12
  simp only [← c50319, ← c50320, ← c50321] at e_816_12
  have hr := e_816_12
  linear_combination hr

theorem publicBatchWrapper86_f15976 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 816 55) = a (.wire 83 63) * a (.virt 16627) := by
  have c50322 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50323 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50324 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_816_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row816 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_816_13
  simp only [← c50322, ← c50323, ← c50324] at e_816_13
  have hr := e_816_13
  linear_combination hr

theorem publicBatchWrapper86_f15977 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 816 59) = a (.wire 83 63) * a (.virt 16628) := by
  have c50325 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50326 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50327 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_816_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row816 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_816_14
  simp only [← c50325, ← c50326, ← c50327] at e_816_14
  have hr := e_816_14
  linear_combination hr

theorem publicBatchWrapper86_f15978 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 816 63) = a (.wire 83 63) * a (.virt 16629) := by
  have c50328 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50329 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50330 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_816_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row816 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_816_15
  simp only [← c50328, ← c50329, ← c50330] at e_816_15
  have hr := e_816_15
  linear_combination hr

theorem publicBatchWrapper86_f15979 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 816 67) = a (.wire 83 63) * a (.virt 16630) := by
  have c50331 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50332 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50333 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_816_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row816 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_816_16
  simp only [← c50331, ← c50332, ← c50333] at e_816_16
  have hr := e_816_16
  linear_combination hr

theorem publicBatchWrapper86_f15980 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 816 71) = a (.wire 83 63) * a (.virt 16631) := by
  have c50334 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50335 := (publicBatchWrapper86_copies1572 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c50336 := (publicBatchWrapper86_copies1573 a h).1
  have e_816_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row816 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_816_17
  simp only [← c50334, ← c50335, ← c50336] at e_816_17
  have hr := e_816_17
  linear_combination hr

theorem publicBatchWrapper86_f15981 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 816 75) = a (.wire 83 63) * a (.virt 16632) := by
  have c50337 := (publicBatchWrapper86_copies1573 a h).2.1
  have c50338 := (publicBatchWrapper86_copies1573 a h).2.2.1
  have c50339 := (publicBatchWrapper86_copies1573 a h).2.2.2.1
  have e_816_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row816 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_816_18
  simp only [← c50337, ← c50338, ← c50339] at e_816_18
  have hr := e_816_18
  linear_combination hr

theorem publicBatchWrapper86_f15982 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 816 79) = a (.wire 83 63) * a (.virt 16633) := by
  have c50340 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.1
  have c50341 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.1
  have c50342 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.1
  have e_816_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row816 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_816_19
  simp only [← c50340, ← c50341, ← c50342] at e_816_19
  have hr := e_816_19
  linear_combination hr

theorem publicBatchWrapper86_f15983 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 817 3) = a (.wire 83 63) * a (.virt 16634) := by
  have c50343 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.1
  have c50344 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.1
  have c50345 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.2.1
  have e_817_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row817 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_817_0
  simp only [← c50343, ← c50344, ← c50345] at e_817_0
  have hr := e_817_0
  linear_combination hr

theorem publicBatchWrapper86_f15984 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 817 7) = a (.wire 83 63) * a (.virt 16635) := by
  have c50346 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.2.2.1
  have c50347 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c50348 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_817_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row817 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_817_1
  simp only [← c50346, ← c50347, ← c50348] at e_817_1
  have hr := e_817_1
  linear_combination hr

theorem publicBatchWrapper86_f15985 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 817 11) = a (.wire 83 63) * a (.virt 16636) := by
  have c50349 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50350 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50351 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_817_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row817 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_817_2
  simp only [← c50349, ← c50350, ← c50351] at e_817_2
  have hr := e_817_2
  linear_combination hr

theorem publicBatchWrapper86_f15986 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 817 15) = a (.wire 83 63) * a (.virt 16637) := by
  have c50352 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50353 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50354 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_817_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row817 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_817_3
  simp only [← c50352, ← c50353, ← c50354] at e_817_3
  have hr := e_817_3
  linear_combination hr

theorem publicBatchWrapper86_f15987 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 817 19) = a (.wire 83 63) * a (.virt 16638) := by
  have c50355 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50356 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50357 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_817_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row817 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_817_4
  simp only [← c50355, ← c50356, ← c50357] at e_817_4
  have hr := e_817_4
  linear_combination hr

theorem publicBatchWrapper86_f15988 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 817 23) = a (.wire 83 63) * a (.virt 16639) := by
  have c50358 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50359 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50360 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_817_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row817 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_817_5
  simp only [← c50358, ← c50359, ← c50360] at e_817_5
  have hr := e_817_5
  linear_combination hr

theorem publicBatchWrapper86_f15989 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 817 27) = a (.wire 83 63) * a (.virt 16640) := by
  have c50361 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50362 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50363 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_817_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row817 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_817_6
  simp only [← c50361, ← c50362, ← c50363] at e_817_6
  have hr := e_817_6
  linear_combination hr

theorem publicBatchWrapper86_f15990 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 817 31) = a (.wire 83 63) * a (.virt 16641) := by
  have c50364 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50365 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50366 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_817_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row817 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_817_7
  simp only [← c50364, ← c50365, ← c50366] at e_817_7
  have hr := e_817_7
  linear_combination hr

theorem publicBatchWrapper86_f15991 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 817 35) = a (.wire 83 63) * a (.virt 16642) := by
  have c50367 := (publicBatchWrapper86_copies1573 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c50368 := (publicBatchWrapper86_copies1574 a h).1
  have c50369 := (publicBatchWrapper86_copies1574 a h).2.1
  have e_817_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row817 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_817_8
  simp only [← c50367, ← c50368, ← c50369] at e_817_8
  have hr := e_817_8
  linear_combination hr

theorem publicBatchWrapper86_f15992 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 817 39) = a (.wire 83 63) * a (.virt 16643) := by
  have c50370 := (publicBatchWrapper86_copies1574 a h).2.2.1
  have c50371 := (publicBatchWrapper86_copies1574 a h).2.2.2.1
  have c50372 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.1
  have e_817_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row817 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_817_9
  simp only [← c50370, ← c50371, ← c50372] at e_817_9
  have hr := e_817_9
  linear_combination hr

theorem publicBatchWrapper86_f15993 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 817 43) = a (.wire 83 63) * a (.virt 16644) := by
  have c50373 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.1
  have c50374 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.1
  have c50375 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.1
  have e_817_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row817 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_817_10
  simp only [← c50373, ← c50374, ← c50375] at e_817_10
  have hr := e_817_10
  linear_combination hr

theorem publicBatchWrapper86_f15994 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 817 47) = a (.wire 83 63) * a (.virt 16645) := by
  have c50376 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.1
  have c50377 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.2.1
  have c50378 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_817_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row817 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_817_11
  simp only [← c50376, ← c50377, ← c50378] at e_817_11
  have hr := e_817_11
  linear_combination hr

theorem publicBatchWrapper86_f15995 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 817 51) = a (.wire 83 63) * a (.virt 16646) := by
  have c50379 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c50380 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50381 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_817_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row817 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_817_12
  simp only [← c50379, ← c50380, ← c50381] at e_817_12
  have hr := e_817_12
  linear_combination hr

theorem publicBatchWrapper86_f15996 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 817 55) = a (.wire 83 63) * a (.virt 16647) := by
  have c50382 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50383 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50384 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_817_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row817 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_817_13
  simp only [← c50382, ← c50383, ← c50384] at e_817_13
  have hr := e_817_13
  linear_combination hr

theorem publicBatchWrapper86_f15997 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 817 59) = a (.wire 83 63) * a (.virt 16648) := by
  have c50385 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50386 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50387 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_817_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row817 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_817_14
  simp only [← c50385, ← c50386, ← c50387] at e_817_14
  have hr := e_817_14
  linear_combination hr

theorem publicBatchWrapper86_f15998 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 817 63) = a (.wire 83 63) * a (.virt 16649) := by
  have c50388 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50389 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50390 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_817_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row817 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_817_15
  simp only [← c50388, ← c50389, ← c50390] at e_817_15
  have hr := e_817_15
  linear_combination hr

theorem publicBatchWrapper86_f15999 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 817 67) = a (.wire 83 63) * a (.virt 16650) := by
  have c50391 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50392 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50393 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_817_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row817 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_817_16
  simp only [← c50391, ← c50392, ← c50393] at e_817_16
  have hr := e_817_16
  linear_combination hr

theorem publicBatchWrapper86_f16000 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 817 71) = a (.wire 83 63) * a (.virt 16651) := by
  have c50394 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50395 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50396 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_817_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row817 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_817_17
  simp only [← c50394, ← c50395, ← c50396] at e_817_17
  have hr := e_817_17
  linear_combination hr

theorem publicBatchWrapper86_f16001 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 817 75) = a (.wire 83 63) * a (.virt 16652) := by
  have c50397 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50398 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50399 := (publicBatchWrapper86_copies1574 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_817_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row817 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_817_18
  simp only [← c50397, ← c50398, ← c50399] at e_817_18
  have hr := e_817_18
  linear_combination hr

theorem publicBatchWrapper86_f16002 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 817 79) = a (.wire 83 63) * a (.virt 16653) := by
  have c50400 := (publicBatchWrapper86_copies1575 a h).1
  have c50401 := (publicBatchWrapper86_copies1575 a h).2.1
  have c50402 := (publicBatchWrapper86_copies1575 a h).2.2.1
  have e_817_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row817 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_817_19
  simp only [← c50400, ← c50401, ← c50402] at e_817_19
  have hr := e_817_19
  linear_combination hr

theorem publicBatchWrapper86_f16003 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 818 3) = a (.wire 83 63) * a (.virt 16654) := by
  have c50403 := (publicBatchWrapper86_copies1575 a h).2.2.2.1
  have c50404 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.1
  have c50405 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.1
  have e_818_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row818 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_818_0
  simp only [← c50403, ← c50404, ← c50405] at e_818_0
  have hr := e_818_0
  linear_combination hr

theorem publicBatchWrapper86_f16004 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 818 7) = a (.wire 83 63) * a (.virt 16655) := by
  have c50406 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.1
  have c50407 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.1
  have c50408 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.1
  have e_818_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row818 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_818_1
  simp only [← c50406, ← c50407, ← c50408] at e_818_1
  have hr := e_818_1
  linear_combination hr

theorem publicBatchWrapper86_f16005 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 818 11) = a (.wire 83 63) * a (.virt 16656) := by
  have c50409 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.2.1
  have c50410 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.2.2.1
  have c50411 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_818_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row818 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_818_2
  simp only [← c50409, ← c50410, ← c50411] at e_818_2
  have hr := e_818_2
  linear_combination hr

theorem publicBatchWrapper86_f16006 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 818 15) = a (.wire 83 63) * a (.virt 16657) := by
  have c50412 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50413 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50414 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_818_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row818 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_818_3
  simp only [← c50412, ← c50413, ← c50414] at e_818_3
  have hr := e_818_3
  linear_combination hr

theorem publicBatchWrapper86_f16007 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 818 19) = a (.wire 83 63) * a (.virt 16658) := by
  have c50415 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50416 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50417 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_818_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row818 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_818_4
  simp only [← c50415, ← c50416, ← c50417] at e_818_4
  have hr := e_818_4
  linear_combination hr

theorem publicBatchWrapper86_f16008 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 818 23) = a (.wire 83 63) * a (.virt 16659) := by
  have c50418 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50419 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50420 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_818_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row818 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_818_5
  simp only [← c50418, ← c50419, ← c50420] at e_818_5
  have hr := e_818_5
  linear_combination hr

theorem publicBatchWrapper86_f16009 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 818 27) = a (.wire 83 63) * a (.virt 16660) := by
  have c50421 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50422 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50423 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_818_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row818 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_818_6
  simp only [← c50421, ← c50422, ← c50423] at e_818_6
  have hr := e_818_6
  linear_combination hr

theorem publicBatchWrapper86_f16010 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 818 31) = a (.wire 83 63) * a (.virt 16661) := by
  have c50424 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50425 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50426 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_818_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row818 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_818_7
  simp only [← c50424, ← c50425, ← c50426] at e_818_7
  have hr := e_818_7
  linear_combination hr

theorem publicBatchWrapper86_f16011 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 818 35) = a (.wire 83 63) * a (.virt 16662) := by
  have c50427 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50428 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50429 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_818_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row818 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_818_8
  simp only [← c50427, ← c50428, ← c50429] at e_818_8
  have hr := e_818_8
  linear_combination hr

theorem publicBatchWrapper86_f16012 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 818 39) = a (.wire 83 63) * a (.virt 16663) := by
  have c50430 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50431 := (publicBatchWrapper86_copies1575 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c50432 := (publicBatchWrapper86_copies1576 a h).1
  have e_818_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row818 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_818_9
  simp only [← c50430, ← c50431, ← c50432] at e_818_9
  have hr := e_818_9
  linear_combination hr

theorem publicBatchWrapper86_f16013 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 818 43) = a (.wire 83 63) * a (.virt 16664) := by
  have c50433 := (publicBatchWrapper86_copies1576 a h).2.1
  have c50434 := (publicBatchWrapper86_copies1576 a h).2.2.1
  have c50435 := (publicBatchWrapper86_copies1576 a h).2.2.2.1
  have e_818_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row818 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_818_10
  simp only [← c50433, ← c50434, ← c50435] at e_818_10
  have hr := e_818_10
  linear_combination hr

theorem publicBatchWrapper86_f16014 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 818 47) = a (.wire 83 63) * a (.virt 16665) := by
  have c50436 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.1
  have c50437 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.1
  have c50438 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.1
  have e_818_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row818 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_818_11
  simp only [← c50436, ← c50437, ← c50438] at e_818_11
  have hr := e_818_11
  linear_combination hr

theorem publicBatchWrapper86_f16015 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 818 51) = a (.wire 83 63) * a (.virt 16666) := by
  have c50439 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.1
  have c50440 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.1
  have c50441 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.2.1
  have e_818_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row818 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_818_12
  simp only [← c50439, ← c50440, ← c50441] at e_818_12
  have hr := e_818_12
  linear_combination hr

theorem publicBatchWrapper86_f16016 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 818 55) = a (.wire 83 63) * a (.virt 16667) := by
  have c50442 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.2.2.1
  have c50443 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c50444 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_818_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row818 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_818_13
  simp only [← c50442, ← c50443, ← c50444] at e_818_13
  have hr := e_818_13
  linear_combination hr

theorem publicBatchWrapper86_f16017 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 818 59) = a (.wire 83 63) * a (.virt 16668) := by
  have c50445 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50446 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50447 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_818_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row818 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_818_14
  simp only [← c50445, ← c50446, ← c50447] at e_818_14
  have hr := e_818_14
  linear_combination hr

theorem publicBatchWrapper86_f16018 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 818 63) = a (.wire 83 63) * a (.virt 16669) := by
  have c50448 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50449 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50450 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_818_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row818 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_818_15
  simp only [← c50448, ← c50449, ← c50450] at e_818_15
  have hr := e_818_15
  linear_combination hr

theorem publicBatchWrapper86_f16019 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 818 67) = a (.wire 83 63) * a (.virt 16670) := by
  have c50451 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50452 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50453 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_818_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row818 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_818_16
  simp only [← c50451, ← c50452, ← c50453] at e_818_16
  have hr := e_818_16
  linear_combination hr

theorem publicBatchWrapper86_f16020 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 818 71) = a (.wire 83 63) * a (.virt 16671) := by
  have c50454 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50455 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50456 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_818_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row818 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_818_17
  simp only [← c50454, ← c50455, ← c50456] at e_818_17
  have hr := e_818_17
  linear_combination hr

theorem publicBatchWrapper86_f16021 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 818 75) = a (.wire 83 63) * a (.virt 16672) := by
  have c50457 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50458 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50459 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_818_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row818 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_818_18
  simp only [← c50457, ← c50458, ← c50459] at e_818_18
  have hr := e_818_18
  linear_combination hr

theorem publicBatchWrapper86_f16022 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 818 79) = a (.wire 83 63) * a (.virt 16673) := by
  have c50460 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50461 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50462 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_818_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row818 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_818_19
  simp only [← c50460, ← c50461, ← c50462] at e_818_19
  have hr := e_818_19
  linear_combination hr

theorem publicBatchWrapper86_f16023 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 819 3) = a (.wire 83 63) * a (.virt 16674) := by
  have c50463 := (publicBatchWrapper86_copies1576 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c50464 := (publicBatchWrapper86_copies1577 a h).1
  have c50465 := (publicBatchWrapper86_copies1577 a h).2.1
  have e_819_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row819 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_819_0
  simp only [← c50463, ← c50464, ← c50465] at e_819_0
  have hr := e_819_0
  linear_combination hr

theorem publicBatchWrapper86_f16024 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 819 7) = a (.wire 83 63) * a (.virt 16675) := by
  have c50466 := (publicBatchWrapper86_copies1577 a h).2.2.1
  have c50467 := (publicBatchWrapper86_copies1577 a h).2.2.2.1
  have c50468 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.1
  have e_819_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row819 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_819_1
  simp only [← c50466, ← c50467, ← c50468] at e_819_1
  have hr := e_819_1
  linear_combination hr

theorem publicBatchWrapper86_f16025 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 819 11) = a (.wire 83 63) * a (.virt 16676) := by
  have c50469 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.1
  have c50470 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.1
  have c50471 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.1
  have e_819_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row819 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_819_2
  simp only [← c50469, ← c50470, ← c50471] at e_819_2
  have hr := e_819_2
  linear_combination hr

theorem publicBatchWrapper86_f16026 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 819 15) = a (.wire 83 63) * a (.virt 16677) := by
  have c50472 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.1
  have c50473 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.2.1
  have c50474 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_819_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row819 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_819_3
  simp only [← c50472, ← c50473, ← c50474] at e_819_3
  have hr := e_819_3
  linear_combination hr

theorem publicBatchWrapper86_f16027 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 819 19) = a (.wire 83 63) * a (.virt 16678) := by
  have c50475 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c50476 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50477 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_819_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row819 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_819_4
  simp only [← c50475, ← c50476, ← c50477] at e_819_4
  have hr := e_819_4
  linear_combination hr

theorem publicBatchWrapper86_f16028 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 819 23) = a (.wire 83 63) * a (.virt 16679) := by
  have c50478 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50479 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50480 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_819_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row819 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_819_5
  simp only [← c50478, ← c50479, ← c50480] at e_819_5
  have hr := e_819_5
  linear_combination hr

theorem publicBatchWrapper86_f16029 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 819 27) = a (.wire 83 63) * a (.virt 16680) := by
  have c50481 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50482 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50483 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_819_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row819 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_819_6
  simp only [← c50481, ← c50482, ← c50483] at e_819_6
  have hr := e_819_6
  linear_combination hr

theorem publicBatchWrapper86_f16030 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 819 31) = a (.wire 83 63) * a (.virt 16681) := by
  have c50484 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50485 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50486 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_819_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row819 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_819_7
  simp only [← c50484, ← c50485, ← c50486] at e_819_7
  have hr := e_819_7
  linear_combination hr

theorem publicBatchWrapper86_f16031 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 819 35) = a (.wire 83 63) * a (.virt 16682) := by
  have c50487 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50488 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50489 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_819_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row819 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_819_8
  simp only [← c50487, ← c50488, ← c50489] at e_819_8
  have hr := e_819_8
  linear_combination hr

theorem publicBatchWrapper86_f16032 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 819 39) = a (.wire 83 63) * a (.virt 16683) := by
  have c50490 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50491 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50492 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_819_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row819 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_819_9
  simp only [← c50490, ← c50491, ← c50492] at e_819_9
  have hr := e_819_9
  linear_combination hr

theorem publicBatchWrapper86_f16033 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 819 43) = a (.wire 83 63) * a (.virt 16684) := by
  have c50493 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50494 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50495 := (publicBatchWrapper86_copies1577 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_819_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row819 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_819_10
  simp only [← c50493, ← c50494, ← c50495] at e_819_10
  have hr := e_819_10
  linear_combination hr

theorem publicBatchWrapper86_f16034 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 819 47) = a (.wire 83 63) * a (.virt 16685) := by
  have c50496 := (publicBatchWrapper86_copies1578 a h).1
  have c50497 := (publicBatchWrapper86_copies1578 a h).2.1
  have c50498 := (publicBatchWrapper86_copies1578 a h).2.2.1
  have e_819_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row819 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_819_11
  simp only [← c50496, ← c50497, ← c50498] at e_819_11
  have hr := e_819_11
  linear_combination hr

theorem publicBatchWrapper86_f16035 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 819 51) = a (.wire 83 63) * a (.virt 16686) := by
  have c50499 := (publicBatchWrapper86_copies1578 a h).2.2.2.1
  have c50500 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.1
  have c50501 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.1
  have e_819_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row819 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_819_12
  simp only [← c50499, ← c50500, ← c50501] at e_819_12
  have hr := e_819_12
  linear_combination hr

theorem publicBatchWrapper86_f16036 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 819 55) = a (.wire 83 63) * a (.virt 16687) := by
  have c50502 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.1
  have c50503 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.1
  have c50504 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.1
  have e_819_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row819 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_819_13
  simp only [← c50502, ← c50503, ← c50504] at e_819_13
  have hr := e_819_13
  linear_combination hr

theorem publicBatchWrapper86_f16037 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 819 59) = a (.wire 83 63) * a (.virt 16688) := by
  have c50505 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.2.1
  have c50506 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.2.2.1
  have c50507 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_819_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row819 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_819_14
  simp only [← c50505, ← c50506, ← c50507] at e_819_14
  have hr := e_819_14
  linear_combination hr

theorem publicBatchWrapper86_f16038 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 819 63) = a (.wire 83 63) * a (.virt 16689) := by
  have c50508 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50509 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50510 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_819_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row819 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_819_15
  simp only [← c50508, ← c50509, ← c50510] at e_819_15
  have hr := e_819_15
  linear_combination hr

theorem publicBatchWrapper86_f16039 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 819 67) = a (.wire 83 63) * a (.virt 16690) := by
  have c50511 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50512 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50513 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_819_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row819 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_819_16
  simp only [← c50511, ← c50512, ← c50513] at e_819_16
  have hr := e_819_16
  linear_combination hr

theorem publicBatchWrapper86_f16040 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 819 71) = a (.wire 83 63) * a (.virt 16691) := by
  have c50514 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50515 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50516 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_819_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row819 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_819_17
  simp only [← c50514, ← c50515, ← c50516] at e_819_17
  have hr := e_819_17
  linear_combination hr

theorem publicBatchWrapper86_f16041 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 819 75) = a (.wire 83 63) * a (.virt 16692) := by
  have c50517 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50518 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50519 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_819_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row819 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_819_18
  simp only [← c50517, ← c50518, ← c50519] at e_819_18
  have hr := e_819_18
  linear_combination hr

theorem publicBatchWrapper86_f16042 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 819 79) = a (.wire 83 63) * a (.virt 16693) := by
  have c50520 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50521 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50522 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_819_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row819 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_819_19
  simp only [← c50520, ← c50521, ← c50522] at e_819_19
  have hr := e_819_19
  linear_combination hr

theorem publicBatchWrapper86_f16043 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 820 3) = a (.wire 83 63) * a (.virt 16694) := by
  have c50523 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50524 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50525 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_820_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row820 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_820_0
  simp only [← c50523, ← c50524, ← c50525] at e_820_0
  have hr := e_820_0
  linear_combination hr

theorem publicBatchWrapper86_f16044 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 820 7) = a (.wire 83 63) * a (.virt 16695) := by
  have c50526 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50527 := (publicBatchWrapper86_copies1578 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c50528 := (publicBatchWrapper86_copies1579 a h).1
  have e_820_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row820 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_820_1
  simp only [← c50526, ← c50527, ← c50528] at e_820_1
  have hr := e_820_1
  linear_combination hr

theorem publicBatchWrapper86_f16045 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 820 11) = a (.wire 83 63) * a (.virt 16696) := by
  have c50529 := (publicBatchWrapper86_copies1579 a h).2.1
  have c50530 := (publicBatchWrapper86_copies1579 a h).2.2.1
  have c50531 := (publicBatchWrapper86_copies1579 a h).2.2.2.1
  have e_820_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row820 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_820_2
  simp only [← c50529, ← c50530, ← c50531] at e_820_2
  have hr := e_820_2
  linear_combination hr

theorem publicBatchWrapper86_f16046 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 820 15) = a (.wire 83 63) * a (.virt 16697) := by
  have c50532 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.1
  have c50533 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.1
  have c50534 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.1
  have e_820_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row820 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_820_3
  simp only [← c50532, ← c50533, ← c50534] at e_820_3
  have hr := e_820_3
  linear_combination hr

theorem publicBatchWrapper86_f16047 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 820 19) = a (.wire 83 63) * a (.virt 16698) := by
  have c50535 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.1
  have c50536 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.1
  have c50537 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.2.1
  have e_820_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row820 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_820_4
  simp only [← c50535, ← c50536, ← c50537] at e_820_4
  have hr := e_820_4
  linear_combination hr

theorem publicBatchWrapper86_f16048 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 820 23) = a (.wire 83 63) * a (.virt 16699) := by
  have c50538 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.2.2.1
  have c50539 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c50540 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_820_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row820 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_820_5
  simp only [← c50538, ← c50539, ← c50540] at e_820_5
  have hr := e_820_5
  linear_combination hr

theorem publicBatchWrapper86_f16049 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 820 27) = a (.wire 83 63) * a (.virt 16700) := by
  have c50541 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50542 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50543 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_820_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row820 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_820_6
  simp only [← c50541, ← c50542, ← c50543] at e_820_6
  have hr := e_820_6
  linear_combination hr

theorem publicBatchWrapper86_f16050 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 820 31) = a (.wire 83 63) * a (.virt 16701) := by
  have c50544 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50545 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50546 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_820_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row820 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_820_7
  simp only [← c50544, ← c50545, ← c50546] at e_820_7
  have hr := e_820_7
  linear_combination hr

theorem publicBatchWrapper86_f16051 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 820 35) = a (.wire 83 63) * a (.virt 16702) := by
  have c50547 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50548 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50549 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_820_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row820 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_820_8
  simp only [← c50547, ← c50548, ← c50549] at e_820_8
  have hr := e_820_8
  linear_combination hr

theorem publicBatchWrapper86_f16052 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 820 39) = a (.wire 83 63) * a (.virt 16703) := by
  have c50550 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50551 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50552 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_820_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row820 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_820_9
  simp only [← c50550, ← c50551, ← c50552] at e_820_9
  have hr := e_820_9
  linear_combination hr

theorem publicBatchWrapper86_f16053 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 820 43) = a (.wire 83 63) * a (.virt 16704) := by
  have c50553 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50554 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50555 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_820_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row820 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_820_10
  simp only [← c50553, ← c50554, ← c50555] at e_820_10
  have hr := e_820_10
  linear_combination hr

theorem publicBatchWrapper86_f16054 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 820 47) = a (.wire 83 63) * a (.virt 16705) := by
  have c50556 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50557 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50558 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_820_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row820 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_820_11
  simp only [← c50556, ← c50557, ← c50558] at e_820_11
  have hr := e_820_11
  linear_combination hr

theorem publicBatchWrapper86_f16055 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 820 51) = a (.wire 83 63) * a (.virt 16706) := by
  have c50559 := (publicBatchWrapper86_copies1579 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c50560 := (publicBatchWrapper86_copies1580 a h).1
  have c50561 := (publicBatchWrapper86_copies1580 a h).2.1
  have e_820_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row820 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_820_12
  simp only [← c50559, ← c50560, ← c50561] at e_820_12
  have hr := e_820_12
  linear_combination hr

theorem publicBatchWrapper86_f16056 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 820 55) = a (.wire 83 63) * a (.virt 16707) := by
  have c50562 := (publicBatchWrapper86_copies1580 a h).2.2.1
  have c50563 := (publicBatchWrapper86_copies1580 a h).2.2.2.1
  have c50564 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.1
  have e_820_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row820 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_820_13
  simp only [← c50562, ← c50563, ← c50564] at e_820_13
  have hr := e_820_13
  linear_combination hr

theorem publicBatchWrapper86_f16057 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 820 59) = a (.wire 83 63) * a (.virt 16708) := by
  have c50565 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.1
  have c50566 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.1
  have c50567 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.1
  have e_820_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row820 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_820_14
  simp only [← c50565, ← c50566, ← c50567] at e_820_14
  have hr := e_820_14
  linear_combination hr

theorem publicBatchWrapper86_f16058 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 820 63) = a (.wire 83 63) * a (.virt 16709) := by
  have c50568 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.1
  have c50569 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.2.1
  have c50570 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_820_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row820 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_820_15
  simp only [← c50568, ← c50569, ← c50570] at e_820_15
  have hr := e_820_15
  linear_combination hr

theorem publicBatchWrapper86_f16059 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 820 67) = a (.wire 83 63) * a (.virt 16710) := by
  have c50571 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c50572 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50573 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_820_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row820 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_820_16
  simp only [← c50571, ← c50572, ← c50573] at e_820_16
  have hr := e_820_16
  linear_combination hr

theorem publicBatchWrapper86_f16060 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 820 71) = a (.wire 83 63) * a (.virt 16711) := by
  have c50574 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50575 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50576 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_820_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row820 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_820_17
  simp only [← c50574, ← c50575, ← c50576] at e_820_17
  have hr := e_820_17
  linear_combination hr

theorem publicBatchWrapper86_f16061 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 820 75) = a (.wire 83 63) * a (.virt 16712) := by
  have c50577 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50578 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50579 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_820_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row820 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_820_18
  simp only [← c50577, ← c50578, ← c50579] at e_820_18
  have hr := e_820_18
  linear_combination hr

theorem publicBatchWrapper86_f16062 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 820 79) = a (.wire 83 63) * a (.virt 16713) := by
  have c50580 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50581 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50582 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_820_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row820 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_820_19
  simp only [← c50580, ← c50581, ← c50582] at e_820_19
  have hr := e_820_19
  linear_combination hr

theorem publicBatchWrapper86_f16063 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 821 3) = a (.wire 83 63) * a (.virt 16714) := by
  have c50583 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50584 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50585 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_821_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row821 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_821_0
  simp only [← c50583, ← c50584, ← c50585] at e_821_0
  have hr := e_821_0
  linear_combination hr

theorem publicBatchWrapper86_f16064 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 821 7) = a (.wire 83 63) * a (.virt 16715) := by
  have c50586 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50587 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50588 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_821_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row821 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_821_1
  simp only [← c50586, ← c50587, ← c50588] at e_821_1
  have hr := e_821_1
  linear_combination hr

theorem publicBatchWrapper86_f16065 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 821 11) = a (.wire 83 63) * a (.virt 16716) := by
  have c50589 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50590 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50591 := (publicBatchWrapper86_copies1580 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_821_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row821 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_821_2
  simp only [← c50589, ← c50590, ← c50591] at e_821_2
  have hr := e_821_2
  linear_combination hr

theorem publicBatchWrapper86_f16066 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 821 15) = a (.wire 83 63) * a (.virt 16717) := by
  have c50592 := (publicBatchWrapper86_copies1581 a h).1
  have c50593 := (publicBatchWrapper86_copies1581 a h).2.1
  have c50594 := (publicBatchWrapper86_copies1581 a h).2.2.1
  have e_821_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row821 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_821_3
  simp only [← c50592, ← c50593, ← c50594] at e_821_3
  have hr := e_821_3
  linear_combination hr

theorem publicBatchWrapper86_f16067 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 821 19) = a (.wire 83 63) * a (.virt 16718) := by
  have c50595 := (publicBatchWrapper86_copies1581 a h).2.2.2.1
  have c50596 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.1
  have c50597 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.1
  have e_821_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row821 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_821_4
  simp only [← c50595, ← c50596, ← c50597] at e_821_4
  have hr := e_821_4
  linear_combination hr

theorem publicBatchWrapper86_f16068 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 821 23) = a (.wire 83 63) * a (.virt 16719) := by
  have c50598 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.1
  have c50599 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.1
  have c50600 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.1
  have e_821_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row821 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_821_5
  simp only [← c50598, ← c50599, ← c50600] at e_821_5
  have hr := e_821_5
  linear_combination hr

theorem publicBatchWrapper86_f16069 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 821 27) = a (.wire 83 63) * a (.virt 16720) := by
  have c50601 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.2.1
  have c50602 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.2.2.1
  have c50603 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_821_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row821 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_821_6
  simp only [← c50601, ← c50602, ← c50603] at e_821_6
  have hr := e_821_6
  linear_combination hr

theorem publicBatchWrapper86_f16070 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 821 31) = a (.wire 83 63) * a (.virt 16721) := by
  have c50604 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50605 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50606 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_821_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row821 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_821_7
  simp only [← c50604, ← c50605, ← c50606] at e_821_7
  have hr := e_821_7
  linear_combination hr

theorem publicBatchWrapper86_f16071 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 821 35) = a (.wire 83 63) * a (.virt 16722) := by
  have c50607 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50608 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50609 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_821_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row821 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_821_8
  simp only [← c50607, ← c50608, ← c50609] at e_821_8
  have hr := e_821_8
  linear_combination hr

theorem publicBatchWrapper86_f16072 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 821 39) = a (.wire 83 63) * a (.virt 16723) := by
  have c50610 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50611 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50612 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_821_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row821 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_821_9
  simp only [← c50610, ← c50611, ← c50612] at e_821_9
  have hr := e_821_9
  linear_combination hr

theorem publicBatchWrapper86_f16073 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 821 43) = a (.wire 83 63) * a (.virt 16724) := by
  have c50613 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50614 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50615 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_821_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row821 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_821_10
  simp only [← c50613, ← c50614, ← c50615] at e_821_10
  have hr := e_821_10
  linear_combination hr

theorem publicBatchWrapper86_f16074 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 821 47) = a (.wire 83 63) * a (.virt 16725) := by
  have c50616 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50617 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50618 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_821_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row821 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_821_11
  simp only [← c50616, ← c50617, ← c50618] at e_821_11
  have hr := e_821_11
  linear_combination hr

theorem publicBatchWrapper86_f16075 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 821 51) = a (.wire 83 63) * a (.virt 16726) := by
  have c50619 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50620 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50621 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_821_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row821 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_821_12
  simp only [← c50619, ← c50620, ← c50621] at e_821_12
  have hr := e_821_12
  linear_combination hr

theorem publicBatchWrapper86_f16076 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 821 55) = a (.wire 83 63) * a (.virt 16727) := by
  have c50622 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50623 := (publicBatchWrapper86_copies1581 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c50624 := (publicBatchWrapper86_copies1582 a h).1
  have e_821_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row821 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_821_13
  simp only [← c50622, ← c50623, ← c50624] at e_821_13
  have hr := e_821_13
  linear_combination hr

theorem publicBatchWrapper86_f16077 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 821 59) = a (.wire 83 63) * a (.virt 16728) := by
  have c50625 := (publicBatchWrapper86_copies1582 a h).2.1
  have c50626 := (publicBatchWrapper86_copies1582 a h).2.2.1
  have c50627 := (publicBatchWrapper86_copies1582 a h).2.2.2.1
  have e_821_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row821 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_821_14
  simp only [← c50625, ← c50626, ← c50627] at e_821_14
  have hr := e_821_14
  linear_combination hr

theorem publicBatchWrapper86_f16078 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 821 63) = a (.wire 83 63) * a (.virt 16729) := by
  have c50628 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.1
  have c50629 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.1
  have c50630 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.1
  have e_821_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row821 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_821_15
  simp only [← c50628, ← c50629, ← c50630] at e_821_15
  have hr := e_821_15
  linear_combination hr

theorem publicBatchWrapper86_f16079 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 821 67) = a (.wire 83 63) * a (.virt 16730) := by
  have c50631 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.1
  have c50632 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.1
  have c50633 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.2.1
  have e_821_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row821 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_821_16
  simp only [← c50631, ← c50632, ← c50633] at e_821_16
  have hr := e_821_16
  linear_combination hr

theorem publicBatchWrapper86_f16080 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 821 71) = a (.wire 83 63) * a (.virt 16731) := by
  have c50634 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.2.2.1
  have c50635 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c50636 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_821_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row821 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_821_17
  simp only [← c50634, ← c50635, ← c50636] at e_821_17
  have hr := e_821_17
  linear_combination hr

theorem publicBatchWrapper86_f16081 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 821 75) = a (.wire 83 63) * a (.virt 16732) := by
  have c50637 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50638 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50639 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_821_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row821 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_821_18
  simp only [← c50637, ← c50638, ← c50639] at e_821_18
  have hr := e_821_18
  linear_combination hr

theorem publicBatchWrapper86_f16082 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 821 79) = a (.wire 83 63) * a (.virt 16733) := by
  have c50640 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50641 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50642 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_821_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row821 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_821_19
  simp only [← c50640, ← c50641, ← c50642] at e_821_19
  have hr := e_821_19
  linear_combination hr

theorem publicBatchWrapper86_f16083 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 822 3) = a (.wire 83 63) * a (.virt 16734) := by
  have c50643 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50644 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50645 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_822_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row822 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_822_0
  simp only [← c50643, ← c50644, ← c50645] at e_822_0
  have hr := e_822_0
  linear_combination hr

theorem publicBatchWrapper86_f16084 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 822 7) = a (.wire 83 63) * a (.virt 16735) := by
  have c50646 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50647 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50648 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_822_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row822 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_822_1
  simp only [← c50646, ← c50647, ← c50648] at e_822_1
  have hr := e_822_1
  linear_combination hr

theorem publicBatchWrapper86_f16085 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 822 11) = a (.wire 83 63) * a (.virt 16736) := by
  have c50649 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50650 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50651 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_822_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row822 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_822_2
  simp only [← c50649, ← c50650, ← c50651] at e_822_2
  have hr := e_822_2
  linear_combination hr

theorem publicBatchWrapper86_f16086 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 822 15) = a (.wire 83 63) * a (.virt 16737) := by
  have c50652 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50653 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50654 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_822_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row822 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_822_3
  simp only [← c50652, ← c50653, ← c50654] at e_822_3
  have hr := e_822_3
  linear_combination hr

theorem publicBatchWrapper86_f16087 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 822 19) = a (.wire 83 63) * a (.virt 16738) := by
  have c50655 := (publicBatchWrapper86_copies1582 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c50656 := (publicBatchWrapper86_copies1583 a h).1
  have c50657 := (publicBatchWrapper86_copies1583 a h).2.1
  have e_822_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row822 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_822_4
  simp only [← c50655, ← c50656, ← c50657] at e_822_4
  have hr := e_822_4
  linear_combination hr

theorem publicBatchWrapper86_f16088 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 822 23) = a (.wire 83 63) * a (.virt 16739) := by
  have c50658 := (publicBatchWrapper86_copies1583 a h).2.2.1
  have c50659 := (publicBatchWrapper86_copies1583 a h).2.2.2.1
  have c50660 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.1
  have e_822_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row822 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_822_5
  simp only [← c50658, ← c50659, ← c50660] at e_822_5
  have hr := e_822_5
  linear_combination hr

theorem publicBatchWrapper86_f16089 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 822 27) = a (.wire 83 63) * a (.virt 16740) := by
  have c50661 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.1
  have c50662 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.1
  have c50663 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.1
  have e_822_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row822 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_822_6
  simp only [← c50661, ← c50662, ← c50663] at e_822_6
  have hr := e_822_6
  linear_combination hr

theorem publicBatchWrapper86_f16090 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 822 31) = a (.wire 83 63) * a (.virt 16741) := by
  have c50664 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.1
  have c50665 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.2.1
  have c50666 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_822_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row822 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_822_7
  simp only [← c50664, ← c50665, ← c50666] at e_822_7
  have hr := e_822_7
  linear_combination hr

theorem publicBatchWrapper86_f16091 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 822 35) = a (.wire 83 63) * a (.virt 16742) := by
  have c50667 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c50668 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50669 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_822_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row822 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_822_8
  simp only [← c50667, ← c50668, ← c50669] at e_822_8
  have hr := e_822_8
  linear_combination hr

theorem publicBatchWrapper86_f16092 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 822 39) = a (.wire 83 63) * a (.virt 16743) := by
  have c50670 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50671 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50672 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_822_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row822 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_822_9
  simp only [← c50670, ← c50671, ← c50672] at e_822_9
  have hr := e_822_9
  linear_combination hr

theorem publicBatchWrapper86_f16093 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 822 43) = a (.wire 83 63) * a (.virt 16744) := by
  have c50673 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50674 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50675 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_822_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row822 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_822_10
  simp only [← c50673, ← c50674, ← c50675] at e_822_10
  have hr := e_822_10
  linear_combination hr

theorem publicBatchWrapper86_f16094 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 822 47) = a (.wire 83 63) * a (.virt 16745) := by
  have c50676 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50677 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50678 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_822_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row822 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_822_11
  simp only [← c50676, ← c50677, ← c50678] at e_822_11
  have hr := e_822_11
  linear_combination hr

theorem publicBatchWrapper86_f16095 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 822 51) = a (.wire 83 63) * a (.virt 16746) := by
  have c50679 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50680 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50681 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_822_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row822 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_822_12
  simp only [← c50679, ← c50680, ← c50681] at e_822_12
  have hr := e_822_12
  linear_combination hr

theorem publicBatchWrapper86_f16096 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 822 55) = a (.wire 83 63) * a (.virt 16747) := by
  have c50682 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50683 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50684 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_822_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row822 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_822_13
  simp only [← c50682, ← c50683, ← c50684] at e_822_13
  have hr := e_822_13
  linear_combination hr

theorem publicBatchWrapper86_f16097 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 822 59) = a (.wire 83 63) * a (.virt 16748) := by
  have c50685 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50686 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50687 := (publicBatchWrapper86_copies1583 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_822_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row822 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_822_14
  simp only [← c50685, ← c50686, ← c50687] at e_822_14
  have hr := e_822_14
  linear_combination hr

theorem publicBatchWrapper86_f16098 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 822 63) = a (.wire 83 63) * a (.virt 16749) := by
  have c50688 := (publicBatchWrapper86_copies1584 a h).1
  have c50689 := (publicBatchWrapper86_copies1584 a h).2.1
  have c50690 := (publicBatchWrapper86_copies1584 a h).2.2.1
  have e_822_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row822 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_822_15
  simp only [← c50688, ← c50689, ← c50690] at e_822_15
  have hr := e_822_15
  linear_combination hr

theorem publicBatchWrapper86_f16099 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 822 67) = a (.wire 83 63) * a (.virt 16750) := by
  have c50691 := (publicBatchWrapper86_copies1584 a h).2.2.2.1
  have c50692 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.1
  have c50693 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.1
  have e_822_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row822 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_822_16
  simp only [← c50691, ← c50692, ← c50693] at e_822_16
  have hr := e_822_16
  linear_combination hr

theorem publicBatchWrapper86_f16100 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 822 71) = a (.wire 83 63) * a (.virt 16751) := by
  have c50694 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.1
  have c50695 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.1
  have c50696 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.1
  have e_822_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row822 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_822_17
  simp only [← c50694, ← c50695, ← c50696] at e_822_17
  have hr := e_822_17
  linear_combination hr

theorem publicBatchWrapper86_f16101 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 822 75) = a (.wire 83 63) * a (.virt 16752) := by
  have c50697 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.2.1
  have c50698 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.2.2.1
  have c50699 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_822_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row822 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_822_18
  simp only [← c50697, ← c50698, ← c50699] at e_822_18
  have hr := e_822_18
  linear_combination hr

theorem publicBatchWrapper86_f16102 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 822 79) = a (.wire 83 63) * a (.virt 16753) := by
  have c50700 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50701 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50702 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_822_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row822 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_822_19
  simp only [← c50700, ← c50701, ← c50702] at e_822_19
  have hr := e_822_19
  linear_combination hr

theorem publicBatchWrapper86_f16103 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 823 3) = a (.wire 83 63) * a (.virt 16754) := by
  have c50703 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50704 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50705 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_823_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row823 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_823_0
  simp only [← c50703, ← c50704, ← c50705] at e_823_0
  have hr := e_823_0
  linear_combination hr

theorem publicBatchWrapper86_f16104 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 823 7) = a (.wire 83 63) * a (.virt 16755) := by
  have c50706 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50707 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50708 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_823_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row823 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_823_1
  simp only [← c50706, ← c50707, ← c50708] at e_823_1
  have hr := e_823_1
  linear_combination hr

theorem publicBatchWrapper86_f16105 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 823 11) = a (.wire 83 63) * a (.virt 16756) := by
  have c50709 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50710 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50711 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_823_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row823 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_823_2
  simp only [← c50709, ← c50710, ← c50711] at e_823_2
  have hr := e_823_2
  linear_combination hr

theorem publicBatchWrapper86_f16106 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 823 15) = a (.wire 83 63) * a (.virt 16757) := by
  have c50712 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50713 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50714 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_823_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row823 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_823_3
  simp only [← c50712, ← c50713, ← c50714] at e_823_3
  have hr := e_823_3
  linear_combination hr

theorem publicBatchWrapper86_f16107 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 823 19) = a (.wire 83 63) * a (.virt 16758) := by
  have c50715 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50716 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50717 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_823_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row823 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_823_4
  simp only [← c50715, ← c50716, ← c50717] at e_823_4
  have hr := e_823_4
  linear_combination hr

theorem publicBatchWrapper86_f16108 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 823 23) = a (.wire 83 63) * a (.virt 16759) := by
  have c50718 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50719 := (publicBatchWrapper86_copies1584 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c50720 := (publicBatchWrapper86_copies1585 a h).1
  have e_823_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row823 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_823_5
  simp only [← c50718, ← c50719, ← c50720] at e_823_5
  have hr := e_823_5
  linear_combination hr

theorem publicBatchWrapper86_f16109 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 823 27) = a (.wire 83 63) * a (.virt 16760) := by
  have c50721 := (publicBatchWrapper86_copies1585 a h).2.1
  have c50722 := (publicBatchWrapper86_copies1585 a h).2.2.1
  have c50723 := (publicBatchWrapper86_copies1585 a h).2.2.2.1
  have e_823_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row823 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_823_6
  simp only [← c50721, ← c50722, ← c50723] at e_823_6
  have hr := e_823_6
  linear_combination hr

theorem publicBatchWrapper86_f16110 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 823 31) = a (.wire 83 63) * a (.virt 16761) := by
  have c50724 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.1
  have c50725 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.1
  have c50726 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.1
  have e_823_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row823 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_823_7
  simp only [← c50724, ← c50725, ← c50726] at e_823_7
  have hr := e_823_7
  linear_combination hr

theorem publicBatchWrapper86_f16111 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 823 35) = a (.wire 83 63) * a (.virt 16762) := by
  have c50727 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.1
  have c50728 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.1
  have c50729 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.2.1
  have e_823_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row823 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_823_8
  simp only [← c50727, ← c50728, ← c50729] at e_823_8
  have hr := e_823_8
  linear_combination hr

theorem publicBatchWrapper86_f16112 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 823 39) = a (.wire 83 63) * a (.virt 16763) := by
  have c50730 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.2.2.1
  have c50731 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c50732 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_823_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row823 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_823_9
  simp only [← c50730, ← c50731, ← c50732] at e_823_9
  have hr := e_823_9
  linear_combination hr

theorem publicBatchWrapper86_f16113 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 823 43) = a (.wire 83 63) * a (.virt 16764) := by
  have c50733 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50734 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50735 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_823_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row823 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_823_10
  simp only [← c50733, ← c50734, ← c50735] at e_823_10
  have hr := e_823_10
  linear_combination hr

theorem publicBatchWrapper86_f16114 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 823 47) = a (.wire 83 63) * a (.virt 16765) := by
  have c50736 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50737 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50738 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_823_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row823 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_823_11
  simp only [← c50736, ← c50737, ← c50738] at e_823_11
  have hr := e_823_11
  linear_combination hr

theorem publicBatchWrapper86_f16115 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 823 51) = a (.wire 83 63) * a (.virt 16766) := by
  have c50739 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50740 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50741 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_823_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row823 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_823_12
  simp only [← c50739, ← c50740, ← c50741] at e_823_12
  have hr := e_823_12
  linear_combination hr

theorem publicBatchWrapper86_f16116 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 823 55) = a (.wire 83 63) * a (.virt 16767) := by
  have c50742 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50743 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50744 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_823_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row823 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_823_13
  simp only [← c50742, ← c50743, ← c50744] at e_823_13
  have hr := e_823_13
  linear_combination hr

theorem publicBatchWrapper86_f16117 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 823 59) = a (.wire 83 63) * a (.virt 16768) := by
  have c50745 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50746 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50747 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_823_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row823 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_823_14
  simp only [← c50745, ← c50746, ← c50747] at e_823_14
  have hr := e_823_14
  linear_combination hr

theorem publicBatchWrapper86_f16118 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 823 63) = a (.wire 83 63) * a (.virt 16769) := by
  have c50748 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50749 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50750 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_823_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row823 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_823_15
  simp only [← c50748, ← c50749, ← c50750] at e_823_15
  have hr := e_823_15
  linear_combination hr

theorem publicBatchWrapper86_f16119 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 823 67) = a (.wire 86 19) * a (.virt 16810) := by
  have c50751 := (publicBatchWrapper86_copies1585 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c50752 := (publicBatchWrapper86_copies1586 a h).1
  have c50753 := (publicBatchWrapper86_copies1586 a h).2.1
  have e_823_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row823 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_823_16
  simp only [← c50751, ← c50752, ← c50753] at e_823_16
  have hr := e_823_16
  linear_combination hr

theorem publicBatchWrapper86_f16120 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 823 71) = a (.wire 86 19) * a (.virt 16811) := by
  have c50754 := (publicBatchWrapper86_copies1586 a h).2.2.1
  have c50755 := (publicBatchWrapper86_copies1586 a h).2.2.2.1
  have c50756 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.1
  have e_823_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row823 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_823_17
  simp only [← c50754, ← c50755, ← c50756] at e_823_17
  have hr := e_823_17
  linear_combination hr

theorem publicBatchWrapper86_f16121 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 823 75) = a (.wire 86 19) * a (.virt 16812) := by
  have c50757 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.1
  have c50758 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.1
  have c50759 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.1
  have e_823_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row823 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_823_18
  simp only [← c50757, ← c50758, ← c50759] at e_823_18
  have hr := e_823_18
  linear_combination hr

theorem publicBatchWrapper86_f16122 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 823 79) = a (.wire 86 19) * a (.virt 16813) := by
  have c50760 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.1
  have c50761 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.2.1
  have c50762 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_823_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row823 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_823_19
  simp only [← c50760, ← c50761, ← c50762] at e_823_19
  have hr := e_823_19
  linear_combination hr

theorem publicBatchWrapper86_f16123 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 824 3) = a (.wire 86 19) * a (.virt 16814) := by
  have c50763 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c50764 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50765 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_824_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row824 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_824_0
  simp only [← c50763, ← c50764, ← c50765] at e_824_0
  have hr := e_824_0
  linear_combination hr

theorem publicBatchWrapper86_f16124 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 824 7) = a (.wire 86 19) * a (.virt 16815) := by
  have c50766 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50767 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50768 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_824_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row824 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_824_1
  simp only [← c50766, ← c50767, ← c50768] at e_824_1
  have hr := e_824_1
  linear_combination hr

theorem publicBatchWrapper86_f16125 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 824 11) = a (.wire 86 19) * a (.virt 16816) := by
  have c50769 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50770 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50771 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_824_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row824 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_824_2
  simp only [← c50769, ← c50770, ← c50771] at e_824_2
  have hr := e_824_2
  linear_combination hr

theorem publicBatchWrapper86_f16126 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 824 15) = a (.wire 86 19) * a (.virt 16817) := by
  have c50772 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50773 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50774 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_824_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row824 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_824_3
  simp only [← c50772, ← c50773, ← c50774] at e_824_3
  have hr := e_824_3
  linear_combination hr

theorem publicBatchWrapper86_f16127 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 824 19) = a (.wire 86 19) * a (.virt 16818) := by
  have c50775 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50776 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50777 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_824_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row824 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_824_4
  simp only [← c50775, ← c50776, ← c50777] at e_824_4
  have hr := e_824_4
  linear_combination hr

theorem publicBatchWrapper86_f16128 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 824 23) = a (.wire 86 19) * a (.virt 16819) := by
  have c50778 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50779 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50780 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_824_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row824 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_824_5
  simp only [← c50778, ← c50779, ← c50780] at e_824_5
  have hr := e_824_5
  linear_combination hr

theorem publicBatchWrapper86_f16129 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 824 27) = a (.wire 86 19) * a (.virt 16820) := by
  have c50781 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50782 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50783 := (publicBatchWrapper86_copies1586 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_824_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row824 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_824_6
  simp only [← c50781, ← c50782, ← c50783] at e_824_6
  have hr := e_824_6
  linear_combination hr

theorem publicBatchWrapper86_f16130 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 824 31) = a (.wire 86 19) * a (.virt 16821) := by
  have c50784 := (publicBatchWrapper86_copies1587 a h).1
  have c50785 := (publicBatchWrapper86_copies1587 a h).2.1
  have c50786 := (publicBatchWrapper86_copies1587 a h).2.2.1
  have e_824_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row824 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_824_7
  simp only [← c50784, ← c50785, ← c50786] at e_824_7
  have hr := e_824_7
  linear_combination hr

theorem publicBatchWrapper86_f16131 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 824 35) = a (.wire 86 19) * a (.virt 16822) := by
  have c50787 := (publicBatchWrapper86_copies1587 a h).2.2.2.1
  have c50788 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.1
  have c50789 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.1
  have e_824_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row824 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_824_8
  simp only [← c50787, ← c50788, ← c50789] at e_824_8
  have hr := e_824_8
  linear_combination hr

theorem publicBatchWrapper86_f16132 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 824 39) = a (.wire 86 19) * a (.virt 16823) := by
  have c50790 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.1
  have c50791 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.1
  have c50792 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.1
  have e_824_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row824 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_824_9
  simp only [← c50790, ← c50791, ← c50792] at e_824_9
  have hr := e_824_9
  linear_combination hr

theorem publicBatchWrapper86_f16133 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 824 43) = a (.wire 86 19) * a (.virt 16824) := by
  have c50793 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.2.1
  have c50794 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.2.2.1
  have c50795 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_824_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row824 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_824_10
  simp only [← c50793, ← c50794, ← c50795] at e_824_10
  have hr := e_824_10
  linear_combination hr

theorem publicBatchWrapper86_f16134 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 824 47) = a (.wire 86 19) * a (.virt 16825) := by
  have c50796 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50797 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50798 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_824_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row824 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_824_11
  simp only [← c50796, ← c50797, ← c50798] at e_824_11
  have hr := e_824_11
  linear_combination hr

theorem publicBatchWrapper86_f16135 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 824 51) = a (.wire 86 19) * a (.virt 16826) := by
  have c50799 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50800 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50801 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_824_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row824 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_824_12
  simp only [← c50799, ← c50800, ← c50801] at e_824_12
  have hr := e_824_12
  linear_combination hr

theorem publicBatchWrapper86_f16136 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 824 55) = a (.wire 86 19) * a (.virt 16827) := by
  have c50802 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50803 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50804 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_824_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row824 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_824_13
  simp only [← c50802, ← c50803, ← c50804] at e_824_13
  have hr := e_824_13
  linear_combination hr

theorem publicBatchWrapper86_f16137 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 824 59) = a (.wire 86 19) * a (.virt 16828) := by
  have c50805 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50806 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50807 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_824_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row824 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_824_14
  simp only [← c50805, ← c50806, ← c50807] at e_824_14
  have hr := e_824_14
  linear_combination hr

theorem publicBatchWrapper86_f16138 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 824 63) = a (.wire 86 19) * a (.virt 16829) := by
  have c50808 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50809 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50810 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_824_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row824 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_824_15
  simp only [← c50808, ← c50809, ← c50810] at e_824_15
  have hr := e_824_15
  linear_combination hr

theorem publicBatchWrapper86_f16139 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 824 67) = a (.wire 86 19) * a (.virt 16830) := by
  have c50811 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50812 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50813 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_824_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row824 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_824_16
  simp only [← c50811, ← c50812, ← c50813] at e_824_16
  have hr := e_824_16
  linear_combination hr

theorem publicBatchWrapper86_f16140 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 824 71) = a (.wire 86 19) * a (.virt 16831) := by
  have c50814 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50815 := (publicBatchWrapper86_copies1587 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c50816 := (publicBatchWrapper86_copies1588 a h).1
  have e_824_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row824 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_824_17
  simp only [← c50814, ← c50815, ← c50816] at e_824_17
  have hr := e_824_17
  linear_combination hr

theorem publicBatchWrapper86_f16141 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 824 75) = a (.wire 86 19) * a (.virt 16832) := by
  have c50817 := (publicBatchWrapper86_copies1588 a h).2.1
  have c50818 := (publicBatchWrapper86_copies1588 a h).2.2.1
  have c50819 := (publicBatchWrapper86_copies1588 a h).2.2.2.1
  have e_824_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row824 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_824_18
  simp only [← c50817, ← c50818, ← c50819] at e_824_18
  have hr := e_824_18
  linear_combination hr

theorem publicBatchWrapper86_f16142 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 824 79) = a (.wire 86 19) * a (.virt 16833) := by
  have c50820 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.1
  have c50821 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.1
  have c50822 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.1
  have e_824_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row824 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_824_19
  simp only [← c50820, ← c50821, ← c50822] at e_824_19
  have hr := e_824_19
  linear_combination hr

theorem publicBatchWrapper86_f16143 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 825 3) = a (.wire 86 19) * a (.virt 16834) := by
  have c50823 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.1
  have c50824 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.1
  have c50825 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.2.1
  have e_825_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row825 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_825_0
  simp only [← c50823, ← c50824, ← c50825] at e_825_0
  have hr := e_825_0
  linear_combination hr

theorem publicBatchWrapper86_f16144 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 825 7) = a (.wire 86 19) * a (.virt 16835) := by
  have c50826 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.2.2.1
  have c50827 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c50828 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_825_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row825 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_825_1
  simp only [← c50826, ← c50827, ← c50828] at e_825_1
  have hr := e_825_1
  linear_combination hr

theorem publicBatchWrapper86_f16145 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 825 11) = a (.wire 86 19) * a (.virt 16836) := by
  have c50829 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50830 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50831 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_825_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row825 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_825_2
  simp only [← c50829, ← c50830, ← c50831] at e_825_2
  have hr := e_825_2
  linear_combination hr

theorem publicBatchWrapper86_f16146 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 825 15) = a (.wire 86 19) * a (.virt 16837) := by
  have c50832 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50833 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50834 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_825_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row825 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_825_3
  simp only [← c50832, ← c50833, ← c50834] at e_825_3
  have hr := e_825_3
  linear_combination hr

theorem publicBatchWrapper86_f16147 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 825 19) = a (.wire 86 19) * a (.virt 16838) := by
  have c50835 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50836 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50837 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_825_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row825 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_825_4
  simp only [← c50835, ← c50836, ← c50837] at e_825_4
  have hr := e_825_4
  linear_combination hr

theorem publicBatchWrapper86_f16148 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 825 23) = a (.wire 86 19) * a (.virt 16839) := by
  have c50838 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50839 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50840 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_825_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row825 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_825_5
  simp only [← c50838, ← c50839, ← c50840] at e_825_5
  have hr := e_825_5
  linear_combination hr

theorem publicBatchWrapper86_f16149 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 825 27) = a (.wire 86 19) * a (.virt 16840) := by
  have c50841 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50842 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50843 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_825_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row825 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_825_6
  simp only [← c50841, ← c50842, ← c50843] at e_825_6
  have hr := e_825_6
  linear_combination hr

theorem publicBatchWrapper86_f16150 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 825 31) = a (.wire 86 19) * a (.virt 16841) := by
  have c50844 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50845 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50846 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_825_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row825 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_825_7
  simp only [← c50844, ← c50845, ← c50846] at e_825_7
  have hr := e_825_7
  linear_combination hr

theorem publicBatchWrapper86_f16151 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 825 35) = a (.wire 86 19) * a (.virt 16842) := by
  have c50847 := (publicBatchWrapper86_copies1588 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c50848 := (publicBatchWrapper86_copies1589 a h).1
  have c50849 := (publicBatchWrapper86_copies1589 a h).2.1
  have e_825_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row825 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_825_8
  simp only [← c50847, ← c50848, ← c50849] at e_825_8
  have hr := e_825_8
  linear_combination hr

theorem publicBatchWrapper86_f16152 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 825 39) = a (.wire 86 19) * a (.virt 16843) := by
  have c50850 := (publicBatchWrapper86_copies1589 a h).2.2.1
  have c50851 := (publicBatchWrapper86_copies1589 a h).2.2.2.1
  have c50852 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.1
  have e_825_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row825 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_825_9
  simp only [← c50850, ← c50851, ← c50852] at e_825_9
  have hr := e_825_9
  linear_combination hr

theorem publicBatchWrapper86_f16153 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 825 43) = a (.wire 86 19) * a (.virt 16844) := by
  have c50853 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.1
  have c50854 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.1
  have c50855 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.1
  have e_825_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row825 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_825_10
  simp only [← c50853, ← c50854, ← c50855] at e_825_10
  have hr := e_825_10
  linear_combination hr

theorem publicBatchWrapper86_f16154 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 825 47) = a (.wire 86 19) * a (.virt 16845) := by
  have c50856 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.1
  have c50857 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.2.1
  have c50858 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_825_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row825 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_825_11
  simp only [← c50856, ← c50857, ← c50858] at e_825_11
  have hr := e_825_11
  linear_combination hr

theorem publicBatchWrapper86_f16155 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 825 51) = a (.wire 86 19) * a (.virt 16846) := by
  have c50859 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c50860 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50861 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_825_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row825 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_825_12
  simp only [← c50859, ← c50860, ← c50861] at e_825_12
  have hr := e_825_12
  linear_combination hr

theorem publicBatchWrapper86_f16156 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 825 55) = a (.wire 86 19) * a (.virt 16847) := by
  have c50862 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50863 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50864 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_825_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row825 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_825_13
  simp only [← c50862, ← c50863, ← c50864] at e_825_13
  have hr := e_825_13
  linear_combination hr

theorem publicBatchWrapper86_f16157 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 825 59) = a (.wire 86 19) * a (.virt 16848) := by
  have c50865 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50866 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50867 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_825_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row825 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_825_14
  simp only [← c50865, ← c50866, ← c50867] at e_825_14
  have hr := e_825_14
  linear_combination hr

theorem publicBatchWrapper86_f16158 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 825 63) = a (.wire 86 19) * a (.virt 16849) := by
  have c50868 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50869 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50870 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_825_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row825 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_825_15
  simp only [← c50868, ← c50869, ← c50870] at e_825_15
  have hr := e_825_15
  linear_combination hr

theorem publicBatchWrapper86_f16159 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 825 67) = a (.wire 86 19) * a (.virt 16850) := by
  have c50871 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50872 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50873 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_825_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row825 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_825_16
  simp only [← c50871, ← c50872, ← c50873] at e_825_16
  have hr := e_825_16
  linear_combination hr

theorem publicBatchWrapper86_f16160 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 825 71) = a (.wire 86 19) * a (.virt 16851) := by
  have c50874 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50875 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50876 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_825_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row825 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_825_17
  simp only [← c50874, ← c50875, ← c50876] at e_825_17
  have hr := e_825_17
  linear_combination hr

theorem publicBatchWrapper86_f16161 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 825 75) = a (.wire 86 19) * a (.virt 16852) := by
  have c50877 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50878 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50879 := (publicBatchWrapper86_copies1589 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_825_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row825 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_825_18
  simp only [← c50877, ← c50878, ← c50879] at e_825_18
  have hr := e_825_18
  linear_combination hr

theorem publicBatchWrapper86_f16162 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 825 79) = a (.wire 86 19) * a (.virt 16853) := by
  have c50880 := (publicBatchWrapper86_copies1590 a h).1
  have c50881 := (publicBatchWrapper86_copies1590 a h).2.1
  have c50882 := (publicBatchWrapper86_copies1590 a h).2.2.1
  have e_825_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row825 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_825_19
  simp only [← c50880, ← c50881, ← c50882] at e_825_19
  have hr := e_825_19
  linear_combination hr

theorem publicBatchWrapper86_f16163 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 826 3) = a (.wire 86 19) * a (.virt 16854) := by
  have c50883 := (publicBatchWrapper86_copies1590 a h).2.2.2.1
  have c50884 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.1
  have c50885 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.1
  have e_826_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row826 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_826_0
  simp only [← c50883, ← c50884, ← c50885] at e_826_0
  have hr := e_826_0
  linear_combination hr

theorem publicBatchWrapper86_f16164 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 826 7) = a (.wire 86 19) * a (.virt 16855) := by
  have c50886 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.1
  have c50887 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.1
  have c50888 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.1
  have e_826_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row826 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_826_1
  simp only [← c50886, ← c50887, ← c50888] at e_826_1
  have hr := e_826_1
  linear_combination hr

theorem publicBatchWrapper86_f16165 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 826 11) = a (.wire 86 19) * a (.virt 16856) := by
  have c50889 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.2.1
  have c50890 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.2.2.1
  have c50891 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_826_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row826 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_826_2
  simp only [← c50889, ← c50890, ← c50891] at e_826_2
  have hr := e_826_2
  linear_combination hr

theorem publicBatchWrapper86_f16166 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 826 15) = a (.wire 86 19) * a (.virt 16857) := by
  have c50892 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50893 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50894 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_826_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row826 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_826_3
  simp only [← c50892, ← c50893, ← c50894] at e_826_3
  have hr := e_826_3
  linear_combination hr

theorem publicBatchWrapper86_f16167 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 826 19) = a (.wire 86 19) * a (.virt 16858) := by
  have c50895 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50896 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50897 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_826_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row826 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_826_4
  simp only [← c50895, ← c50896, ← c50897] at e_826_4
  have hr := e_826_4
  linear_combination hr

theorem publicBatchWrapper86_f16168 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 826 23) = a (.wire 86 19) * a (.virt 16859) := by
  have c50898 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50899 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50900 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_826_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row826 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_826_5
  simp only [← c50898, ← c50899, ← c50900] at e_826_5
  have hr := e_826_5
  linear_combination hr

theorem publicBatchWrapper86_f16169 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 826 27) = a (.wire 86 19) * a (.virt 16860) := by
  have c50901 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50902 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50903 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_826_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row826 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_826_6
  simp only [← c50901, ← c50902, ← c50903] at e_826_6
  have hr := e_826_6
  linear_combination hr

theorem publicBatchWrapper86_f16170 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 826 31) = a (.wire 86 19) * a (.virt 16861) := by
  have c50904 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50905 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50906 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_826_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row826 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_826_7
  simp only [← c50904, ← c50905, ← c50906] at e_826_7
  have hr := e_826_7
  linear_combination hr

theorem publicBatchWrapper86_f16171 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 826 35) = a (.wire 86 19) * a (.virt 16862) := by
  have c50907 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50908 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50909 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_826_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row826 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_826_8
  simp only [← c50907, ← c50908, ← c50909] at e_826_8
  have hr := e_826_8
  linear_combination hr

theorem publicBatchWrapper86_f16172 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 826 39) = a (.wire 86 19) * a (.virt 16863) := by
  have c50910 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50911 := (publicBatchWrapper86_copies1590 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c50912 := (publicBatchWrapper86_copies1591 a h).1
  have e_826_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row826 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_826_9
  simp only [← c50910, ← c50911, ← c50912] at e_826_9
  have hr := e_826_9
  linear_combination hr

theorem publicBatchWrapper86_f16173 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 826 43) = a (.wire 86 19) * a (.virt 16864) := by
  have c50913 := (publicBatchWrapper86_copies1591 a h).2.1
  have c50914 := (publicBatchWrapper86_copies1591 a h).2.2.1
  have c50915 := (publicBatchWrapper86_copies1591 a h).2.2.2.1
  have e_826_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row826 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_826_10
  simp only [← c50913, ← c50914, ← c50915] at e_826_10
  have hr := e_826_10
  linear_combination hr

theorem publicBatchWrapper86_f16174 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 826 47) = a (.wire 86 19) * a (.virt 16865) := by
  have c50916 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.1
  have c50917 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.1
  have c50918 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.1
  have e_826_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row826 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_826_11
  simp only [← c50916, ← c50917, ← c50918] at e_826_11
  have hr := e_826_11
  linear_combination hr

theorem publicBatchWrapper86_f16175 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 826 51) = a (.wire 86 19) * a (.virt 16866) := by
  have c50919 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.1
  have c50920 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.1
  have c50921 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.2.1
  have e_826_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row826 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_826_12
  simp only [← c50919, ← c50920, ← c50921] at e_826_12
  have hr := e_826_12
  linear_combination hr

theorem publicBatchWrapper86_f16176 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 826 55) = a (.wire 86 19) * a (.virt 16867) := by
  have c50922 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.2.2.1
  have c50923 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c50924 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_826_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row826 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_826_13
  simp only [← c50922, ← c50923, ← c50924] at e_826_13
  have hr := e_826_13
  linear_combination hr

theorem publicBatchWrapper86_f16177 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 826 59) = a (.wire 86 19) * a (.virt 16868) := by
  have c50925 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50926 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50927 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_826_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row826 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_826_14
  simp only [← c50925, ← c50926, ← c50927] at e_826_14
  have hr := e_826_14
  linear_combination hr

theorem publicBatchWrapper86_f16178 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 826 63) = a (.wire 86 19) * a (.virt 16869) := by
  have c50928 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50929 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50930 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_826_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row826 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_826_15
  simp only [← c50928, ← c50929, ← c50930] at e_826_15
  have hr := e_826_15
  linear_combination hr

theorem publicBatchWrapper86_f16179 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 826 67) = a (.wire 86 19) * a (.virt 16870) := by
  have c50931 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50932 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50933 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_826_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row826 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_826_16
  simp only [← c50931, ← c50932, ← c50933] at e_826_16
  have hr := e_826_16
  linear_combination hr

theorem publicBatchWrapper86_f16180 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 826 71) = a (.wire 86 19) * a (.virt 16871) := by
  have c50934 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50935 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50936 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_826_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row826 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_826_17
  simp only [← c50934, ← c50935, ← c50936] at e_826_17
  have hr := e_826_17
  linear_combination hr

theorem publicBatchWrapper86_f16181 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 826 75) = a (.wire 86 19) * a (.virt 16872) := by
  have c50937 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50938 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50939 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_826_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row826 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_826_18
  simp only [← c50937, ← c50938, ← c50939] at e_826_18
  have hr := e_826_18
  linear_combination hr

theorem publicBatchWrapper86_f16182 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 826 79) = a (.wire 86 19) * a (.virt 16873) := by
  have c50940 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50941 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50942 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_826_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row826 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_826_19
  simp only [← c50940, ← c50941, ← c50942] at e_826_19
  have hr := e_826_19
  linear_combination hr

theorem publicBatchWrapper86_f16183 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 827 3) = a (.wire 86 19) * a (.virt 16874) := by
  have c50943 := (publicBatchWrapper86_copies1591 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c50944 := (publicBatchWrapper86_copies1592 a h).1
  have c50945 := (publicBatchWrapper86_copies1592 a h).2.1
  have e_827_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row827 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_827_0
  simp only [← c50943, ← c50944, ← c50945] at e_827_0
  have hr := e_827_0
  linear_combination hr

theorem publicBatchWrapper86_f16184 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 827 7) = a (.wire 86 19) * a (.virt 16875) := by
  have c50946 := (publicBatchWrapper86_copies1592 a h).2.2.1
  have c50947 := (publicBatchWrapper86_copies1592 a h).2.2.2.1
  have c50948 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.1
  have e_827_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row827 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_827_1
  simp only [← c50946, ← c50947, ← c50948] at e_827_1
  have hr := e_827_1
  linear_combination hr

theorem publicBatchWrapper86_f16185 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 827 11) = a (.wire 86 19) * a (.virt 16876) := by
  have c50949 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.1
  have c50950 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.1
  have c50951 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.1
  have e_827_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row827 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_827_2
  simp only [← c50949, ← c50950, ← c50951] at e_827_2
  have hr := e_827_2
  linear_combination hr

theorem publicBatchWrapper86_f16186 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 827 15) = a (.wire 86 19) * a (.virt 16877) := by
  have c50952 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.1
  have c50953 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.2.1
  have c50954 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_827_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row827 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_827_3
  simp only [← c50952, ← c50953, ← c50954] at e_827_3
  have hr := e_827_3
  linear_combination hr

theorem publicBatchWrapper86_f16187 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 827 19) = a (.wire 86 19) * a (.virt 16878) := by
  have c50955 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c50956 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50957 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_827_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row827 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_827_4
  simp only [← c50955, ← c50956, ← c50957] at e_827_4
  have hr := e_827_4
  linear_combination hr

theorem publicBatchWrapper86_f16188 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 827 23) = a (.wire 86 19) * a (.virt 16879) := by
  have c50958 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50959 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50960 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_827_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row827 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_827_5
  simp only [← c50958, ← c50959, ← c50960] at e_827_5
  have hr := e_827_5
  linear_combination hr

theorem publicBatchWrapper86_f16189 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 827 27) = a (.wire 86 19) * a (.virt 16880) := by
  have c50961 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50962 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50963 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_827_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row827 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_827_6
  simp only [← c50961, ← c50962, ← c50963] at e_827_6
  have hr := e_827_6
  linear_combination hr

theorem publicBatchWrapper86_f16190 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 827 31) = a (.wire 86 19) * a (.virt 16881) := by
  have c50964 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50965 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50966 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_827_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row827 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_827_7
  simp only [← c50964, ← c50965, ← c50966] at e_827_7
  have hr := e_827_7
  linear_combination hr

theorem publicBatchWrapper86_f16191 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 827 35) = a (.wire 86 19) * a (.virt 16882) := by
  have c50967 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50968 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50969 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_827_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row827 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_827_8
  simp only [← c50967, ← c50968, ← c50969] at e_827_8
  have hr := e_827_8
  linear_combination hr

theorem publicBatchWrapper86_f16192 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 827 39) = a (.wire 86 19) * a (.virt 16883) := by
  have c50970 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50971 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50972 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_827_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row827 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_827_9
  simp only [← c50970, ← c50971, ← c50972] at e_827_9
  have hr := e_827_9
  linear_combination hr

theorem publicBatchWrapper86_f16193 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 827 43) = a (.wire 86 19) * a (.virt 16884) := by
  have c50973 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50974 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50975 := (publicBatchWrapper86_copies1592 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_827_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row827 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_827_10
  simp only [← c50973, ← c50974, ← c50975] at e_827_10
  have hr := e_827_10
  linear_combination hr

theorem publicBatchWrapper86_f16194 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 827 47) = a (.wire 86 19) * a (.virt 16885) := by
  have c50976 := (publicBatchWrapper86_copies1593 a h).1
  have c50977 := (publicBatchWrapper86_copies1593 a h).2.1
  have c50978 := (publicBatchWrapper86_copies1593 a h).2.2.1
  have e_827_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row827 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_827_11
  simp only [← c50976, ← c50977, ← c50978] at e_827_11
  have hr := e_827_11
  linear_combination hr

theorem publicBatchWrapper86_f16195 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 827 51) = a (.wire 86 19) * a (.virt 16886) := by
  have c50979 := (publicBatchWrapper86_copies1593 a h).2.2.2.1
  have c50980 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.1
  have c50981 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.1
  have e_827_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row827 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_827_12
  simp only [← c50979, ← c50980, ← c50981] at e_827_12
  have hr := e_827_12
  linear_combination hr

theorem publicBatchWrapper86_f16196 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 827 55) = a (.wire 86 19) * a (.virt 16887) := by
  have c50982 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.1
  have c50983 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.1
  have c50984 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.1
  have e_827_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row827 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_827_13
  simp only [← c50982, ← c50983, ← c50984] at e_827_13
  have hr := e_827_13
  linear_combination hr

theorem publicBatchWrapper86_f16197 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 827 59) = a (.wire 86 19) * a (.virt 16888) := by
  have c50985 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.2.1
  have c50986 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.2.2.1
  have c50987 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_827_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row827 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_827_14
  simp only [← c50985, ← c50986, ← c50987] at e_827_14
  have hr := e_827_14
  linear_combination hr

theorem publicBatchWrapper86_f16198 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 827 63) = a (.wire 86 19) * a (.virt 16889) := by
  have c50988 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50989 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50990 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_827_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row827 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_827_15
  simp only [← c50988, ← c50989, ← c50990] at e_827_15
  have hr := e_827_15
  linear_combination hr

theorem publicBatchWrapper86_f16199 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 827 67) = a (.wire 86 19) * a (.virt 16890) := by
  have c50991 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50992 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50993 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_827_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row827 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_827_16
  simp only [← c50991, ← c50992, ← c50993] at e_827_16
  have hr := e_827_16
  linear_combination hr

theorem publicBatchWrapper86_f16200 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 827 71) = a (.wire 86 19) * a (.virt 16891) := by
  have c50994 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50995 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50996 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_827_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row827 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_827_17
  simp only [← c50994, ← c50995, ← c50996] at e_827_17
  have hr := e_827_17
  linear_combination hr

theorem publicBatchWrapper86_f16201 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 827 75) = a (.wire 86 19) * a (.virt 16892) := by
  have c50997 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50998 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c50999 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_827_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row827 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_827_18
  simp only [← c50997, ← c50998, ← c50999] at e_827_18
  have hr := e_827_18
  linear_combination hr

theorem publicBatchWrapper86_f16202 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 827 79) = a (.wire 86 19) * a (.virt 16893) := by
  have c51000 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51001 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51002 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_827_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row827 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_827_19
  simp only [← c51000, ← c51001, ← c51002] at e_827_19
  have hr := e_827_19
  linear_combination hr

theorem publicBatchWrapper86_f16203 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 828 3) = a (.wire 86 19) * a (.virt 16894) := by
  have c51003 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51004 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51005 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_828_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row828 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_828_0
  simp only [← c51003, ← c51004, ← c51005] at e_828_0
  have hr := e_828_0
  linear_combination hr

theorem publicBatchWrapper86_f16204 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 828 7) = a (.wire 86 19) * a (.virt 16895) := by
  have c51006 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51007 := (publicBatchWrapper86_copies1593 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c51008 := (publicBatchWrapper86_copies1594 a h).1
  have e_828_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row828 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_828_1
  simp only [← c51006, ← c51007, ← c51008] at e_828_1
  have hr := e_828_1
  linear_combination hr

theorem publicBatchWrapper86_f16205 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 828 11) = a (.wire 86 19) * a (.virt 16896) := by
  have c51009 := (publicBatchWrapper86_copies1594 a h).2.1
  have c51010 := (publicBatchWrapper86_copies1594 a h).2.2.1
  have c51011 := (publicBatchWrapper86_copies1594 a h).2.2.2.1
  have e_828_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row828 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_828_2
  simp only [← c51009, ← c51010, ← c51011] at e_828_2
  have hr := e_828_2
  linear_combination hr

theorem publicBatchWrapper86_f16206 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 828 15) = a (.wire 86 19) * a (.virt 16897) := by
  have c51012 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.1
  have c51013 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.1
  have c51014 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.1
  have e_828_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row828 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_828_3
  simp only [← c51012, ← c51013, ← c51014] at e_828_3
  have hr := e_828_3
  linear_combination hr

theorem publicBatchWrapper86_f16207 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 828 19) = a (.wire 86 19) * a (.virt 16898) := by
  have c51015 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.1
  have c51016 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.1
  have c51017 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.2.1
  have e_828_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row828 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_828_4
  simp only [← c51015, ← c51016, ← c51017] at e_828_4
  have hr := e_828_4
  linear_combination hr

theorem publicBatchWrapper86_f16208 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 828 23) = a (.wire 86 19) * a (.virt 16899) := by
  have c51018 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.2.2.1
  have c51019 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c51020 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_828_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row828 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_828_5
  simp only [← c51018, ← c51019, ← c51020] at e_828_5
  have hr := e_828_5
  linear_combination hr

theorem publicBatchWrapper86_f16209 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 828 27) = a (.wire 86 19) * a (.virt 16900) := by
  have c51021 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51022 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51023 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_828_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row828 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_828_6
  simp only [← c51021, ← c51022, ← c51023] at e_828_6
  have hr := e_828_6
  linear_combination hr

theorem publicBatchWrapper86_f16210 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 828 31) = a (.wire 86 19) * a (.virt 16901) := by
  have c51024 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51025 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51026 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_828_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row828 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_828_7
  simp only [← c51024, ← c51025, ← c51026] at e_828_7
  have hr := e_828_7
  linear_combination hr

theorem publicBatchWrapper86_f16211 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 828 35) = a (.wire 86 19) * a (.virt 16902) := by
  have c51027 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51028 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51029 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_828_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row828 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_828_8
  simp only [← c51027, ← c51028, ← c51029] at e_828_8
  have hr := e_828_8
  linear_combination hr

theorem publicBatchWrapper86_f16212 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 828 39) = a (.wire 86 19) * a (.virt 16903) := by
  have c51030 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51031 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51032 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_828_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row828 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_828_9
  simp only [← c51030, ← c51031, ← c51032] at e_828_9
  have hr := e_828_9
  linear_combination hr

theorem publicBatchWrapper86_f16213 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 828 43) = a (.wire 86 19) * a (.virt 16904) := by
  have c51033 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51034 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51035 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_828_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row828 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_828_10
  simp only [← c51033, ← c51034, ← c51035] at e_828_10
  have hr := e_828_10
  linear_combination hr

theorem publicBatchWrapper86_f16214 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 828 47) = a (.wire 86 19) * a (.virt 16905) := by
  have c51036 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51037 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51038 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_828_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row828 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_828_11
  simp only [← c51036, ← c51037, ← c51038] at e_828_11
  have hr := e_828_11
  linear_combination hr

theorem publicBatchWrapper86_f16215 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 828 51) = a (.wire 86 19) * a (.virt 16906) := by
  have c51039 := (publicBatchWrapper86_copies1594 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c51040 := (publicBatchWrapper86_copies1595 a h).1
  have c51041 := (publicBatchWrapper86_copies1595 a h).2.1
  have e_828_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row828 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_828_12
  simp only [← c51039, ← c51040, ← c51041] at e_828_12
  have hr := e_828_12
  linear_combination hr

theorem publicBatchWrapper86_f16216 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 828 55) = a (.wire 86 19) * a (.virt 16907) := by
  have c51042 := (publicBatchWrapper86_copies1595 a h).2.2.1
  have c51043 := (publicBatchWrapper86_copies1595 a h).2.2.2.1
  have c51044 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.1
  have e_828_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row828 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_828_13
  simp only [← c51042, ← c51043, ← c51044] at e_828_13
  have hr := e_828_13
  linear_combination hr

theorem publicBatchWrapper86_f16217 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 828 59) = a (.wire 86 19) * a (.virt 16908) := by
  have c51045 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.1
  have c51046 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.1
  have c51047 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.1
  have e_828_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row828 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_828_14
  simp only [← c51045, ← c51046, ← c51047] at e_828_14
  have hr := e_828_14
  linear_combination hr

theorem publicBatchWrapper86_f16218 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 828 63) = a (.wire 86 19) * a (.virt 16909) := by
  have c51048 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.1
  have c51049 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.2.1
  have c51050 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_828_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row828 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_828_15
  simp only [← c51048, ← c51049, ← c51050] at e_828_15
  have hr := e_828_15
  linear_combination hr

theorem publicBatchWrapper86_f16219 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 828 67) = a (.wire 86 19) * a (.virt 16910) := by
  have c51051 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c51052 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51053 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_828_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row828 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_828_16
  simp only [← c51051, ← c51052, ← c51053] at e_828_16
  have hr := e_828_16
  linear_combination hr

theorem publicBatchWrapper86_f16220 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 828 71) = a (.wire 86 19) * a (.virt 16911) := by
  have c51054 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51055 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51056 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_828_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row828 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_828_17
  simp only [← c51054, ← c51055, ← c51056] at e_828_17
  have hr := e_828_17
  linear_combination hr

theorem publicBatchWrapper86_f16221 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 828 75) = a (.wire 86 19) * a (.virt 16912) := by
  have c51057 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51058 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51059 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_828_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row828 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_828_18
  simp only [← c51057, ← c51058, ← c51059] at e_828_18
  have hr := e_828_18
  linear_combination hr

theorem publicBatchWrapper86_f16222 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 828 79) = a (.wire 86 19) * a (.virt 16913) := by
  have c51060 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51061 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51062 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_828_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row828 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_828_19
  simp only [← c51060, ← c51061, ← c51062] at e_828_19
  have hr := e_828_19
  linear_combination hr

theorem publicBatchWrapper86_f16223 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 829 3) = a (.wire 86 19) * a (.virt 16914) := by
  have c51063 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51064 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51065 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_829_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row829 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_829_0
  simp only [← c51063, ← c51064, ← c51065] at e_829_0
  have hr := e_829_0
  linear_combination hr

theorem publicBatchWrapper86_f16224 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 829 7) = a (.wire 86 19) * a (.virt 16915) := by
  have c51066 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51067 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51068 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_829_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row829 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_829_1
  simp only [← c51066, ← c51067, ← c51068] at e_829_1
  have hr := e_829_1
  linear_combination hr

theorem publicBatchWrapper86_f16225 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 829 11) = a (.wire 86 19) * a (.virt 16916) := by
  have c51069 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51070 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51071 := (publicBatchWrapper86_copies1595 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_829_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row829 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_829_2
  simp only [← c51069, ← c51070, ← c51071] at e_829_2
  have hr := e_829_2
  linear_combination hr

theorem publicBatchWrapper86_f16226 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 829 15) = a (.wire 86 19) * a (.virt 16917) := by
  have c51072 := (publicBatchWrapper86_copies1596 a h).1
  have c51073 := (publicBatchWrapper86_copies1596 a h).2.1
  have c51074 := (publicBatchWrapper86_copies1596 a h).2.2.1
  have e_829_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row829 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_829_3
  simp only [← c51072, ← c51073, ← c51074] at e_829_3
  have hr := e_829_3
  linear_combination hr

theorem publicBatchWrapper86_f16227 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 829 19) = a (.wire 86 19) * a (.virt 16918) := by
  have c51075 := (publicBatchWrapper86_copies1596 a h).2.2.2.1
  have c51076 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.1
  have c51077 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.1
  have e_829_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row829 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_829_4
  simp only [← c51075, ← c51076, ← c51077] at e_829_4
  have hr := e_829_4
  linear_combination hr

theorem publicBatchWrapper86_f16228 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 829 23) = a (.wire 86 19) * a (.virt 16919) := by
  have c51078 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.1
  have c51079 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.1
  have c51080 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.1
  have e_829_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row829 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_829_5
  simp only [← c51078, ← c51079, ← c51080] at e_829_5
  have hr := e_829_5
  linear_combination hr

theorem publicBatchWrapper86_f16229 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 829 27) = a (.wire 86 19) * a (.virt 16920) := by
  have c51081 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.2.1
  have c51082 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.2.2.1
  have c51083 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_829_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row829 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_829_6
  simp only [← c51081, ← c51082, ← c51083] at e_829_6
  have hr := e_829_6
  linear_combination hr

theorem publicBatchWrapper86_f16230 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 829 31) = a (.wire 86 19) * a (.virt 16921) := by
  have c51084 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51085 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51086 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_829_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row829 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_829_7
  simp only [← c51084, ← c51085, ← c51086] at e_829_7
  have hr := e_829_7
  linear_combination hr

theorem publicBatchWrapper86_f16231 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 829 35) = a (.wire 86 19) * a (.virt 16922) := by
  have c51087 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51088 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51089 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_829_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row829 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_829_8
  simp only [← c51087, ← c51088, ← c51089] at e_829_8
  have hr := e_829_8
  linear_combination hr

theorem publicBatchWrapper86_f16232 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 829 39) = a (.wire 86 19) * a (.virt 16923) := by
  have c51090 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51091 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51092 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_829_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row829 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_829_9
  simp only [← c51090, ← c51091, ← c51092] at e_829_9
  have hr := e_829_9
  linear_combination hr

theorem publicBatchWrapper86_f16233 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 829 43) = a (.wire 86 19) * a (.virt 16924) := by
  have c51093 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51094 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51095 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_829_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row829 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_829_10
  simp only [← c51093, ← c51094, ← c51095] at e_829_10
  have hr := e_829_10
  linear_combination hr

theorem publicBatchWrapper86_f16234 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 829 47) = a (.wire 86 19) * a (.virt 16925) := by
  have c51096 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51097 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51098 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_829_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row829 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_829_11
  simp only [← c51096, ← c51097, ← c51098] at e_829_11
  have hr := e_829_11
  linear_combination hr

theorem publicBatchWrapper86_f16235 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 829 51) = a (.wire 86 19) * a (.virt 16926) := by
  have c51099 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51100 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51101 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_829_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row829 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_829_12
  simp only [← c51099, ← c51100, ← c51101] at e_829_12
  have hr := e_829_12
  linear_combination hr

theorem publicBatchWrapper86_f16236 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 829 55) = a (.wire 86 19) * a (.virt 16927) := by
  have c51102 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51103 := (publicBatchWrapper86_copies1596 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c51104 := (publicBatchWrapper86_copies1597 a h).1
  have e_829_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row829 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_829_13
  simp only [← c51102, ← c51103, ← c51104] at e_829_13
  have hr := e_829_13
  linear_combination hr

theorem publicBatchWrapper86_f16237 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 829 59) = a (.wire 86 19) * a (.virt 16928) := by
  have c51105 := (publicBatchWrapper86_copies1597 a h).2.1
  have c51106 := (publicBatchWrapper86_copies1597 a h).2.2.1
  have c51107 := (publicBatchWrapper86_copies1597 a h).2.2.2.1
  have e_829_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row829 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_829_14
  simp only [← c51105, ← c51106, ← c51107] at e_829_14
  have hr := e_829_14
  linear_combination hr

theorem publicBatchWrapper86_f16238 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 829 63) = a (.wire 86 19) * a (.virt 16929) := by
  have c51108 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.1
  have c51109 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.1
  have c51110 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.1
  have e_829_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row829 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_829_15
  simp only [← c51108, ← c51109, ← c51110] at e_829_15
  have hr := e_829_15
  linear_combination hr

theorem publicBatchWrapper86_f16239 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 829 67) = a (.wire 86 19) * a (.virt 16930) := by
  have c51111 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.1
  have c51112 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.1
  have c51113 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.2.1
  have e_829_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row829 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_829_16
  simp only [← c51111, ← c51112, ← c51113] at e_829_16
  have hr := e_829_16
  linear_combination hr

theorem publicBatchWrapper86_f16240 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 829 71) = a (.wire 86 19) * a (.virt 16931) := by
  have c51114 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.2.2.1
  have c51115 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c51116 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_829_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row829 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_829_17
  simp only [← c51114, ← c51115, ← c51116] at e_829_17
  have hr := e_829_17
  linear_combination hr

theorem publicBatchWrapper86_f16241 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 829 75) = a (.wire 86 19) * a (.virt 16932) := by
  have c51117 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51118 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51119 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_829_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row829 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_829_18
  simp only [← c51117, ← c51118, ← c51119] at e_829_18
  have hr := e_829_18
  linear_combination hr

theorem publicBatchWrapper86_f16242 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 829 79) = a (.wire 86 19) * a (.virt 16933) := by
  have c51120 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51121 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51122 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_829_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row829 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_829_19
  simp only [← c51120, ← c51121, ← c51122] at e_829_19
  have hr := e_829_19
  linear_combination hr

theorem publicBatchWrapper86_f16243 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 830 3) = a (.wire 86 19) * a (.virt 16934) := by
  have c51123 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51124 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51125 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_830_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row830 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_830_0
  simp only [← c51123, ← c51124, ← c51125] at e_830_0
  have hr := e_830_0
  linear_combination hr

theorem publicBatchWrapper86_f16244 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 830 7) = a (.wire 86 19) * a (.virt 16935) := by
  have c51126 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51127 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51128 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_830_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row830 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_830_1
  simp only [← c51126, ← c51127, ← c51128] at e_830_1
  have hr := e_830_1
  linear_combination hr

theorem publicBatchWrapper86_f16245 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 830 11) = a (.wire 86 19) * a (.virt 16936) := by
  have c51129 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51130 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51131 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_830_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row830 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_830_2
  simp only [← c51129, ← c51130, ← c51131] at e_830_2
  have hr := e_830_2
  linear_combination hr

theorem publicBatchWrapper86_f16246 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 830 15) = a (.wire 86 19) * a (.virt 16937) := by
  have c51132 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51133 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51134 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_830_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row830 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_830_3
  simp only [← c51132, ← c51133, ← c51134] at e_830_3
  have hr := e_830_3
  linear_combination hr

theorem publicBatchWrapper86_f16247 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 830 19) = a (.wire 86 19) * a (.virt 16938) := by
  have c51135 := (publicBatchWrapper86_copies1597 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c51136 := (publicBatchWrapper86_copies1598 a h).1
  have c51137 := (publicBatchWrapper86_copies1598 a h).2.1
  have e_830_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row830 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_830_4
  simp only [← c51135, ← c51136, ← c51137] at e_830_4
  have hr := e_830_4
  linear_combination hr

theorem publicBatchWrapper86_f16248 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 830 23) = a (.wire 86 19) * a (.virt 16939) := by
  have c51138 := (publicBatchWrapper86_copies1598 a h).2.2.1
  have c51139 := (publicBatchWrapper86_copies1598 a h).2.2.2.1
  have c51140 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.1
  have e_830_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row830 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_830_5
  simp only [← c51138, ← c51139, ← c51140] at e_830_5
  have hr := e_830_5
  linear_combination hr

theorem publicBatchWrapper86_f16249 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 830 27) = a (.wire 86 19) * a (.virt 16940) := by
  have c51141 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.1
  have c51142 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.1
  have c51143 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.1
  have e_830_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row830 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_830_6
  simp only [← c51141, ← c51142, ← c51143] at e_830_6
  have hr := e_830_6
  linear_combination hr

theorem publicBatchWrapper86_f16250 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 830 31) = a (.wire 86 19) * a (.virt 16941) := by
  have c51144 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.1
  have c51145 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.2.1
  have c51146 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_830_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row830 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_830_7
  simp only [← c51144, ← c51145, ← c51146] at e_830_7
  have hr := e_830_7
  linear_combination hr

theorem publicBatchWrapper86_f16251 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 830 35) = a (.wire 86 19) * a (.virt 16942) := by
  have c51147 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c51148 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51149 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_830_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row830 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_830_8
  simp only [← c51147, ← c51148, ← c51149] at e_830_8
  have hr := e_830_8
  linear_combination hr

theorem publicBatchWrapper86_f16252 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 830 39) = a (.wire 86 19) * a (.virt 16943) := by
  have c51150 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51151 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51152 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_830_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row830 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_830_9
  simp only [← c51150, ← c51151, ← c51152] at e_830_9
  have hr := e_830_9
  linear_combination hr

theorem publicBatchWrapper86_f16253 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 830 43) = a (.wire 86 19) * a (.virt 16944) := by
  have c51153 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51154 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51155 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_830_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row830 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_830_10
  simp only [← c51153, ← c51154, ← c51155] at e_830_10
  have hr := e_830_10
  linear_combination hr

theorem publicBatchWrapper86_f16254 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 830 47) = a (.wire 86 19) * a (.virt 16945) := by
  have c51156 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51157 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51158 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_830_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row830 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_830_11
  simp only [← c51156, ← c51157, ← c51158] at e_830_11
  have hr := e_830_11
  linear_combination hr

theorem publicBatchWrapper86_f16255 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 830 51) = a (.wire 86 19) * a (.virt 16946) := by
  have c51159 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51160 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51161 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_830_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row830 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_830_12
  simp only [← c51159, ← c51160, ← c51161] at e_830_12
  have hr := e_830_12
  linear_combination hr

theorem publicBatchWrapper86_f16256 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 830 55) = a (.wire 86 19) * a (.virt 16947) := by
  have c51162 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51163 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51164 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_830_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row830 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_830_13
  simp only [← c51162, ← c51163, ← c51164] at e_830_13
  have hr := e_830_13
  linear_combination hr

theorem publicBatchWrapper86_f16257 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 830 59) = a (.wire 86 19) * a (.virt 16948) := by
  have c51165 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51166 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51167 := (publicBatchWrapper86_copies1598 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_830_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row830 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_830_14
  simp only [← c51165, ← c51166, ← c51167] at e_830_14
  have hr := e_830_14
  linear_combination hr

theorem publicBatchWrapper86_f16258 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 830 63) = a (.wire 86 19) * a (.virt 16949) := by
  have c51168 := (publicBatchWrapper86_copies1599 a h).1
  have c51169 := (publicBatchWrapper86_copies1599 a h).2.1
  have c51170 := (publicBatchWrapper86_copies1599 a h).2.2.1
  have e_830_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row830 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_830_15
  simp only [← c51168, ← c51169, ← c51170] at e_830_15
  have hr := e_830_15
  linear_combination hr

theorem publicBatchWrapper86_f16259 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 830 67) = a (.wire 86 19) * a (.virt 16950) := by
  have c51171 := (publicBatchWrapper86_copies1599 a h).2.2.2.1
  have c51172 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.1
  have c51173 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.1
  have e_830_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row830 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_830_16
  simp only [← c51171, ← c51172, ← c51173] at e_830_16
  have hr := e_830_16
  linear_combination hr

theorem publicBatchWrapper86_f16260 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 830 71) = a (.wire 86 19) * a (.virt 16951) := by
  have c51174 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.1
  have c51175 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.1
  have c51176 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.1
  have e_830_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row830 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_830_17
  simp only [← c51174, ← c51175, ← c51176] at e_830_17
  have hr := e_830_17
  linear_combination hr

theorem publicBatchWrapper86_f16261 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 830 75) = a (.wire 86 19) * a (.virt 16952) := by
  have c51177 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.2.1
  have c51178 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.2.2.1
  have c51179 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_830_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row830 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_830_18
  simp only [← c51177, ← c51178, ← c51179] at e_830_18
  have hr := e_830_18
  linear_combination hr

theorem publicBatchWrapper86_f16262 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 830 79) = a (.wire 86 19) * a (.virt 16953) := by
  have c51180 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51181 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51182 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_830_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row830 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_830_19
  simp only [← c51180, ← c51181, ← c51182] at e_830_19
  have hr := e_830_19
  linear_combination hr

theorem publicBatchWrapper86_f16263 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 831 3) = a (.wire 86 19) * a (.virt 16954) := by
  have c51183 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51184 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51185 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_831_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row831 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_831_0
  simp only [← c51183, ← c51184, ← c51185] at e_831_0
  have hr := e_831_0
  linear_combination hr

theorem publicBatchWrapper86_f16264 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 831 7) = a (.wire 86 19) * a (.virt 16955) := by
  have c51186 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51187 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51188 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_831_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row831 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_831_1
  simp only [← c51186, ← c51187, ← c51188] at e_831_1
  have hr := e_831_1
  linear_combination hr

theorem publicBatchWrapper86_f16265 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 831 11) = a (.wire 86 19) * a (.virt 16956) := by
  have c51189 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51190 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51191 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_831_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row831 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_831_2
  simp only [← c51189, ← c51190, ← c51191] at e_831_2
  have hr := e_831_2
  linear_combination hr

theorem publicBatchWrapper86_f16266 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 831 15) = a (.wire 86 19) * a (.virt 16957) := by
  have c51192 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51193 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51194 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_831_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row831 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_831_3
  simp only [← c51192, ← c51193, ← c51194] at e_831_3
  have hr := e_831_3
  linear_combination hr

theorem publicBatchWrapper86_f16267 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 831 19) = a (.wire 86 19) * a (.virt 16958) := by
  have c51195 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51196 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51197 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_831_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row831 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_831_4
  simp only [← c51195, ← c51196, ← c51197] at e_831_4
  have hr := e_831_4
  linear_combination hr

theorem publicBatchWrapper86_f16268 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 831 23) = a (.wire 86 19) * a (.virt 16959) := by
  have c51198 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51199 := (publicBatchWrapper86_copies1599 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c51200 := (publicBatchWrapper86_copies1600 a h).1
  have e_831_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row831 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_831_5
  simp only [← c51198, ← c51199, ← c51200] at e_831_5
  have hr := e_831_5
  linear_combination hr

theorem publicBatchWrapper86_f16269 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 831 27) = a (.wire 86 19) * a (.virt 16960) := by
  have c51201 := (publicBatchWrapper86_copies1600 a h).2.1
  have c51202 := (publicBatchWrapper86_copies1600 a h).2.2.1
  have c51203 := (publicBatchWrapper86_copies1600 a h).2.2.2.1
  have e_831_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row831 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_831_6
  simp only [← c51201, ← c51202, ← c51203] at e_831_6
  have hr := e_831_6
  linear_combination hr

theorem publicBatchWrapper86_f16270 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 831 31) = a (.wire 86 19) * a (.virt 16961) := by
  have c51204 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.1
  have c51205 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.1
  have c51206 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.1
  have e_831_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row831 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_831_7
  simp only [← c51204, ← c51205, ← c51206] at e_831_7
  have hr := e_831_7
  linear_combination hr

theorem publicBatchWrapper86_f16271 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 831 35) = a (.wire 86 19) * a (.virt 16962) := by
  have c51207 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.1
  have c51208 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.1
  have c51209 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.2.1
  have e_831_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row831 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_831_8
  simp only [← c51207, ← c51208, ← c51209] at e_831_8
  have hr := e_831_8
  linear_combination hr

theorem publicBatchWrapper86_f16272 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 831 39) = a (.wire 86 19) * a (.virt 16963) := by
  have c51210 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.2.2.1
  have c51211 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c51212 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_831_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row831 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_831_9
  simp only [← c51210, ← c51211, ← c51212] at e_831_9
  have hr := e_831_9
  linear_combination hr

theorem publicBatchWrapper86_f16273 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 831 43) = a (.wire 86 19) * a (.virt 16964) := by
  have c51213 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51214 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51215 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_831_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row831 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_831_10
  simp only [← c51213, ← c51214, ← c51215] at e_831_10
  have hr := e_831_10
  linear_combination hr

theorem publicBatchWrapper86_f16274 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 831 47) = a (.wire 86 19) * a (.virt 16965) := by
  have c51216 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51217 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51218 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_831_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row831 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_831_11
  simp only [← c51216, ← c51217, ← c51218] at e_831_11
  have hr := e_831_11
  linear_combination hr

theorem publicBatchWrapper86_f16275 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 831 51) = a (.wire 86 19) * a (.virt 16966) := by
  have c51219 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51220 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51221 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_831_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row831 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_831_12
  simp only [← c51219, ← c51220, ← c51221] at e_831_12
  have hr := e_831_12
  linear_combination hr

theorem publicBatchWrapper86_f16276 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 831 55) = a (.wire 86 19) * a (.virt 16967) := by
  have c51222 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51223 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51224 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_831_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row831 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_831_13
  simp only [← c51222, ← c51223, ← c51224] at e_831_13
  have hr := e_831_13
  linear_combination hr

theorem publicBatchWrapper86_f16277 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 831 59) = a (.wire 86 19) * a (.virt 16968) := by
  have c51225 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51226 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51227 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_831_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row831 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_831_14
  simp only [← c51225, ← c51226, ← c51227] at e_831_14
  have hr := e_831_14
  linear_combination hr

theorem publicBatchWrapper86_f16278 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 831 63) = a (.wire 86 19) * a (.virt 16969) := by
  have c51228 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51229 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51230 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_831_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row831 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_831_15
  simp only [← c51228, ← c51229, ← c51230] at e_831_15
  have hr := e_831_15
  linear_combination hr

theorem publicBatchWrapper86_f16279 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 831 67) = a (.wire 86 55) * a (.virt 17010) := by
  have c51231 := (publicBatchWrapper86_copies1600 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c51232 := (publicBatchWrapper86_copies1601 a h).1
  have c51233 := (publicBatchWrapper86_copies1601 a h).2.1
  have e_831_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row831 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_831_16
  simp only [← c51231, ← c51232, ← c51233] at e_831_16
  have hr := e_831_16
  linear_combination hr

theorem publicBatchWrapper86_f16280 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 831 71) = a (.wire 86 55) * a (.virt 17011) := by
  have c51234 := (publicBatchWrapper86_copies1601 a h).2.2.1
  have c51235 := (publicBatchWrapper86_copies1601 a h).2.2.2.1
  have c51236 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.1
  have e_831_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row831 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_831_17
  simp only [← c51234, ← c51235, ← c51236] at e_831_17
  have hr := e_831_17
  linear_combination hr

theorem publicBatchWrapper86_f16281 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 831 75) = a (.wire 86 55) * a (.virt 17012) := by
  have c51237 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.1
  have c51238 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.1
  have c51239 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.1
  have e_831_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row831 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_831_18
  simp only [← c51237, ← c51238, ← c51239] at e_831_18
  have hr := e_831_18
  linear_combination hr

theorem publicBatchWrapper86_f16282 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 831 79) = a (.wire 86 55) * a (.virt 17013) := by
  have c51240 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.1
  have c51241 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.2.1
  have c51242 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_831_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row831 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_831_19
  simp only [← c51240, ← c51241, ← c51242] at e_831_19
  have hr := e_831_19
  linear_combination hr

theorem publicBatchWrapper86_f16283 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 832 3) = a (.wire 86 55) * a (.virt 17014) := by
  have c51243 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c51244 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51245 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_832_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row832 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_832_0
  simp only [← c51243, ← c51244, ← c51245] at e_832_0
  have hr := e_832_0
  linear_combination hr

theorem publicBatchWrapper86_f16284 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 832 7) = a (.wire 86 55) * a (.virt 17015) := by
  have c51246 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51247 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51248 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_832_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row832 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_832_1
  simp only [← c51246, ← c51247, ← c51248] at e_832_1
  have hr := e_832_1
  linear_combination hr

theorem publicBatchWrapper86_f16285 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 832 11) = a (.wire 86 55) * a (.virt 17016) := by
  have c51249 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51250 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51251 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_832_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row832 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_832_2
  simp only [← c51249, ← c51250, ← c51251] at e_832_2
  have hr := e_832_2
  linear_combination hr

theorem publicBatchWrapper86_f16286 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 832 15) = a (.wire 86 55) * a (.virt 17017) := by
  have c51252 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51253 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51254 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_832_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row832 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_832_3
  simp only [← c51252, ← c51253, ← c51254] at e_832_3
  have hr := e_832_3
  linear_combination hr

theorem publicBatchWrapper86_f16287 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 832 19) = a (.wire 86 55) * a (.virt 17018) := by
  have c51255 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51256 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51257 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_832_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row832 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_832_4
  simp only [← c51255, ← c51256, ← c51257] at e_832_4
  have hr := e_832_4
  linear_combination hr

theorem publicBatchWrapper86_f16288 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 832 23) = a (.wire 86 55) * a (.virt 17019) := by
  have c51258 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51259 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51260 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_832_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row832 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_832_5
  simp only [← c51258, ← c51259, ← c51260] at e_832_5
  have hr := e_832_5
  linear_combination hr

theorem publicBatchWrapper86_f16289 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 832 27) = a (.wire 86 55) * a (.virt 17020) := by
  have c51261 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51262 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51263 := (publicBatchWrapper86_copies1601 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_832_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row832 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_832_6
  simp only [← c51261, ← c51262, ← c51263] at e_832_6
  have hr := e_832_6
  linear_combination hr

theorem publicBatchWrapper86_f16290 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 832 31) = a (.wire 86 55) * a (.virt 17021) := by
  have c51264 := (publicBatchWrapper86_copies1602 a h).1
  have c51265 := (publicBatchWrapper86_copies1602 a h).2.1
  have c51266 := (publicBatchWrapper86_copies1602 a h).2.2.1
  have e_832_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row832 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_832_7
  simp only [← c51264, ← c51265, ← c51266] at e_832_7
  have hr := e_832_7
  linear_combination hr

theorem publicBatchWrapper86_f16291 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 832 35) = a (.wire 86 55) * a (.virt 17022) := by
  have c51267 := (publicBatchWrapper86_copies1602 a h).2.2.2.1
  have c51268 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.1
  have c51269 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.1
  have e_832_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row832 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_832_8
  simp only [← c51267, ← c51268, ← c51269] at e_832_8
  have hr := e_832_8
  linear_combination hr

theorem publicBatchWrapper86_f16292 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 832 39) = a (.wire 86 55) * a (.virt 17023) := by
  have c51270 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.1
  have c51271 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.1
  have c51272 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.1
  have e_832_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row832 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_832_9
  simp only [← c51270, ← c51271, ← c51272] at e_832_9
  have hr := e_832_9
  linear_combination hr

theorem publicBatchWrapper86_f16293 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 832 43) = a (.wire 86 55) * a (.virt 17024) := by
  have c51273 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.2.1
  have c51274 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.2.2.1
  have c51275 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_832_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row832 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_832_10
  simp only [← c51273, ← c51274, ← c51275] at e_832_10
  have hr := e_832_10
  linear_combination hr

theorem publicBatchWrapper86_f16294 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 832 47) = a (.wire 86 55) * a (.virt 17025) := by
  have c51276 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51277 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51278 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_832_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row832 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_832_11
  simp only [← c51276, ← c51277, ← c51278] at e_832_11
  have hr := e_832_11
  linear_combination hr

theorem publicBatchWrapper86_f16295 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 832 51) = a (.wire 86 55) * a (.virt 17026) := by
  have c51279 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51280 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51281 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_832_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row832 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_832_12
  simp only [← c51279, ← c51280, ← c51281] at e_832_12
  have hr := e_832_12
  linear_combination hr

theorem publicBatchWrapper86_f16296 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 832 55) = a (.wire 86 55) * a (.virt 17027) := by
  have c51282 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51283 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51284 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_832_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row832 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_832_13
  simp only [← c51282, ← c51283, ← c51284] at e_832_13
  have hr := e_832_13
  linear_combination hr

theorem publicBatchWrapper86_f16297 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 832 59) = a (.wire 86 55) * a (.virt 17028) := by
  have c51285 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51286 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51287 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_832_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row832 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_832_14
  simp only [← c51285, ← c51286, ← c51287] at e_832_14
  have hr := e_832_14
  linear_combination hr

theorem publicBatchWrapper86_f16298 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 832 63) = a (.wire 86 55) * a (.virt 17029) := by
  have c51288 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51289 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51290 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_832_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row832 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_832_15
  simp only [← c51288, ← c51289, ← c51290] at e_832_15
  have hr := e_832_15
  linear_combination hr

theorem publicBatchWrapper86_f16299 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 832 67) = a (.wire 86 55) * a (.virt 17030) := by
  have c51291 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51292 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51293 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_832_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row832 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_832_16
  simp only [← c51291, ← c51292, ← c51293] at e_832_16
  have hr := e_832_16
  linear_combination hr

theorem publicBatchWrapper86_f16300 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 832 71) = a (.wire 86 55) * a (.virt 17031) := by
  have c51294 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51295 := (publicBatchWrapper86_copies1602 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c51296 := (publicBatchWrapper86_copies1603 a h).1
  have e_832_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row832 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_832_17
  simp only [← c51294, ← c51295, ← c51296] at e_832_17
  have hr := e_832_17
  linear_combination hr

theorem publicBatchWrapper86_f16301 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 832 75) = a (.wire 86 55) * a (.virt 17032) := by
  have c51297 := (publicBatchWrapper86_copies1603 a h).2.1
  have c51298 := (publicBatchWrapper86_copies1603 a h).2.2.1
  have c51299 := (publicBatchWrapper86_copies1603 a h).2.2.2.1
  have e_832_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row832 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_832_18
  simp only [← c51297, ← c51298, ← c51299] at e_832_18
  have hr := e_832_18
  linear_combination hr

theorem publicBatchWrapper86_f16302 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 832 79) = a (.wire 86 55) * a (.virt 17033) := by
  have c51300 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.1
  have c51301 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.1
  have c51302 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.1
  have e_832_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row832 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_832_19
  simp only [← c51300, ← c51301, ← c51302] at e_832_19
  have hr := e_832_19
  linear_combination hr

theorem publicBatchWrapper86_f16303 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 833 3) = a (.wire 86 55) * a (.virt 17034) := by
  have c51303 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.1
  have c51304 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.1
  have c51305 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.2.1
  have e_833_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row833 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_833_0
  simp only [← c51303, ← c51304, ← c51305] at e_833_0
  have hr := e_833_0
  linear_combination hr

theorem publicBatchWrapper86_f16304 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 833 7) = a (.wire 86 55) * a (.virt 17035) := by
  have c51306 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.2.2.1
  have c51307 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c51308 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_833_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row833 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_833_1
  simp only [← c51306, ← c51307, ← c51308] at e_833_1
  have hr := e_833_1
  linear_combination hr

theorem publicBatchWrapper86_f16305 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 833 11) = a (.wire 86 55) * a (.virt 17036) := by
  have c51309 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51310 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51311 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_833_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row833 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_833_2
  simp only [← c51309, ← c51310, ← c51311] at e_833_2
  have hr := e_833_2
  linear_combination hr

theorem publicBatchWrapper86_f16306 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 833 15) = a (.wire 86 55) * a (.virt 17037) := by
  have c51312 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51313 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51314 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_833_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row833 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_833_3
  simp only [← c51312, ← c51313, ← c51314] at e_833_3
  have hr := e_833_3
  linear_combination hr

theorem publicBatchWrapper86_f16307 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 833 19) = a (.wire 86 55) * a (.virt 17038) := by
  have c51315 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51316 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51317 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_833_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row833 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_833_4
  simp only [← c51315, ← c51316, ← c51317] at e_833_4
  have hr := e_833_4
  linear_combination hr

theorem publicBatchWrapper86_f16308 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 833 23) = a (.wire 86 55) * a (.virt 17039) := by
  have c51318 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51319 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51320 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_833_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row833 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_833_5
  simp only [← c51318, ← c51319, ← c51320] at e_833_5
  have hr := e_833_5
  linear_combination hr

theorem publicBatchWrapper86_f16309 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 833 27) = a (.wire 86 55) * a (.virt 17040) := by
  have c51321 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51322 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51323 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_833_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row833 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_833_6
  simp only [← c51321, ← c51322, ← c51323] at e_833_6
  have hr := e_833_6
  linear_combination hr

theorem publicBatchWrapper86_f16310 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 833 31) = a (.wire 86 55) * a (.virt 17041) := by
  have c51324 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51325 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51326 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_833_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row833 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_833_7
  simp only [← c51324, ← c51325, ← c51326] at e_833_7
  have hr := e_833_7
  linear_combination hr

theorem publicBatchWrapper86_f16311 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 833 35) = a (.wire 86 55) * a (.virt 17042) := by
  have c51327 := (publicBatchWrapper86_copies1603 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c51328 := (publicBatchWrapper86_copies1604 a h).1
  have c51329 := (publicBatchWrapper86_copies1604 a h).2.1
  have e_833_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row833 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_833_8
  simp only [← c51327, ← c51328, ← c51329] at e_833_8
  have hr := e_833_8
  linear_combination hr

theorem publicBatchWrapper86_f16312 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 833 39) = a (.wire 86 55) * a (.virt 17043) := by
  have c51330 := (publicBatchWrapper86_copies1604 a h).2.2.1
  have c51331 := (publicBatchWrapper86_copies1604 a h).2.2.2.1
  have c51332 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.1
  have e_833_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row833 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_833_9
  simp only [← c51330, ← c51331, ← c51332] at e_833_9
  have hr := e_833_9
  linear_combination hr

theorem publicBatchWrapper86_f16313 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 833 43) = a (.wire 86 55) * a (.virt 17044) := by
  have c51333 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.1
  have c51334 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.1
  have c51335 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.1
  have e_833_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row833 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_833_10
  simp only [← c51333, ← c51334, ← c51335] at e_833_10
  have hr := e_833_10
  linear_combination hr

theorem publicBatchWrapper86_f16314 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 833 47) = a (.wire 86 55) * a (.virt 17045) := by
  have c51336 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.1
  have c51337 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.2.1
  have c51338 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_833_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row833 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_833_11
  simp only [← c51336, ← c51337, ← c51338] at e_833_11
  have hr := e_833_11
  linear_combination hr

theorem publicBatchWrapper86_f16315 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 833 51) = a (.wire 86 55) * a (.virt 17046) := by
  have c51339 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c51340 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51341 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_833_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row833 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_833_12
  simp only [← c51339, ← c51340, ← c51341] at e_833_12
  have hr := e_833_12
  linear_combination hr

theorem publicBatchWrapper86_f16316 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 833 55) = a (.wire 86 55) * a (.virt 17047) := by
  have c51342 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51343 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51344 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_833_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row833 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_833_13
  simp only [← c51342, ← c51343, ← c51344] at e_833_13
  have hr := e_833_13
  linear_combination hr

theorem publicBatchWrapper86_f16317 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 833 59) = a (.wire 86 55) * a (.virt 17048) := by
  have c51345 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51346 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51347 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_833_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row833 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_833_14
  simp only [← c51345, ← c51346, ← c51347] at e_833_14
  have hr := e_833_14
  linear_combination hr

theorem publicBatchWrapper86_f16318 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 833 63) = a (.wire 86 55) * a (.virt 17049) := by
  have c51348 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51349 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51350 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_833_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row833 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_833_15
  simp only [← c51348, ← c51349, ← c51350] at e_833_15
  have hr := e_833_15
  linear_combination hr

theorem publicBatchWrapper86_f16319 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 833 67) = a (.wire 86 55) * a (.virt 17050) := by
  have c51351 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51352 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51353 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_833_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row833 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_833_16
  simp only [← c51351, ← c51352, ← c51353] at e_833_16
  have hr := e_833_16
  linear_combination hr

theorem publicBatchWrapper86_f16320 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 833 71) = a (.wire 86 55) * a (.virt 17051) := by
  have c51354 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51355 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51356 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_833_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row833 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_833_17
  simp only [← c51354, ← c51355, ← c51356] at e_833_17
  have hr := e_833_17
  linear_combination hr

theorem publicBatchWrapper86_f16321 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 833 75) = a (.wire 86 55) * a (.virt 17052) := by
  have c51357 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51358 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51359 := (publicBatchWrapper86_copies1604 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_833_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row833 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_833_18
  simp only [← c51357, ← c51358, ← c51359] at e_833_18
  have hr := e_833_18
  linear_combination hr

theorem publicBatchWrapper86_f16322 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 833 79) = a (.wire 86 55) * a (.virt 17053) := by
  have c51360 := (publicBatchWrapper86_copies1605 a h).1
  have c51361 := (publicBatchWrapper86_copies1605 a h).2.1
  have c51362 := (publicBatchWrapper86_copies1605 a h).2.2.1
  have e_833_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row833 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_833_19
  simp only [← c51360, ← c51361, ← c51362] at e_833_19
  have hr := e_833_19
  linear_combination hr

theorem publicBatchWrapper86_f16323 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 834 3) = a (.wire 86 55) * a (.virt 17054) := by
  have c51363 := (publicBatchWrapper86_copies1605 a h).2.2.2.1
  have c51364 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.1
  have c51365 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.1
  have e_834_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row834 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_834_0
  simp only [← c51363, ← c51364, ← c51365] at e_834_0
  have hr := e_834_0
  linear_combination hr

theorem publicBatchWrapper86_f16324 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 834 7) = a (.wire 86 55) * a (.virt 17055) := by
  have c51366 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.1
  have c51367 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.1
  have c51368 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.1
  have e_834_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row834 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_834_1
  simp only [← c51366, ← c51367, ← c51368] at e_834_1
  have hr := e_834_1
  linear_combination hr

theorem publicBatchWrapper86_f16325 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 834 11) = a (.wire 86 55) * a (.virt 17056) := by
  have c51369 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.2.1
  have c51370 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.2.2.1
  have c51371 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_834_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row834 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_834_2
  simp only [← c51369, ← c51370, ← c51371] at e_834_2
  have hr := e_834_2
  linear_combination hr

theorem publicBatchWrapper86_f16326 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 834 15) = a (.wire 86 55) * a (.virt 17057) := by
  have c51372 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51373 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51374 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_834_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row834 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_834_3
  simp only [← c51372, ← c51373, ← c51374] at e_834_3
  have hr := e_834_3
  linear_combination hr

theorem publicBatchWrapper86_f16327 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 834 19) = a (.wire 86 55) * a (.virt 17058) := by
  have c51375 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51376 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51377 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_834_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row834 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_834_4
  simp only [← c51375, ← c51376, ← c51377] at e_834_4
  have hr := e_834_4
  linear_combination hr

theorem publicBatchWrapper86_f16328 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 834 23) = a (.wire 86 55) * a (.virt 17059) := by
  have c51378 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51379 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51380 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_834_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row834 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_834_5
  simp only [← c51378, ← c51379, ← c51380] at e_834_5
  have hr := e_834_5
  linear_combination hr

theorem publicBatchWrapper86_f16329 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 834 27) = a (.wire 86 55) * a (.virt 17060) := by
  have c51381 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51382 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51383 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_834_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row834 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_834_6
  simp only [← c51381, ← c51382, ← c51383] at e_834_6
  have hr := e_834_6
  linear_combination hr

theorem publicBatchWrapper86_f16330 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 834 31) = a (.wire 86 55) * a (.virt 17061) := by
  have c51384 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51385 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51386 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_834_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row834 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_834_7
  simp only [← c51384, ← c51385, ← c51386] at e_834_7
  have hr := e_834_7
  linear_combination hr

theorem publicBatchWrapper86_f16331 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 834 35) = a (.wire 86 55) * a (.virt 17062) := by
  have c51387 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51388 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51389 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_834_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row834 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_834_8
  simp only [← c51387, ← c51388, ← c51389] at e_834_8
  have hr := e_834_8
  linear_combination hr

theorem publicBatchWrapper86_f16332 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 834 39) = a (.wire 86 55) * a (.virt 17063) := by
  have c51390 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51391 := (publicBatchWrapper86_copies1605 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c51392 := (publicBatchWrapper86_copies1606 a h).1
  have e_834_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row834 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_834_9
  simp only [← c51390, ← c51391, ← c51392] at e_834_9
  have hr := e_834_9
  linear_combination hr

theorem publicBatchWrapper86_f16333 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 834 43) = a (.wire 86 55) * a (.virt 17064) := by
  have c51393 := (publicBatchWrapper86_copies1606 a h).2.1
  have c51394 := (publicBatchWrapper86_copies1606 a h).2.2.1
  have c51395 := (publicBatchWrapper86_copies1606 a h).2.2.2.1
  have e_834_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row834 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_834_10
  simp only [← c51393, ← c51394, ← c51395] at e_834_10
  have hr := e_834_10
  linear_combination hr

theorem publicBatchWrapper86_f16334 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 834 47) = a (.wire 86 55) * a (.virt 17065) := by
  have c51396 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.1
  have c51397 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.1
  have c51398 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.1
  have e_834_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row834 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_834_11
  simp only [← c51396, ← c51397, ← c51398] at e_834_11
  have hr := e_834_11
  linear_combination hr

theorem publicBatchWrapper86_f16335 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 834 51) = a (.wire 86 55) * a (.virt 17066) := by
  have c51399 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.1
  have c51400 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.1
  have c51401 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.2.1
  have e_834_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row834 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_834_12
  simp only [← c51399, ← c51400, ← c51401] at e_834_12
  have hr := e_834_12
  linear_combination hr

theorem publicBatchWrapper86_f16336 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 834 55) = a (.wire 86 55) * a (.virt 17067) := by
  have c51402 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.2.2.1
  have c51403 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c51404 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_834_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row834 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_834_13
  simp only [← c51402, ← c51403, ← c51404] at e_834_13
  have hr := e_834_13
  linear_combination hr

theorem publicBatchWrapper86_f16337 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 834 59) = a (.wire 86 55) * a (.virt 17068) := by
  have c51405 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51406 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51407 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_834_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row834 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_834_14
  simp only [← c51405, ← c51406, ← c51407] at e_834_14
  have hr := e_834_14
  linear_combination hr

theorem publicBatchWrapper86_f16338 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 834 63) = a (.wire 86 55) * a (.virt 17069) := by
  have c51408 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51409 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51410 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_834_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row834 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_834_15
  simp only [← c51408, ← c51409, ← c51410] at e_834_15
  have hr := e_834_15
  linear_combination hr

theorem publicBatchWrapper86_f16339 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 834 67) = a (.wire 86 55) * a (.virt 17070) := by
  have c51411 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51412 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51413 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_834_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row834 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_834_16
  simp only [← c51411, ← c51412, ← c51413] at e_834_16
  have hr := e_834_16
  linear_combination hr

theorem publicBatchWrapper86_f16340 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 834 71) = a (.wire 86 55) * a (.virt 17071) := by
  have c51414 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51415 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51416 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_834_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row834 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_834_17
  simp only [← c51414, ← c51415, ← c51416] at e_834_17
  have hr := e_834_17
  linear_combination hr

theorem publicBatchWrapper86_f16341 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 834 75) = a (.wire 86 55) * a (.virt 17072) := by
  have c51417 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51418 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51419 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_834_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row834 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_834_18
  simp only [← c51417, ← c51418, ← c51419] at e_834_18
  have hr := e_834_18
  linear_combination hr

theorem publicBatchWrapper86_f16342 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 834 79) = a (.wire 86 55) * a (.virt 17073) := by
  have c51420 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51421 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51422 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_834_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row834 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_834_19
  simp only [← c51420, ← c51421, ← c51422] at e_834_19
  have hr := e_834_19
  linear_combination hr

theorem publicBatchWrapper86_f16343 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 835 3) = a (.wire 86 55) * a (.virt 17074) := by
  have c51423 := (publicBatchWrapper86_copies1606 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c51424 := (publicBatchWrapper86_copies1607 a h).1
  have c51425 := (publicBatchWrapper86_copies1607 a h).2.1
  have e_835_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row835 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_835_0
  simp only [← c51423, ← c51424, ← c51425] at e_835_0
  have hr := e_835_0
  linear_combination hr

theorem publicBatchWrapper86_f16344 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 835 7) = a (.wire 86 55) * a (.virt 17075) := by
  have c51426 := (publicBatchWrapper86_copies1607 a h).2.2.1
  have c51427 := (publicBatchWrapper86_copies1607 a h).2.2.2.1
  have c51428 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.1
  have e_835_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row835 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_835_1
  simp only [← c51426, ← c51427, ← c51428] at e_835_1
  have hr := e_835_1
  linear_combination hr

theorem publicBatchWrapper86_f16345 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 835 11) = a (.wire 86 55) * a (.virt 17076) := by
  have c51429 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.1
  have c51430 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.1
  have c51431 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.1
  have e_835_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row835 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_835_2
  simp only [← c51429, ← c51430, ← c51431] at e_835_2
  have hr := e_835_2
  linear_combination hr

theorem publicBatchWrapper86_f16346 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 835 15) = a (.wire 86 55) * a (.virt 17077) := by
  have c51432 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.1
  have c51433 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.2.1
  have c51434 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_835_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row835 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_835_3
  simp only [← c51432, ← c51433, ← c51434] at e_835_3
  have hr := e_835_3
  linear_combination hr

theorem publicBatchWrapper86_f16347 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 835 19) = a (.wire 86 55) * a (.virt 17078) := by
  have c51435 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c51436 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51437 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_835_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row835 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_835_4
  simp only [← c51435, ← c51436, ← c51437] at e_835_4
  have hr := e_835_4
  linear_combination hr

theorem publicBatchWrapper86_f16348 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 835 23) = a (.wire 86 55) * a (.virt 17079) := by
  have c51438 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51439 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51440 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_835_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row835 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_835_5
  simp only [← c51438, ← c51439, ← c51440] at e_835_5
  have hr := e_835_5
  linear_combination hr

theorem publicBatchWrapper86_f16349 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 835 27) = a (.wire 86 55) * a (.virt 17080) := by
  have c51441 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51442 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51443 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_835_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row835 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_835_6
  simp only [← c51441, ← c51442, ← c51443] at e_835_6
  have hr := e_835_6
  linear_combination hr

theorem publicBatchWrapper86_f16350 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 835 31) = a (.wire 86 55) * a (.virt 17081) := by
  have c51444 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51445 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51446 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_835_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row835 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_835_7
  simp only [← c51444, ← c51445, ← c51446] at e_835_7
  have hr := e_835_7
  linear_combination hr

theorem publicBatchWrapper86_f16351 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 835 35) = a (.wire 86 55) * a (.virt 17082) := by
  have c51447 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51448 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51449 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_835_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row835 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_835_8
  simp only [← c51447, ← c51448, ← c51449] at e_835_8
  have hr := e_835_8
  linear_combination hr

theorem publicBatchWrapper86_f16352 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 835 39) = a (.wire 86 55) * a (.virt 17083) := by
  have c51450 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51451 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51452 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_835_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row835 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_835_9
  simp only [← c51450, ← c51451, ← c51452] at e_835_9
  have hr := e_835_9
  linear_combination hr

theorem publicBatchWrapper86_f16353 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 835 43) = a (.wire 86 55) * a (.virt 17084) := by
  have c51453 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51454 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51455 := (publicBatchWrapper86_copies1607 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_835_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row835 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_835_10
  simp only [← c51453, ← c51454, ← c51455] at e_835_10
  have hr := e_835_10
  linear_combination hr

theorem publicBatchWrapper86_f16354 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 835 47) = a (.wire 86 55) * a (.virt 17085) := by
  have c51456 := (publicBatchWrapper86_copies1608 a h).1
  have c51457 := (publicBatchWrapper86_copies1608 a h).2.1
  have c51458 := (publicBatchWrapper86_copies1608 a h).2.2.1
  have e_835_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row835 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_835_11
  simp only [← c51456, ← c51457, ← c51458] at e_835_11
  have hr := e_835_11
  linear_combination hr

theorem publicBatchWrapper86_f16355 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 835 51) = a (.wire 86 55) * a (.virt 17086) := by
  have c51459 := (publicBatchWrapper86_copies1608 a h).2.2.2.1
  have c51460 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.1
  have c51461 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.1
  have e_835_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row835 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_835_12
  simp only [← c51459, ← c51460, ← c51461] at e_835_12
  have hr := e_835_12
  linear_combination hr

theorem publicBatchWrapper86_f16356 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 835 55) = a (.wire 86 55) * a (.virt 17087) := by
  have c51462 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.1
  have c51463 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.1
  have c51464 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.1
  have e_835_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row835 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_835_13
  simp only [← c51462, ← c51463, ← c51464] at e_835_13
  have hr := e_835_13
  linear_combination hr

theorem publicBatchWrapper86_f16357 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 835 59) = a (.wire 86 55) * a (.virt 17088) := by
  have c51465 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.2.1
  have c51466 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.2.2.1
  have c51467 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_835_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row835 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_835_14
  simp only [← c51465, ← c51466, ← c51467] at e_835_14
  have hr := e_835_14
  linear_combination hr

theorem publicBatchWrapper86_f16358 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 835 63) = a (.wire 86 55) * a (.virt 17089) := by
  have c51468 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51469 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51470 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_835_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row835 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_835_15
  simp only [← c51468, ← c51469, ← c51470] at e_835_15
  have hr := e_835_15
  linear_combination hr

theorem publicBatchWrapper86_f16359 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 835 67) = a (.wire 86 55) * a (.virt 17090) := by
  have c51471 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51472 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51473 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_835_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row835 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_835_16
  simp only [← c51471, ← c51472, ← c51473] at e_835_16
  have hr := e_835_16
  linear_combination hr

theorem publicBatchWrapper86_f16360 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 835 71) = a (.wire 86 55) * a (.virt 17091) := by
  have c51474 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51475 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51476 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_835_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row835 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_835_17
  simp only [← c51474, ← c51475, ← c51476] at e_835_17
  have hr := e_835_17
  linear_combination hr

theorem publicBatchWrapper86_f16361 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 835 75) = a (.wire 86 55) * a (.virt 17092) := by
  have c51477 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51478 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51479 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_835_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row835 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_835_18
  simp only [← c51477, ← c51478, ← c51479] at e_835_18
  have hr := e_835_18
  linear_combination hr

theorem publicBatchWrapper86_f16362 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 835 79) = a (.wire 86 55) * a (.virt 17093) := by
  have c51480 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51481 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51482 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_835_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row835 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_835_19
  simp only [← c51480, ← c51481, ← c51482] at e_835_19
  have hr := e_835_19
  linear_combination hr

theorem publicBatchWrapper86_f16363 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 836 3) = a (.wire 86 55) * a (.virt 17094) := by
  have c51483 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51484 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51485 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_836_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row836 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_836_0
  simp only [← c51483, ← c51484, ← c51485] at e_836_0
  have hr := e_836_0
  linear_combination hr

theorem publicBatchWrapper86_f16364 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 836 7) = a (.wire 86 55) * a (.virt 17095) := by
  have c51486 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51487 := (publicBatchWrapper86_copies1608 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c51488 := (publicBatchWrapper86_copies1609 a h).1
  have e_836_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row836 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_836_1
  simp only [← c51486, ← c51487, ← c51488] at e_836_1
  have hr := e_836_1
  linear_combination hr

theorem publicBatchWrapper86_f16365 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 836 11) = a (.wire 86 55) * a (.virt 17096) := by
  have c51489 := (publicBatchWrapper86_copies1609 a h).2.1
  have c51490 := (publicBatchWrapper86_copies1609 a h).2.2.1
  have c51491 := (publicBatchWrapper86_copies1609 a h).2.2.2.1
  have e_836_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row836 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_836_2
  simp only [← c51489, ← c51490, ← c51491] at e_836_2
  have hr := e_836_2
  linear_combination hr

theorem publicBatchWrapper86_f16366 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 836 15) = a (.wire 86 55) * a (.virt 17097) := by
  have c51492 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.1
  have c51493 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.1
  have c51494 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.1
  have e_836_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row836 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_836_3
  simp only [← c51492, ← c51493, ← c51494] at e_836_3
  have hr := e_836_3
  linear_combination hr

theorem publicBatchWrapper86_f16367 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 836 19) = a (.wire 86 55) * a (.virt 17098) := by
  have c51495 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.1
  have c51496 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.1
  have c51497 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.2.1
  have e_836_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row836 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_836_4
  simp only [← c51495, ← c51496, ← c51497] at e_836_4
  have hr := e_836_4
  linear_combination hr

theorem publicBatchWrapper86_f16368 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 836 23) = a (.wire 86 55) * a (.virt 17099) := by
  have c51498 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.2.2.1
  have c51499 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c51500 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_836_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row836 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_836_5
  simp only [← c51498, ← c51499, ← c51500] at e_836_5
  have hr := e_836_5
  linear_combination hr

theorem publicBatchWrapper86_f16369 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 836 27) = a (.wire 86 55) * a (.virt 17100) := by
  have c51501 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51502 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51503 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_836_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row836 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_836_6
  simp only [← c51501, ← c51502, ← c51503] at e_836_6
  have hr := e_836_6
  linear_combination hr

theorem publicBatchWrapper86_f16370 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 836 31) = a (.wire 86 55) * a (.virt 17101) := by
  have c51504 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51505 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51506 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_836_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row836 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_836_7
  simp only [← c51504, ← c51505, ← c51506] at e_836_7
  have hr := e_836_7
  linear_combination hr

theorem publicBatchWrapper86_f16371 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 836 35) = a (.wire 86 55) * a (.virt 17102) := by
  have c51507 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51508 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51509 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_836_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row836 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_836_8
  simp only [← c51507, ← c51508, ← c51509] at e_836_8
  have hr := e_836_8
  linear_combination hr

theorem publicBatchWrapper86_f16372 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 836 39) = a (.wire 86 55) * a (.virt 17103) := by
  have c51510 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51511 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51512 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_836_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row836 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_836_9
  simp only [← c51510, ← c51511, ← c51512] at e_836_9
  have hr := e_836_9
  linear_combination hr

theorem publicBatchWrapper86_f16373 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 836 43) = a (.wire 86 55) * a (.virt 17104) := by
  have c51513 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51514 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51515 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_836_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row836 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_836_10
  simp only [← c51513, ← c51514, ← c51515] at e_836_10
  have hr := e_836_10
  linear_combination hr

theorem publicBatchWrapper86_f16374 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 836 47) = a (.wire 86 55) * a (.virt 17105) := by
  have c51516 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51517 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51518 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_836_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row836 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_836_11
  simp only [← c51516, ← c51517, ← c51518] at e_836_11
  have hr := e_836_11
  linear_combination hr

theorem publicBatchWrapper86_f16375 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 836 51) = a (.wire 86 55) * a (.virt 17106) := by
  have c51519 := (publicBatchWrapper86_copies1609 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c51520 := (publicBatchWrapper86_copies1610 a h).1
  have c51521 := (publicBatchWrapper86_copies1610 a h).2.1
  have e_836_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row836 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_836_12
  simp only [← c51519, ← c51520, ← c51521] at e_836_12
  have hr := e_836_12
  linear_combination hr

theorem publicBatchWrapper86_f16376 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 836 55) = a (.wire 86 55) * a (.virt 17107) := by
  have c51522 := (publicBatchWrapper86_copies1610 a h).2.2.1
  have c51523 := (publicBatchWrapper86_copies1610 a h).2.2.2.1
  have c51524 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.1
  have e_836_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row836 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_836_13
  simp only [← c51522, ← c51523, ← c51524] at e_836_13
  have hr := e_836_13
  linear_combination hr

theorem publicBatchWrapper86_f16377 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 836 59) = a (.wire 86 55) * a (.virt 17108) := by
  have c51525 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.1
  have c51526 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.1
  have c51527 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.1
  have e_836_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row836 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_836_14
  simp only [← c51525, ← c51526, ← c51527] at e_836_14
  have hr := e_836_14
  linear_combination hr

theorem publicBatchWrapper86_f16378 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 836 63) = a (.wire 86 55) * a (.virt 17109) := by
  have c51528 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.1
  have c51529 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.2.1
  have c51530 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_836_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row836 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_836_15
  simp only [← c51528, ← c51529, ← c51530] at e_836_15
  have hr := e_836_15
  linear_combination hr

theorem publicBatchWrapper86_f16379 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 836 67) = a (.wire 86 55) * a (.virt 17110) := by
  have c51531 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c51532 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51533 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_836_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row836 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_836_16
  simp only [← c51531, ← c51532, ← c51533] at e_836_16
  have hr := e_836_16
  linear_combination hr

theorem publicBatchWrapper86_f16380 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 836 71) = a (.wire 86 55) * a (.virt 17111) := by
  have c51534 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51535 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51536 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_836_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row836 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_836_17
  simp only [← c51534, ← c51535, ← c51536] at e_836_17
  have hr := e_836_17
  linear_combination hr

theorem publicBatchWrapper86_f16381 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 836 75) = a (.wire 86 55) * a (.virt 17112) := by
  have c51537 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51538 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51539 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_836_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row836 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_836_18
  simp only [← c51537, ← c51538, ← c51539] at e_836_18
  have hr := e_836_18
  linear_combination hr

theorem publicBatchWrapper86_f16382 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 836 79) = a (.wire 86 55) * a (.virt 17113) := by
  have c51540 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51541 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51542 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_836_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row836 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_836_19
  simp only [← c51540, ← c51541, ← c51542] at e_836_19
  have hr := e_836_19
  linear_combination hr

theorem publicBatchWrapper86_f16383 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 837 3) = a (.wire 86 55) * a (.virt 17114) := by
  have c51543 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51544 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51545 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_837_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row837 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_837_0
  simp only [← c51543, ← c51544, ← c51545] at e_837_0
  have hr := e_837_0
  linear_combination hr

theorem publicBatchWrapper86_f16384 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 837 7) = a (.wire 86 55) * a (.virt 17115) := by
  have c51546 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51547 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51548 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_837_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row837 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_837_1
  simp only [← c51546, ← c51547, ← c51548] at e_837_1
  have hr := e_837_1
  linear_combination hr

theorem publicBatchWrapper86_f16385 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 837 11) = a (.wire 86 55) * a (.virt 17116) := by
  have c51549 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51550 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51551 := (publicBatchWrapper86_copies1610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_837_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row837 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_837_2
  simp only [← c51549, ← c51550, ← c51551] at e_837_2
  have hr := e_837_2
  linear_combination hr

theorem publicBatchWrapper86_f16386 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 837 15) = a (.wire 86 55) * a (.virt 17117) := by
  have c51552 := (publicBatchWrapper86_copies1611 a h).1
  have c51553 := (publicBatchWrapper86_copies1611 a h).2.1
  have c51554 := (publicBatchWrapper86_copies1611 a h).2.2.1
  have e_837_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row837 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_837_3
  simp only [← c51552, ← c51553, ← c51554] at e_837_3
  have hr := e_837_3
  linear_combination hr

theorem publicBatchWrapper86_f16387 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 837 19) = a (.wire 86 55) * a (.virt 17118) := by
  have c51555 := (publicBatchWrapper86_copies1611 a h).2.2.2.1
  have c51556 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.1
  have c51557 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.1
  have e_837_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row837 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_837_4
  simp only [← c51555, ← c51556, ← c51557] at e_837_4
  have hr := e_837_4
  linear_combination hr

theorem publicBatchWrapper86_f16388 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 837 23) = a (.wire 86 55) * a (.virt 17119) := by
  have c51558 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.1
  have c51559 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.1
  have c51560 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.1
  have e_837_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row837 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_837_5
  simp only [← c51558, ← c51559, ← c51560] at e_837_5
  have hr := e_837_5
  linear_combination hr

theorem publicBatchWrapper86_f16389 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 837 27) = a (.wire 86 55) * a (.virt 17120) := by
  have c51561 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.2.1
  have c51562 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.2.2.1
  have c51563 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_837_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row837 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_837_6
  simp only [← c51561, ← c51562, ← c51563] at e_837_6
  have hr := e_837_6
  linear_combination hr

theorem publicBatchWrapper86_f16390 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 837 31) = a (.wire 86 55) * a (.virt 17121) := by
  have c51564 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51565 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51566 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_837_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row837 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_837_7
  simp only [← c51564, ← c51565, ← c51566] at e_837_7
  have hr := e_837_7
  linear_combination hr

theorem publicBatchWrapper86_f16391 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 837 35) = a (.wire 86 55) * a (.virt 17122) := by
  have c51567 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51568 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51569 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_837_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row837 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_837_8
  simp only [← c51567, ← c51568, ← c51569] at e_837_8
  have hr := e_837_8
  linear_combination hr

theorem publicBatchWrapper86_f16392 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 837 39) = a (.wire 86 55) * a (.virt 17123) := by
  have c51570 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51571 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51572 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_837_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row837 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_837_9
  simp only [← c51570, ← c51571, ← c51572] at e_837_9
  have hr := e_837_9
  linear_combination hr

theorem publicBatchWrapper86_f16393 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 837 43) = a (.wire 86 55) * a (.virt 17124) := by
  have c51573 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51574 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51575 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_837_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row837 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_837_10
  simp only [← c51573, ← c51574, ← c51575] at e_837_10
  have hr := e_837_10
  linear_combination hr

theorem publicBatchWrapper86_f16394 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 837 47) = a (.wire 86 55) * a (.virt 17125) := by
  have c51576 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51577 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51578 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_837_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row837 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_837_11
  simp only [← c51576, ← c51577, ← c51578] at e_837_11
  have hr := e_837_11
  linear_combination hr

theorem publicBatchWrapper86_f16395 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 837 51) = a (.wire 86 55) * a (.virt 17126) := by
  have c51579 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51580 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51581 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_837_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row837 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_837_12
  simp only [← c51579, ← c51580, ← c51581] at e_837_12
  have hr := e_837_12
  linear_combination hr

theorem publicBatchWrapper86_f16396 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 837 55) = a (.wire 86 55) * a (.virt 17127) := by
  have c51582 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51583 := (publicBatchWrapper86_copies1611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c51584 := (publicBatchWrapper86_copies1612 a h).1
  have e_837_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row837 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_837_13
  simp only [← c51582, ← c51583, ← c51584] at e_837_13
  have hr := e_837_13
  linear_combination hr

theorem publicBatchWrapper86_f16397 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 837 59) = a (.wire 86 55) * a (.virt 17128) := by
  have c51585 := (publicBatchWrapper86_copies1612 a h).2.1
  have c51586 := (publicBatchWrapper86_copies1612 a h).2.2.1
  have c51587 := (publicBatchWrapper86_copies1612 a h).2.2.2.1
  have e_837_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row837 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_837_14
  simp only [← c51585, ← c51586, ← c51587] at e_837_14
  have hr := e_837_14
  linear_combination hr

theorem publicBatchWrapper86_f16398 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 837 63) = a (.wire 86 55) * a (.virt 17129) := by
  have c51588 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.1
  have c51589 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.1
  have c51590 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.1
  have e_837_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row837 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_837_15
  simp only [← c51588, ← c51589, ← c51590] at e_837_15
  have hr := e_837_15
  linear_combination hr

theorem publicBatchWrapper86_f16399 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 837 67) = a (.wire 86 55) * a (.virt 17130) := by
  have c51591 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.1
  have c51592 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.1
  have c51593 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.2.1
  have e_837_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row837 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_837_16
  simp only [← c51591, ← c51592, ← c51593] at e_837_16
  have hr := e_837_16
  linear_combination hr

theorem publicBatchWrapper86_f16400 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 837 71) = a (.wire 86 55) * a (.virt 17131) := by
  have c51594 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.2.2.1
  have c51595 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c51596 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_837_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row837 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_837_17
  simp only [← c51594, ← c51595, ← c51596] at e_837_17
  have hr := e_837_17
  linear_combination hr

theorem publicBatchWrapper86_f16401 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 837 75) = a (.wire 86 55) * a (.virt 17132) := by
  have c51597 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51598 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51599 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_837_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row837 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_837_18
  simp only [← c51597, ← c51598, ← c51599] at e_837_18
  have hr := e_837_18
  linear_combination hr

theorem publicBatchWrapper86_f16402 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 837 79) = a (.wire 86 55) * a (.virt 17133) := by
  have c51600 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51601 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51602 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_837_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row837 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_837_19
  simp only [← c51600, ← c51601, ← c51602] at e_837_19
  have hr := e_837_19
  linear_combination hr

theorem publicBatchWrapper86_f16403 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 838 3) = a (.wire 86 55) * a (.virt 17134) := by
  have c51603 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51604 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51605 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_838_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row838 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_838_0
  simp only [← c51603, ← c51604, ← c51605] at e_838_0
  have hr := e_838_0
  linear_combination hr

theorem publicBatchWrapper86_f16404 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 838 7) = a (.wire 86 55) * a (.virt 17135) := by
  have c51606 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51607 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51608 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_838_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row838 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_838_1
  simp only [← c51606, ← c51607, ← c51608] at e_838_1
  have hr := e_838_1
  linear_combination hr

theorem publicBatchWrapper86_f16405 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 838 11) = a (.wire 86 55) * a (.virt 17136) := by
  have c51609 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51610 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51611 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_838_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row838 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_838_2
  simp only [← c51609, ← c51610, ← c51611] at e_838_2
  have hr := e_838_2
  linear_combination hr

theorem publicBatchWrapper86_f16406 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 838 15) = a (.wire 86 55) * a (.virt 17137) := by
  have c51612 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51613 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51614 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_838_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row838 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_838_3
  simp only [← c51612, ← c51613, ← c51614] at e_838_3
  have hr := e_838_3
  linear_combination hr

theorem publicBatchWrapper86_f16407 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 838 19) = a (.wire 86 55) * a (.virt 17138) := by
  have c51615 := (publicBatchWrapper86_copies1612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c51616 := (publicBatchWrapper86_copies1613 a h).1
  have c51617 := (publicBatchWrapper86_copies1613 a h).2.1
  have e_838_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row838 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_838_4
  simp only [← c51615, ← c51616, ← c51617] at e_838_4
  have hr := e_838_4
  linear_combination hr

theorem publicBatchWrapper86_f16408 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 838 23) = a (.wire 86 55) * a (.virt 17139) := by
  have c51618 := (publicBatchWrapper86_copies1613 a h).2.2.1
  have c51619 := (publicBatchWrapper86_copies1613 a h).2.2.2.1
  have c51620 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.1
  have e_838_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row838 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_838_5
  simp only [← c51618, ← c51619, ← c51620] at e_838_5
  have hr := e_838_5
  linear_combination hr

theorem publicBatchWrapper86_f16409 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 838 27) = a (.wire 86 55) * a (.virt 17140) := by
  have c51621 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.1
  have c51622 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.1
  have c51623 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.1
  have e_838_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row838 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_838_6
  simp only [← c51621, ← c51622, ← c51623] at e_838_6
  have hr := e_838_6
  linear_combination hr

theorem publicBatchWrapper86_f16410 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 838 31) = a (.wire 86 55) * a (.virt 17141) := by
  have c51624 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.1
  have c51625 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.2.1
  have c51626 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_838_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row838 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_838_7
  simp only [← c51624, ← c51625, ← c51626] at e_838_7
  have hr := e_838_7
  linear_combination hr

theorem publicBatchWrapper86_f16411 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 838 35) = a (.wire 86 55) * a (.virt 17142) := by
  have c51627 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c51628 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51629 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_838_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row838 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_838_8
  simp only [← c51627, ← c51628, ← c51629] at e_838_8
  have hr := e_838_8
  linear_combination hr

theorem publicBatchWrapper86_f16412 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 838 39) = a (.wire 86 55) * a (.virt 17143) := by
  have c51630 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51631 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51632 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_838_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row838 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_838_9
  simp only [← c51630, ← c51631, ← c51632] at e_838_9
  have hr := e_838_9
  linear_combination hr

theorem publicBatchWrapper86_f16413 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 838 43) = a (.wire 86 55) * a (.virt 17144) := by
  have c51633 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51634 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51635 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_838_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row838 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_838_10
  simp only [← c51633, ← c51634, ← c51635] at e_838_10
  have hr := e_838_10
  linear_combination hr

theorem publicBatchWrapper86_f16414 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 838 47) = a (.wire 86 55) * a (.virt 17145) := by
  have c51636 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51637 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51638 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_838_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row838 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_838_11
  simp only [← c51636, ← c51637, ← c51638] at e_838_11
  have hr := e_838_11
  linear_combination hr

theorem publicBatchWrapper86_f16415 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 838 51) = a (.wire 86 55) * a (.virt 17146) := by
  have c51639 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51640 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51641 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_838_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row838 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_838_12
  simp only [← c51639, ← c51640, ← c51641] at e_838_12
  have hr := e_838_12
  linear_combination hr

theorem publicBatchWrapper86_f16416 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 838 55) = a (.wire 86 55) * a (.virt 17147) := by
  have c51642 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51643 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51644 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_838_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row838 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_838_13
  simp only [← c51642, ← c51643, ← c51644] at e_838_13
  have hr := e_838_13
  linear_combination hr

theorem publicBatchWrapper86_f16417 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 838 59) = a (.wire 86 55) * a (.virt 17148) := by
  have c51645 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51646 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51647 := (publicBatchWrapper86_copies1613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_838_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row838 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_838_14
  simp only [← c51645, ← c51646, ← c51647] at e_838_14
  have hr := e_838_14
  linear_combination hr

theorem publicBatchWrapper86_f16418 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 838 63) = a (.wire 86 55) * a (.virt 17149) := by
  have c51648 := (publicBatchWrapper86_copies1614 a h).1
  have c51649 := (publicBatchWrapper86_copies1614 a h).2.1
  have c51650 := (publicBatchWrapper86_copies1614 a h).2.2.1
  have e_838_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row838 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_838_15
  simp only [← c51648, ← c51649, ← c51650] at e_838_15
  have hr := e_838_15
  linear_combination hr

theorem publicBatchWrapper86_f16419 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 838 67) = a (.wire 86 55) * a (.virt 17150) := by
  have c51651 := (publicBatchWrapper86_copies1614 a h).2.2.2.1
  have c51652 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.1
  have c51653 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.1
  have e_838_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row838 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_838_16
  simp only [← c51651, ← c51652, ← c51653] at e_838_16
  have hr := e_838_16
  linear_combination hr

theorem publicBatchWrapper86_f16420 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 838 71) = a (.wire 86 55) * a (.virt 17151) := by
  have c51654 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.1
  have c51655 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.1
  have c51656 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.1
  have e_838_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row838 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_838_17
  simp only [← c51654, ← c51655, ← c51656] at e_838_17
  have hr := e_838_17
  linear_combination hr

theorem publicBatchWrapper86_f16421 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 838 75) = a (.wire 86 55) * a (.virt 17152) := by
  have c51657 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.2.1
  have c51658 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.2.2.1
  have c51659 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_838_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row838 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_838_18
  simp only [← c51657, ← c51658, ← c51659] at e_838_18
  have hr := e_838_18
  linear_combination hr

theorem publicBatchWrapper86_f16422 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 838 79) = a (.wire 86 55) * a (.virt 17153) := by
  have c51660 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51661 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51662 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_838_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row838 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_838_19
  simp only [← c51660, ← c51661, ← c51662] at e_838_19
  have hr := e_838_19
  linear_combination hr

theorem publicBatchWrapper86_f16423 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 839 3) = a (.wire 86 55) * a (.virt 17154) := by
  have c51663 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51664 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51665 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_839_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row839 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_839_0
  simp only [← c51663, ← c51664, ← c51665] at e_839_0
  have hr := e_839_0
  linear_combination hr

theorem publicBatchWrapper86_f16424 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 839 7) = a (.wire 86 55) * a (.virt 17155) := by
  have c51666 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51667 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51668 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_839_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row839 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_839_1
  simp only [← c51666, ← c51667, ← c51668] at e_839_1
  have hr := e_839_1
  linear_combination hr

theorem publicBatchWrapper86_f16425 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 839 11) = a (.wire 86 55) * a (.virt 17156) := by
  have c51669 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51670 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51671 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_839_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row839 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_839_2
  simp only [← c51669, ← c51670, ← c51671] at e_839_2
  have hr := e_839_2
  linear_combination hr

theorem publicBatchWrapper86_f16426 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 839 15) = a (.wire 86 55) * a (.virt 17157) := by
  have c51672 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51673 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51674 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_839_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row839 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_839_3
  simp only [← c51672, ← c51673, ← c51674] at e_839_3
  have hr := e_839_3
  linear_combination hr

theorem publicBatchWrapper86_f16427 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 839 19) = a (.wire 86 55) * a (.virt 17158) := by
  have c51675 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51676 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51677 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_839_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row839 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_839_4
  simp only [← c51675, ← c51676, ← c51677] at e_839_4
  have hr := e_839_4
  linear_combination hr

theorem publicBatchWrapper86_f16428 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 839 23) = a (.wire 86 55) * a (.virt 17159) := by
  have c51678 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51679 := (publicBatchWrapper86_copies1614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c51680 := (publicBatchWrapper86_copies1615 a h).1
  have e_839_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row839 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_839_5
  simp only [← c51678, ← c51679, ← c51680] at e_839_5
  have hr := e_839_5
  linear_combination hr

theorem publicBatchWrapper86_f16429 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 839 27) = a (.wire 86 55) * a (.virt 17160) := by
  have c51681 := (publicBatchWrapper86_copies1615 a h).2.1
  have c51682 := (publicBatchWrapper86_copies1615 a h).2.2.1
  have c51683 := (publicBatchWrapper86_copies1615 a h).2.2.2.1
  have e_839_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row839 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_839_6
  simp only [← c51681, ← c51682, ← c51683] at e_839_6
  have hr := e_839_6
  linear_combination hr

theorem publicBatchWrapper86_f16430 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 839 31) = a (.wire 86 55) * a (.virt 17161) := by
  have c51684 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.1
  have c51685 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.1
  have c51686 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.1
  have e_839_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row839 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_839_7
  simp only [← c51684, ← c51685, ← c51686] at e_839_7
  have hr := e_839_7
  linear_combination hr

theorem publicBatchWrapper86_f16431 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 839 35) = a (.wire 86 55) * a (.virt 17162) := by
  have c51687 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.1
  have c51688 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.1
  have c51689 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.2.1
  have e_839_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row839 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_839_8
  simp only [← c51687, ← c51688, ← c51689] at e_839_8
  have hr := e_839_8
  linear_combination hr

theorem publicBatchWrapper86_f16432 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 839 39) = a (.wire 86 55) * a (.virt 17163) := by
  have c51690 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.2.2.1
  have c51691 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c51692 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_839_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row839 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_839_9
  simp only [← c51690, ← c51691, ← c51692] at e_839_9
  have hr := e_839_9
  linear_combination hr

theorem publicBatchWrapper86_f16433 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 839 43) = a (.wire 86 55) * a (.virt 17164) := by
  have c51693 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51694 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51695 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_839_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row839 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_839_10
  simp only [← c51693, ← c51694, ← c51695] at e_839_10
  have hr := e_839_10
  linear_combination hr

theorem publicBatchWrapper86_f16434 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 839 47) = a (.wire 86 55) * a (.virt 17165) := by
  have c51696 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51697 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51698 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_839_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row839 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_839_11
  simp only [← c51696, ← c51697, ← c51698] at e_839_11
  have hr := e_839_11
  linear_combination hr

theorem publicBatchWrapper86_f16435 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 839 51) = a (.wire 86 55) * a (.virt 17166) := by
  have c51699 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51700 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51701 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_839_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row839 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_839_12
  simp only [← c51699, ← c51700, ← c51701] at e_839_12
  have hr := e_839_12
  linear_combination hr

theorem publicBatchWrapper86_f16436 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 839 55) = a (.wire 86 55) * a (.virt 17167) := by
  have c51702 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51703 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51704 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_839_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row839 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_839_13
  simp only [← c51702, ← c51703, ← c51704] at e_839_13
  have hr := e_839_13
  linear_combination hr

theorem publicBatchWrapper86_f16437 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 839 59) = a (.wire 86 55) * a (.virt 17168) := by
  have c51705 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51706 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51707 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_839_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row839 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_839_14
  simp only [← c51705, ← c51706, ← c51707] at e_839_14
  have hr := e_839_14
  linear_combination hr

theorem publicBatchWrapper86_f16438 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 839 63) = a (.wire 86 55) * a (.virt 17169) := by
  have c51708 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51709 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51710 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_839_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row839 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_839_15
  simp only [← c51708, ← c51709, ← c51710] at e_839_15
  have hr := e_839_15
  linear_combination hr

theorem publicBatchWrapper86_f16439 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 839 67) = a (.wire 1 35) * a (.virt 168) := by
  have c51711 := (publicBatchWrapper86_copies1615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c51712 := (publicBatchWrapper86_copies1616 a h).1
  have c51713 := (publicBatchWrapper86_copies1616 a h).2.1
  have e_839_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row839 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_839_16
  simp only [← c51711, ← c51712, ← c51713] at e_839_16
  have hr := e_839_16
  linear_combination hr

theorem publicBatchWrapper86_f16440 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 839 71) = a (.wire 1 35) * a (.virt 169) := by
  have c51714 := (publicBatchWrapper86_copies1616 a h).2.2.1
  have c51715 := (publicBatchWrapper86_copies1616 a h).2.2.2.1
  have c51716 := (publicBatchWrapper86_copies1616 a h).2.2.2.2.1
  have e_839_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row839 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_839_17
  simp only [← c51714, ← c51715, ← c51716] at e_839_17
  have hr := e_839_17
  linear_combination hr

theorem publicBatchWrapper86_f16441 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 839 75) = a (.wire 1 35) * a (.virt 170) := by
  have c51717 := (publicBatchWrapper86_copies1616 a h).2.2.2.2.2.1
  have c51718 := (publicBatchWrapper86_copies1616 a h).2.2.2.2.2.2.1
  have c51719 := (publicBatchWrapper86_copies1616 a h).2.2.2.2.2.2.2.1
  have e_839_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row839 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_839_18
  simp only [← c51717, ← c51718, ← c51719] at e_839_18
  have hr := e_839_18
  linear_combination hr

theorem publicBatchWrapper86_f16442 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 839 79) = a (.wire 1 35) * a (.virt 171) := by
  have c51720 := (publicBatchWrapper86_copies1616 a h).2.2.2.2.2.2.2.2.1
  have c51721 := (publicBatchWrapper86_copies1616 a h).2.2.2.2.2.2.2.2.2.1
  have c51722 := (publicBatchWrapper86_copies1616 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_839_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row839 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_839_19
  simp only [← c51720, ← c51721, ← c51722] at e_839_19
  have hr := e_839_19
  linear_combination hr

theorem publicBatchWrapper86_f16443 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 840 3) = a (.wire 1 35) * a (.virt 172) := by
  have c51723 := (publicBatchWrapper86_copies1616 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c51724 := (publicBatchWrapper86_copies1616 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51725 := (publicBatchWrapper86_copies1616 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_840_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row840 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_840_0
  simp only [← c51723, ← c51724, ← c51725] at e_840_0
  have hr := e_840_0
  linear_combination hr

theorem publicBatchWrapper86_f16444 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 840 7) = a (.wire 1 35) * a (.virt 173) := by
  have c51726 := (publicBatchWrapper86_copies1616 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51727 := (publicBatchWrapper86_copies1616 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51728 := (publicBatchWrapper86_copies1616 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_840_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row840 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_840_1
  simp only [← c51726, ← c51727, ← c51728] at e_840_1
  have hr := e_840_1
  linear_combination hr

theorem publicBatchWrapper86_f16445 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 840 11) = a (.wire 1 35) * a (.virt 174) := by
  have c51729 := (publicBatchWrapper86_copies1616 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51730 := (publicBatchWrapper86_copies1616 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51731 := (publicBatchWrapper86_copies1616 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_840_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row840 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_840_2
  simp only [← c51729, ← c51730, ← c51731] at e_840_2
  have hr := e_840_2
  linear_combination hr

theorem publicBatchWrapper86_f16446 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 840 15) = a (.wire 1 35) * a (.virt 175) := by
  have c51732 := (publicBatchWrapper86_copies1616 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51733 := (publicBatchWrapper86_copies1616 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51734 := (publicBatchWrapper86_copies1616 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_840_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row840 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_840_3
  simp only [← c51732, ← c51733, ← c51734] at e_840_3
  have hr := e_840_3
  linear_combination hr

theorem publicBatchWrapper86_f16447 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 840 19) = a (.wire 1 35) * a (.virt 176) := by
  have c51735 := (publicBatchWrapper86_copies1616 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51736 := (publicBatchWrapper86_copies1616 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51737 := (publicBatchWrapper86_copies1616 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_840_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row840 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_840_4
  simp only [← c51735, ← c51736, ← c51737] at e_840_4
  have hr := e_840_4
  linear_combination hr

theorem publicBatchWrapper86_f16448 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 840 23) = a (.wire 1 35) * a (.virt 177) := by
  have c51738 := (publicBatchWrapper86_copies1616 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51739 := (publicBatchWrapper86_copies1616 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51740 := (publicBatchWrapper86_copies1616 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_840_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row840 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_840_5
  simp only [← c51738, ← c51739, ← c51740] at e_840_5
  have hr := e_840_5
  linear_combination hr

theorem publicBatchWrapper86_f16449 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 840 27) = a (.wire 1 35) * a (.virt 178) := by
  have c51741 := (publicBatchWrapper86_copies1616 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51742 := (publicBatchWrapper86_copies1616 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51743 := (publicBatchWrapper86_copies1616 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_840_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row840 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_840_6
  simp only [← c51741, ← c51742, ← c51743] at e_840_6
  have hr := e_840_6
  linear_combination hr

theorem publicBatchWrapper86_f16450 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 840 31) = a (.wire 1 35) * a (.virt 179) := by
  have c51744 := (publicBatchWrapper86_copies1617 a h).1
  have c51745 := (publicBatchWrapper86_copies1617 a h).2.1
  have c51746 := (publicBatchWrapper86_copies1617 a h).2.2.1
  have e_840_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row840 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_840_7
  simp only [← c51744, ← c51745, ← c51746] at e_840_7
  have hr := e_840_7
  linear_combination hr

theorem publicBatchWrapper86_f16451 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 840 35) = a (.wire 1 35) * a (.virt 180) := by
  have c51747 := (publicBatchWrapper86_copies1617 a h).2.2.2.1
  have c51748 := (publicBatchWrapper86_copies1617 a h).2.2.2.2.1
  have c51749 := (publicBatchWrapper86_copies1617 a h).2.2.2.2.2.1
  have e_840_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row840 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_840_8
  simp only [← c51747, ← c51748, ← c51749] at e_840_8
  have hr := e_840_8
  linear_combination hr

theorem publicBatchWrapper86_f16452 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 840 39) = a (.wire 1 35) * a (.virt 181) := by
  have c51750 := (publicBatchWrapper86_copies1617 a h).2.2.2.2.2.2.1
  have c51751 := (publicBatchWrapper86_copies1617 a h).2.2.2.2.2.2.2.1
  have c51752 := (publicBatchWrapper86_copies1617 a h).2.2.2.2.2.2.2.2.1
  have e_840_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row840 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_840_9
  simp only [← c51750, ← c51751, ← c51752] at e_840_9
  have hr := e_840_9
  linear_combination hr

theorem publicBatchWrapper86_f16453 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 840 43) = a (.wire 1 35) * a (.virt 182) := by
  have c51753 := (publicBatchWrapper86_copies1617 a h).2.2.2.2.2.2.2.2.2.1
  have c51754 := (publicBatchWrapper86_copies1617 a h).2.2.2.2.2.2.2.2.2.2.1
  have c51755 := (publicBatchWrapper86_copies1617 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_840_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row840 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_840_10
  simp only [← c51753, ← c51754, ← c51755] at e_840_10
  have hr := e_840_10
  linear_combination hr

theorem publicBatchWrapper86_f16454 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 840 47) = a (.wire 1 35) * a (.virt 183) := by
  have c51756 := (publicBatchWrapper86_copies1617 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51757 := (publicBatchWrapper86_copies1617 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51758 := (publicBatchWrapper86_copies1617 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_840_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row840 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_840_11
  simp only [← c51756, ← c51757, ← c51758] at e_840_11
  have hr := e_840_11
  linear_combination hr

theorem publicBatchWrapper86_f16455 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 840 51) = a (.wire 1 35) * a (.virt 184) := by
  have c51759 := (publicBatchWrapper86_copies1617 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51760 := (publicBatchWrapper86_copies1617 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51761 := (publicBatchWrapper86_copies1617 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_840_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row840 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_840_12
  simp only [← c51759, ← c51760, ← c51761] at e_840_12
  have hr := e_840_12
  linear_combination hr

theorem publicBatchWrapper86_f16456 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 840 55) = a (.wire 1 35) * a (.virt 185) := by
  have c51762 := (publicBatchWrapper86_copies1617 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51763 := (publicBatchWrapper86_copies1617 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51764 := (publicBatchWrapper86_copies1617 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_840_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row840 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_840_13
  simp only [← c51762, ← c51763, ← c51764] at e_840_13
  have hr := e_840_13
  linear_combination hr

theorem publicBatchWrapper86_f16457 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 840 59) = a (.wire 1 35) * a (.virt 186) := by
  have c51765 := (publicBatchWrapper86_copies1617 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51766 := (publicBatchWrapper86_copies1617 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51767 := (publicBatchWrapper86_copies1617 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_840_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row840 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_840_14
  simp only [← c51765, ← c51766, ← c51767] at e_840_14
  have hr := e_840_14
  linear_combination hr

theorem publicBatchWrapper86_f16458 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 840 63) = a (.wire 1 35) * a (.virt 187) := by
  have c51768 := (publicBatchWrapper86_copies1617 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51769 := (publicBatchWrapper86_copies1617 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51770 := (publicBatchWrapper86_copies1617 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_840_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row840 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_840_15
  simp only [← c51768, ← c51769, ← c51770] at e_840_15
  have hr := e_840_15
  linear_combination hr

theorem publicBatchWrapper86_f16459 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 840 67) = a (.wire 1 35) * a (.virt 188) := by
  have c51771 := (publicBatchWrapper86_copies1617 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51772 := (publicBatchWrapper86_copies1617 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51773 := (publicBatchWrapper86_copies1617 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_840_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row840 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_840_16
  simp only [← c51771, ← c51772, ← c51773] at e_840_16
  have hr := e_840_16
  linear_combination hr

theorem publicBatchWrapper86_f16460 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 840 71) = a (.wire 1 35) * a (.virt 189) := by
  have c51774 := (publicBatchWrapper86_copies1617 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51775 := (publicBatchWrapper86_copies1617 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c51776 := (publicBatchWrapper86_copies1618 a h).1
  have e_840_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row840 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_840_17
  simp only [← c51774, ← c51775, ← c51776] at e_840_17
  have hr := e_840_17
  linear_combination hr

theorem publicBatchWrapper86_f16461 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 840 75) = a (.wire 1 35) * a (.virt 190) := by
  have c51777 := (publicBatchWrapper86_copies1618 a h).2.1
  have c51778 := (publicBatchWrapper86_copies1618 a h).2.2.1
  have c51779 := (publicBatchWrapper86_copies1618 a h).2.2.2.1
  have e_840_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row840 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_840_18
  simp only [← c51777, ← c51778, ← c51779] at e_840_18
  have hr := e_840_18
  linear_combination hr

theorem publicBatchWrapper86_f16462 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 840 79) = a (.wire 1 35) * a (.virt 191) := by
  have c51780 := (publicBatchWrapper86_copies1618 a h).2.2.2.2.1
  have c51781 := (publicBatchWrapper86_copies1618 a h).2.2.2.2.2.1
  have c51782 := (publicBatchWrapper86_copies1618 a h).2.2.2.2.2.2.1
  have e_840_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row840 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_840_19
  simp only [← c51780, ← c51781, ← c51782] at e_840_19
  have hr := e_840_19
  linear_combination hr

theorem publicBatchWrapper86_f16463 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 841 3) = a (.wire 1 35) * a (.virt 192) := by
  have c51783 := (publicBatchWrapper86_copies1618 a h).2.2.2.2.2.2.2.1
  have c51784 := (publicBatchWrapper86_copies1618 a h).2.2.2.2.2.2.2.2.1
  have c51785 := (publicBatchWrapper86_copies1618 a h).2.2.2.2.2.2.2.2.2.1
  have e_841_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row841 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_841_0
  simp only [← c51783, ← c51784, ← c51785] at e_841_0
  have hr := e_841_0
  linear_combination hr

theorem publicBatchWrapper86_f16464 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 841 7) = a (.wire 1 35) * a (.virt 193) := by
  have c51786 := (publicBatchWrapper86_copies1618 a h).2.2.2.2.2.2.2.2.2.2.1
  have c51787 := (publicBatchWrapper86_copies1618 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c51788 := (publicBatchWrapper86_copies1618 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_841_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row841 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_841_1
  simp only [← c51786, ← c51787, ← c51788] at e_841_1
  have hr := e_841_1
  linear_combination hr

theorem publicBatchWrapper86_f16465 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 841 11) = a (.wire 1 35) * a (.virt 194) := by
  have c51789 := (publicBatchWrapper86_copies1618 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51790 := (publicBatchWrapper86_copies1618 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51791 := (publicBatchWrapper86_copies1618 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_841_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row841 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_841_2
  simp only [← c51789, ← c51790, ← c51791] at e_841_2
  have hr := e_841_2
  linear_combination hr

theorem publicBatchWrapper86_f16466 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 841 15) = a (.wire 1 35) * a (.virt 195) := by
  have c51792 := (publicBatchWrapper86_copies1618 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51793 := (publicBatchWrapper86_copies1618 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51794 := (publicBatchWrapper86_copies1618 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_841_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row841 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_841_3
  simp only [← c51792, ← c51793, ← c51794] at e_841_3
  have hr := e_841_3
  linear_combination hr

theorem publicBatchWrapper86_f16467 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 841 19) = a (.wire 1 35) * a (.virt 196) := by
  have c51795 := (publicBatchWrapper86_copies1618 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51796 := (publicBatchWrapper86_copies1618 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51797 := (publicBatchWrapper86_copies1618 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_841_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row841 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_841_4
  simp only [← c51795, ← c51796, ← c51797] at e_841_4
  have hr := e_841_4
  linear_combination hr

theorem publicBatchWrapper86_f16468 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 841 23) = a (.wire 1 35) * a (.virt 197) := by
  have c51798 := (publicBatchWrapper86_copies1618 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51799 := (publicBatchWrapper86_copies1618 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51800 := (publicBatchWrapper86_copies1618 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_841_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row841 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_841_5
  simp only [← c51798, ← c51799, ← c51800] at e_841_5
  have hr := e_841_5
  linear_combination hr

theorem publicBatchWrapper86_f16469 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 841 27) = a (.wire 1 35) * a (.virt 198) := by
  have c51801 := (publicBatchWrapper86_copies1618 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51802 := (publicBatchWrapper86_copies1618 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51803 := (publicBatchWrapper86_copies1618 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_841_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row841 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_841_6
  simp only [← c51801, ← c51802, ← c51803] at e_841_6
  have hr := e_841_6
  linear_combination hr

theorem publicBatchWrapper86_f16470 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 841 31) = a (.wire 1 35) * a (.virt 199) := by
  have c51804 := (publicBatchWrapper86_copies1618 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51805 := (publicBatchWrapper86_copies1618 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51806 := (publicBatchWrapper86_copies1618 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_841_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row841 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_841_7
  simp only [← c51804, ← c51805, ← c51806] at e_841_7
  have hr := e_841_7
  linear_combination hr

theorem publicBatchWrapper86_f16471 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 841 35) = a (.wire 1 71) * a (.virt 370) := by
  have c51807 := (publicBatchWrapper86_copies1618 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c51808 := (publicBatchWrapper86_copies1619 a h).1
  have c51809 := (publicBatchWrapper86_copies1619 a h).2.1
  have e_841_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row841 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_841_8
  simp only [← c51807, ← c51808, ← c51809] at e_841_8
  have hr := e_841_8
  linear_combination hr

theorem publicBatchWrapper86_f16472 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 841 39) = a (.wire 1 71) * a (.virt 371) := by
  have c51810 := (publicBatchWrapper86_copies1619 a h).2.2.1
  have c51811 := (publicBatchWrapper86_copies1619 a h).2.2.2.1
  have c51812 := (publicBatchWrapper86_copies1619 a h).2.2.2.2.1
  have e_841_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row841 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_841_9
  simp only [← c51810, ← c51811, ← c51812] at e_841_9
  have hr := e_841_9
  linear_combination hr

theorem publicBatchWrapper86_f16473 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 841 43) = a (.wire 1 71) * a (.virt 372) := by
  have c51813 := (publicBatchWrapper86_copies1619 a h).2.2.2.2.2.1
  have c51814 := (publicBatchWrapper86_copies1619 a h).2.2.2.2.2.2.1
  have c51815 := (publicBatchWrapper86_copies1619 a h).2.2.2.2.2.2.2.1
  have e_841_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row841 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_841_10
  simp only [← c51813, ← c51814, ← c51815] at e_841_10
  have hr := e_841_10
  linear_combination hr

theorem publicBatchWrapper86_f16474 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 841 47) = a (.wire 1 71) * a (.virt 373) := by
  have c51816 := (publicBatchWrapper86_copies1619 a h).2.2.2.2.2.2.2.2.1
  have c51817 := (publicBatchWrapper86_copies1619 a h).2.2.2.2.2.2.2.2.2.1
  have c51818 := (publicBatchWrapper86_copies1619 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_841_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row841 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_841_11
  simp only [← c51816, ← c51817, ← c51818] at e_841_11
  have hr := e_841_11
  linear_combination hr

theorem publicBatchWrapper86_f16475 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 841 51) = a (.wire 1 71) * a (.virt 374) := by
  have c51819 := (publicBatchWrapper86_copies1619 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c51820 := (publicBatchWrapper86_copies1619 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51821 := (publicBatchWrapper86_copies1619 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_841_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row841 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_841_12
  simp only [← c51819, ← c51820, ← c51821] at e_841_12
  have hr := e_841_12
  linear_combination hr

theorem publicBatchWrapper86_f16476 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 841 55) = a (.wire 1 71) * a (.virt 375) := by
  have c51822 := (publicBatchWrapper86_copies1619 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51823 := (publicBatchWrapper86_copies1619 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51824 := (publicBatchWrapper86_copies1619 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_841_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row841 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_841_13
  simp only [← c51822, ← c51823, ← c51824] at e_841_13
  have hr := e_841_13
  linear_combination hr

theorem publicBatchWrapper86_f16477 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 841 59) = a (.wire 1 71) * a (.virt 376) := by
  have c51825 := (publicBatchWrapper86_copies1619 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51826 := (publicBatchWrapper86_copies1619 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51827 := (publicBatchWrapper86_copies1619 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_841_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row841 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_841_14
  simp only [← c51825, ← c51826, ← c51827] at e_841_14
  have hr := e_841_14
  linear_combination hr

theorem publicBatchWrapper86_f16478 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 841 63) = a (.wire 1 71) * a (.virt 377) := by
  have c51828 := (publicBatchWrapper86_copies1619 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51829 := (publicBatchWrapper86_copies1619 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51830 := (publicBatchWrapper86_copies1619 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_841_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row841 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_841_15
  simp only [← c51828, ← c51829, ← c51830] at e_841_15
  have hr := e_841_15
  linear_combination hr

theorem publicBatchWrapper86_f16479 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 841 67) = a (.wire 1 71) * a (.virt 378) := by
  have c51831 := (publicBatchWrapper86_copies1619 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51832 := (publicBatchWrapper86_copies1619 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51833 := (publicBatchWrapper86_copies1619 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_841_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row841 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_841_16
  simp only [← c51831, ← c51832, ← c51833] at e_841_16
  have hr := e_841_16
  linear_combination hr

theorem publicBatchWrapper86_f16480 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 841 71) = a (.wire 1 71) * a (.virt 379) := by
  have c51834 := (publicBatchWrapper86_copies1619 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51835 := (publicBatchWrapper86_copies1619 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51836 := (publicBatchWrapper86_copies1619 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_841_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row841 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_841_17
  simp only [← c51834, ← c51835, ← c51836] at e_841_17
  have hr := e_841_17
  linear_combination hr

theorem publicBatchWrapper86_f16481 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 841 75) = a (.wire 1 71) * a (.virt 380) := by
  have c51837 := (publicBatchWrapper86_copies1619 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51838 := (publicBatchWrapper86_copies1619 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51839 := (publicBatchWrapper86_copies1619 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_841_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row841 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_841_18
  simp only [← c51837, ← c51838, ← c51839] at e_841_18
  have hr := e_841_18
  linear_combination hr

theorem publicBatchWrapper86_f16482 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 841 79) = a (.wire 1 71) * a (.virt 381) := by
  have c51840 := (publicBatchWrapper86_copies1620 a h).1
  have c51841 := (publicBatchWrapper86_copies1620 a h).2.1
  have c51842 := (publicBatchWrapper86_copies1620 a h).2.2.1
  have e_841_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row841 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_841_19
  simp only [← c51840, ← c51841, ← c51842] at e_841_19
  have hr := e_841_19
  linear_combination hr

theorem publicBatchWrapper86_f16483 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 842 3) = a (.wire 1 71) * a (.virt 382) := by
  have c51843 := (publicBatchWrapper86_copies1620 a h).2.2.2.1
  have c51844 := (publicBatchWrapper86_copies1620 a h).2.2.2.2.1
  have c51845 := (publicBatchWrapper86_copies1620 a h).2.2.2.2.2.1
  have e_842_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row842 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_842_0
  simp only [← c51843, ← c51844, ← c51845] at e_842_0
  have hr := e_842_0
  linear_combination hr

theorem publicBatchWrapper86_f16484 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 842 7) = a (.wire 1 71) * a (.virt 383) := by
  have c51846 := (publicBatchWrapper86_copies1620 a h).2.2.2.2.2.2.1
  have c51847 := (publicBatchWrapper86_copies1620 a h).2.2.2.2.2.2.2.1
  have c51848 := (publicBatchWrapper86_copies1620 a h).2.2.2.2.2.2.2.2.1
  have e_842_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row842 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_842_1
  simp only [← c51846, ← c51847, ← c51848] at e_842_1
  have hr := e_842_1
  linear_combination hr

theorem publicBatchWrapper86_f16485 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 842 11) = a (.wire 1 71) * a (.virt 384) := by
  have c51849 := (publicBatchWrapper86_copies1620 a h).2.2.2.2.2.2.2.2.2.1
  have c51850 := (publicBatchWrapper86_copies1620 a h).2.2.2.2.2.2.2.2.2.2.1
  have c51851 := (publicBatchWrapper86_copies1620 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_842_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row842 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_842_2
  simp only [← c51849, ← c51850, ← c51851] at e_842_2
  have hr := e_842_2
  linear_combination hr

theorem publicBatchWrapper86_f16486 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 842 15) = a (.wire 1 71) * a (.virt 385) := by
  have c51852 := (publicBatchWrapper86_copies1620 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51853 := (publicBatchWrapper86_copies1620 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51854 := (publicBatchWrapper86_copies1620 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_842_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row842 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_842_3
  simp only [← c51852, ← c51853, ← c51854] at e_842_3
  have hr := e_842_3
  linear_combination hr

theorem publicBatchWrapper86_f16487 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 842 19) = a (.wire 1 71) * a (.virt 386) := by
  have c51855 := (publicBatchWrapper86_copies1620 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51856 := (publicBatchWrapper86_copies1620 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51857 := (publicBatchWrapper86_copies1620 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_842_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row842 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_842_4
  simp only [← c51855, ← c51856, ← c51857] at e_842_4
  have hr := e_842_4
  linear_combination hr

theorem publicBatchWrapper86_f16488 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 842 23) = a (.wire 1 71) * a (.virt 387) := by
  have c51858 := (publicBatchWrapper86_copies1620 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51859 := (publicBatchWrapper86_copies1620 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51860 := (publicBatchWrapper86_copies1620 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_842_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row842 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_842_5
  simp only [← c51858, ← c51859, ← c51860] at e_842_5
  have hr := e_842_5
  linear_combination hr

theorem publicBatchWrapper86_f16489 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 842 27) = a (.wire 1 71) * a (.virt 388) := by
  have c51861 := (publicBatchWrapper86_copies1620 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51862 := (publicBatchWrapper86_copies1620 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51863 := (publicBatchWrapper86_copies1620 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_842_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row842 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_842_6
  simp only [← c51861, ← c51862, ← c51863] at e_842_6
  have hr := e_842_6
  linear_combination hr

theorem publicBatchWrapper86_f16490 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 842 31) = a (.wire 1 71) * a (.virt 389) := by
  have c51864 := (publicBatchWrapper86_copies1620 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51865 := (publicBatchWrapper86_copies1620 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51866 := (publicBatchWrapper86_copies1620 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_842_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row842 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_842_7
  simp only [← c51864, ← c51865, ← c51866] at e_842_7
  have hr := e_842_7
  linear_combination hr

theorem publicBatchWrapper86_f16491 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 842 35) = a (.wire 1 71) * a (.virt 390) := by
  have c51867 := (publicBatchWrapper86_copies1620 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51868 := (publicBatchWrapper86_copies1620 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51869 := (publicBatchWrapper86_copies1620 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_842_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row842 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_842_8
  simp only [← c51867, ← c51868, ← c51869] at e_842_8
  have hr := e_842_8
  linear_combination hr

theorem publicBatchWrapper86_f16492 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 842 39) = a (.wire 1 71) * a (.virt 391) := by
  have c51870 := (publicBatchWrapper86_copies1620 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51871 := (publicBatchWrapper86_copies1620 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c51872 := (publicBatchWrapper86_copies1621 a h).1
  have e_842_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row842 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_842_9
  simp only [← c51870, ← c51871, ← c51872] at e_842_9
  have hr := e_842_9
  linear_combination hr

theorem publicBatchWrapper86_f16493 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 842 43) = a (.wire 1 71) * a (.virt 392) := by
  have c51873 := (publicBatchWrapper86_copies1621 a h).2.1
  have c51874 := (publicBatchWrapper86_copies1621 a h).2.2.1
  have c51875 := (publicBatchWrapper86_copies1621 a h).2.2.2.1
  have e_842_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row842 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_842_10
  simp only [← c51873, ← c51874, ← c51875] at e_842_10
  have hr := e_842_10
  linear_combination hr

theorem publicBatchWrapper86_f16494 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 842 47) = a (.wire 1 71) * a (.virt 393) := by
  have c51876 := (publicBatchWrapper86_copies1621 a h).2.2.2.2.1
  have c51877 := (publicBatchWrapper86_copies1621 a h).2.2.2.2.2.1
  have c51878 := (publicBatchWrapper86_copies1621 a h).2.2.2.2.2.2.1
  have e_842_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row842 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_842_11
  simp only [← c51876, ← c51877, ← c51878] at e_842_11
  have hr := e_842_11
  linear_combination hr

theorem publicBatchWrapper86_f16495 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 842 51) = a (.wire 1 71) * a (.virt 394) := by
  have c51879 := (publicBatchWrapper86_copies1621 a h).2.2.2.2.2.2.2.1
  have c51880 := (publicBatchWrapper86_copies1621 a h).2.2.2.2.2.2.2.2.1
  have c51881 := (publicBatchWrapper86_copies1621 a h).2.2.2.2.2.2.2.2.2.1
  have e_842_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row842 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_842_12
  simp only [← c51879, ← c51880, ← c51881] at e_842_12
  have hr := e_842_12
  linear_combination hr

theorem publicBatchWrapper86_f16496 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 842 55) = a (.wire 1 71) * a (.virt 395) := by
  have c51882 := (publicBatchWrapper86_copies1621 a h).2.2.2.2.2.2.2.2.2.2.1
  have c51883 := (publicBatchWrapper86_copies1621 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c51884 := (publicBatchWrapper86_copies1621 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_842_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row842 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_842_13
  simp only [← c51882, ← c51883, ← c51884] at e_842_13
  have hr := e_842_13
  linear_combination hr

theorem publicBatchWrapper86_f16497 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 842 59) = a (.wire 1 71) * a (.virt 396) := by
  have c51885 := (publicBatchWrapper86_copies1621 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51886 := (publicBatchWrapper86_copies1621 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51887 := (publicBatchWrapper86_copies1621 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_842_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row842 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_842_14
  simp only [← c51885, ← c51886, ← c51887] at e_842_14
  have hr := e_842_14
  linear_combination hr

theorem publicBatchWrapper86_f16498 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 842 63) = a (.wire 1 71) * a (.virt 397) := by
  have c51888 := (publicBatchWrapper86_copies1621 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51889 := (publicBatchWrapper86_copies1621 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51890 := (publicBatchWrapper86_copies1621 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_842_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row842 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_842_15
  simp only [← c51888, ← c51889, ← c51890] at e_842_15
  have hr := e_842_15
  linear_combination hr

theorem publicBatchWrapper86_f16499 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 842 67) = a (.wire 1 71) * a (.virt 398) := by
  have c51891 := (publicBatchWrapper86_copies1621 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51892 := (publicBatchWrapper86_copies1621 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51893 := (publicBatchWrapper86_copies1621 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_842_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row842 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_842_16
  simp only [← c51891, ← c51892, ← c51893] at e_842_16
  have hr := e_842_16
  linear_combination hr

theorem publicBatchWrapper86_f16500 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 842 71) = a (.wire 1 71) * a (.virt 399) := by
  have c51894 := (publicBatchWrapper86_copies1621 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51895 := (publicBatchWrapper86_copies1621 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51896 := (publicBatchWrapper86_copies1621 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_842_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row842 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_842_17
  simp only [← c51894, ← c51895, ← c51896] at e_842_17
  have hr := e_842_17
  linear_combination hr

theorem publicBatchWrapper86_f16501 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 842 75) = a (.wire 1 71) * a (.virt 400) := by
  have c51897 := (publicBatchWrapper86_copies1621 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51898 := (publicBatchWrapper86_copies1621 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51899 := (publicBatchWrapper86_copies1621 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_842_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row842 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_842_18
  simp only [← c51897, ← c51898, ← c51899] at e_842_18
  have hr := e_842_18
  linear_combination hr

theorem publicBatchWrapper86_f16502 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 842 79) = a (.wire 1 71) * a (.virt 401) := by
  have c51900 := (publicBatchWrapper86_copies1621 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51901 := (publicBatchWrapper86_copies1621 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51902 := (publicBatchWrapper86_copies1621 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_842_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row842 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_842_19
  simp only [← c51900, ← c51901, ← c51902] at e_842_19
  have hr := e_842_19
  linear_combination hr

theorem publicBatchWrapper86_f16503 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 843 3) = a (.wire 3 27) * a (.virt 570) := by
  have c51903 := (publicBatchWrapper86_copies1621 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c51904 := (publicBatchWrapper86_copies1622 a h).1
  have c51905 := (publicBatchWrapper86_copies1622 a h).2.1
  have e_843_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row843 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_843_0
  simp only [← c51903, ← c51904, ← c51905] at e_843_0
  have hr := e_843_0
  linear_combination hr

theorem publicBatchWrapper86_f16504 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 843 7) = a (.wire 3 27) * a (.virt 571) := by
  have c51906 := (publicBatchWrapper86_copies1622 a h).2.2.1
  have c51907 := (publicBatchWrapper86_copies1622 a h).2.2.2.1
  have c51908 := (publicBatchWrapper86_copies1622 a h).2.2.2.2.1
  have e_843_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row843 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_843_1
  simp only [← c51906, ← c51907, ← c51908] at e_843_1
  have hr := e_843_1
  linear_combination hr

theorem publicBatchWrapper86_f16505 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 843 11) = a (.wire 3 27) * a (.virt 572) := by
  have c51909 := (publicBatchWrapper86_copies1622 a h).2.2.2.2.2.1
  have c51910 := (publicBatchWrapper86_copies1622 a h).2.2.2.2.2.2.1
  have c51911 := (publicBatchWrapper86_copies1622 a h).2.2.2.2.2.2.2.1
  have e_843_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row843 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_843_2
  simp only [← c51909, ← c51910, ← c51911] at e_843_2
  have hr := e_843_2
  linear_combination hr

theorem publicBatchWrapper86_f16506 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 843 15) = a (.wire 3 27) * a (.virt 573) := by
  have c51912 := (publicBatchWrapper86_copies1622 a h).2.2.2.2.2.2.2.2.1
  have c51913 := (publicBatchWrapper86_copies1622 a h).2.2.2.2.2.2.2.2.2.1
  have c51914 := (publicBatchWrapper86_copies1622 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_843_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row843 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_843_3
  simp only [← c51912, ← c51913, ← c51914] at e_843_3
  have hr := e_843_3
  linear_combination hr

theorem publicBatchWrapper86_f16507 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 843 19) = a (.wire 3 27) * a (.virt 574) := by
  have c51915 := (publicBatchWrapper86_copies1622 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c51916 := (publicBatchWrapper86_copies1622 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51917 := (publicBatchWrapper86_copies1622 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_843_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row843 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_843_4
  simp only [← c51915, ← c51916, ← c51917] at e_843_4
  have hr := e_843_4
  linear_combination hr

theorem publicBatchWrapper86_f16508 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 843 23) = a (.wire 3 27) * a (.virt 575) := by
  have c51918 := (publicBatchWrapper86_copies1622 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51919 := (publicBatchWrapper86_copies1622 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51920 := (publicBatchWrapper86_copies1622 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_843_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row843 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_843_5
  simp only [← c51918, ← c51919, ← c51920] at e_843_5
  have hr := e_843_5
  linear_combination hr

theorem publicBatchWrapper86_f16509 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 843 27) = a (.wire 3 27) * a (.virt 576) := by
  have c51921 := (publicBatchWrapper86_copies1622 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51922 := (publicBatchWrapper86_copies1622 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51923 := (publicBatchWrapper86_copies1622 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_843_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row843 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_843_6
  simp only [← c51921, ← c51922, ← c51923] at e_843_6
  have hr := e_843_6
  linear_combination hr

theorem publicBatchWrapper86_f16510 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 843 31) = a (.wire 3 27) * a (.virt 577) := by
  have c51924 := (publicBatchWrapper86_copies1622 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51925 := (publicBatchWrapper86_copies1622 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51926 := (publicBatchWrapper86_copies1622 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_843_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row843 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_843_7
  simp only [← c51924, ← c51925, ← c51926] at e_843_7
  have hr := e_843_7
  linear_combination hr

theorem publicBatchWrapper86_f16511 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 843 35) = a (.wire 3 27) * a (.virt 578) := by
  have c51927 := (publicBatchWrapper86_copies1622 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51928 := (publicBatchWrapper86_copies1622 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51929 := (publicBatchWrapper86_copies1622 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_843_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row843 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_843_8
  simp only [← c51927, ← c51928, ← c51929] at e_843_8
  have hr := e_843_8
  linear_combination hr

theorem publicBatchWrapper86_f16512 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 843 39) = a (.wire 3 27) * a (.virt 579) := by
  have c51930 := (publicBatchWrapper86_copies1622 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51931 := (publicBatchWrapper86_copies1622 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51932 := (publicBatchWrapper86_copies1622 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_843_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row843 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_843_9
  simp only [← c51930, ← c51931, ← c51932] at e_843_9
  have hr := e_843_9
  linear_combination hr

theorem publicBatchWrapper86_f16513 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 843 43) = a (.wire 3 27) * a (.virt 580) := by
  have c51933 := (publicBatchWrapper86_copies1622 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51934 := (publicBatchWrapper86_copies1622 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51935 := (publicBatchWrapper86_copies1622 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_843_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row843 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_843_10
  simp only [← c51933, ← c51934, ← c51935] at e_843_10
  have hr := e_843_10
  linear_combination hr

theorem publicBatchWrapper86_f16514 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 843 47) = a (.wire 3 27) * a (.virt 581) := by
  have c51936 := (publicBatchWrapper86_copies1623 a h).1
  have c51937 := (publicBatchWrapper86_copies1623 a h).2.1
  have c51938 := (publicBatchWrapper86_copies1623 a h).2.2.1
  have e_843_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row843 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_843_11
  simp only [← c51936, ← c51937, ← c51938] at e_843_11
  have hr := e_843_11
  linear_combination hr

theorem publicBatchWrapper86_f16515 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 843 51) = a (.wire 3 27) * a (.virt 582) := by
  have c51939 := (publicBatchWrapper86_copies1623 a h).2.2.2.1
  have c51940 := (publicBatchWrapper86_copies1623 a h).2.2.2.2.1
  have c51941 := (publicBatchWrapper86_copies1623 a h).2.2.2.2.2.1
  have e_843_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row843 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_843_12
  simp only [← c51939, ← c51940, ← c51941] at e_843_12
  have hr := e_843_12
  linear_combination hr

theorem publicBatchWrapper86_f16516 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 843 55) = a (.wire 3 27) * a (.virt 583) := by
  have c51942 := (publicBatchWrapper86_copies1623 a h).2.2.2.2.2.2.1
  have c51943 := (publicBatchWrapper86_copies1623 a h).2.2.2.2.2.2.2.1
  have c51944 := (publicBatchWrapper86_copies1623 a h).2.2.2.2.2.2.2.2.1
  have e_843_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row843 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_843_13
  simp only [← c51942, ← c51943, ← c51944] at e_843_13
  have hr := e_843_13
  linear_combination hr

theorem publicBatchWrapper86_f16517 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 843 59) = a (.wire 3 27) * a (.virt 584) := by
  have c51945 := (publicBatchWrapper86_copies1623 a h).2.2.2.2.2.2.2.2.2.1
  have c51946 := (publicBatchWrapper86_copies1623 a h).2.2.2.2.2.2.2.2.2.2.1
  have c51947 := (publicBatchWrapper86_copies1623 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_843_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row843 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_843_14
  simp only [← c51945, ← c51946, ← c51947] at e_843_14
  have hr := e_843_14
  linear_combination hr

theorem publicBatchWrapper86_f16518 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 843 63) = a (.wire 3 27) * a (.virt 585) := by
  have c51948 := (publicBatchWrapper86_copies1623 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51949 := (publicBatchWrapper86_copies1623 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51950 := (publicBatchWrapper86_copies1623 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_843_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row843 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_843_15
  simp only [← c51948, ← c51949, ← c51950] at e_843_15
  have hr := e_843_15
  linear_combination hr

theorem publicBatchWrapper86_f16519 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 843 67) = a (.wire 3 27) * a (.virt 586) := by
  have c51951 := (publicBatchWrapper86_copies1623 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51952 := (publicBatchWrapper86_copies1623 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51953 := (publicBatchWrapper86_copies1623 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_843_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row843 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_843_16
  simp only [← c51951, ← c51952, ← c51953] at e_843_16
  have hr := e_843_16
  linear_combination hr

theorem publicBatchWrapper86_f16520 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 843 71) = a (.wire 3 27) * a (.virt 587) := by
  have c51954 := (publicBatchWrapper86_copies1623 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51955 := (publicBatchWrapper86_copies1623 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51956 := (publicBatchWrapper86_copies1623 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_843_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row843 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_843_17
  simp only [← c51954, ← c51955, ← c51956] at e_843_17
  have hr := e_843_17
  linear_combination hr

theorem publicBatchWrapper86_f16521 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 843 75) = a (.wire 3 27) * a (.virt 588) := by
  have c51957 := (publicBatchWrapper86_copies1623 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51958 := (publicBatchWrapper86_copies1623 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51959 := (publicBatchWrapper86_copies1623 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_843_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row843 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_843_18
  simp only [← c51957, ← c51958, ← c51959] at e_843_18
  have hr := e_843_18
  linear_combination hr

theorem publicBatchWrapper86_f16522 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 843 79) = a (.wire 3 27) * a (.virt 589) := by
  have c51960 := (publicBatchWrapper86_copies1623 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51961 := (publicBatchWrapper86_copies1623 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51962 := (publicBatchWrapper86_copies1623 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_843_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row843 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_843_19
  simp only [← c51960, ← c51961, ← c51962] at e_843_19
  have hr := e_843_19
  linear_combination hr

theorem publicBatchWrapper86_f16523 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 844 3) = a (.wire 3 27) * a (.virt 590) := by
  have c51963 := (publicBatchWrapper86_copies1623 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51964 := (publicBatchWrapper86_copies1623 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51965 := (publicBatchWrapper86_copies1623 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_844_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row844 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_844_0
  simp only [← c51963, ← c51964, ← c51965] at e_844_0
  have hr := e_844_0
  linear_combination hr

theorem publicBatchWrapper86_f16524 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 844 7) = a (.wire 3 27) * a (.virt 591) := by
  have c51966 := (publicBatchWrapper86_copies1623 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51967 := (publicBatchWrapper86_copies1623 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c51968 := (publicBatchWrapper86_copies1624 a h).1
  have e_844_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row844 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_844_1
  simp only [← c51966, ← c51967, ← c51968] at e_844_1
  have hr := e_844_1
  linear_combination hr

theorem publicBatchWrapper86_f16525 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 844 11) = a (.wire 3 27) * a (.virt 592) := by
  have c51969 := (publicBatchWrapper86_copies1624 a h).2.1
  have c51970 := (publicBatchWrapper86_copies1624 a h).2.2.1
  have c51971 := (publicBatchWrapper86_copies1624 a h).2.2.2.1
  have e_844_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row844 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_844_2
  simp only [← c51969, ← c51970, ← c51971] at e_844_2
  have hr := e_844_2
  linear_combination hr

theorem publicBatchWrapper86_f16526 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 844 15) = a (.wire 3 27) * a (.virt 593) := by
  have c51972 := (publicBatchWrapper86_copies1624 a h).2.2.2.2.1
  have c51973 := (publicBatchWrapper86_copies1624 a h).2.2.2.2.2.1
  have c51974 := (publicBatchWrapper86_copies1624 a h).2.2.2.2.2.2.1
  have e_844_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row844 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_844_3
  simp only [← c51972, ← c51973, ← c51974] at e_844_3
  have hr := e_844_3
  linear_combination hr

theorem publicBatchWrapper86_f16527 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 844 19) = a (.wire 3 27) * a (.virt 594) := by
  have c51975 := (publicBatchWrapper86_copies1624 a h).2.2.2.2.2.2.2.1
  have c51976 := (publicBatchWrapper86_copies1624 a h).2.2.2.2.2.2.2.2.1
  have c51977 := (publicBatchWrapper86_copies1624 a h).2.2.2.2.2.2.2.2.2.1
  have e_844_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row844 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_844_4
  simp only [← c51975, ← c51976, ← c51977] at e_844_4
  have hr := e_844_4
  linear_combination hr

theorem publicBatchWrapper86_f16528 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 844 23) = a (.wire 3 27) * a (.virt 595) := by
  have c51978 := (publicBatchWrapper86_copies1624 a h).2.2.2.2.2.2.2.2.2.2.1
  have c51979 := (publicBatchWrapper86_copies1624 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c51980 := (publicBatchWrapper86_copies1624 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_844_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row844 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_844_5
  simp only [← c51978, ← c51979, ← c51980] at e_844_5
  have hr := e_844_5
  linear_combination hr

theorem publicBatchWrapper86_f16529 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 844 27) = a (.wire 3 27) * a (.virt 596) := by
  have c51981 := (publicBatchWrapper86_copies1624 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51982 := (publicBatchWrapper86_copies1624 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51983 := (publicBatchWrapper86_copies1624 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_844_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row844 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_844_6
  simp only [← c51981, ← c51982, ← c51983] at e_844_6
  have hr := e_844_6
  linear_combination hr

theorem publicBatchWrapper86_f16530 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 844 31) = a (.wire 3 27) * a (.virt 597) := by
  have c51984 := (publicBatchWrapper86_copies1624 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51985 := (publicBatchWrapper86_copies1624 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51986 := (publicBatchWrapper86_copies1624 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_844_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row844 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_844_7
  simp only [← c51984, ← c51985, ← c51986] at e_844_7
  have hr := e_844_7
  linear_combination hr

theorem publicBatchWrapper86_f16531 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 844 35) = a (.wire 3 27) * a (.virt 598) := by
  have c51987 := (publicBatchWrapper86_copies1624 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51988 := (publicBatchWrapper86_copies1624 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51989 := (publicBatchWrapper86_copies1624 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_844_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row844 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_844_8
  simp only [← c51987, ← c51988, ← c51989] at e_844_8
  have hr := e_844_8
  linear_combination hr

theorem publicBatchWrapper86_f16532 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 844 39) = a (.wire 3 27) * a (.virt 599) := by
  have c51990 := (publicBatchWrapper86_copies1624 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51991 := (publicBatchWrapper86_copies1624 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51992 := (publicBatchWrapper86_copies1624 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_844_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row844 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_844_9
  simp only [← c51990, ← c51991, ← c51992] at e_844_9
  have hr := e_844_9
  linear_combination hr

theorem publicBatchWrapper86_f16533 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 844 43) = a (.wire 3 27) * a (.virt 600) := by
  have c51993 := (publicBatchWrapper86_copies1624 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51994 := (publicBatchWrapper86_copies1624 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51995 := (publicBatchWrapper86_copies1624 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_844_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row844 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_844_10
  simp only [← c51993, ← c51994, ← c51995] at e_844_10
  have hr := e_844_10
  linear_combination hr

theorem publicBatchWrapper86_f16534 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 844 47) = a (.wire 3 27) * a (.virt 601) := by
  have c51996 := (publicBatchWrapper86_copies1624 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51997 := (publicBatchWrapper86_copies1624 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c51998 := (publicBatchWrapper86_copies1624 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_844_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row844 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_844_11
  simp only [← c51996, ← c51997, ← c51998] at e_844_11
  have hr := e_844_11
  linear_combination hr

theorem publicBatchWrapper86_f16535 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 844 51) = a (.wire 3 63) * a (.virt 770) := by
  have c51999 := (publicBatchWrapper86_copies1624 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c52000 := (publicBatchWrapper86_copies1625 a h).1
  have c52001 := (publicBatchWrapper86_copies1625 a h).2.1
  have e_844_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row844 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_844_12
  simp only [← c51999, ← c52000, ← c52001] at e_844_12
  have hr := e_844_12
  linear_combination hr

theorem publicBatchWrapper86_f16536 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 844 55) = a (.wire 3 63) * a (.virt 771) := by
  have c52002 := (publicBatchWrapper86_copies1625 a h).2.2.1
  have c52003 := (publicBatchWrapper86_copies1625 a h).2.2.2.1
  have c52004 := (publicBatchWrapper86_copies1625 a h).2.2.2.2.1
  have e_844_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row844 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_844_13
  simp only [← c52002, ← c52003, ← c52004] at e_844_13
  have hr := e_844_13
  linear_combination hr

theorem publicBatchWrapper86_f16537 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 844 59) = a (.wire 3 63) * a (.virt 772) := by
  have c52005 := (publicBatchWrapper86_copies1625 a h).2.2.2.2.2.1
  have c52006 := (publicBatchWrapper86_copies1625 a h).2.2.2.2.2.2.1
  have c52007 := (publicBatchWrapper86_copies1625 a h).2.2.2.2.2.2.2.1
  have e_844_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row844 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_844_14
  simp only [← c52005, ← c52006, ← c52007] at e_844_14
  have hr := e_844_14
  linear_combination hr

theorem publicBatchWrapper86_f16538 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 844 63) = a (.wire 3 63) * a (.virt 773) := by
  have c52008 := (publicBatchWrapper86_copies1625 a h).2.2.2.2.2.2.2.2.1
  have c52009 := (publicBatchWrapper86_copies1625 a h).2.2.2.2.2.2.2.2.2.1
  have c52010 := (publicBatchWrapper86_copies1625 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_844_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row844 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_844_15
  simp only [← c52008, ← c52009, ← c52010] at e_844_15
  have hr := e_844_15
  linear_combination hr

theorem publicBatchWrapper86_f16539 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 844 67) = a (.wire 3 63) * a (.virt 774) := by
  have c52011 := (publicBatchWrapper86_copies1625 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c52012 := (publicBatchWrapper86_copies1625 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52013 := (publicBatchWrapper86_copies1625 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_844_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row844 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_844_16
  simp only [← c52011, ← c52012, ← c52013] at e_844_16
  have hr := e_844_16
  linear_combination hr

theorem publicBatchWrapper86_f16540 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 844 71) = a (.wire 3 63) * a (.virt 775) := by
  have c52014 := (publicBatchWrapper86_copies1625 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52015 := (publicBatchWrapper86_copies1625 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52016 := (publicBatchWrapper86_copies1625 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_844_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row844 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_844_17
  simp only [← c52014, ← c52015, ← c52016] at e_844_17
  have hr := e_844_17
  linear_combination hr

theorem publicBatchWrapper86_f16541 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 844 75) = a (.wire 3 63) * a (.virt 776) := by
  have c52017 := (publicBatchWrapper86_copies1625 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52018 := (publicBatchWrapper86_copies1625 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52019 := (publicBatchWrapper86_copies1625 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_844_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row844 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_844_18
  simp only [← c52017, ← c52018, ← c52019] at e_844_18
  have hr := e_844_18
  linear_combination hr

theorem publicBatchWrapper86_f16542 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 844 79) = a (.wire 3 63) * a (.virt 777) := by
  have c52020 := (publicBatchWrapper86_copies1625 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52021 := (publicBatchWrapper86_copies1625 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52022 := (publicBatchWrapper86_copies1625 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_844_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row844 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_844_19
  simp only [← c52020, ← c52021, ← c52022] at e_844_19
  have hr := e_844_19
  linear_combination hr

theorem publicBatchWrapper86_f16543 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 845 3) = a (.wire 3 63) * a (.virt 778) := by
  have c52023 := (publicBatchWrapper86_copies1625 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52024 := (publicBatchWrapper86_copies1625 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52025 := (publicBatchWrapper86_copies1625 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_845_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row845 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_845_0
  simp only [← c52023, ← c52024, ← c52025] at e_845_0
  have hr := e_845_0
  linear_combination hr

theorem publicBatchWrapper86_f16544 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 845 7) = a (.wire 3 63) * a (.virt 779) := by
  have c52026 := (publicBatchWrapper86_copies1625 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52027 := (publicBatchWrapper86_copies1625 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52028 := (publicBatchWrapper86_copies1625 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_845_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row845 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_845_1
  simp only [← c52026, ← c52027, ← c52028] at e_845_1
  have hr := e_845_1
  linear_combination hr

theorem publicBatchWrapper86_f16545 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 845 11) = a (.wire 3 63) * a (.virt 780) := by
  have c52029 := (publicBatchWrapper86_copies1625 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52030 := (publicBatchWrapper86_copies1625 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52031 := (publicBatchWrapper86_copies1625 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_845_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row845 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_845_2
  simp only [← c52029, ← c52030, ← c52031] at e_845_2
  have hr := e_845_2
  linear_combination hr

theorem publicBatchWrapper86_f16546 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 845 15) = a (.wire 3 63) * a (.virt 781) := by
  have c52032 := (publicBatchWrapper86_copies1626 a h).1
  have c52033 := (publicBatchWrapper86_copies1626 a h).2.1
  have c52034 := (publicBatchWrapper86_copies1626 a h).2.2.1
  have e_845_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row845 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_845_3
  simp only [← c52032, ← c52033, ← c52034] at e_845_3
  have hr := e_845_3
  linear_combination hr

theorem publicBatchWrapper86_f16547 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 845 19) = a (.wire 3 63) * a (.virt 782) := by
  have c52035 := (publicBatchWrapper86_copies1626 a h).2.2.2.1
  have c52036 := (publicBatchWrapper86_copies1626 a h).2.2.2.2.1
  have c52037 := (publicBatchWrapper86_copies1626 a h).2.2.2.2.2.1
  have e_845_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row845 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_845_4
  simp only [← c52035, ← c52036, ← c52037] at e_845_4
  have hr := e_845_4
  linear_combination hr

theorem publicBatchWrapper86_f16548 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 845 23) = a (.wire 3 63) * a (.virt 783) := by
  have c52038 := (publicBatchWrapper86_copies1626 a h).2.2.2.2.2.2.1
  have c52039 := (publicBatchWrapper86_copies1626 a h).2.2.2.2.2.2.2.1
  have c52040 := (publicBatchWrapper86_copies1626 a h).2.2.2.2.2.2.2.2.1
  have e_845_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row845 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_845_5
  simp only [← c52038, ← c52039, ← c52040] at e_845_5
  have hr := e_845_5
  linear_combination hr

theorem publicBatchWrapper86_f16549 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 845 27) = a (.wire 3 63) * a (.virt 784) := by
  have c52041 := (publicBatchWrapper86_copies1626 a h).2.2.2.2.2.2.2.2.2.1
  have c52042 := (publicBatchWrapper86_copies1626 a h).2.2.2.2.2.2.2.2.2.2.1
  have c52043 := (publicBatchWrapper86_copies1626 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_845_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row845 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_845_6
  simp only [← c52041, ← c52042, ← c52043] at e_845_6
  have hr := e_845_6
  linear_combination hr

theorem publicBatchWrapper86_f16550 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 845 31) = a (.wire 3 63) * a (.virt 785) := by
  have c52044 := (publicBatchWrapper86_copies1626 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52045 := (publicBatchWrapper86_copies1626 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52046 := (publicBatchWrapper86_copies1626 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_845_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row845 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_845_7
  simp only [← c52044, ← c52045, ← c52046] at e_845_7
  have hr := e_845_7
  linear_combination hr

theorem publicBatchWrapper86_f16551 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 845 35) = a (.wire 3 63) * a (.virt 786) := by
  have c52047 := (publicBatchWrapper86_copies1626 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52048 := (publicBatchWrapper86_copies1626 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52049 := (publicBatchWrapper86_copies1626 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_845_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row845 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_845_8
  simp only [← c52047, ← c52048, ← c52049] at e_845_8
  have hr := e_845_8
  linear_combination hr

theorem publicBatchWrapper86_f16552 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 845 39) = a (.wire 3 63) * a (.virt 787) := by
  have c52050 := (publicBatchWrapper86_copies1626 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52051 := (publicBatchWrapper86_copies1626 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52052 := (publicBatchWrapper86_copies1626 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_845_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row845 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_845_9
  simp only [← c52050, ← c52051, ← c52052] at e_845_9
  have hr := e_845_9
  linear_combination hr

theorem publicBatchWrapper86_f16553 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 845 43) = a (.wire 3 63) * a (.virt 788) := by
  have c52053 := (publicBatchWrapper86_copies1626 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52054 := (publicBatchWrapper86_copies1626 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52055 := (publicBatchWrapper86_copies1626 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_845_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row845 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_845_10
  simp only [← c52053, ← c52054, ← c52055] at e_845_10
  have hr := e_845_10
  linear_combination hr

theorem publicBatchWrapper86_f16554 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 845 47) = a (.wire 3 63) * a (.virt 789) := by
  have c52056 := (publicBatchWrapper86_copies1626 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52057 := (publicBatchWrapper86_copies1626 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52058 := (publicBatchWrapper86_copies1626 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_845_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row845 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_845_11
  simp only [← c52056, ← c52057, ← c52058] at e_845_11
  have hr := e_845_11
  linear_combination hr

theorem publicBatchWrapper86_f16555 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 845 51) = a (.wire 3 63) * a (.virt 790) := by
  have c52059 := (publicBatchWrapper86_copies1626 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52060 := (publicBatchWrapper86_copies1626 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52061 := (publicBatchWrapper86_copies1626 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_845_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row845 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_845_12
  simp only [← c52059, ← c52060, ← c52061] at e_845_12
  have hr := e_845_12
  linear_combination hr

theorem publicBatchWrapper86_f16556 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 845 55) = a (.wire 3 63) * a (.virt 791) := by
  have c52062 := (publicBatchWrapper86_copies1626 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52063 := (publicBatchWrapper86_copies1626 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c52064 := (publicBatchWrapper86_copies1627 a h).1
  have e_845_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row845 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_845_13
  simp only [← c52062, ← c52063, ← c52064] at e_845_13
  have hr := e_845_13
  linear_combination hr

theorem publicBatchWrapper86_f16557 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 845 59) = a (.wire 3 63) * a (.virt 792) := by
  have c52065 := (publicBatchWrapper86_copies1627 a h).2.1
  have c52066 := (publicBatchWrapper86_copies1627 a h).2.2.1
  have c52067 := (publicBatchWrapper86_copies1627 a h).2.2.2.1
  have e_845_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row845 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_845_14
  simp only [← c52065, ← c52066, ← c52067] at e_845_14
  have hr := e_845_14
  linear_combination hr

theorem publicBatchWrapper86_f16558 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 845 63) = a (.wire 3 63) * a (.virt 793) := by
  have c52068 := (publicBatchWrapper86_copies1627 a h).2.2.2.2.1
  have c52069 := (publicBatchWrapper86_copies1627 a h).2.2.2.2.2.1
  have c52070 := (publicBatchWrapper86_copies1627 a h).2.2.2.2.2.2.1
  have e_845_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row845 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_845_15
  simp only [← c52068, ← c52069, ← c52070] at e_845_15
  have hr := e_845_15
  linear_combination hr

theorem publicBatchWrapper86_f16559 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 845 67) = a (.wire 3 63) * a (.virt 794) := by
  have c52071 := (publicBatchWrapper86_copies1627 a h).2.2.2.2.2.2.2.1
  have c52072 := (publicBatchWrapper86_copies1627 a h).2.2.2.2.2.2.2.2.1
  have c52073 := (publicBatchWrapper86_copies1627 a h).2.2.2.2.2.2.2.2.2.1
  have e_845_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row845 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_845_16
  simp only [← c52071, ← c52072, ← c52073] at e_845_16
  have hr := e_845_16
  linear_combination hr

theorem publicBatchWrapper86_f16560 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 845 71) = a (.wire 3 63) * a (.virt 795) := by
  have c52074 := (publicBatchWrapper86_copies1627 a h).2.2.2.2.2.2.2.2.2.2.1
  have c52075 := (publicBatchWrapper86_copies1627 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c52076 := (publicBatchWrapper86_copies1627 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_845_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row845 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_845_17
  simp only [← c52074, ← c52075, ← c52076] at e_845_17
  have hr := e_845_17
  linear_combination hr

theorem publicBatchWrapper86_f16561 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 845 75) = a (.wire 3 63) * a (.virt 796) := by
  have c52077 := (publicBatchWrapper86_copies1627 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52078 := (publicBatchWrapper86_copies1627 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52079 := (publicBatchWrapper86_copies1627 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_845_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row845 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_845_18
  simp only [← c52077, ← c52078, ← c52079] at e_845_18
  have hr := e_845_18
  linear_combination hr

theorem publicBatchWrapper86_f16562 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 845 79) = a (.wire 3 63) * a (.virt 797) := by
  have c52080 := (publicBatchWrapper86_copies1627 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52081 := (publicBatchWrapper86_copies1627 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52082 := (publicBatchWrapper86_copies1627 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_845_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row845 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_845_19
  simp only [← c52080, ← c52081, ← c52082] at e_845_19
  have hr := e_845_19
  linear_combination hr

theorem publicBatchWrapper86_f16563 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 846 3) = a (.wire 3 63) * a (.virt 798) := by
  have c52083 := (publicBatchWrapper86_copies1627 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52084 := (publicBatchWrapper86_copies1627 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52085 := (publicBatchWrapper86_copies1627 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_846_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row846 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_846_0
  simp only [← c52083, ← c52084, ← c52085] at e_846_0
  have hr := e_846_0
  linear_combination hr

theorem publicBatchWrapper86_f16564 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 846 7) = a (.wire 3 63) * a (.virt 799) := by
  have c52086 := (publicBatchWrapper86_copies1627 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52087 := (publicBatchWrapper86_copies1627 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52088 := (publicBatchWrapper86_copies1627 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_846_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row846 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_846_1
  simp only [← c52086, ← c52087, ← c52088] at e_846_1
  have hr := e_846_1
  linear_combination hr

theorem publicBatchWrapper86_f16565 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 846 11) = a (.wire 3 63) * a (.virt 800) := by
  have c52089 := (publicBatchWrapper86_copies1627 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52090 := (publicBatchWrapper86_copies1627 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52091 := (publicBatchWrapper86_copies1627 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_846_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row846 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_846_2
  simp only [← c52089, ← c52090, ← c52091] at e_846_2
  have hr := e_846_2
  linear_combination hr

theorem publicBatchWrapper86_f16566 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 846 15) = a (.wire 3 63) * a (.virt 801) := by
  have c52092 := (publicBatchWrapper86_copies1627 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52093 := (publicBatchWrapper86_copies1627 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52094 := (publicBatchWrapper86_copies1627 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_846_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row846 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_846_3
  simp only [← c52092, ← c52093, ← c52094] at e_846_3
  have hr := e_846_3
  linear_combination hr

theorem publicBatchWrapper86_f16567 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 846 19) = a (.wire 6 19) * a (.virt 970) := by
  have c52095 := (publicBatchWrapper86_copies1627 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c52096 := (publicBatchWrapper86_copies1628 a h).1
  have c52097 := (publicBatchWrapper86_copies1628 a h).2.1
  have e_846_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row846 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_846_4
  simp only [← c52095, ← c52096, ← c52097] at e_846_4
  have hr := e_846_4
  linear_combination hr

theorem publicBatchWrapper86_f16568 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 846 23) = a (.wire 6 19) * a (.virt 971) := by
  have c52098 := (publicBatchWrapper86_copies1628 a h).2.2.1
  have c52099 := (publicBatchWrapper86_copies1628 a h).2.2.2.1
  have c52100 := (publicBatchWrapper86_copies1628 a h).2.2.2.2.1
  have e_846_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row846 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_846_5
  simp only [← c52098, ← c52099, ← c52100] at e_846_5
  have hr := e_846_5
  linear_combination hr

theorem publicBatchWrapper86_f16569 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 846 27) = a (.wire 6 19) * a (.virt 972) := by
  have c52101 := (publicBatchWrapper86_copies1628 a h).2.2.2.2.2.1
  have c52102 := (publicBatchWrapper86_copies1628 a h).2.2.2.2.2.2.1
  have c52103 := (publicBatchWrapper86_copies1628 a h).2.2.2.2.2.2.2.1
  have e_846_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row846 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_846_6
  simp only [← c52101, ← c52102, ← c52103] at e_846_6
  have hr := e_846_6
  linear_combination hr

theorem publicBatchWrapper86_f16570 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 846 31) = a (.wire 6 19) * a (.virt 973) := by
  have c52104 := (publicBatchWrapper86_copies1628 a h).2.2.2.2.2.2.2.2.1
  have c52105 := (publicBatchWrapper86_copies1628 a h).2.2.2.2.2.2.2.2.2.1
  have c52106 := (publicBatchWrapper86_copies1628 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_846_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row846 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_846_7
  simp only [← c52104, ← c52105, ← c52106] at e_846_7
  have hr := e_846_7
  linear_combination hr

theorem publicBatchWrapper86_f16571 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 846 35) = a (.wire 6 19) * a (.virt 974) := by
  have c52107 := (publicBatchWrapper86_copies1628 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c52108 := (publicBatchWrapper86_copies1628 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52109 := (publicBatchWrapper86_copies1628 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_846_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row846 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_846_8
  simp only [← c52107, ← c52108, ← c52109] at e_846_8
  have hr := e_846_8
  linear_combination hr

theorem publicBatchWrapper86_f16572 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 846 39) = a (.wire 6 19) * a (.virt 975) := by
  have c52110 := (publicBatchWrapper86_copies1628 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52111 := (publicBatchWrapper86_copies1628 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52112 := (publicBatchWrapper86_copies1628 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_846_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row846 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_846_9
  simp only [← c52110, ← c52111, ← c52112] at e_846_9
  have hr := e_846_9
  linear_combination hr

theorem publicBatchWrapper86_f16573 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 846 43) = a (.wire 6 19) * a (.virt 976) := by
  have c52113 := (publicBatchWrapper86_copies1628 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52114 := (publicBatchWrapper86_copies1628 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52115 := (publicBatchWrapper86_copies1628 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_846_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row846 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_846_10
  simp only [← c52113, ← c52114, ← c52115] at e_846_10
  have hr := e_846_10
  linear_combination hr

theorem publicBatchWrapper86_f16574 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 846 47) = a (.wire 6 19) * a (.virt 977) := by
  have c52116 := (publicBatchWrapper86_copies1628 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52117 := (publicBatchWrapper86_copies1628 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52118 := (publicBatchWrapper86_copies1628 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_846_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row846 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_846_11
  simp only [← c52116, ← c52117, ← c52118] at e_846_11
  have hr := e_846_11
  linear_combination hr

theorem publicBatchWrapper86_f16575 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 846 51) = a (.wire 6 19) * a (.virt 978) := by
  have c52119 := (publicBatchWrapper86_copies1628 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52120 := (publicBatchWrapper86_copies1628 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52121 := (publicBatchWrapper86_copies1628 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_846_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row846 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_846_12
  simp only [← c52119, ← c52120, ← c52121] at e_846_12
  have hr := e_846_12
  linear_combination hr

theorem publicBatchWrapper86_f16576 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 846 55) = a (.wire 6 19) * a (.virt 979) := by
  have c52122 := (publicBatchWrapper86_copies1628 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52123 := (publicBatchWrapper86_copies1628 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52124 := (publicBatchWrapper86_copies1628 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_846_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row846 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_846_13
  simp only [← c52122, ← c52123, ← c52124] at e_846_13
  have hr := e_846_13
  linear_combination hr

theorem publicBatchWrapper86_f16577 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 846 59) = a (.wire 6 19) * a (.virt 980) := by
  have c52125 := (publicBatchWrapper86_copies1628 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52126 := (publicBatchWrapper86_copies1628 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52127 := (publicBatchWrapper86_copies1628 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_846_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row846 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_846_14
  simp only [← c52125, ← c52126, ← c52127] at e_846_14
  have hr := e_846_14
  linear_combination hr

theorem publicBatchWrapper86_f16578 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 846 63) = a (.wire 6 19) * a (.virt 981) := by
  have c52128 := (publicBatchWrapper86_copies1629 a h).1
  have c52129 := (publicBatchWrapper86_copies1629 a h).2.1
  have c52130 := (publicBatchWrapper86_copies1629 a h).2.2.1
  have e_846_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row846 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_846_15
  simp only [← c52128, ← c52129, ← c52130] at e_846_15
  have hr := e_846_15
  linear_combination hr

theorem publicBatchWrapper86_f16579 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 846 67) = a (.wire 6 19) * a (.virt 982) := by
  have c52131 := (publicBatchWrapper86_copies1629 a h).2.2.2.1
  have c52132 := (publicBatchWrapper86_copies1629 a h).2.2.2.2.1
  have c52133 := (publicBatchWrapper86_copies1629 a h).2.2.2.2.2.1
  have e_846_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row846 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_846_16
  simp only [← c52131, ← c52132, ← c52133] at e_846_16
  have hr := e_846_16
  linear_combination hr

theorem publicBatchWrapper86_f16580 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 846 71) = a (.wire 6 19) * a (.virt 983) := by
  have c52134 := (publicBatchWrapper86_copies1629 a h).2.2.2.2.2.2.1
  have c52135 := (publicBatchWrapper86_copies1629 a h).2.2.2.2.2.2.2.1
  have c52136 := (publicBatchWrapper86_copies1629 a h).2.2.2.2.2.2.2.2.1
  have e_846_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row846 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_846_17
  simp only [← c52134, ← c52135, ← c52136] at e_846_17
  have hr := e_846_17
  linear_combination hr

theorem publicBatchWrapper86_f16581 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 846 75) = a (.wire 6 19) * a (.virt 984) := by
  have c52137 := (publicBatchWrapper86_copies1629 a h).2.2.2.2.2.2.2.2.2.1
  have c52138 := (publicBatchWrapper86_copies1629 a h).2.2.2.2.2.2.2.2.2.2.1
  have c52139 := (publicBatchWrapper86_copies1629 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_846_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row846 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_846_18
  simp only [← c52137, ← c52138, ← c52139] at e_846_18
  have hr := e_846_18
  linear_combination hr

theorem publicBatchWrapper86_f16582 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 846 79) = a (.wire 6 19) * a (.virt 985) := by
  have c52140 := (publicBatchWrapper86_copies1629 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52141 := (publicBatchWrapper86_copies1629 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52142 := (publicBatchWrapper86_copies1629 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_846_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row846 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_846_19
  simp only [← c52140, ← c52141, ← c52142] at e_846_19
  have hr := e_846_19
  linear_combination hr

theorem publicBatchWrapper86_f16583 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 847 3) = a (.wire 6 19) * a (.virt 986) := by
  have c52143 := (publicBatchWrapper86_copies1629 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52144 := (publicBatchWrapper86_copies1629 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52145 := (publicBatchWrapper86_copies1629 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_847_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row847 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_847_0
  simp only [← c52143, ← c52144, ← c52145] at e_847_0
  have hr := e_847_0
  linear_combination hr

theorem publicBatchWrapper86_f16584 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 847 7) = a (.wire 6 19) * a (.virt 987) := by
  have c52146 := (publicBatchWrapper86_copies1629 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52147 := (publicBatchWrapper86_copies1629 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52148 := (publicBatchWrapper86_copies1629 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_847_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row847 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_847_1
  simp only [← c52146, ← c52147, ← c52148] at e_847_1
  have hr := e_847_1
  linear_combination hr

theorem publicBatchWrapper86_f16585 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 847 11) = a (.wire 6 19) * a (.virt 988) := by
  have c52149 := (publicBatchWrapper86_copies1629 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52150 := (publicBatchWrapper86_copies1629 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52151 := (publicBatchWrapper86_copies1629 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_847_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row847 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_847_2
  simp only [← c52149, ← c52150, ← c52151] at e_847_2
  have hr := e_847_2
  linear_combination hr

theorem publicBatchWrapper86_f16586 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 847 15) = a (.wire 6 19) * a (.virt 989) := by
  have c52152 := (publicBatchWrapper86_copies1629 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52153 := (publicBatchWrapper86_copies1629 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52154 := (publicBatchWrapper86_copies1629 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_847_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row847 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_847_3
  simp only [← c52152, ← c52153, ← c52154] at e_847_3
  have hr := e_847_3
  linear_combination hr

theorem publicBatchWrapper86_f16587 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 847 19) = a (.wire 6 19) * a (.virt 990) := by
  have c52155 := (publicBatchWrapper86_copies1629 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52156 := (publicBatchWrapper86_copies1629 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52157 := (publicBatchWrapper86_copies1629 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_847_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row847 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_847_4
  simp only [← c52155, ← c52156, ← c52157] at e_847_4
  have hr := e_847_4
  linear_combination hr

theorem publicBatchWrapper86_f16588 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 847 23) = a (.wire 6 19) * a (.virt 991) := by
  have c52158 := (publicBatchWrapper86_copies1629 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52159 := (publicBatchWrapper86_copies1629 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c52160 := (publicBatchWrapper86_copies1630 a h).1
  have e_847_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row847 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_847_5
  simp only [← c52158, ← c52159, ← c52160] at e_847_5
  have hr := e_847_5
  linear_combination hr

theorem publicBatchWrapper86_f16589 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 847 27) = a (.wire 6 19) * a (.virt 992) := by
  have c52161 := (publicBatchWrapper86_copies1630 a h).2.1
  have c52162 := (publicBatchWrapper86_copies1630 a h).2.2.1
  have c52163 := (publicBatchWrapper86_copies1630 a h).2.2.2.1
  have e_847_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row847 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_847_6
  simp only [← c52161, ← c52162, ← c52163] at e_847_6
  have hr := e_847_6
  linear_combination hr

theorem publicBatchWrapper86_f16590 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 847 31) = a (.wire 6 19) * a (.virt 993) := by
  have c52164 := (publicBatchWrapper86_copies1630 a h).2.2.2.2.1
  have c52165 := (publicBatchWrapper86_copies1630 a h).2.2.2.2.2.1
  have c52166 := (publicBatchWrapper86_copies1630 a h).2.2.2.2.2.2.1
  have e_847_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row847 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_847_7
  simp only [← c52164, ← c52165, ← c52166] at e_847_7
  have hr := e_847_7
  linear_combination hr

theorem publicBatchWrapper86_f16591 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 847 35) = a (.wire 6 19) * a (.virt 994) := by
  have c52167 := (publicBatchWrapper86_copies1630 a h).2.2.2.2.2.2.2.1
  have c52168 := (publicBatchWrapper86_copies1630 a h).2.2.2.2.2.2.2.2.1
  have c52169 := (publicBatchWrapper86_copies1630 a h).2.2.2.2.2.2.2.2.2.1
  have e_847_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row847 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_847_8
  simp only [← c52167, ← c52168, ← c52169] at e_847_8
  have hr := e_847_8
  linear_combination hr

theorem publicBatchWrapper86_f16592 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 847 39) = a (.wire 6 19) * a (.virt 995) := by
  have c52170 := (publicBatchWrapper86_copies1630 a h).2.2.2.2.2.2.2.2.2.2.1
  have c52171 := (publicBatchWrapper86_copies1630 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c52172 := (publicBatchWrapper86_copies1630 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_847_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row847 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_847_9
  simp only [← c52170, ← c52171, ← c52172] at e_847_9
  have hr := e_847_9
  linear_combination hr

theorem publicBatchWrapper86_f16593 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 847 43) = a (.wire 6 19) * a (.virt 996) := by
  have c52173 := (publicBatchWrapper86_copies1630 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52174 := (publicBatchWrapper86_copies1630 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52175 := (publicBatchWrapper86_copies1630 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_847_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row847 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_847_10
  simp only [← c52173, ← c52174, ← c52175] at e_847_10
  have hr := e_847_10
  linear_combination hr

theorem publicBatchWrapper86_f16594 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 847 47) = a (.wire 6 19) * a (.virt 997) := by
  have c52176 := (publicBatchWrapper86_copies1630 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52177 := (publicBatchWrapper86_copies1630 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52178 := (publicBatchWrapper86_copies1630 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_847_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row847 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_847_11
  simp only [← c52176, ← c52177, ← c52178] at e_847_11
  have hr := e_847_11
  linear_combination hr

theorem publicBatchWrapper86_f16595 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 847 51) = a (.wire 6 19) * a (.virt 998) := by
  have c52179 := (publicBatchWrapper86_copies1630 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52180 := (publicBatchWrapper86_copies1630 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52181 := (publicBatchWrapper86_copies1630 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_847_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row847 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_847_12
  simp only [← c52179, ← c52180, ← c52181] at e_847_12
  have hr := e_847_12
  linear_combination hr

theorem publicBatchWrapper86_f16596 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 847 55) = a (.wire 6 19) * a (.virt 999) := by
  have c52182 := (publicBatchWrapper86_copies1630 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52183 := (publicBatchWrapper86_copies1630 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52184 := (publicBatchWrapper86_copies1630 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_847_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row847 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_847_13
  simp only [← c52182, ← c52183, ← c52184] at e_847_13
  have hr := e_847_13
  linear_combination hr

theorem publicBatchWrapper86_f16597 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 847 59) = a (.wire 6 19) * a (.virt 1000) := by
  have c52185 := (publicBatchWrapper86_copies1630 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52186 := (publicBatchWrapper86_copies1630 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52187 := (publicBatchWrapper86_copies1630 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_847_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row847 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_847_14
  simp only [← c52185, ← c52186, ← c52187] at e_847_14
  have hr := e_847_14
  linear_combination hr

theorem publicBatchWrapper86_f16598 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 847 63) = a (.wire 6 19) * a (.virt 1001) := by
  have c52188 := (publicBatchWrapper86_copies1630 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52189 := (publicBatchWrapper86_copies1630 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52190 := (publicBatchWrapper86_copies1630 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_847_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row847 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_847_15
  simp only [← c52188, ← c52189, ← c52190] at e_847_15
  have hr := e_847_15
  linear_combination hr

theorem publicBatchWrapper86_f16599 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 847 67) = a (.wire 6 55) * a (.virt 1170) := by
  have c52191 := (publicBatchWrapper86_copies1630 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c52192 := (publicBatchWrapper86_copies1631 a h).1
  have c52193 := (publicBatchWrapper86_copies1631 a h).2.1
  have e_847_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row847 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_847_16
  simp only [← c52191, ← c52192, ← c52193] at e_847_16
  have hr := e_847_16
  linear_combination hr

theorem publicBatchWrapper86_f16600 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 847 71) = a (.wire 6 55) * a (.virt 1171) := by
  have c52194 := (publicBatchWrapper86_copies1631 a h).2.2.1
  have c52195 := (publicBatchWrapper86_copies1631 a h).2.2.2.1
  have c52196 := (publicBatchWrapper86_copies1631 a h).2.2.2.2.1
  have e_847_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row847 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_847_17
  simp only [← c52194, ← c52195, ← c52196] at e_847_17
  have hr := e_847_17
  linear_combination hr

theorem publicBatchWrapper86_f16601 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 847 75) = a (.wire 6 55) * a (.virt 1172) := by
  have c52197 := (publicBatchWrapper86_copies1631 a h).2.2.2.2.2.1
  have c52198 := (publicBatchWrapper86_copies1631 a h).2.2.2.2.2.2.1
  have c52199 := (publicBatchWrapper86_copies1631 a h).2.2.2.2.2.2.2.1
  have e_847_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row847 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_847_18
  simp only [← c52197, ← c52198, ← c52199] at e_847_18
  have hr := e_847_18
  linear_combination hr

theorem publicBatchWrapper86_f16602 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 847 79) = a (.wire 6 55) * a (.virt 1173) := by
  have c52200 := (publicBatchWrapper86_copies1631 a h).2.2.2.2.2.2.2.2.1
  have c52201 := (publicBatchWrapper86_copies1631 a h).2.2.2.2.2.2.2.2.2.1
  have c52202 := (publicBatchWrapper86_copies1631 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_847_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row847 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_847_19
  simp only [← c52200, ← c52201, ← c52202] at e_847_19
  have hr := e_847_19
  linear_combination hr

theorem publicBatchWrapper86_f16603 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 848 3) = a (.wire 6 55) * a (.virt 1174) := by
  have c52203 := (publicBatchWrapper86_copies1631 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c52204 := (publicBatchWrapper86_copies1631 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52205 := (publicBatchWrapper86_copies1631 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_848_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row848 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_848_0
  simp only [← c52203, ← c52204, ← c52205] at e_848_0
  have hr := e_848_0
  linear_combination hr

theorem publicBatchWrapper86_f16604 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 848 7) = a (.wire 6 55) * a (.virt 1175) := by
  have c52206 := (publicBatchWrapper86_copies1631 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52207 := (publicBatchWrapper86_copies1631 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52208 := (publicBatchWrapper86_copies1631 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_848_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row848 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_848_1
  simp only [← c52206, ← c52207, ← c52208] at e_848_1
  have hr := e_848_1
  linear_combination hr

theorem publicBatchWrapper86_f16605 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 848 11) = a (.wire 6 55) * a (.virt 1176) := by
  have c52209 := (publicBatchWrapper86_copies1631 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52210 := (publicBatchWrapper86_copies1631 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52211 := (publicBatchWrapper86_copies1631 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_848_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row848 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_848_2
  simp only [← c52209, ← c52210, ← c52211] at e_848_2
  have hr := e_848_2
  linear_combination hr

theorem publicBatchWrapper86_f16606 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 848 15) = a (.wire 6 55) * a (.virt 1177) := by
  have c52212 := (publicBatchWrapper86_copies1631 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52213 := (publicBatchWrapper86_copies1631 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52214 := (publicBatchWrapper86_copies1631 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_848_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row848 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_848_3
  simp only [← c52212, ← c52213, ← c52214] at e_848_3
  have hr := e_848_3
  linear_combination hr

theorem publicBatchWrapper86_f16607 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 848 19) = a (.wire 6 55) * a (.virt 1178) := by
  have c52215 := (publicBatchWrapper86_copies1631 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52216 := (publicBatchWrapper86_copies1631 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52217 := (publicBatchWrapper86_copies1631 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_848_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row848 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_848_4
  simp only [← c52215, ← c52216, ← c52217] at e_848_4
  have hr := e_848_4
  linear_combination hr

theorem publicBatchWrapper86_f16608 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 848 23) = a (.wire 6 55) * a (.virt 1179) := by
  have c52218 := (publicBatchWrapper86_copies1631 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52219 := (publicBatchWrapper86_copies1631 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52220 := (publicBatchWrapper86_copies1631 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_848_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row848 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_848_5
  simp only [← c52218, ← c52219, ← c52220] at e_848_5
  have hr := e_848_5
  linear_combination hr

theorem publicBatchWrapper86_f16609 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 848 27) = a (.wire 6 55) * a (.virt 1180) := by
  have c52221 := (publicBatchWrapper86_copies1631 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52222 := (publicBatchWrapper86_copies1631 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52223 := (publicBatchWrapper86_copies1631 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_848_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row848 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_848_6
  simp only [← c52221, ← c52222, ← c52223] at e_848_6
  have hr := e_848_6
  linear_combination hr

theorem publicBatchWrapper86_f16610 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 848 31) = a (.wire 6 55) * a (.virt 1181) := by
  have c52224 := (publicBatchWrapper86_copies1632 a h).1
  have c52225 := (publicBatchWrapper86_copies1632 a h).2.1
  have c52226 := (publicBatchWrapper86_copies1632 a h).2.2.1
  have e_848_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row848 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_848_7
  simp only [← c52224, ← c52225, ← c52226] at e_848_7
  have hr := e_848_7
  linear_combination hr

theorem publicBatchWrapper86_f16611 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 848 35) = a (.wire 6 55) * a (.virt 1182) := by
  have c52227 := (publicBatchWrapper86_copies1632 a h).2.2.2.1
  have c52228 := (publicBatchWrapper86_copies1632 a h).2.2.2.2.1
  have c52229 := (publicBatchWrapper86_copies1632 a h).2.2.2.2.2.1
  have e_848_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row848 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_848_8
  simp only [← c52227, ← c52228, ← c52229] at e_848_8
  have hr := e_848_8
  linear_combination hr

theorem publicBatchWrapper86_f16612 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 848 39) = a (.wire 6 55) * a (.virt 1183) := by
  have c52230 := (publicBatchWrapper86_copies1632 a h).2.2.2.2.2.2.1
  have c52231 := (publicBatchWrapper86_copies1632 a h).2.2.2.2.2.2.2.1
  have c52232 := (publicBatchWrapper86_copies1632 a h).2.2.2.2.2.2.2.2.1
  have e_848_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row848 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_848_9
  simp only [← c52230, ← c52231, ← c52232] at e_848_9
  have hr := e_848_9
  linear_combination hr

theorem publicBatchWrapper86_f16613 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 848 43) = a (.wire 6 55) * a (.virt 1184) := by
  have c52233 := (publicBatchWrapper86_copies1632 a h).2.2.2.2.2.2.2.2.2.1
  have c52234 := (publicBatchWrapper86_copies1632 a h).2.2.2.2.2.2.2.2.2.2.1
  have c52235 := (publicBatchWrapper86_copies1632 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_848_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row848 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_848_10
  simp only [← c52233, ← c52234, ← c52235] at e_848_10
  have hr := e_848_10
  linear_combination hr

theorem publicBatchWrapper86_f16614 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 848 47) = a (.wire 6 55) * a (.virt 1185) := by
  have c52236 := (publicBatchWrapper86_copies1632 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52237 := (publicBatchWrapper86_copies1632 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52238 := (publicBatchWrapper86_copies1632 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_848_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row848 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_848_11
  simp only [← c52236, ← c52237, ← c52238] at e_848_11
  have hr := e_848_11
  linear_combination hr

theorem publicBatchWrapper86_f16615 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 848 51) = a (.wire 6 55) * a (.virt 1186) := by
  have c52239 := (publicBatchWrapper86_copies1632 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52240 := (publicBatchWrapper86_copies1632 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52241 := (publicBatchWrapper86_copies1632 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_848_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row848 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_848_12
  simp only [← c52239, ← c52240, ← c52241] at e_848_12
  have hr := e_848_12
  linear_combination hr

theorem publicBatchWrapper86_f16616 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 848 55) = a (.wire 6 55) * a (.virt 1187) := by
  have c52242 := (publicBatchWrapper86_copies1632 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52243 := (publicBatchWrapper86_copies1632 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52244 := (publicBatchWrapper86_copies1632 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_848_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row848 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_848_13
  simp only [← c52242, ← c52243, ← c52244] at e_848_13
  have hr := e_848_13
  linear_combination hr

theorem publicBatchWrapper86_f16617 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 848 59) = a (.wire 6 55) * a (.virt 1188) := by
  have c52245 := (publicBatchWrapper86_copies1632 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52246 := (publicBatchWrapper86_copies1632 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52247 := (publicBatchWrapper86_copies1632 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_848_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row848 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_848_14
  simp only [← c52245, ← c52246, ← c52247] at e_848_14
  have hr := e_848_14
  linear_combination hr

theorem publicBatchWrapper86_f16618 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 848 63) = a (.wire 6 55) * a (.virt 1189) := by
  have c52248 := (publicBatchWrapper86_copies1632 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52249 := (publicBatchWrapper86_copies1632 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52250 := (publicBatchWrapper86_copies1632 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_848_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row848 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_848_15
  simp only [← c52248, ← c52249, ← c52250] at e_848_15
  have hr := e_848_15
  linear_combination hr

theorem publicBatchWrapper86_f16619 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 848 67) = a (.wire 6 55) * a (.virt 1190) := by
  have c52251 := (publicBatchWrapper86_copies1632 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52252 := (publicBatchWrapper86_copies1632 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52253 := (publicBatchWrapper86_copies1632 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_848_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row848 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_848_16
  simp only [← c52251, ← c52252, ← c52253] at e_848_16
  have hr := e_848_16
  linear_combination hr

theorem publicBatchWrapper86_f16620 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 848 71) = a (.wire 6 55) * a (.virt 1191) := by
  have c52254 := (publicBatchWrapper86_copies1632 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52255 := (publicBatchWrapper86_copies1632 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c52256 := (publicBatchWrapper86_copies1633 a h).1
  have e_848_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row848 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_848_17
  simp only [← c52254, ← c52255, ← c52256] at e_848_17
  have hr := e_848_17
  linear_combination hr

theorem publicBatchWrapper86_f16621 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 848 75) = a (.wire 6 55) * a (.virt 1192) := by
  have c52257 := (publicBatchWrapper86_copies1633 a h).2.1
  have c52258 := (publicBatchWrapper86_copies1633 a h).2.2.1
  have c52259 := (publicBatchWrapper86_copies1633 a h).2.2.2.1
  have e_848_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row848 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_848_18
  simp only [← c52257, ← c52258, ← c52259] at e_848_18
  have hr := e_848_18
  linear_combination hr

theorem publicBatchWrapper86_f16622 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 848 79) = a (.wire 6 55) * a (.virt 1193) := by
  have c52260 := (publicBatchWrapper86_copies1633 a h).2.2.2.2.1
  have c52261 := (publicBatchWrapper86_copies1633 a h).2.2.2.2.2.1
  have c52262 := (publicBatchWrapper86_copies1633 a h).2.2.2.2.2.2.1
  have e_848_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row848 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_848_19
  simp only [← c52260, ← c52261, ← c52262] at e_848_19
  have hr := e_848_19
  linear_combination hr

theorem publicBatchWrapper86_f16623 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 849 3) = a (.wire 6 55) * a (.virt 1194) := by
  have c52263 := (publicBatchWrapper86_copies1633 a h).2.2.2.2.2.2.2.1
  have c52264 := (publicBatchWrapper86_copies1633 a h).2.2.2.2.2.2.2.2.1
  have c52265 := (publicBatchWrapper86_copies1633 a h).2.2.2.2.2.2.2.2.2.1
  have e_849_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row849 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_849_0
  simp only [← c52263, ← c52264, ← c52265] at e_849_0
  have hr := e_849_0
  linear_combination hr

theorem publicBatchWrapper86_f16624 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 849 7) = a (.wire 6 55) * a (.virt 1195) := by
  have c52266 := (publicBatchWrapper86_copies1633 a h).2.2.2.2.2.2.2.2.2.2.1
  have c52267 := (publicBatchWrapper86_copies1633 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c52268 := (publicBatchWrapper86_copies1633 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_849_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row849 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_849_1
  simp only [← c52266, ← c52267, ← c52268] at e_849_1
  have hr := e_849_1
  linear_combination hr

theorem publicBatchWrapper86_f16625 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 849 11) = a (.wire 6 55) * a (.virt 1196) := by
  have c52269 := (publicBatchWrapper86_copies1633 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52270 := (publicBatchWrapper86_copies1633 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52271 := (publicBatchWrapper86_copies1633 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_849_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row849 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_849_2
  simp only [← c52269, ← c52270, ← c52271] at e_849_2
  have hr := e_849_2
  linear_combination hr

theorem publicBatchWrapper86_f16626 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 849 15) = a (.wire 6 55) * a (.virt 1197) := by
  have c52272 := (publicBatchWrapper86_copies1633 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52273 := (publicBatchWrapper86_copies1633 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52274 := (publicBatchWrapper86_copies1633 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_849_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row849 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_849_3
  simp only [← c52272, ← c52273, ← c52274] at e_849_3
  have hr := e_849_3
  linear_combination hr

theorem publicBatchWrapper86_f16627 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 849 19) = a (.wire 6 55) * a (.virt 1198) := by
  have c52275 := (publicBatchWrapper86_copies1633 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52276 := (publicBatchWrapper86_copies1633 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52277 := (publicBatchWrapper86_copies1633 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_849_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row849 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_849_4
  simp only [← c52275, ← c52276, ← c52277] at e_849_4
  have hr := e_849_4
  linear_combination hr

theorem publicBatchWrapper86_f16628 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 849 23) = a (.wire 6 55) * a (.virt 1199) := by
  have c52278 := (publicBatchWrapper86_copies1633 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52279 := (publicBatchWrapper86_copies1633 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52280 := (publicBatchWrapper86_copies1633 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_849_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row849 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_849_5
  simp only [← c52278, ← c52279, ← c52280] at e_849_5
  have hr := e_849_5
  linear_combination hr

theorem publicBatchWrapper86_f16629 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 849 27) = a (.wire 6 55) * a (.virt 1200) := by
  have c52281 := (publicBatchWrapper86_copies1633 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52282 := (publicBatchWrapper86_copies1633 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52283 := (publicBatchWrapper86_copies1633 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_849_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row849 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_849_6
  simp only [← c52281, ← c52282, ← c52283] at e_849_6
  have hr := e_849_6
  linear_combination hr

theorem publicBatchWrapper86_f16630 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 849 31) = a (.wire 6 55) * a (.virt 1201) := by
  have c52284 := (publicBatchWrapper86_copies1633 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52285 := (publicBatchWrapper86_copies1633 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52286 := (publicBatchWrapper86_copies1633 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_849_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row849 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_849_7
  simp only [← c52284, ← c52285, ← c52286] at e_849_7
  have hr := e_849_7
  linear_combination hr

theorem publicBatchWrapper86_f16631 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 849 35) = a (.wire 8 11) * a (.virt 1370) := by
  have c52287 := (publicBatchWrapper86_copies1633 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c52288 := (publicBatchWrapper86_copies1634 a h).1
  have c52289 := (publicBatchWrapper86_copies1634 a h).2.1
  have e_849_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row849 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_849_8
  simp only [← c52287, ← c52288, ← c52289] at e_849_8
  have hr := e_849_8
  linear_combination hr

theorem publicBatchWrapper86_f16632 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 849 39) = a (.wire 8 11) * a (.virt 1371) := by
  have c52290 := (publicBatchWrapper86_copies1634 a h).2.2.1
  have c52291 := (publicBatchWrapper86_copies1634 a h).2.2.2.1
  have c52292 := (publicBatchWrapper86_copies1634 a h).2.2.2.2.1
  have e_849_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row849 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_849_9
  simp only [← c52290, ← c52291, ← c52292] at e_849_9
  have hr := e_849_9
  linear_combination hr

theorem publicBatchWrapper86_f16633 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 849 43) = a (.wire 8 11) * a (.virt 1372) := by
  have c52293 := (publicBatchWrapper86_copies1634 a h).2.2.2.2.2.1
  have c52294 := (publicBatchWrapper86_copies1634 a h).2.2.2.2.2.2.1
  have c52295 := (publicBatchWrapper86_copies1634 a h).2.2.2.2.2.2.2.1
  have e_849_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row849 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_849_10
  simp only [← c52293, ← c52294, ← c52295] at e_849_10
  have hr := e_849_10
  linear_combination hr

theorem publicBatchWrapper86_f16634 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 849 47) = a (.wire 8 11) * a (.virt 1373) := by
  have c52296 := (publicBatchWrapper86_copies1634 a h).2.2.2.2.2.2.2.2.1
  have c52297 := (publicBatchWrapper86_copies1634 a h).2.2.2.2.2.2.2.2.2.1
  have c52298 := (publicBatchWrapper86_copies1634 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_849_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row849 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_849_11
  simp only [← c52296, ← c52297, ← c52298] at e_849_11
  have hr := e_849_11
  linear_combination hr

theorem publicBatchWrapper86_f16635 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 849 51) = a (.wire 8 11) * a (.virt 1374) := by
  have c52299 := (publicBatchWrapper86_copies1634 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c52300 := (publicBatchWrapper86_copies1634 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52301 := (publicBatchWrapper86_copies1634 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_849_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row849 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_849_12
  simp only [← c52299, ← c52300, ← c52301] at e_849_12
  have hr := e_849_12
  linear_combination hr

theorem publicBatchWrapper86_f16636 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 849 55) = a (.wire 8 11) * a (.virt 1375) := by
  have c52302 := (publicBatchWrapper86_copies1634 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52303 := (publicBatchWrapper86_copies1634 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52304 := (publicBatchWrapper86_copies1634 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_849_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row849 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_849_13
  simp only [← c52302, ← c52303, ← c52304] at e_849_13
  have hr := e_849_13
  linear_combination hr

theorem publicBatchWrapper86_f16637 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 849 59) = a (.wire 8 11) * a (.virt 1376) := by
  have c52305 := (publicBatchWrapper86_copies1634 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52306 := (publicBatchWrapper86_copies1634 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52307 := (publicBatchWrapper86_copies1634 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_849_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row849 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_849_14
  simp only [← c52305, ← c52306, ← c52307] at e_849_14
  have hr := e_849_14
  linear_combination hr

theorem publicBatchWrapper86_f16638 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 849 63) = a (.wire 8 11) * a (.virt 1377) := by
  have c52308 := (publicBatchWrapper86_copies1634 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52309 := (publicBatchWrapper86_copies1634 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52310 := (publicBatchWrapper86_copies1634 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_849_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row849 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_849_15
  simp only [← c52308, ← c52309, ← c52310] at e_849_15
  have hr := e_849_15
  linear_combination hr

theorem publicBatchWrapper86_f16639 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 849 67) = a (.wire 8 11) * a (.virt 1378) := by
  have c52311 := (publicBatchWrapper86_copies1634 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52312 := (publicBatchWrapper86_copies1634 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52313 := (publicBatchWrapper86_copies1634 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_849_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row849 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_849_16
  simp only [← c52311, ← c52312, ← c52313] at e_849_16
  have hr := e_849_16
  linear_combination hr

theorem publicBatchWrapper86_f16640 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 849 71) = a (.wire 8 11) * a (.virt 1379) := by
  have c52314 := (publicBatchWrapper86_copies1634 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52315 := (publicBatchWrapper86_copies1634 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52316 := (publicBatchWrapper86_copies1634 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_849_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row849 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_849_17
  simp only [← c52314, ← c52315, ← c52316] at e_849_17
  have hr := e_849_17
  linear_combination hr

theorem publicBatchWrapper86_f16641 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 849 75) = a (.wire 8 11) * a (.virt 1380) := by
  have c52317 := (publicBatchWrapper86_copies1634 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52318 := (publicBatchWrapper86_copies1634 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52319 := (publicBatchWrapper86_copies1634 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_849_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row849 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_849_18
  simp only [← c52317, ← c52318, ← c52319] at e_849_18
  have hr := e_849_18
  linear_combination hr

theorem publicBatchWrapper86_f16642 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 849 79) = a (.wire 8 11) * a (.virt 1381) := by
  have c52320 := (publicBatchWrapper86_copies1635 a h).1
  have c52321 := (publicBatchWrapper86_copies1635 a h).2.1
  have c52322 := (publicBatchWrapper86_copies1635 a h).2.2.1
  have e_849_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row849 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_849_19
  simp only [← c52320, ← c52321, ← c52322] at e_849_19
  have hr := e_849_19
  linear_combination hr

theorem publicBatchWrapper86_f16643 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 850 3) = a (.wire 8 11) * a (.virt 1382) := by
  have c52323 := (publicBatchWrapper86_copies1635 a h).2.2.2.1
  have c52324 := (publicBatchWrapper86_copies1635 a h).2.2.2.2.1
  have c52325 := (publicBatchWrapper86_copies1635 a h).2.2.2.2.2.1
  have e_850_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row850 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_850_0
  simp only [← c52323, ← c52324, ← c52325] at e_850_0
  have hr := e_850_0
  linear_combination hr

theorem publicBatchWrapper86_f16644 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 850 7) = a (.wire 8 11) * a (.virt 1383) := by
  have c52326 := (publicBatchWrapper86_copies1635 a h).2.2.2.2.2.2.1
  have c52327 := (publicBatchWrapper86_copies1635 a h).2.2.2.2.2.2.2.1
  have c52328 := (publicBatchWrapper86_copies1635 a h).2.2.2.2.2.2.2.2.1
  have e_850_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row850 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_850_1
  simp only [← c52326, ← c52327, ← c52328] at e_850_1
  have hr := e_850_1
  linear_combination hr

theorem publicBatchWrapper86_f16645 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 850 11) = a (.wire 8 11) * a (.virt 1384) := by
  have c52329 := (publicBatchWrapper86_copies1635 a h).2.2.2.2.2.2.2.2.2.1
  have c52330 := (publicBatchWrapper86_copies1635 a h).2.2.2.2.2.2.2.2.2.2.1
  have c52331 := (publicBatchWrapper86_copies1635 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_850_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row850 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_850_2
  simp only [← c52329, ← c52330, ← c52331] at e_850_2
  have hr := e_850_2
  linear_combination hr

theorem publicBatchWrapper86_f16646 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 850 15) = a (.wire 8 11) * a (.virt 1385) := by
  have c52332 := (publicBatchWrapper86_copies1635 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52333 := (publicBatchWrapper86_copies1635 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52334 := (publicBatchWrapper86_copies1635 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_850_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row850 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_850_3
  simp only [← c52332, ← c52333, ← c52334] at e_850_3
  have hr := e_850_3
  linear_combination hr

theorem publicBatchWrapper86_f16647 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 850 19) = a (.wire 8 11) * a (.virt 1386) := by
  have c52335 := (publicBatchWrapper86_copies1635 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52336 := (publicBatchWrapper86_copies1635 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52337 := (publicBatchWrapper86_copies1635 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_850_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row850 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_850_4
  simp only [← c52335, ← c52336, ← c52337] at e_850_4
  have hr := e_850_4
  linear_combination hr

theorem publicBatchWrapper86_f16648 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 850 23) = a (.wire 8 11) * a (.virt 1387) := by
  have c52338 := (publicBatchWrapper86_copies1635 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52339 := (publicBatchWrapper86_copies1635 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52340 := (publicBatchWrapper86_copies1635 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_850_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row850 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_850_5
  simp only [← c52338, ← c52339, ← c52340] at e_850_5
  have hr := e_850_5
  linear_combination hr

theorem publicBatchWrapper86_f16649 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 850 27) = a (.wire 8 11) * a (.virt 1388) := by
  have c52341 := (publicBatchWrapper86_copies1635 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52342 := (publicBatchWrapper86_copies1635 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52343 := (publicBatchWrapper86_copies1635 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_850_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row850 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_850_6
  simp only [← c52341, ← c52342, ← c52343] at e_850_6
  have hr := e_850_6
  linear_combination hr

theorem publicBatchWrapper86_f16650 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 850 31) = a (.wire 8 11) * a (.virt 1389) := by
  have c52344 := (publicBatchWrapper86_copies1635 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52345 := (publicBatchWrapper86_copies1635 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52346 := (publicBatchWrapper86_copies1635 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_850_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row850 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_850_7
  simp only [← c52344, ← c52345, ← c52346] at e_850_7
  have hr := e_850_7
  linear_combination hr

theorem publicBatchWrapper86_f16651 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 850 35) = a (.wire 8 11) * a (.virt 1390) := by
  have c52347 := (publicBatchWrapper86_copies1635 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52348 := (publicBatchWrapper86_copies1635 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52349 := (publicBatchWrapper86_copies1635 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_850_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row850 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_850_8
  simp only [← c52347, ← c52348, ← c52349] at e_850_8
  have hr := e_850_8
  linear_combination hr

theorem publicBatchWrapper86_f16652 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 850 39) = a (.wire 8 11) * a (.virt 1391) := by
  have c52350 := (publicBatchWrapper86_copies1635 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52351 := (publicBatchWrapper86_copies1635 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c52352 := (publicBatchWrapper86_copies1636 a h).1
  have e_850_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row850 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_850_9
  simp only [← c52350, ← c52351, ← c52352] at e_850_9
  have hr := e_850_9
  linear_combination hr

theorem publicBatchWrapper86_f16653 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 850 43) = a (.wire 8 11) * a (.virt 1392) := by
  have c52353 := (publicBatchWrapper86_copies1636 a h).2.1
  have c52354 := (publicBatchWrapper86_copies1636 a h).2.2.1
  have c52355 := (publicBatchWrapper86_copies1636 a h).2.2.2.1
  have e_850_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row850 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_850_10
  simp only [← c52353, ← c52354, ← c52355] at e_850_10
  have hr := e_850_10
  linear_combination hr

theorem publicBatchWrapper86_f16654 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 850 47) = a (.wire 8 11) * a (.virt 1393) := by
  have c52356 := (publicBatchWrapper86_copies1636 a h).2.2.2.2.1
  have c52357 := (publicBatchWrapper86_copies1636 a h).2.2.2.2.2.1
  have c52358 := (publicBatchWrapper86_copies1636 a h).2.2.2.2.2.2.1
  have e_850_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row850 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_850_11
  simp only [← c52356, ← c52357, ← c52358] at e_850_11
  have hr := e_850_11
  linear_combination hr

theorem publicBatchWrapper86_f16655 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 850 51) = a (.wire 8 11) * a (.virt 1394) := by
  have c52359 := (publicBatchWrapper86_copies1636 a h).2.2.2.2.2.2.2.1
  have c52360 := (publicBatchWrapper86_copies1636 a h).2.2.2.2.2.2.2.2.1
  have c52361 := (publicBatchWrapper86_copies1636 a h).2.2.2.2.2.2.2.2.2.1
  have e_850_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row850 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_850_12
  simp only [← c52359, ← c52360, ← c52361] at e_850_12
  have hr := e_850_12
  linear_combination hr

theorem publicBatchWrapper86_f16656 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 850 55) = a (.wire 8 11) * a (.virt 1395) := by
  have c52362 := (publicBatchWrapper86_copies1636 a h).2.2.2.2.2.2.2.2.2.2.1
  have c52363 := (publicBatchWrapper86_copies1636 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c52364 := (publicBatchWrapper86_copies1636 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_850_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row850 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_850_13
  simp only [← c52362, ← c52363, ← c52364] at e_850_13
  have hr := e_850_13
  linear_combination hr

theorem publicBatchWrapper86_f16657 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 850 59) = a (.wire 8 11) * a (.virt 1396) := by
  have c52365 := (publicBatchWrapper86_copies1636 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52366 := (publicBatchWrapper86_copies1636 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52367 := (publicBatchWrapper86_copies1636 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_850_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row850 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_850_14
  simp only [← c52365, ← c52366, ← c52367] at e_850_14
  have hr := e_850_14
  linear_combination hr

theorem publicBatchWrapper86_f16658 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 850 63) = a (.wire 8 11) * a (.virt 1397) := by
  have c52368 := (publicBatchWrapper86_copies1636 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52369 := (publicBatchWrapper86_copies1636 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52370 := (publicBatchWrapper86_copies1636 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_850_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row850 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_850_15
  simp only [← c52368, ← c52369, ← c52370] at e_850_15
  have hr := e_850_15
  linear_combination hr

theorem publicBatchWrapper86_f16659 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 850 67) = a (.wire 8 11) * a (.virt 1398) := by
  have c52371 := (publicBatchWrapper86_copies1636 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52372 := (publicBatchWrapper86_copies1636 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52373 := (publicBatchWrapper86_copies1636 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_850_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row850 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_850_16
  simp only [← c52371, ← c52372, ← c52373] at e_850_16
  have hr := e_850_16
  linear_combination hr

theorem publicBatchWrapper86_f16660 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 850 71) = a (.wire 8 11) * a (.virt 1399) := by
  have c52374 := (publicBatchWrapper86_copies1636 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52375 := (publicBatchWrapper86_copies1636 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52376 := (publicBatchWrapper86_copies1636 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_850_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row850 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_850_17
  simp only [← c52374, ← c52375, ← c52376] at e_850_17
  have hr := e_850_17
  linear_combination hr

theorem publicBatchWrapper86_f16661 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 850 75) = a (.wire 8 11) * a (.virt 1400) := by
  have c52377 := (publicBatchWrapper86_copies1636 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52378 := (publicBatchWrapper86_copies1636 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52379 := (publicBatchWrapper86_copies1636 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_850_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row850 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_850_18
  simp only [← c52377, ← c52378, ← c52379] at e_850_18
  have hr := e_850_18
  linear_combination hr

theorem publicBatchWrapper86_f16662 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 850 79) = a (.wire 8 11) * a (.virt 1401) := by
  have c52380 := (publicBatchWrapper86_copies1636 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52381 := (publicBatchWrapper86_copies1636 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52382 := (publicBatchWrapper86_copies1636 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_850_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row850 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_850_19
  simp only [← c52380, ← c52381, ← c52382] at e_850_19
  have hr := e_850_19
  linear_combination hr

theorem publicBatchWrapper86_f16663 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 851 3) = a (.wire 8 47) * a (.virt 1570) := by
  have c52383 := (publicBatchWrapper86_copies1636 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c52384 := (publicBatchWrapper86_copies1637 a h).1
  have c52385 := (publicBatchWrapper86_copies1637 a h).2.1
  have e_851_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row851 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_851_0
  simp only [← c52383, ← c52384, ← c52385] at e_851_0
  have hr := e_851_0
  linear_combination hr

theorem publicBatchWrapper86_f16664 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 851 7) = a (.wire 8 47) * a (.virt 1571) := by
  have c52386 := (publicBatchWrapper86_copies1637 a h).2.2.1
  have c52387 := (publicBatchWrapper86_copies1637 a h).2.2.2.1
  have c52388 := (publicBatchWrapper86_copies1637 a h).2.2.2.2.1
  have e_851_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row851 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_851_1
  simp only [← c52386, ← c52387, ← c52388] at e_851_1
  have hr := e_851_1
  linear_combination hr

theorem publicBatchWrapper86_f16665 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 851 11) = a (.wire 8 47) * a (.virt 1572) := by
  have c52389 := (publicBatchWrapper86_copies1637 a h).2.2.2.2.2.1
  have c52390 := (publicBatchWrapper86_copies1637 a h).2.2.2.2.2.2.1
  have c52391 := (publicBatchWrapper86_copies1637 a h).2.2.2.2.2.2.2.1
  have e_851_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row851 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_851_2
  simp only [← c52389, ← c52390, ← c52391] at e_851_2
  have hr := e_851_2
  linear_combination hr

theorem publicBatchWrapper86_f16666 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 851 15) = a (.wire 8 47) * a (.virt 1573) := by
  have c52392 := (publicBatchWrapper86_copies1637 a h).2.2.2.2.2.2.2.2.1
  have c52393 := (publicBatchWrapper86_copies1637 a h).2.2.2.2.2.2.2.2.2.1
  have c52394 := (publicBatchWrapper86_copies1637 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_851_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row851 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_851_3
  simp only [← c52392, ← c52393, ← c52394] at e_851_3
  have hr := e_851_3
  linear_combination hr

theorem publicBatchWrapper86_f16667 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 851 19) = a (.wire 8 47) * a (.virt 1574) := by
  have c52395 := (publicBatchWrapper86_copies1637 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c52396 := (publicBatchWrapper86_copies1637 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52397 := (publicBatchWrapper86_copies1637 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_851_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row851 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_851_4
  simp only [← c52395, ← c52396, ← c52397] at e_851_4
  have hr := e_851_4
  linear_combination hr

theorem publicBatchWrapper86_f16668 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 851 23) = a (.wire 8 47) * a (.virt 1575) := by
  have c52398 := (publicBatchWrapper86_copies1637 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52399 := (publicBatchWrapper86_copies1637 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52400 := (publicBatchWrapper86_copies1637 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_851_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row851 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_851_5
  simp only [← c52398, ← c52399, ← c52400] at e_851_5
  have hr := e_851_5
  linear_combination hr

theorem publicBatchWrapper86_f16669 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 851 27) = a (.wire 8 47) * a (.virt 1576) := by
  have c52401 := (publicBatchWrapper86_copies1637 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52402 := (publicBatchWrapper86_copies1637 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52403 := (publicBatchWrapper86_copies1637 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_851_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row851 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_851_6
  simp only [← c52401, ← c52402, ← c52403] at e_851_6
  have hr := e_851_6
  linear_combination hr

theorem publicBatchWrapper86_f16670 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 851 31) = a (.wire 8 47) * a (.virt 1577) := by
  have c52404 := (publicBatchWrapper86_copies1637 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52405 := (publicBatchWrapper86_copies1637 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52406 := (publicBatchWrapper86_copies1637 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_851_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row851 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_851_7
  simp only [← c52404, ← c52405, ← c52406] at e_851_7
  have hr := e_851_7
  linear_combination hr

theorem publicBatchWrapper86_f16671 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 851 35) = a (.wire 8 47) * a (.virt 1578) := by
  have c52407 := (publicBatchWrapper86_copies1637 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52408 := (publicBatchWrapper86_copies1637 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52409 := (publicBatchWrapper86_copies1637 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_851_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row851 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_851_8
  simp only [← c52407, ← c52408, ← c52409] at e_851_8
  have hr := e_851_8
  linear_combination hr

theorem publicBatchWrapper86_f16672 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 851 39) = a (.wire 8 47) * a (.virt 1579) := by
  have c52410 := (publicBatchWrapper86_copies1637 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52411 := (publicBatchWrapper86_copies1637 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52412 := (publicBatchWrapper86_copies1637 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_851_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row851 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_851_9
  simp only [← c52410, ← c52411, ← c52412] at e_851_9
  have hr := e_851_9
  linear_combination hr

theorem publicBatchWrapper86_f16673 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 851 43) = a (.wire 8 47) * a (.virt 1580) := by
  have c52413 := (publicBatchWrapper86_copies1637 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52414 := (publicBatchWrapper86_copies1637 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52415 := (publicBatchWrapper86_copies1637 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_851_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row851 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_851_10
  simp only [← c52413, ← c52414, ← c52415] at e_851_10
  have hr := e_851_10
  linear_combination hr

theorem publicBatchWrapper86_f16674 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 851 47) = a (.wire 8 47) * a (.virt 1581) := by
  have c52416 := (publicBatchWrapper86_copies1638 a h).1
  have c52417 := (publicBatchWrapper86_copies1638 a h).2.1
  have c52418 := (publicBatchWrapper86_copies1638 a h).2.2.1
  have e_851_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row851 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_851_11
  simp only [← c52416, ← c52417, ← c52418] at e_851_11
  have hr := e_851_11
  linear_combination hr

theorem publicBatchWrapper86_f16675 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 851 51) = a (.wire 8 47) * a (.virt 1582) := by
  have c52419 := (publicBatchWrapper86_copies1638 a h).2.2.2.1
  have c52420 := (publicBatchWrapper86_copies1638 a h).2.2.2.2.1
  have c52421 := (publicBatchWrapper86_copies1638 a h).2.2.2.2.2.1
  have e_851_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row851 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_851_12
  simp only [← c52419, ← c52420, ← c52421] at e_851_12
  have hr := e_851_12
  linear_combination hr

theorem publicBatchWrapper86_f16676 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 851 55) = a (.wire 8 47) * a (.virt 1583) := by
  have c52422 := (publicBatchWrapper86_copies1638 a h).2.2.2.2.2.2.1
  have c52423 := (publicBatchWrapper86_copies1638 a h).2.2.2.2.2.2.2.1
  have c52424 := (publicBatchWrapper86_copies1638 a h).2.2.2.2.2.2.2.2.1
  have e_851_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row851 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_851_13
  simp only [← c52422, ← c52423, ← c52424] at e_851_13
  have hr := e_851_13
  linear_combination hr

theorem publicBatchWrapper86_f16677 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 851 59) = a (.wire 8 47) * a (.virt 1584) := by
  have c52425 := (publicBatchWrapper86_copies1638 a h).2.2.2.2.2.2.2.2.2.1
  have c52426 := (publicBatchWrapper86_copies1638 a h).2.2.2.2.2.2.2.2.2.2.1
  have c52427 := (publicBatchWrapper86_copies1638 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_851_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row851 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_851_14
  simp only [← c52425, ← c52426, ← c52427] at e_851_14
  have hr := e_851_14
  linear_combination hr

theorem publicBatchWrapper86_f16678 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 851 63) = a (.wire 8 47) * a (.virt 1585) := by
  have c52428 := (publicBatchWrapper86_copies1638 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52429 := (publicBatchWrapper86_copies1638 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52430 := (publicBatchWrapper86_copies1638 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_851_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row851 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_851_15
  simp only [← c52428, ← c52429, ← c52430] at e_851_15
  have hr := e_851_15
  linear_combination hr

theorem publicBatchWrapper86_f16679 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 851 67) = a (.wire 8 47) * a (.virt 1586) := by
  have c52431 := (publicBatchWrapper86_copies1638 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52432 := (publicBatchWrapper86_copies1638 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52433 := (publicBatchWrapper86_copies1638 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_851_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row851 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_851_16
  simp only [← c52431, ← c52432, ← c52433] at e_851_16
  have hr := e_851_16
  linear_combination hr

theorem publicBatchWrapper86_f16680 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 851 71) = a (.wire 8 47) * a (.virt 1587) := by
  have c52434 := (publicBatchWrapper86_copies1638 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52435 := (publicBatchWrapper86_copies1638 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52436 := (publicBatchWrapper86_copies1638 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_851_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row851 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_851_17
  simp only [← c52434, ← c52435, ← c52436] at e_851_17
  have hr := e_851_17
  linear_combination hr

theorem publicBatchWrapper86_f16681 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 851 75) = a (.wire 8 47) * a (.virt 1588) := by
  have c52437 := (publicBatchWrapper86_copies1638 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52438 := (publicBatchWrapper86_copies1638 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52439 := (publicBatchWrapper86_copies1638 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_851_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row851 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_851_18
  simp only [← c52437, ← c52438, ← c52439] at e_851_18
  have hr := e_851_18
  linear_combination hr

theorem publicBatchWrapper86_f16682 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 851 79) = a (.wire 8 47) * a (.virt 1589) := by
  have c52440 := (publicBatchWrapper86_copies1638 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52441 := (publicBatchWrapper86_copies1638 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52442 := (publicBatchWrapper86_copies1638 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_851_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row851 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_851_19
  simp only [← c52440, ← c52441, ← c52442] at e_851_19
  have hr := e_851_19
  linear_combination hr

theorem publicBatchWrapper86_f16683 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 852 3) = a (.wire 8 47) * a (.virt 1590) := by
  have c52443 := (publicBatchWrapper86_copies1638 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52444 := (publicBatchWrapper86_copies1638 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52445 := (publicBatchWrapper86_copies1638 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_852_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row852 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_852_0
  simp only [← c52443, ← c52444, ← c52445] at e_852_0
  have hr := e_852_0
  linear_combination hr

theorem publicBatchWrapper86_f16684 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 852 7) = a (.wire 8 47) * a (.virt 1591) := by
  have c52446 := (publicBatchWrapper86_copies1638 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52447 := (publicBatchWrapper86_copies1638 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c52448 := (publicBatchWrapper86_copies1639 a h).1
  have e_852_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row852 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_852_1
  simp only [← c52446, ← c52447, ← c52448] at e_852_1
  have hr := e_852_1
  linear_combination hr

theorem publicBatchWrapper86_f16685 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 852 11) = a (.wire 8 47) * a (.virt 1592) := by
  have c52449 := (publicBatchWrapper86_copies1639 a h).2.1
  have c52450 := (publicBatchWrapper86_copies1639 a h).2.2.1
  have c52451 := (publicBatchWrapper86_copies1639 a h).2.2.2.1
  have e_852_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row852 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_852_2
  simp only [← c52449, ← c52450, ← c52451] at e_852_2
  have hr := e_852_2
  linear_combination hr

theorem publicBatchWrapper86_f16686 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 852 15) = a (.wire 8 47) * a (.virt 1593) := by
  have c52452 := (publicBatchWrapper86_copies1639 a h).2.2.2.2.1
  have c52453 := (publicBatchWrapper86_copies1639 a h).2.2.2.2.2.1
  have c52454 := (publicBatchWrapper86_copies1639 a h).2.2.2.2.2.2.1
  have e_852_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row852 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_852_3
  simp only [← c52452, ← c52453, ← c52454] at e_852_3
  have hr := e_852_3
  linear_combination hr

theorem publicBatchWrapper86_f16687 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 852 19) = a (.wire 8 47) * a (.virt 1594) := by
  have c52455 := (publicBatchWrapper86_copies1639 a h).2.2.2.2.2.2.2.1
  have c52456 := (publicBatchWrapper86_copies1639 a h).2.2.2.2.2.2.2.2.1
  have c52457 := (publicBatchWrapper86_copies1639 a h).2.2.2.2.2.2.2.2.2.1
  have e_852_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row852 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_852_4
  simp only [← c52455, ← c52456, ← c52457] at e_852_4
  have hr := e_852_4
  linear_combination hr

theorem publicBatchWrapper86_f16688 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 852 23) = a (.wire 8 47) * a (.virt 1595) := by
  have c52458 := (publicBatchWrapper86_copies1639 a h).2.2.2.2.2.2.2.2.2.2.1
  have c52459 := (publicBatchWrapper86_copies1639 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c52460 := (publicBatchWrapper86_copies1639 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_852_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row852 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_852_5
  simp only [← c52458, ← c52459, ← c52460] at e_852_5
  have hr := e_852_5
  linear_combination hr

theorem publicBatchWrapper86_f16689 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 852 27) = a (.wire 8 47) * a (.virt 1596) := by
  have c52461 := (publicBatchWrapper86_copies1639 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52462 := (publicBatchWrapper86_copies1639 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52463 := (publicBatchWrapper86_copies1639 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_852_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row852 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_852_6
  simp only [← c52461, ← c52462, ← c52463] at e_852_6
  have hr := e_852_6
  linear_combination hr

theorem publicBatchWrapper86_f16690 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 852 31) = a (.wire 8 47) * a (.virt 1597) := by
  have c52464 := (publicBatchWrapper86_copies1639 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52465 := (publicBatchWrapper86_copies1639 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52466 := (publicBatchWrapper86_copies1639 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_852_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row852 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_852_7
  simp only [← c52464, ← c52465, ← c52466] at e_852_7
  have hr := e_852_7
  linear_combination hr

theorem publicBatchWrapper86_f16691 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 852 35) = a (.wire 8 47) * a (.virt 1598) := by
  have c52467 := (publicBatchWrapper86_copies1639 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52468 := (publicBatchWrapper86_copies1639 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52469 := (publicBatchWrapper86_copies1639 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_852_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row852 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_852_8
  simp only [← c52467, ← c52468, ← c52469] at e_852_8
  have hr := e_852_8
  linear_combination hr

theorem publicBatchWrapper86_f16692 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 852 39) = a (.wire 8 47) * a (.virt 1599) := by
  have c52470 := (publicBatchWrapper86_copies1639 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52471 := (publicBatchWrapper86_copies1639 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52472 := (publicBatchWrapper86_copies1639 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_852_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row852 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_852_9
  simp only [← c52470, ← c52471, ← c52472] at e_852_9
  have hr := e_852_9
  linear_combination hr

theorem publicBatchWrapper86_f16693 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 852 43) = a (.wire 8 47) * a (.virt 1600) := by
  have c52473 := (publicBatchWrapper86_copies1639 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52474 := (publicBatchWrapper86_copies1639 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52475 := (publicBatchWrapper86_copies1639 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_852_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row852 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_852_10
  simp only [← c52473, ← c52474, ← c52475] at e_852_10
  have hr := e_852_10
  linear_combination hr

theorem publicBatchWrapper86_f16694 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 852 47) = a (.wire 8 47) * a (.virt 1601) := by
  have c52476 := (publicBatchWrapper86_copies1639 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52477 := (publicBatchWrapper86_copies1639 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52478 := (publicBatchWrapper86_copies1639 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_852_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row852 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_852_11
  simp only [← c52476, ← c52477, ← c52478] at e_852_11
  have hr := e_852_11
  linear_combination hr

theorem publicBatchWrapper86_f16695 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 852 51) = a (.wire 10 3) * a (.virt 1770) := by
  have c52479 := (publicBatchWrapper86_copies1639 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c52480 := (publicBatchWrapper86_copies1640 a h).1
  have c52481 := (publicBatchWrapper86_copies1640 a h).2.1
  have e_852_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row852 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_852_12
  simp only [← c52479, ← c52480, ← c52481] at e_852_12
  have hr := e_852_12
  linear_combination hr

theorem publicBatchWrapper86_f16696 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 852 55) = a (.wire 10 3) * a (.virt 1771) := by
  have c52482 := (publicBatchWrapper86_copies1640 a h).2.2.1
  have c52483 := (publicBatchWrapper86_copies1640 a h).2.2.2.1
  have c52484 := (publicBatchWrapper86_copies1640 a h).2.2.2.2.1
  have e_852_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row852 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_852_13
  simp only [← c52482, ← c52483, ← c52484] at e_852_13
  have hr := e_852_13
  linear_combination hr

theorem publicBatchWrapper86_f16697 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 852 59) = a (.wire 10 3) * a (.virt 1772) := by
  have c52485 := (publicBatchWrapper86_copies1640 a h).2.2.2.2.2.1
  have c52486 := (publicBatchWrapper86_copies1640 a h).2.2.2.2.2.2.1
  have c52487 := (publicBatchWrapper86_copies1640 a h).2.2.2.2.2.2.2.1
  have e_852_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row852 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_852_14
  simp only [← c52485, ← c52486, ← c52487] at e_852_14
  have hr := e_852_14
  linear_combination hr

theorem publicBatchWrapper86_f16698 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 852 63) = a (.wire 10 3) * a (.virt 1773) := by
  have c52488 := (publicBatchWrapper86_copies1640 a h).2.2.2.2.2.2.2.2.1
  have c52489 := (publicBatchWrapper86_copies1640 a h).2.2.2.2.2.2.2.2.2.1
  have c52490 := (publicBatchWrapper86_copies1640 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_852_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row852 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_852_15
  simp only [← c52488, ← c52489, ← c52490] at e_852_15
  have hr := e_852_15
  linear_combination hr

theorem publicBatchWrapper86_f16699 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 852 67) = a (.wire 10 3) * a (.virt 1774) := by
  have c52491 := (publicBatchWrapper86_copies1640 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c52492 := (publicBatchWrapper86_copies1640 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52493 := (publicBatchWrapper86_copies1640 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_852_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row852 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_852_16
  simp only [← c52491, ← c52492, ← c52493] at e_852_16
  have hr := e_852_16
  linear_combination hr

theorem publicBatchWrapper86_f16700 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 852 71) = a (.wire 10 3) * a (.virt 1775) := by
  have c52494 := (publicBatchWrapper86_copies1640 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52495 := (publicBatchWrapper86_copies1640 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52496 := (publicBatchWrapper86_copies1640 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_852_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row852 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_852_17
  simp only [← c52494, ← c52495, ← c52496] at e_852_17
  have hr := e_852_17
  linear_combination hr

theorem publicBatchWrapper86_f16701 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 852 75) = a (.wire 10 3) * a (.virt 1776) := by
  have c52497 := (publicBatchWrapper86_copies1640 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52498 := (publicBatchWrapper86_copies1640 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52499 := (publicBatchWrapper86_copies1640 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_852_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row852 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_852_18
  simp only [← c52497, ← c52498, ← c52499] at e_852_18
  have hr := e_852_18
  linear_combination hr

theorem publicBatchWrapper86_f16702 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 852 79) = a (.wire 10 3) * a (.virt 1777) := by
  have c52500 := (publicBatchWrapper86_copies1640 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52501 := (publicBatchWrapper86_copies1640 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52502 := (publicBatchWrapper86_copies1640 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_852_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row852 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_852_19
  simp only [← c52500, ← c52501, ← c52502] at e_852_19
  have hr := e_852_19
  linear_combination hr

theorem publicBatchWrapper86_f16703 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 853 3) = a (.wire 10 3) * a (.virt 1778) := by
  have c52503 := (publicBatchWrapper86_copies1640 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52504 := (publicBatchWrapper86_copies1640 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52505 := (publicBatchWrapper86_copies1640 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_853_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row853 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_853_0
  simp only [← c52503, ← c52504, ← c52505] at e_853_0
  have hr := e_853_0
  linear_combination hr

theorem publicBatchWrapper86_f16704 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 853 7) = a (.wire 10 3) * a (.virt 1779) := by
  have c52506 := (publicBatchWrapper86_copies1640 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52507 := (publicBatchWrapper86_copies1640 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52508 := (publicBatchWrapper86_copies1640 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_853_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row853 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_853_1
  simp only [← c52506, ← c52507, ← c52508] at e_853_1
  have hr := e_853_1
  linear_combination hr

theorem publicBatchWrapper86_f16705 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 853 11) = a (.wire 10 3) * a (.virt 1780) := by
  have c52509 := (publicBatchWrapper86_copies1640 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52510 := (publicBatchWrapper86_copies1640 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52511 := (publicBatchWrapper86_copies1640 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_853_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row853 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_853_2
  simp only [← c52509, ← c52510, ← c52511] at e_853_2
  have hr := e_853_2
  linear_combination hr

theorem publicBatchWrapper86_f16706 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 853 15) = a (.wire 10 3) * a (.virt 1781) := by
  have c52512 := (publicBatchWrapper86_copies1641 a h).1
  have c52513 := (publicBatchWrapper86_copies1641 a h).2.1
  have c52514 := (publicBatchWrapper86_copies1641 a h).2.2.1
  have e_853_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row853 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_853_3
  simp only [← c52512, ← c52513, ← c52514] at e_853_3
  have hr := e_853_3
  linear_combination hr

theorem publicBatchWrapper86_f16707 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 853 19) = a (.wire 10 3) * a (.virt 1782) := by
  have c52515 := (publicBatchWrapper86_copies1641 a h).2.2.2.1
  have c52516 := (publicBatchWrapper86_copies1641 a h).2.2.2.2.1
  have c52517 := (publicBatchWrapper86_copies1641 a h).2.2.2.2.2.1
  have e_853_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row853 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_853_4
  simp only [← c52515, ← c52516, ← c52517] at e_853_4
  have hr := e_853_4
  linear_combination hr

theorem publicBatchWrapper86_f16708 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 853 23) = a (.wire 10 3) * a (.virt 1783) := by
  have c52518 := (publicBatchWrapper86_copies1641 a h).2.2.2.2.2.2.1
  have c52519 := (publicBatchWrapper86_copies1641 a h).2.2.2.2.2.2.2.1
  have c52520 := (publicBatchWrapper86_copies1641 a h).2.2.2.2.2.2.2.2.1
  have e_853_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row853 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_853_5
  simp only [← c52518, ← c52519, ← c52520] at e_853_5
  have hr := e_853_5
  linear_combination hr

theorem publicBatchWrapper86_f16709 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 853 27) = a (.wire 10 3) * a (.virt 1784) := by
  have c52521 := (publicBatchWrapper86_copies1641 a h).2.2.2.2.2.2.2.2.2.1
  have c52522 := (publicBatchWrapper86_copies1641 a h).2.2.2.2.2.2.2.2.2.2.1
  have c52523 := (publicBatchWrapper86_copies1641 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_853_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row853 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_853_6
  simp only [← c52521, ← c52522, ← c52523] at e_853_6
  have hr := e_853_6
  linear_combination hr

theorem publicBatchWrapper86_f16710 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 853 31) = a (.wire 10 3) * a (.virt 1785) := by
  have c52524 := (publicBatchWrapper86_copies1641 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52525 := (publicBatchWrapper86_copies1641 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c52526 := (publicBatchWrapper86_copies1641 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_853_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row853 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_853_7
  simp only [← c52524, ← c52525, ← c52526] at e_853_7
  have hr := e_853_7
  linear_combination hr

end Plonky2Spec.Generated
