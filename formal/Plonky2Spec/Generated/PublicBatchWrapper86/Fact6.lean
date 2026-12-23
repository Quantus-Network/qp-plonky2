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

theorem publicBatchWrapper86_f5711 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 303 35) = a (.wire 19 43) * a (.virt 3762) := by
  have c19527 := (publicBatchWrapper86_copies610 a h).2.2.2.2.2.2.2.1
  have c19528 := (publicBatchWrapper86_copies610 a h).2.2.2.2.2.2.2.2.1
  have c19529 := (publicBatchWrapper86_copies610 a h).2.2.2.2.2.2.2.2.2.1
  have e_303_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row303 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_303_8
  simp only [← c19527, ← c19528, ← c19529] at e_303_8
  have hr := e_303_8
  linear_combination hr

theorem publicBatchWrapper86_f5712 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 303 39) = a (.wire 19 43) * a (.virt 3763) := by
  have c19530 := (publicBatchWrapper86_copies610 a h).2.2.2.2.2.2.2.2.2.2.1
  have c19531 := (publicBatchWrapper86_copies610 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c19532 := (publicBatchWrapper86_copies610 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_303_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row303 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_303_9
  simp only [← c19530, ← c19531, ← c19532] at e_303_9
  have hr := e_303_9
  linear_combination hr

theorem publicBatchWrapper86_f5713 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 303 43) = a (.wire 19 43) * a (.virt 3764) := by
  have c19533 := (publicBatchWrapper86_copies610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19534 := (publicBatchWrapper86_copies610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19535 := (publicBatchWrapper86_copies610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_303_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row303 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_303_10
  simp only [← c19533, ← c19534, ← c19535] at e_303_10
  have hr := e_303_10
  linear_combination hr

theorem publicBatchWrapper86_f5714 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 303 47) = a (.wire 19 43) * a (.virt 3765) := by
  have c19536 := (publicBatchWrapper86_copies610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19537 := (publicBatchWrapper86_copies610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19538 := (publicBatchWrapper86_copies610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_303_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row303 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_303_11
  simp only [← c19536, ← c19537, ← c19538] at e_303_11
  have hr := e_303_11
  linear_combination hr

theorem publicBatchWrapper86_f5715 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 303 51) = a (.wire 19 43) * a (.virt 3766) := by
  have c19539 := (publicBatchWrapper86_copies610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19540 := (publicBatchWrapper86_copies610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19541 := (publicBatchWrapper86_copies610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_303_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row303 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_303_12
  simp only [← c19539, ← c19540, ← c19541] at e_303_12
  have hr := e_303_12
  linear_combination hr

theorem publicBatchWrapper86_f5716 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 303 55) = a (.wire 19 43) * a (.virt 3767) := by
  have c19542 := (publicBatchWrapper86_copies610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19543 := (publicBatchWrapper86_copies610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19544 := (publicBatchWrapper86_copies610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_303_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row303 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_303_13
  simp only [← c19542, ← c19543, ← c19544] at e_303_13
  have hr := e_303_13
  linear_combination hr

theorem publicBatchWrapper86_f5717 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 303 59) = a (.wire 19 43) * a (.virt 3768) := by
  have c19545 := (publicBatchWrapper86_copies610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19546 := (publicBatchWrapper86_copies610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19547 := (publicBatchWrapper86_copies610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_303_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row303 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_303_14
  simp only [← c19545, ← c19546, ← c19547] at e_303_14
  have hr := e_303_14
  linear_combination hr

theorem publicBatchWrapper86_f5718 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 303 63) = a (.wire 19 43) * a (.virt 3769) := by
  have c19548 := (publicBatchWrapper86_copies610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19549 := (publicBatchWrapper86_copies610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19550 := (publicBatchWrapper86_copies610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_303_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row303 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_303_15
  simp only [← c19548, ← c19549, ← c19550] at e_303_15
  have hr := e_303_15
  linear_combination hr

theorem publicBatchWrapper86_f5719 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 303 67) = a (.wire 19 79) * a (.virt 3810) := by
  have c19551 := (publicBatchWrapper86_copies610 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c19552 := (publicBatchWrapper86_copies611 a h).1
  have c19553 := (publicBatchWrapper86_copies611 a h).2.1
  have e_303_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row303 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_303_16
  simp only [← c19551, ← c19552, ← c19553] at e_303_16
  have hr := e_303_16
  linear_combination hr

theorem publicBatchWrapper86_f5720 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 303 71) = a (.wire 19 79) * a (.virt 3811) := by
  have c19554 := (publicBatchWrapper86_copies611 a h).2.2.1
  have c19555 := (publicBatchWrapper86_copies611 a h).2.2.2.1
  have c19556 := (publicBatchWrapper86_copies611 a h).2.2.2.2.1
  have e_303_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row303 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_303_17
  simp only [← c19554, ← c19555, ← c19556] at e_303_17
  have hr := e_303_17
  linear_combination hr

theorem publicBatchWrapper86_f5721 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 303 75) = a (.wire 19 79) * a (.virt 3812) := by
  have c19557 := (publicBatchWrapper86_copies611 a h).2.2.2.2.2.1
  have c19558 := (publicBatchWrapper86_copies611 a h).2.2.2.2.2.2.1
  have c19559 := (publicBatchWrapper86_copies611 a h).2.2.2.2.2.2.2.1
  have e_303_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row303 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_303_18
  simp only [← c19557, ← c19558, ← c19559] at e_303_18
  have hr := e_303_18
  linear_combination hr

theorem publicBatchWrapper86_f5722 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 303 79) = a (.wire 19 79) * a (.virt 3813) := by
  have c19560 := (publicBatchWrapper86_copies611 a h).2.2.2.2.2.2.2.2.1
  have c19561 := (publicBatchWrapper86_copies611 a h).2.2.2.2.2.2.2.2.2.1
  have c19562 := (publicBatchWrapper86_copies611 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_303_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row303 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_303_19
  simp only [← c19560, ← c19561, ← c19562] at e_303_19
  have hr := e_303_19
  linear_combination hr

theorem publicBatchWrapper86_f5723 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 304 3) = a (.wire 19 79) * a (.virt 3814) := by
  have c19563 := (publicBatchWrapper86_copies611 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c19564 := (publicBatchWrapper86_copies611 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19565 := (publicBatchWrapper86_copies611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_304_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row304 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_304_0
  simp only [← c19563, ← c19564, ← c19565] at e_304_0
  have hr := e_304_0
  linear_combination hr

theorem publicBatchWrapper86_f5724 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 304 7) = a (.wire 19 79) * a (.virt 3815) := by
  have c19566 := (publicBatchWrapper86_copies611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19567 := (publicBatchWrapper86_copies611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19568 := (publicBatchWrapper86_copies611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_304_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row304 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_304_1
  simp only [← c19566, ← c19567, ← c19568] at e_304_1
  have hr := e_304_1
  linear_combination hr

theorem publicBatchWrapper86_f5725 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 304 11) = a (.wire 19 79) * a (.virt 3816) := by
  have c19569 := (publicBatchWrapper86_copies611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19570 := (publicBatchWrapper86_copies611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19571 := (publicBatchWrapper86_copies611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_304_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row304 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_304_2
  simp only [← c19569, ← c19570, ← c19571] at e_304_2
  have hr := e_304_2
  linear_combination hr

theorem publicBatchWrapper86_f5726 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 304 15) = a (.wire 19 79) * a (.virt 3817) := by
  have c19572 := (publicBatchWrapper86_copies611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19573 := (publicBatchWrapper86_copies611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19574 := (publicBatchWrapper86_copies611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_304_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row304 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_304_3
  simp only [← c19572, ← c19573, ← c19574] at e_304_3
  have hr := e_304_3
  linear_combination hr

theorem publicBatchWrapper86_f5727 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 304 19) = a (.wire 19 79) * a (.virt 3818) := by
  have c19575 := (publicBatchWrapper86_copies611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19576 := (publicBatchWrapper86_copies611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19577 := (publicBatchWrapper86_copies611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_304_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row304 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_304_4
  simp only [← c19575, ← c19576, ← c19577] at e_304_4
  have hr := e_304_4
  linear_combination hr

theorem publicBatchWrapper86_f5728 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 304 23) = a (.wire 19 79) * a (.virt 3819) := by
  have c19578 := (publicBatchWrapper86_copies611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19579 := (publicBatchWrapper86_copies611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19580 := (publicBatchWrapper86_copies611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_304_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row304 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_304_5
  simp only [← c19578, ← c19579, ← c19580] at e_304_5
  have hr := e_304_5
  linear_combination hr

theorem publicBatchWrapper86_f5729 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 304 27) = a (.wire 19 79) * a (.virt 3820) := by
  have c19581 := (publicBatchWrapper86_copies611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19582 := (publicBatchWrapper86_copies611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19583 := (publicBatchWrapper86_copies611 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_304_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row304 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_304_6
  simp only [← c19581, ← c19582, ← c19583] at e_304_6
  have hr := e_304_6
  linear_combination hr

theorem publicBatchWrapper86_f5730 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 304 31) = a (.wire 19 79) * a (.virt 3821) := by
  have c19584 := (publicBatchWrapper86_copies612 a h).1
  have c19585 := (publicBatchWrapper86_copies612 a h).2.1
  have c19586 := (publicBatchWrapper86_copies612 a h).2.2.1
  have e_304_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row304 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_304_7
  simp only [← c19584, ← c19585, ← c19586] at e_304_7
  have hr := e_304_7
  linear_combination hr

theorem publicBatchWrapper86_f5731 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 304 35) = a (.wire 19 79) * a (.virt 3822) := by
  have c19587 := (publicBatchWrapper86_copies612 a h).2.2.2.1
  have c19588 := (publicBatchWrapper86_copies612 a h).2.2.2.2.1
  have c19589 := (publicBatchWrapper86_copies612 a h).2.2.2.2.2.1
  have e_304_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row304 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_304_8
  simp only [← c19587, ← c19588, ← c19589] at e_304_8
  have hr := e_304_8
  linear_combination hr

theorem publicBatchWrapper86_f5732 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 304 39) = a (.wire 19 79) * a (.virt 3823) := by
  have c19590 := (publicBatchWrapper86_copies612 a h).2.2.2.2.2.2.1
  have c19591 := (publicBatchWrapper86_copies612 a h).2.2.2.2.2.2.2.1
  have c19592 := (publicBatchWrapper86_copies612 a h).2.2.2.2.2.2.2.2.1
  have e_304_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row304 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_304_9
  simp only [← c19590, ← c19591, ← c19592] at e_304_9
  have hr := e_304_9
  linear_combination hr

theorem publicBatchWrapper86_f5733 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 304 43) = a (.wire 19 79) * a (.virt 3824) := by
  have c19593 := (publicBatchWrapper86_copies612 a h).2.2.2.2.2.2.2.2.2.1
  have c19594 := (publicBatchWrapper86_copies612 a h).2.2.2.2.2.2.2.2.2.2.1
  have c19595 := (publicBatchWrapper86_copies612 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_304_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row304 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_304_10
  simp only [← c19593, ← c19594, ← c19595] at e_304_10
  have hr := e_304_10
  linear_combination hr

theorem publicBatchWrapper86_f5734 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 304 47) = a (.wire 19 79) * a (.virt 3825) := by
  have c19596 := (publicBatchWrapper86_copies612 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19597 := (publicBatchWrapper86_copies612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19598 := (publicBatchWrapper86_copies612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_304_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row304 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_304_11
  simp only [← c19596, ← c19597, ← c19598] at e_304_11
  have hr := e_304_11
  linear_combination hr

theorem publicBatchWrapper86_f5735 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 304 51) = a (.wire 19 79) * a (.virt 3826) := by
  have c19599 := (publicBatchWrapper86_copies612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19600 := (publicBatchWrapper86_copies612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19601 := (publicBatchWrapper86_copies612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_304_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row304 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_304_12
  simp only [← c19599, ← c19600, ← c19601] at e_304_12
  have hr := e_304_12
  linear_combination hr

theorem publicBatchWrapper86_f5736 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 304 55) = a (.wire 19 79) * a (.virt 3827) := by
  have c19602 := (publicBatchWrapper86_copies612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19603 := (publicBatchWrapper86_copies612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19604 := (publicBatchWrapper86_copies612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_304_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row304 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_304_13
  simp only [← c19602, ← c19603, ← c19604] at e_304_13
  have hr := e_304_13
  linear_combination hr

theorem publicBatchWrapper86_f5737 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 304 59) = a (.wire 19 79) * a (.virt 3828) := by
  have c19605 := (publicBatchWrapper86_copies612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19606 := (publicBatchWrapper86_copies612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19607 := (publicBatchWrapper86_copies612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_304_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row304 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_304_14
  simp only [← c19605, ← c19606, ← c19607] at e_304_14
  have hr := e_304_14
  linear_combination hr

theorem publicBatchWrapper86_f5738 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 304 63) = a (.wire 19 79) * a (.virt 3829) := by
  have c19608 := (publicBatchWrapper86_copies612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19609 := (publicBatchWrapper86_copies612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19610 := (publicBatchWrapper86_copies612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_304_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row304 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_304_15
  simp only [← c19608, ← c19609, ← c19610] at e_304_15
  have hr := e_304_15
  linear_combination hr

theorem publicBatchWrapper86_f5739 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 304 67) = a (.wire 19 79) * a (.virt 3830) := by
  have c19611 := (publicBatchWrapper86_copies612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19612 := (publicBatchWrapper86_copies612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19613 := (publicBatchWrapper86_copies612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_304_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row304 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_304_16
  simp only [← c19611, ← c19612, ← c19613] at e_304_16
  have hr := e_304_16
  linear_combination hr

theorem publicBatchWrapper86_f5740 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 304 71) = a (.wire 19 79) * a (.virt 3831) := by
  have c19614 := (publicBatchWrapper86_copies612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19615 := (publicBatchWrapper86_copies612 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c19616 := (publicBatchWrapper86_copies613 a h).1
  have e_304_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row304 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_304_17
  simp only [← c19614, ← c19615, ← c19616] at e_304_17
  have hr := e_304_17
  linear_combination hr

theorem publicBatchWrapper86_f5741 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 304 75) = a (.wire 19 79) * a (.virt 3832) := by
  have c19617 := (publicBatchWrapper86_copies613 a h).2.1
  have c19618 := (publicBatchWrapper86_copies613 a h).2.2.1
  have c19619 := (publicBatchWrapper86_copies613 a h).2.2.2.1
  have e_304_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row304 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_304_18
  simp only [← c19617, ← c19618, ← c19619] at e_304_18
  have hr := e_304_18
  linear_combination hr

theorem publicBatchWrapper86_f5742 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 304 79) = a (.wire 19 79) * a (.virt 3833) := by
  have c19620 := (publicBatchWrapper86_copies613 a h).2.2.2.2.1
  have c19621 := (publicBatchWrapper86_copies613 a h).2.2.2.2.2.1
  have c19622 := (publicBatchWrapper86_copies613 a h).2.2.2.2.2.2.1
  have e_304_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row304 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_304_19
  simp only [← c19620, ← c19621, ← c19622] at e_304_19
  have hr := e_304_19
  linear_combination hr

theorem publicBatchWrapper86_f5743 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 305 3) = a (.wire 19 79) * a (.virt 3834) := by
  have c19623 := (publicBatchWrapper86_copies613 a h).2.2.2.2.2.2.2.1
  have c19624 := (publicBatchWrapper86_copies613 a h).2.2.2.2.2.2.2.2.1
  have c19625 := (publicBatchWrapper86_copies613 a h).2.2.2.2.2.2.2.2.2.1
  have e_305_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row305 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_305_0
  simp only [← c19623, ← c19624, ← c19625] at e_305_0
  have hr := e_305_0
  linear_combination hr

theorem publicBatchWrapper86_f5744 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 305 7) = a (.wire 19 79) * a (.virt 3835) := by
  have c19626 := (publicBatchWrapper86_copies613 a h).2.2.2.2.2.2.2.2.2.2.1
  have c19627 := (publicBatchWrapper86_copies613 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c19628 := (publicBatchWrapper86_copies613 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_305_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row305 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_305_1
  simp only [← c19626, ← c19627, ← c19628] at e_305_1
  have hr := e_305_1
  linear_combination hr

theorem publicBatchWrapper86_f5745 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 305 11) = a (.wire 19 79) * a (.virt 3836) := by
  have c19629 := (publicBatchWrapper86_copies613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19630 := (publicBatchWrapper86_copies613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19631 := (publicBatchWrapper86_copies613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_305_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row305 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_305_2
  simp only [← c19629, ← c19630, ← c19631] at e_305_2
  have hr := e_305_2
  linear_combination hr

theorem publicBatchWrapper86_f5746 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 305 15) = a (.wire 19 79) * a (.virt 3837) := by
  have c19632 := (publicBatchWrapper86_copies613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19633 := (publicBatchWrapper86_copies613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19634 := (publicBatchWrapper86_copies613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_305_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row305 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_305_3
  simp only [← c19632, ← c19633, ← c19634] at e_305_3
  have hr := e_305_3
  linear_combination hr

theorem publicBatchWrapper86_f5747 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 305 19) = a (.wire 19 79) * a (.virt 3838) := by
  have c19635 := (publicBatchWrapper86_copies613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19636 := (publicBatchWrapper86_copies613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19637 := (publicBatchWrapper86_copies613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_305_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row305 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_305_4
  simp only [← c19635, ← c19636, ← c19637] at e_305_4
  have hr := e_305_4
  linear_combination hr

theorem publicBatchWrapper86_f5748 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 305 23) = a (.wire 19 79) * a (.virt 3839) := by
  have c19638 := (publicBatchWrapper86_copies613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19639 := (publicBatchWrapper86_copies613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19640 := (publicBatchWrapper86_copies613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_305_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row305 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_305_5
  simp only [← c19638, ← c19639, ← c19640] at e_305_5
  have hr := e_305_5
  linear_combination hr

theorem publicBatchWrapper86_f5749 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 305 27) = a (.wire 19 79) * a (.virt 3840) := by
  have c19641 := (publicBatchWrapper86_copies613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19642 := (publicBatchWrapper86_copies613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19643 := (publicBatchWrapper86_copies613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_305_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row305 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_305_6
  simp only [← c19641, ← c19642, ← c19643] at e_305_6
  have hr := e_305_6
  linear_combination hr

theorem publicBatchWrapper86_f5750 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 305 31) = a (.wire 19 79) * a (.virt 3841) := by
  have c19644 := (publicBatchWrapper86_copies613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19645 := (publicBatchWrapper86_copies613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19646 := (publicBatchWrapper86_copies613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_305_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row305 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_305_7
  simp only [← c19644, ← c19645, ← c19646] at e_305_7
  have hr := e_305_7
  linear_combination hr

theorem publicBatchWrapper86_f5751 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 305 35) = a (.wire 19 79) * a (.virt 3842) := by
  have c19647 := (publicBatchWrapper86_copies613 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c19648 := (publicBatchWrapper86_copies614 a h).1
  have c19649 := (publicBatchWrapper86_copies614 a h).2.1
  have e_305_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row305 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_305_8
  simp only [← c19647, ← c19648, ← c19649] at e_305_8
  have hr := e_305_8
  linear_combination hr

theorem publicBatchWrapper86_f5752 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 305 39) = a (.wire 19 79) * a (.virt 3843) := by
  have c19650 := (publicBatchWrapper86_copies614 a h).2.2.1
  have c19651 := (publicBatchWrapper86_copies614 a h).2.2.2.1
  have c19652 := (publicBatchWrapper86_copies614 a h).2.2.2.2.1
  have e_305_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row305 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_305_9
  simp only [← c19650, ← c19651, ← c19652] at e_305_9
  have hr := e_305_9
  linear_combination hr

theorem publicBatchWrapper86_f5753 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 305 43) = a (.wire 19 79) * a (.virt 3844) := by
  have c19653 := (publicBatchWrapper86_copies614 a h).2.2.2.2.2.1
  have c19654 := (publicBatchWrapper86_copies614 a h).2.2.2.2.2.2.1
  have c19655 := (publicBatchWrapper86_copies614 a h).2.2.2.2.2.2.2.1
  have e_305_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row305 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_305_10
  simp only [← c19653, ← c19654, ← c19655] at e_305_10
  have hr := e_305_10
  linear_combination hr

theorem publicBatchWrapper86_f5754 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 305 47) = a (.wire 19 79) * a (.virt 3845) := by
  have c19656 := (publicBatchWrapper86_copies614 a h).2.2.2.2.2.2.2.2.1
  have c19657 := (publicBatchWrapper86_copies614 a h).2.2.2.2.2.2.2.2.2.1
  have c19658 := (publicBatchWrapper86_copies614 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_305_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row305 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_305_11
  simp only [← c19656, ← c19657, ← c19658] at e_305_11
  have hr := e_305_11
  linear_combination hr

theorem publicBatchWrapper86_f5755 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 305 51) = a (.wire 19 79) * a (.virt 3846) := by
  have c19659 := (publicBatchWrapper86_copies614 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c19660 := (publicBatchWrapper86_copies614 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19661 := (publicBatchWrapper86_copies614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_305_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row305 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_305_12
  simp only [← c19659, ← c19660, ← c19661] at e_305_12
  have hr := e_305_12
  linear_combination hr

theorem publicBatchWrapper86_f5756 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 305 55) = a (.wire 19 79) * a (.virt 3847) := by
  have c19662 := (publicBatchWrapper86_copies614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19663 := (publicBatchWrapper86_copies614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19664 := (publicBatchWrapper86_copies614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_305_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row305 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_305_13
  simp only [← c19662, ← c19663, ← c19664] at e_305_13
  have hr := e_305_13
  linear_combination hr

theorem publicBatchWrapper86_f5757 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 305 59) = a (.wire 19 79) * a (.virt 3848) := by
  have c19665 := (publicBatchWrapper86_copies614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19666 := (publicBatchWrapper86_copies614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19667 := (publicBatchWrapper86_copies614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_305_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row305 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_305_14
  simp only [← c19665, ← c19666, ← c19667] at e_305_14
  have hr := e_305_14
  linear_combination hr

theorem publicBatchWrapper86_f5758 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 305 63) = a (.wire 19 79) * a (.virt 3849) := by
  have c19668 := (publicBatchWrapper86_copies614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19669 := (publicBatchWrapper86_copies614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19670 := (publicBatchWrapper86_copies614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_305_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row305 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_305_15
  simp only [← c19668, ← c19669, ← c19670] at e_305_15
  have hr := e_305_15
  linear_combination hr

theorem publicBatchWrapper86_f5759 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 305 67) = a (.wire 19 79) * a (.virt 3850) := by
  have c19671 := (publicBatchWrapper86_copies614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19672 := (publicBatchWrapper86_copies614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19673 := (publicBatchWrapper86_copies614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_305_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row305 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_305_16
  simp only [← c19671, ← c19672, ← c19673] at e_305_16
  have hr := e_305_16
  linear_combination hr

theorem publicBatchWrapper86_f5760 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 305 71) = a (.wire 19 79) * a (.virt 3851) := by
  have c19674 := (publicBatchWrapper86_copies614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19675 := (publicBatchWrapper86_copies614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19676 := (publicBatchWrapper86_copies614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_305_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row305 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_305_17
  simp only [← c19674, ← c19675, ← c19676] at e_305_17
  have hr := e_305_17
  linear_combination hr

theorem publicBatchWrapper86_f5761 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 305 75) = a (.wire 19 79) * a (.virt 3852) := by
  have c19677 := (publicBatchWrapper86_copies614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19678 := (publicBatchWrapper86_copies614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19679 := (publicBatchWrapper86_copies614 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_305_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row305 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_305_18
  simp only [← c19677, ← c19678, ← c19679] at e_305_18
  have hr := e_305_18
  linear_combination hr

theorem publicBatchWrapper86_f5762 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 305 79) = a (.wire 19 79) * a (.virt 3853) := by
  have c19680 := (publicBatchWrapper86_copies615 a h).1
  have c19681 := (publicBatchWrapper86_copies615 a h).2.1
  have c19682 := (publicBatchWrapper86_copies615 a h).2.2.1
  have e_305_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row305 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_305_19
  simp only [← c19680, ← c19681, ← c19682] at e_305_19
  have hr := e_305_19
  linear_combination hr

theorem publicBatchWrapper86_f5763 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 306 3) = a (.wire 19 79) * a (.virt 3854) := by
  have c19683 := (publicBatchWrapper86_copies615 a h).2.2.2.1
  have c19684 := (publicBatchWrapper86_copies615 a h).2.2.2.2.1
  have c19685 := (publicBatchWrapper86_copies615 a h).2.2.2.2.2.1
  have e_306_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row306 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_306_0
  simp only [← c19683, ← c19684, ← c19685] at e_306_0
  have hr := e_306_0
  linear_combination hr

theorem publicBatchWrapper86_f5764 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 306 7) = a (.wire 19 79) * a (.virt 3855) := by
  have c19686 := (publicBatchWrapper86_copies615 a h).2.2.2.2.2.2.1
  have c19687 := (publicBatchWrapper86_copies615 a h).2.2.2.2.2.2.2.1
  have c19688 := (publicBatchWrapper86_copies615 a h).2.2.2.2.2.2.2.2.1
  have e_306_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row306 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_306_1
  simp only [← c19686, ← c19687, ← c19688] at e_306_1
  have hr := e_306_1
  linear_combination hr

theorem publicBatchWrapper86_f5765 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 306 11) = a (.wire 19 79) * a (.virt 3856) := by
  have c19689 := (publicBatchWrapper86_copies615 a h).2.2.2.2.2.2.2.2.2.1
  have c19690 := (publicBatchWrapper86_copies615 a h).2.2.2.2.2.2.2.2.2.2.1
  have c19691 := (publicBatchWrapper86_copies615 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_306_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row306 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_306_2
  simp only [← c19689, ← c19690, ← c19691] at e_306_2
  have hr := e_306_2
  linear_combination hr

theorem publicBatchWrapper86_f5766 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 306 15) = a (.wire 19 79) * a (.virt 3857) := by
  have c19692 := (publicBatchWrapper86_copies615 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19693 := (publicBatchWrapper86_copies615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19694 := (publicBatchWrapper86_copies615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_306_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row306 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_306_3
  simp only [← c19692, ← c19693, ← c19694] at e_306_3
  have hr := e_306_3
  linear_combination hr

theorem publicBatchWrapper86_f5767 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 306 19) = a (.wire 19 79) * a (.virt 3858) := by
  have c19695 := (publicBatchWrapper86_copies615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19696 := (publicBatchWrapper86_copies615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19697 := (publicBatchWrapper86_copies615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_306_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row306 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_306_4
  simp only [← c19695, ← c19696, ← c19697] at e_306_4
  have hr := e_306_4
  linear_combination hr

theorem publicBatchWrapper86_f5768 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 306 23) = a (.wire 19 79) * a (.virt 3859) := by
  have c19698 := (publicBatchWrapper86_copies615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19699 := (publicBatchWrapper86_copies615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19700 := (publicBatchWrapper86_copies615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_306_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row306 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_306_5
  simp only [← c19698, ← c19699, ← c19700] at e_306_5
  have hr := e_306_5
  linear_combination hr

theorem publicBatchWrapper86_f5769 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 306 27) = a (.wire 19 79) * a (.virt 3860) := by
  have c19701 := (publicBatchWrapper86_copies615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19702 := (publicBatchWrapper86_copies615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19703 := (publicBatchWrapper86_copies615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_306_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row306 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_306_6
  simp only [← c19701, ← c19702, ← c19703] at e_306_6
  have hr := e_306_6
  linear_combination hr

theorem publicBatchWrapper86_f5770 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 306 31) = a (.wire 19 79) * a (.virt 3861) := by
  have c19704 := (publicBatchWrapper86_copies615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19705 := (publicBatchWrapper86_copies615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19706 := (publicBatchWrapper86_copies615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_306_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row306 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_306_7
  simp only [← c19704, ← c19705, ← c19706] at e_306_7
  have hr := e_306_7
  linear_combination hr

theorem publicBatchWrapper86_f5771 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 306 35) = a (.wire 19 79) * a (.virt 3862) := by
  have c19707 := (publicBatchWrapper86_copies615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19708 := (publicBatchWrapper86_copies615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19709 := (publicBatchWrapper86_copies615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_306_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row306 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_306_8
  simp only [← c19707, ← c19708, ← c19709] at e_306_8
  have hr := e_306_8
  linear_combination hr

theorem publicBatchWrapper86_f5772 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 306 39) = a (.wire 19 79) * a (.virt 3863) := by
  have c19710 := (publicBatchWrapper86_copies615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19711 := (publicBatchWrapper86_copies615 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c19712 := (publicBatchWrapper86_copies616 a h).1
  have e_306_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row306 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_306_9
  simp only [← c19710, ← c19711, ← c19712] at e_306_9
  have hr := e_306_9
  linear_combination hr

theorem publicBatchWrapper86_f5773 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 306 43) = a (.wire 19 79) * a (.virt 3864) := by
  have c19713 := (publicBatchWrapper86_copies616 a h).2.1
  have c19714 := (publicBatchWrapper86_copies616 a h).2.2.1
  have c19715 := (publicBatchWrapper86_copies616 a h).2.2.2.1
  have e_306_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row306 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_306_10
  simp only [← c19713, ← c19714, ← c19715] at e_306_10
  have hr := e_306_10
  linear_combination hr

theorem publicBatchWrapper86_f5774 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 306 47) = a (.wire 19 79) * a (.virt 3865) := by
  have c19716 := (publicBatchWrapper86_copies616 a h).2.2.2.2.1
  have c19717 := (publicBatchWrapper86_copies616 a h).2.2.2.2.2.1
  have c19718 := (publicBatchWrapper86_copies616 a h).2.2.2.2.2.2.1
  have e_306_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row306 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_306_11
  simp only [← c19716, ← c19717, ← c19718] at e_306_11
  have hr := e_306_11
  linear_combination hr

theorem publicBatchWrapper86_f5775 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 306 51) = a (.wire 19 79) * a (.virt 3866) := by
  have c19719 := (publicBatchWrapper86_copies616 a h).2.2.2.2.2.2.2.1
  have c19720 := (publicBatchWrapper86_copies616 a h).2.2.2.2.2.2.2.2.1
  have c19721 := (publicBatchWrapper86_copies616 a h).2.2.2.2.2.2.2.2.2.1
  have e_306_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row306 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_306_12
  simp only [← c19719, ← c19720, ← c19721] at e_306_12
  have hr := e_306_12
  linear_combination hr

theorem publicBatchWrapper86_f5776 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 306 55) = a (.wire 19 79) * a (.virt 3867) := by
  have c19722 := (publicBatchWrapper86_copies616 a h).2.2.2.2.2.2.2.2.2.2.1
  have c19723 := (publicBatchWrapper86_copies616 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c19724 := (publicBatchWrapper86_copies616 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_306_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row306 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_306_13
  simp only [← c19722, ← c19723, ← c19724] at e_306_13
  have hr := e_306_13
  linear_combination hr

theorem publicBatchWrapper86_f5777 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 306 59) = a (.wire 19 79) * a (.virt 3868) := by
  have c19725 := (publicBatchWrapper86_copies616 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19726 := (publicBatchWrapper86_copies616 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19727 := (publicBatchWrapper86_copies616 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_306_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row306 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_306_14
  simp only [← c19725, ← c19726, ← c19727] at e_306_14
  have hr := e_306_14
  linear_combination hr

theorem publicBatchWrapper86_f5778 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 306 63) = a (.wire 19 79) * a (.virt 3869) := by
  have c19728 := (publicBatchWrapper86_copies616 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19729 := (publicBatchWrapper86_copies616 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19730 := (publicBatchWrapper86_copies616 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_306_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row306 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_306_15
  simp only [← c19728, ← c19729, ← c19730] at e_306_15
  have hr := e_306_15
  linear_combination hr

theorem publicBatchWrapper86_f5779 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 306 67) = a (.wire 19 79) * a (.virt 3870) := by
  have c19731 := (publicBatchWrapper86_copies616 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19732 := (publicBatchWrapper86_copies616 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19733 := (publicBatchWrapper86_copies616 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_306_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row306 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_306_16
  simp only [← c19731, ← c19732, ← c19733] at e_306_16
  have hr := e_306_16
  linear_combination hr

theorem publicBatchWrapper86_f5780 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 306 71) = a (.wire 19 79) * a (.virt 3871) := by
  have c19734 := (publicBatchWrapper86_copies616 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19735 := (publicBatchWrapper86_copies616 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19736 := (publicBatchWrapper86_copies616 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_306_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row306 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_306_17
  simp only [← c19734, ← c19735, ← c19736] at e_306_17
  have hr := e_306_17
  linear_combination hr

theorem publicBatchWrapper86_f5781 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 306 75) = a (.wire 19 79) * a (.virt 3872) := by
  have c19737 := (publicBatchWrapper86_copies616 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19738 := (publicBatchWrapper86_copies616 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19739 := (publicBatchWrapper86_copies616 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_306_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row306 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_306_18
  simp only [← c19737, ← c19738, ← c19739] at e_306_18
  have hr := e_306_18
  linear_combination hr

theorem publicBatchWrapper86_f5782 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 306 79) = a (.wire 19 79) * a (.virt 3873) := by
  have c19740 := (publicBatchWrapper86_copies616 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19741 := (publicBatchWrapper86_copies616 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19742 := (publicBatchWrapper86_copies616 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_306_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row306 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_306_19
  simp only [← c19740, ← c19741, ← c19742] at e_306_19
  have hr := e_306_19
  linear_combination hr

theorem publicBatchWrapper86_f5783 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 307 3) = a (.wire 19 79) * a (.virt 3874) := by
  have c19743 := (publicBatchWrapper86_copies616 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c19744 := (publicBatchWrapper86_copies617 a h).1
  have c19745 := (publicBatchWrapper86_copies617 a h).2.1
  have e_307_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row307 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_307_0
  simp only [← c19743, ← c19744, ← c19745] at e_307_0
  have hr := e_307_0
  linear_combination hr

theorem publicBatchWrapper86_f5784 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 307 7) = a (.wire 19 79) * a (.virt 3875) := by
  have c19746 := (publicBatchWrapper86_copies617 a h).2.2.1
  have c19747 := (publicBatchWrapper86_copies617 a h).2.2.2.1
  have c19748 := (publicBatchWrapper86_copies617 a h).2.2.2.2.1
  have e_307_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row307 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_307_1
  simp only [← c19746, ← c19747, ← c19748] at e_307_1
  have hr := e_307_1
  linear_combination hr

theorem publicBatchWrapper86_f5785 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 307 11) = a (.wire 19 79) * a (.virt 3876) := by
  have c19749 := (publicBatchWrapper86_copies617 a h).2.2.2.2.2.1
  have c19750 := (publicBatchWrapper86_copies617 a h).2.2.2.2.2.2.1
  have c19751 := (publicBatchWrapper86_copies617 a h).2.2.2.2.2.2.2.1
  have e_307_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row307 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_307_2
  simp only [← c19749, ← c19750, ← c19751] at e_307_2
  have hr := e_307_2
  linear_combination hr

theorem publicBatchWrapper86_f5786 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 307 15) = a (.wire 19 79) * a (.virt 3877) := by
  have c19752 := (publicBatchWrapper86_copies617 a h).2.2.2.2.2.2.2.2.1
  have c19753 := (publicBatchWrapper86_copies617 a h).2.2.2.2.2.2.2.2.2.1
  have c19754 := (publicBatchWrapper86_copies617 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_307_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row307 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_307_3
  simp only [← c19752, ← c19753, ← c19754] at e_307_3
  have hr := e_307_3
  linear_combination hr

theorem publicBatchWrapper86_f5787 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 307 19) = a (.wire 19 79) * a (.virt 3878) := by
  have c19755 := (publicBatchWrapper86_copies617 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c19756 := (publicBatchWrapper86_copies617 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19757 := (publicBatchWrapper86_copies617 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_307_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row307 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_307_4
  simp only [← c19755, ← c19756, ← c19757] at e_307_4
  have hr := e_307_4
  linear_combination hr

theorem publicBatchWrapper86_f5788 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 307 23) = a (.wire 19 79) * a (.virt 3879) := by
  have c19758 := (publicBatchWrapper86_copies617 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19759 := (publicBatchWrapper86_copies617 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19760 := (publicBatchWrapper86_copies617 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_307_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row307 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_307_5
  simp only [← c19758, ← c19759, ← c19760] at e_307_5
  have hr := e_307_5
  linear_combination hr

theorem publicBatchWrapper86_f5789 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 307 27) = a (.wire 19 79) * a (.virt 3880) := by
  have c19761 := (publicBatchWrapper86_copies617 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19762 := (publicBatchWrapper86_copies617 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19763 := (publicBatchWrapper86_copies617 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_307_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row307 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_307_6
  simp only [← c19761, ← c19762, ← c19763] at e_307_6
  have hr := e_307_6
  linear_combination hr

theorem publicBatchWrapper86_f5790 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 307 31) = a (.wire 19 79) * a (.virt 3881) := by
  have c19764 := (publicBatchWrapper86_copies617 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19765 := (publicBatchWrapper86_copies617 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19766 := (publicBatchWrapper86_copies617 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_307_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row307 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_307_7
  simp only [← c19764, ← c19765, ← c19766] at e_307_7
  have hr := e_307_7
  linear_combination hr

theorem publicBatchWrapper86_f5791 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 307 35) = a (.wire 19 79) * a (.virt 3882) := by
  have c19767 := (publicBatchWrapper86_copies617 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19768 := (publicBatchWrapper86_copies617 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19769 := (publicBatchWrapper86_copies617 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_307_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row307 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_307_8
  simp only [← c19767, ← c19768, ← c19769] at e_307_8
  have hr := e_307_8
  linear_combination hr

theorem publicBatchWrapper86_f5792 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 307 39) = a (.wire 19 79) * a (.virt 3883) := by
  have c19770 := (publicBatchWrapper86_copies617 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19771 := (publicBatchWrapper86_copies617 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19772 := (publicBatchWrapper86_copies617 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_307_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row307 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_307_9
  simp only [← c19770, ← c19771, ← c19772] at e_307_9
  have hr := e_307_9
  linear_combination hr

theorem publicBatchWrapper86_f5793 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 307 43) = a (.wire 19 79) * a (.virt 3884) := by
  have c19773 := (publicBatchWrapper86_copies617 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19774 := (publicBatchWrapper86_copies617 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19775 := (publicBatchWrapper86_copies617 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_307_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row307 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_307_10
  simp only [← c19773, ← c19774, ← c19775] at e_307_10
  have hr := e_307_10
  linear_combination hr

theorem publicBatchWrapper86_f5794 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 307 47) = a (.wire 19 79) * a (.virt 3885) := by
  have c19776 := (publicBatchWrapper86_copies618 a h).1
  have c19777 := (publicBatchWrapper86_copies618 a h).2.1
  have c19778 := (publicBatchWrapper86_copies618 a h).2.2.1
  have e_307_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row307 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_307_11
  simp only [← c19776, ← c19777, ← c19778] at e_307_11
  have hr := e_307_11
  linear_combination hr

theorem publicBatchWrapper86_f5795 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 307 51) = a (.wire 19 79) * a (.virt 3886) := by
  have c19779 := (publicBatchWrapper86_copies618 a h).2.2.2.1
  have c19780 := (publicBatchWrapper86_copies618 a h).2.2.2.2.1
  have c19781 := (publicBatchWrapper86_copies618 a h).2.2.2.2.2.1
  have e_307_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row307 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_307_12
  simp only [← c19779, ← c19780, ← c19781] at e_307_12
  have hr := e_307_12
  linear_combination hr

theorem publicBatchWrapper86_f5796 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 307 55) = a (.wire 19 79) * a (.virt 3887) := by
  have c19782 := (publicBatchWrapper86_copies618 a h).2.2.2.2.2.2.1
  have c19783 := (publicBatchWrapper86_copies618 a h).2.2.2.2.2.2.2.1
  have c19784 := (publicBatchWrapper86_copies618 a h).2.2.2.2.2.2.2.2.1
  have e_307_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row307 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_307_13
  simp only [← c19782, ← c19783, ← c19784] at e_307_13
  have hr := e_307_13
  linear_combination hr

theorem publicBatchWrapper86_f5797 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 307 59) = a (.wire 19 79) * a (.virt 3888) := by
  have c19785 := (publicBatchWrapper86_copies618 a h).2.2.2.2.2.2.2.2.2.1
  have c19786 := (publicBatchWrapper86_copies618 a h).2.2.2.2.2.2.2.2.2.2.1
  have c19787 := (publicBatchWrapper86_copies618 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_307_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row307 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_307_14
  simp only [← c19785, ← c19786, ← c19787] at e_307_14
  have hr := e_307_14
  linear_combination hr

theorem publicBatchWrapper86_f5798 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 307 63) = a (.wire 19 79) * a (.virt 3889) := by
  have c19788 := (publicBatchWrapper86_copies618 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19789 := (publicBatchWrapper86_copies618 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19790 := (publicBatchWrapper86_copies618 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_307_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row307 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_307_15
  simp only [← c19788, ← c19789, ← c19790] at e_307_15
  have hr := e_307_15
  linear_combination hr

theorem publicBatchWrapper86_f5799 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 307 67) = a (.wire 19 79) * a (.virt 3890) := by
  have c19791 := (publicBatchWrapper86_copies618 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19792 := (publicBatchWrapper86_copies618 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19793 := (publicBatchWrapper86_copies618 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_307_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row307 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_307_16
  simp only [← c19791, ← c19792, ← c19793] at e_307_16
  have hr := e_307_16
  linear_combination hr

theorem publicBatchWrapper86_f5800 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 307 71) = a (.wire 19 79) * a (.virt 3891) := by
  have c19794 := (publicBatchWrapper86_copies618 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19795 := (publicBatchWrapper86_copies618 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19796 := (publicBatchWrapper86_copies618 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_307_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row307 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_307_17
  simp only [← c19794, ← c19795, ← c19796] at e_307_17
  have hr := e_307_17
  linear_combination hr

theorem publicBatchWrapper86_f5801 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 307 75) = a (.wire 19 79) * a (.virt 3892) := by
  have c19797 := (publicBatchWrapper86_copies618 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19798 := (publicBatchWrapper86_copies618 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19799 := (publicBatchWrapper86_copies618 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_307_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row307 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_307_18
  simp only [← c19797, ← c19798, ← c19799] at e_307_18
  have hr := e_307_18
  linear_combination hr

theorem publicBatchWrapper86_f5802 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 307 79) = a (.wire 19 79) * a (.virt 3893) := by
  have c19800 := (publicBatchWrapper86_copies618 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19801 := (publicBatchWrapper86_copies618 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19802 := (publicBatchWrapper86_copies618 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_307_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row307 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_307_19
  simp only [← c19800, ← c19801, ← c19802] at e_307_19
  have hr := e_307_19
  linear_combination hr

theorem publicBatchWrapper86_f5803 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 308 3) = a (.wire 19 79) * a (.virt 3894) := by
  have c19803 := (publicBatchWrapper86_copies618 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19804 := (publicBatchWrapper86_copies618 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19805 := (publicBatchWrapper86_copies618 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_308_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row308 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_308_0
  simp only [← c19803, ← c19804, ← c19805] at e_308_0
  have hr := e_308_0
  linear_combination hr

theorem publicBatchWrapper86_f5804 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 308 7) = a (.wire 19 79) * a (.virt 3895) := by
  have c19806 := (publicBatchWrapper86_copies618 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19807 := (publicBatchWrapper86_copies618 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c19808 := (publicBatchWrapper86_copies619 a h).1
  have e_308_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row308 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_308_1
  simp only [← c19806, ← c19807, ← c19808] at e_308_1
  have hr := e_308_1
  linear_combination hr

theorem publicBatchWrapper86_f5805 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 308 11) = a (.wire 19 79) * a (.virt 3896) := by
  have c19809 := (publicBatchWrapper86_copies619 a h).2.1
  have c19810 := (publicBatchWrapper86_copies619 a h).2.2.1
  have c19811 := (publicBatchWrapper86_copies619 a h).2.2.2.1
  have e_308_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row308 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_308_2
  simp only [← c19809, ← c19810, ← c19811] at e_308_2
  have hr := e_308_2
  linear_combination hr

theorem publicBatchWrapper86_f5806 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 308 15) = a (.wire 19 79) * a (.virt 3897) := by
  have c19812 := (publicBatchWrapper86_copies619 a h).2.2.2.2.1
  have c19813 := (publicBatchWrapper86_copies619 a h).2.2.2.2.2.1
  have c19814 := (publicBatchWrapper86_copies619 a h).2.2.2.2.2.2.1
  have e_308_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row308 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_308_3
  simp only [← c19812, ← c19813, ← c19814] at e_308_3
  have hr := e_308_3
  linear_combination hr

theorem publicBatchWrapper86_f5807 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 308 19) = a (.wire 19 79) * a (.virt 3898) := by
  have c19815 := (publicBatchWrapper86_copies619 a h).2.2.2.2.2.2.2.1
  have c19816 := (publicBatchWrapper86_copies619 a h).2.2.2.2.2.2.2.2.1
  have c19817 := (publicBatchWrapper86_copies619 a h).2.2.2.2.2.2.2.2.2.1
  have e_308_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row308 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_308_4
  simp only [← c19815, ← c19816, ← c19817] at e_308_4
  have hr := e_308_4
  linear_combination hr

theorem publicBatchWrapper86_f5808 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 308 23) = a (.wire 19 79) * a (.virt 3899) := by
  have c19818 := (publicBatchWrapper86_copies619 a h).2.2.2.2.2.2.2.2.2.2.1
  have c19819 := (publicBatchWrapper86_copies619 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c19820 := (publicBatchWrapper86_copies619 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_308_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row308 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_308_5
  simp only [← c19818, ← c19819, ← c19820] at e_308_5
  have hr := e_308_5
  linear_combination hr

theorem publicBatchWrapper86_f5809 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 308 27) = a (.wire 19 79) * a (.virt 3900) := by
  have c19821 := (publicBatchWrapper86_copies619 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19822 := (publicBatchWrapper86_copies619 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19823 := (publicBatchWrapper86_copies619 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_308_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row308 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_308_6
  simp only [← c19821, ← c19822, ← c19823] at e_308_6
  have hr := e_308_6
  linear_combination hr

theorem publicBatchWrapper86_f5810 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 308 31) = a (.wire 19 79) * a (.virt 3901) := by
  have c19824 := (publicBatchWrapper86_copies619 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19825 := (publicBatchWrapper86_copies619 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19826 := (publicBatchWrapper86_copies619 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_308_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row308 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_308_7
  simp only [← c19824, ← c19825, ← c19826] at e_308_7
  have hr := e_308_7
  linear_combination hr

theorem publicBatchWrapper86_f5811 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 308 35) = a (.wire 19 79) * a (.virt 3902) := by
  have c19827 := (publicBatchWrapper86_copies619 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19828 := (publicBatchWrapper86_copies619 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19829 := (publicBatchWrapper86_copies619 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_308_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row308 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_308_8
  simp only [← c19827, ← c19828, ← c19829] at e_308_8
  have hr := e_308_8
  linear_combination hr

theorem publicBatchWrapper86_f5812 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 308 39) = a (.wire 19 79) * a (.virt 3903) := by
  have c19830 := (publicBatchWrapper86_copies619 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19831 := (publicBatchWrapper86_copies619 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19832 := (publicBatchWrapper86_copies619 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_308_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row308 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_308_9
  simp only [← c19830, ← c19831, ← c19832] at e_308_9
  have hr := e_308_9
  linear_combination hr

theorem publicBatchWrapper86_f5813 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 308 43) = a (.wire 19 79) * a (.virt 3904) := by
  have c19833 := (publicBatchWrapper86_copies619 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19834 := (publicBatchWrapper86_copies619 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19835 := (publicBatchWrapper86_copies619 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_308_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row308 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_308_10
  simp only [← c19833, ← c19834, ← c19835] at e_308_10
  have hr := e_308_10
  linear_combination hr

theorem publicBatchWrapper86_f5814 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 308 47) = a (.wire 19 79) * a (.virt 3905) := by
  have c19836 := (publicBatchWrapper86_copies619 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19837 := (publicBatchWrapper86_copies619 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19838 := (publicBatchWrapper86_copies619 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_308_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row308 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_308_11
  simp only [← c19836, ← c19837, ← c19838] at e_308_11
  have hr := e_308_11
  linear_combination hr

theorem publicBatchWrapper86_f5815 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 308 51) = a (.wire 19 79) * a (.virt 3906) := by
  have c19839 := (publicBatchWrapper86_copies619 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c19840 := (publicBatchWrapper86_copies620 a h).1
  have c19841 := (publicBatchWrapper86_copies620 a h).2.1
  have e_308_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row308 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_308_12
  simp only [← c19839, ← c19840, ← c19841] at e_308_12
  have hr := e_308_12
  linear_combination hr

theorem publicBatchWrapper86_f5816 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 308 55) = a (.wire 19 79) * a (.virt 3907) := by
  have c19842 := (publicBatchWrapper86_copies620 a h).2.2.1
  have c19843 := (publicBatchWrapper86_copies620 a h).2.2.2.1
  have c19844 := (publicBatchWrapper86_copies620 a h).2.2.2.2.1
  have e_308_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row308 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_308_13
  simp only [← c19842, ← c19843, ← c19844] at e_308_13
  have hr := e_308_13
  linear_combination hr

theorem publicBatchWrapper86_f5817 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 308 59) = a (.wire 19 79) * a (.virt 3908) := by
  have c19845 := (publicBatchWrapper86_copies620 a h).2.2.2.2.2.1
  have c19846 := (publicBatchWrapper86_copies620 a h).2.2.2.2.2.2.1
  have c19847 := (publicBatchWrapper86_copies620 a h).2.2.2.2.2.2.2.1
  have e_308_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row308 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_308_14
  simp only [← c19845, ← c19846, ← c19847] at e_308_14
  have hr := e_308_14
  linear_combination hr

theorem publicBatchWrapper86_f5818 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 308 63) = a (.wire 19 79) * a (.virt 3909) := by
  have c19848 := (publicBatchWrapper86_copies620 a h).2.2.2.2.2.2.2.2.1
  have c19849 := (publicBatchWrapper86_copies620 a h).2.2.2.2.2.2.2.2.2.1
  have c19850 := (publicBatchWrapper86_copies620 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_308_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row308 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_308_15
  simp only [← c19848, ← c19849, ← c19850] at e_308_15
  have hr := e_308_15
  linear_combination hr

theorem publicBatchWrapper86_f5819 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 308 67) = a (.wire 19 79) * a (.virt 3910) := by
  have c19851 := (publicBatchWrapper86_copies620 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c19852 := (publicBatchWrapper86_copies620 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19853 := (publicBatchWrapper86_copies620 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_308_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row308 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_308_16
  simp only [← c19851, ← c19852, ← c19853] at e_308_16
  have hr := e_308_16
  linear_combination hr

theorem publicBatchWrapper86_f5820 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 308 71) = a (.wire 19 79) * a (.virt 3911) := by
  have c19854 := (publicBatchWrapper86_copies620 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19855 := (publicBatchWrapper86_copies620 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19856 := (publicBatchWrapper86_copies620 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_308_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row308 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_308_17
  simp only [← c19854, ← c19855, ← c19856] at e_308_17
  have hr := e_308_17
  linear_combination hr

theorem publicBatchWrapper86_f5821 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 308 75) = a (.wire 19 79) * a (.virt 3912) := by
  have c19857 := (publicBatchWrapper86_copies620 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19858 := (publicBatchWrapper86_copies620 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19859 := (publicBatchWrapper86_copies620 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_308_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row308 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_308_18
  simp only [← c19857, ← c19858, ← c19859] at e_308_18
  have hr := e_308_18
  linear_combination hr

theorem publicBatchWrapper86_f5822 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 308 79) = a (.wire 19 79) * a (.virt 3913) := by
  have c19860 := (publicBatchWrapper86_copies620 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19861 := (publicBatchWrapper86_copies620 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19862 := (publicBatchWrapper86_copies620 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_308_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row308 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_308_19
  simp only [← c19860, ← c19861, ← c19862] at e_308_19
  have hr := e_308_19
  linear_combination hr

theorem publicBatchWrapper86_f5823 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 309 3) = a (.wire 19 79) * a (.virt 3914) := by
  have c19863 := (publicBatchWrapper86_copies620 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19864 := (publicBatchWrapper86_copies620 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19865 := (publicBatchWrapper86_copies620 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_309_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row309 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_309_0
  simp only [← c19863, ← c19864, ← c19865] at e_309_0
  have hr := e_309_0
  linear_combination hr

theorem publicBatchWrapper86_f5824 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 309 7) = a (.wire 19 79) * a (.virt 3915) := by
  have c19866 := (publicBatchWrapper86_copies620 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19867 := (publicBatchWrapper86_copies620 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19868 := (publicBatchWrapper86_copies620 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_309_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row309 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_309_1
  simp only [← c19866, ← c19867, ← c19868] at e_309_1
  have hr := e_309_1
  linear_combination hr

theorem publicBatchWrapper86_f5825 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 309 11) = a (.wire 19 79) * a (.virt 3916) := by
  have c19869 := (publicBatchWrapper86_copies620 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19870 := (publicBatchWrapper86_copies620 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19871 := (publicBatchWrapper86_copies620 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_309_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row309 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_309_2
  simp only [← c19869, ← c19870, ← c19871] at e_309_2
  have hr := e_309_2
  linear_combination hr

theorem publicBatchWrapper86_f5826 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 309 15) = a (.wire 19 79) * a (.virt 3917) := by
  have c19872 := (publicBatchWrapper86_copies621 a h).1
  have c19873 := (publicBatchWrapper86_copies621 a h).2.1
  have c19874 := (publicBatchWrapper86_copies621 a h).2.2.1
  have e_309_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row309 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_309_3
  simp only [← c19872, ← c19873, ← c19874] at e_309_3
  have hr := e_309_3
  linear_combination hr

theorem publicBatchWrapper86_f5827 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 309 19) = a (.wire 19 79) * a (.virt 3918) := by
  have c19875 := (publicBatchWrapper86_copies621 a h).2.2.2.1
  have c19876 := (publicBatchWrapper86_copies621 a h).2.2.2.2.1
  have c19877 := (publicBatchWrapper86_copies621 a h).2.2.2.2.2.1
  have e_309_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row309 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_309_4
  simp only [← c19875, ← c19876, ← c19877] at e_309_4
  have hr := e_309_4
  linear_combination hr

theorem publicBatchWrapper86_f5828 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 309 23) = a (.wire 19 79) * a (.virt 3919) := by
  have c19878 := (publicBatchWrapper86_copies621 a h).2.2.2.2.2.2.1
  have c19879 := (publicBatchWrapper86_copies621 a h).2.2.2.2.2.2.2.1
  have c19880 := (publicBatchWrapper86_copies621 a h).2.2.2.2.2.2.2.2.1
  have e_309_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row309 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_309_5
  simp only [← c19878, ← c19879, ← c19880] at e_309_5
  have hr := e_309_5
  linear_combination hr

theorem publicBatchWrapper86_f5829 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 309 27) = a (.wire 19 79) * a (.virt 3920) := by
  have c19881 := (publicBatchWrapper86_copies621 a h).2.2.2.2.2.2.2.2.2.1
  have c19882 := (publicBatchWrapper86_copies621 a h).2.2.2.2.2.2.2.2.2.2.1
  have c19883 := (publicBatchWrapper86_copies621 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_309_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row309 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_309_6
  simp only [← c19881, ← c19882, ← c19883] at e_309_6
  have hr := e_309_6
  linear_combination hr

theorem publicBatchWrapper86_f5830 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 309 31) = a (.wire 19 79) * a (.virt 3921) := by
  have c19884 := (publicBatchWrapper86_copies621 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19885 := (publicBatchWrapper86_copies621 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19886 := (publicBatchWrapper86_copies621 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_309_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row309 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_309_7
  simp only [← c19884, ← c19885, ← c19886] at e_309_7
  have hr := e_309_7
  linear_combination hr

theorem publicBatchWrapper86_f5831 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 309 35) = a (.wire 19 79) * a (.virt 3922) := by
  have c19887 := (publicBatchWrapper86_copies621 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19888 := (publicBatchWrapper86_copies621 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19889 := (publicBatchWrapper86_copies621 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_309_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row309 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_309_8
  simp only [← c19887, ← c19888, ← c19889] at e_309_8
  have hr := e_309_8
  linear_combination hr

theorem publicBatchWrapper86_f5832 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 309 39) = a (.wire 19 79) * a (.virt 3923) := by
  have c19890 := (publicBatchWrapper86_copies621 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19891 := (publicBatchWrapper86_copies621 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19892 := (publicBatchWrapper86_copies621 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_309_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row309 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_309_9
  simp only [← c19890, ← c19891, ← c19892] at e_309_9
  have hr := e_309_9
  linear_combination hr

theorem publicBatchWrapper86_f5833 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 309 43) = a (.wire 19 79) * a (.virt 3924) := by
  have c19893 := (publicBatchWrapper86_copies621 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19894 := (publicBatchWrapper86_copies621 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19895 := (publicBatchWrapper86_copies621 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_309_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row309 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_309_10
  simp only [← c19893, ← c19894, ← c19895] at e_309_10
  have hr := e_309_10
  linear_combination hr

theorem publicBatchWrapper86_f5834 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 309 47) = a (.wire 19 79) * a (.virt 3925) := by
  have c19896 := (publicBatchWrapper86_copies621 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19897 := (publicBatchWrapper86_copies621 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19898 := (publicBatchWrapper86_copies621 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_309_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row309 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_309_11
  simp only [← c19896, ← c19897, ← c19898] at e_309_11
  have hr := e_309_11
  linear_combination hr

theorem publicBatchWrapper86_f5835 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 309 51) = a (.wire 19 79) * a (.virt 3926) := by
  have c19899 := (publicBatchWrapper86_copies621 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19900 := (publicBatchWrapper86_copies621 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19901 := (publicBatchWrapper86_copies621 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_309_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row309 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_309_12
  simp only [← c19899, ← c19900, ← c19901] at e_309_12
  have hr := e_309_12
  linear_combination hr

theorem publicBatchWrapper86_f5836 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 309 55) = a (.wire 19 79) * a (.virt 3927) := by
  have c19902 := (publicBatchWrapper86_copies621 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19903 := (publicBatchWrapper86_copies621 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c19904 := (publicBatchWrapper86_copies622 a h).1
  have e_309_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row309 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_309_13
  simp only [← c19902, ← c19903, ← c19904] at e_309_13
  have hr := e_309_13
  linear_combination hr

theorem publicBatchWrapper86_f5837 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 309 59) = a (.wire 19 79) * a (.virt 3928) := by
  have c19905 := (publicBatchWrapper86_copies622 a h).2.1
  have c19906 := (publicBatchWrapper86_copies622 a h).2.2.1
  have c19907 := (publicBatchWrapper86_copies622 a h).2.2.2.1
  have e_309_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row309 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_309_14
  simp only [← c19905, ← c19906, ← c19907] at e_309_14
  have hr := e_309_14
  linear_combination hr

theorem publicBatchWrapper86_f5838 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 309 63) = a (.wire 19 79) * a (.virt 3929) := by
  have c19908 := (publicBatchWrapper86_copies622 a h).2.2.2.2.1
  have c19909 := (publicBatchWrapper86_copies622 a h).2.2.2.2.2.1
  have c19910 := (publicBatchWrapper86_copies622 a h).2.2.2.2.2.2.1
  have e_309_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row309 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_309_15
  simp only [← c19908, ← c19909, ← c19910] at e_309_15
  have hr := e_309_15
  linear_combination hr

theorem publicBatchWrapper86_f5839 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 309 67) = a (.wire 19 79) * a (.virt 3930) := by
  have c19911 := (publicBatchWrapper86_copies622 a h).2.2.2.2.2.2.2.1
  have c19912 := (publicBatchWrapper86_copies622 a h).2.2.2.2.2.2.2.2.1
  have c19913 := (publicBatchWrapper86_copies622 a h).2.2.2.2.2.2.2.2.2.1
  have e_309_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row309 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_309_16
  simp only [← c19911, ← c19912, ← c19913] at e_309_16
  have hr := e_309_16
  linear_combination hr

theorem publicBatchWrapper86_f5840 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 309 71) = a (.wire 19 79) * a (.virt 3931) := by
  have c19914 := (publicBatchWrapper86_copies622 a h).2.2.2.2.2.2.2.2.2.2.1
  have c19915 := (publicBatchWrapper86_copies622 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c19916 := (publicBatchWrapper86_copies622 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_309_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row309 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_309_17
  simp only [← c19914, ← c19915, ← c19916] at e_309_17
  have hr := e_309_17
  linear_combination hr

theorem publicBatchWrapper86_f5841 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 309 75) = a (.wire 19 79) * a (.virt 3932) := by
  have c19917 := (publicBatchWrapper86_copies622 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19918 := (publicBatchWrapper86_copies622 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19919 := (publicBatchWrapper86_copies622 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_309_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row309 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_309_18
  simp only [← c19917, ← c19918, ← c19919] at e_309_18
  have hr := e_309_18
  linear_combination hr

theorem publicBatchWrapper86_f5842 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 309 79) = a (.wire 19 79) * a (.virt 3933) := by
  have c19920 := (publicBatchWrapper86_copies622 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19921 := (publicBatchWrapper86_copies622 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19922 := (publicBatchWrapper86_copies622 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_309_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row309 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_309_19
  simp only [← c19920, ← c19921, ← c19922] at e_309_19
  have hr := e_309_19
  linear_combination hr

theorem publicBatchWrapper86_f5843 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 310 3) = a (.wire 19 79) * a (.virt 3934) := by
  have c19923 := (publicBatchWrapper86_copies622 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19924 := (publicBatchWrapper86_copies622 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19925 := (publicBatchWrapper86_copies622 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_310_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row310 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_310_0
  simp only [← c19923, ← c19924, ← c19925] at e_310_0
  have hr := e_310_0
  linear_combination hr

theorem publicBatchWrapper86_f5844 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 310 7) = a (.wire 19 79) * a (.virt 3935) := by
  have c19926 := (publicBatchWrapper86_copies622 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19927 := (publicBatchWrapper86_copies622 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19928 := (publicBatchWrapper86_copies622 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_310_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row310 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_310_1
  simp only [← c19926, ← c19927, ← c19928] at e_310_1
  have hr := e_310_1
  linear_combination hr

theorem publicBatchWrapper86_f5845 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 310 11) = a (.wire 19 79) * a (.virt 3936) := by
  have c19929 := (publicBatchWrapper86_copies622 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19930 := (publicBatchWrapper86_copies622 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19931 := (publicBatchWrapper86_copies622 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_310_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row310 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_310_2
  simp only [← c19929, ← c19930, ← c19931] at e_310_2
  have hr := e_310_2
  linear_combination hr

theorem publicBatchWrapper86_f5846 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 310 15) = a (.wire 19 79) * a (.virt 3937) := by
  have c19932 := (publicBatchWrapper86_copies622 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19933 := (publicBatchWrapper86_copies622 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19934 := (publicBatchWrapper86_copies622 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_310_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row310 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_310_3
  simp only [← c19932, ← c19933, ← c19934] at e_310_3
  have hr := e_310_3
  linear_combination hr

theorem publicBatchWrapper86_f5847 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 310 19) = a (.wire 19 79) * a (.virt 3938) := by
  have c19935 := (publicBatchWrapper86_copies622 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c19936 := (publicBatchWrapper86_copies623 a h).1
  have c19937 := (publicBatchWrapper86_copies623 a h).2.1
  have e_310_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row310 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_310_4
  simp only [← c19935, ← c19936, ← c19937] at e_310_4
  have hr := e_310_4
  linear_combination hr

theorem publicBatchWrapper86_f5848 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 310 23) = a (.wire 19 79) * a (.virt 3939) := by
  have c19938 := (publicBatchWrapper86_copies623 a h).2.2.1
  have c19939 := (publicBatchWrapper86_copies623 a h).2.2.2.1
  have c19940 := (publicBatchWrapper86_copies623 a h).2.2.2.2.1
  have e_310_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row310 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_310_5
  simp only [← c19938, ← c19939, ← c19940] at e_310_5
  have hr := e_310_5
  linear_combination hr

theorem publicBatchWrapper86_f5849 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 310 27) = a (.wire 19 79) * a (.virt 3940) := by
  have c19941 := (publicBatchWrapper86_copies623 a h).2.2.2.2.2.1
  have c19942 := (publicBatchWrapper86_copies623 a h).2.2.2.2.2.2.1
  have c19943 := (publicBatchWrapper86_copies623 a h).2.2.2.2.2.2.2.1
  have e_310_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row310 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_310_6
  simp only [← c19941, ← c19942, ← c19943] at e_310_6
  have hr := e_310_6
  linear_combination hr

theorem publicBatchWrapper86_f5850 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 310 31) = a (.wire 19 79) * a (.virt 3941) := by
  have c19944 := (publicBatchWrapper86_copies623 a h).2.2.2.2.2.2.2.2.1
  have c19945 := (publicBatchWrapper86_copies623 a h).2.2.2.2.2.2.2.2.2.1
  have c19946 := (publicBatchWrapper86_copies623 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_310_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row310 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_310_7
  simp only [← c19944, ← c19945, ← c19946] at e_310_7
  have hr := e_310_7
  linear_combination hr

theorem publicBatchWrapper86_f5851 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 310 35) = a (.wire 19 79) * a (.virt 3942) := by
  have c19947 := (publicBatchWrapper86_copies623 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c19948 := (publicBatchWrapper86_copies623 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19949 := (publicBatchWrapper86_copies623 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_310_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row310 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_310_8
  simp only [← c19947, ← c19948, ← c19949] at e_310_8
  have hr := e_310_8
  linear_combination hr

theorem publicBatchWrapper86_f5852 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 310 39) = a (.wire 19 79) * a (.virt 3943) := by
  have c19950 := (publicBatchWrapper86_copies623 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19951 := (publicBatchWrapper86_copies623 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19952 := (publicBatchWrapper86_copies623 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_310_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row310 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_310_9
  simp only [← c19950, ← c19951, ← c19952] at e_310_9
  have hr := e_310_9
  linear_combination hr

theorem publicBatchWrapper86_f5853 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 310 43) = a (.wire 19 79) * a (.virt 3944) := by
  have c19953 := (publicBatchWrapper86_copies623 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19954 := (publicBatchWrapper86_copies623 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19955 := (publicBatchWrapper86_copies623 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_310_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row310 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_310_10
  simp only [← c19953, ← c19954, ← c19955] at e_310_10
  have hr := e_310_10
  linear_combination hr

theorem publicBatchWrapper86_f5854 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 310 47) = a (.wire 19 79) * a (.virt 3945) := by
  have c19956 := (publicBatchWrapper86_copies623 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19957 := (publicBatchWrapper86_copies623 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19958 := (publicBatchWrapper86_copies623 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_310_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row310 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_310_11
  simp only [← c19956, ← c19957, ← c19958] at e_310_11
  have hr := e_310_11
  linear_combination hr

theorem publicBatchWrapper86_f5855 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 310 51) = a (.wire 19 79) * a (.virt 3946) := by
  have c19959 := (publicBatchWrapper86_copies623 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19960 := (publicBatchWrapper86_copies623 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19961 := (publicBatchWrapper86_copies623 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_310_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row310 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_310_12
  simp only [← c19959, ← c19960, ← c19961] at e_310_12
  have hr := e_310_12
  linear_combination hr

theorem publicBatchWrapper86_f5856 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 310 55) = a (.wire 19 79) * a (.virt 3947) := by
  have c19962 := (publicBatchWrapper86_copies623 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19963 := (publicBatchWrapper86_copies623 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19964 := (publicBatchWrapper86_copies623 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_310_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row310 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_310_13
  simp only [← c19962, ← c19963, ← c19964] at e_310_13
  have hr := e_310_13
  linear_combination hr

theorem publicBatchWrapper86_f5857 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 310 59) = a (.wire 19 79) * a (.virt 3948) := by
  have c19965 := (publicBatchWrapper86_copies623 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19966 := (publicBatchWrapper86_copies623 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19967 := (publicBatchWrapper86_copies623 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_310_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row310 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_310_14
  simp only [← c19965, ← c19966, ← c19967] at e_310_14
  have hr := e_310_14
  linear_combination hr

theorem publicBatchWrapper86_f5858 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 310 63) = a (.wire 19 79) * a (.virt 3949) := by
  have c19968 := (publicBatchWrapper86_copies624 a h).1
  have c19969 := (publicBatchWrapper86_copies624 a h).2.1
  have c19970 := (publicBatchWrapper86_copies624 a h).2.2.1
  have e_310_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row310 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_310_15
  simp only [← c19968, ← c19969, ← c19970] at e_310_15
  have hr := e_310_15
  linear_combination hr

theorem publicBatchWrapper86_f5859 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 310 67) = a (.wire 19 79) * a (.virt 3950) := by
  have c19971 := (publicBatchWrapper86_copies624 a h).2.2.2.1
  have c19972 := (publicBatchWrapper86_copies624 a h).2.2.2.2.1
  have c19973 := (publicBatchWrapper86_copies624 a h).2.2.2.2.2.1
  have e_310_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row310 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_310_16
  simp only [← c19971, ← c19972, ← c19973] at e_310_16
  have hr := e_310_16
  linear_combination hr

theorem publicBatchWrapper86_f5860 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 310 71) = a (.wire 19 79) * a (.virt 3951) := by
  have c19974 := (publicBatchWrapper86_copies624 a h).2.2.2.2.2.2.1
  have c19975 := (publicBatchWrapper86_copies624 a h).2.2.2.2.2.2.2.1
  have c19976 := (publicBatchWrapper86_copies624 a h).2.2.2.2.2.2.2.2.1
  have e_310_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row310 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_310_17
  simp only [← c19974, ← c19975, ← c19976] at e_310_17
  have hr := e_310_17
  linear_combination hr

theorem publicBatchWrapper86_f5861 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 310 75) = a (.wire 19 79) * a (.virt 3952) := by
  have c19977 := (publicBatchWrapper86_copies624 a h).2.2.2.2.2.2.2.2.2.1
  have c19978 := (publicBatchWrapper86_copies624 a h).2.2.2.2.2.2.2.2.2.2.1
  have c19979 := (publicBatchWrapper86_copies624 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_310_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row310 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_310_18
  simp only [← c19977, ← c19978, ← c19979] at e_310_18
  have hr := e_310_18
  linear_combination hr

theorem publicBatchWrapper86_f5862 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 310 79) = a (.wire 19 79) * a (.virt 3953) := by
  have c19980 := (publicBatchWrapper86_copies624 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19981 := (publicBatchWrapper86_copies624 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19982 := (publicBatchWrapper86_copies624 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_310_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row310 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_310_19
  simp only [← c19980, ← c19981, ← c19982] at e_310_19
  have hr := e_310_19
  linear_combination hr

theorem publicBatchWrapper86_f5863 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 311 3) = a (.wire 19 79) * a (.virt 3954) := by
  have c19983 := (publicBatchWrapper86_copies624 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19984 := (publicBatchWrapper86_copies624 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19985 := (publicBatchWrapper86_copies624 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_311_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row311 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_311_0
  simp only [← c19983, ← c19984, ← c19985] at e_311_0
  have hr := e_311_0
  linear_combination hr

theorem publicBatchWrapper86_f5864 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 311 7) = a (.wire 19 79) * a (.virt 3955) := by
  have c19986 := (publicBatchWrapper86_copies624 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19987 := (publicBatchWrapper86_copies624 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19988 := (publicBatchWrapper86_copies624 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_311_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row311 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_311_1
  simp only [← c19986, ← c19987, ← c19988] at e_311_1
  have hr := e_311_1
  linear_combination hr

theorem publicBatchWrapper86_f5865 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 311 11) = a (.wire 19 79) * a (.virt 3956) := by
  have c19989 := (publicBatchWrapper86_copies624 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19990 := (publicBatchWrapper86_copies624 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19991 := (publicBatchWrapper86_copies624 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_311_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row311 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_311_2
  simp only [← c19989, ← c19990, ← c19991] at e_311_2
  have hr := e_311_2
  linear_combination hr

theorem publicBatchWrapper86_f5866 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 311 15) = a (.wire 19 79) * a (.virt 3957) := by
  have c19992 := (publicBatchWrapper86_copies624 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19993 := (publicBatchWrapper86_copies624 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19994 := (publicBatchWrapper86_copies624 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_311_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row311 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_311_3
  simp only [← c19992, ← c19993, ← c19994] at e_311_3
  have hr := e_311_3
  linear_combination hr

theorem publicBatchWrapper86_f5867 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 311 19) = a (.wire 19 79) * a (.virt 3958) := by
  have c19995 := (publicBatchWrapper86_copies624 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19996 := (publicBatchWrapper86_copies624 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19997 := (publicBatchWrapper86_copies624 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_311_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row311 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_311_4
  simp only [← c19995, ← c19996, ← c19997] at e_311_4
  have hr := e_311_4
  linear_combination hr

theorem publicBatchWrapper86_f5868 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 311 23) = a (.wire 19 79) * a (.virt 3959) := by
  have c19998 := (publicBatchWrapper86_copies624 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c19999 := (publicBatchWrapper86_copies624 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c20000 := (publicBatchWrapper86_copies625 a h).1
  have e_311_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row311 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_311_5
  simp only [← c19998, ← c19999, ← c20000] at e_311_5
  have hr := e_311_5
  linear_combination hr

theorem publicBatchWrapper86_f5869 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 311 27) = a (.wire 19 79) * a (.virt 3960) := by
  have c20001 := (publicBatchWrapper86_copies625 a h).2.1
  have c20002 := (publicBatchWrapper86_copies625 a h).2.2.1
  have c20003 := (publicBatchWrapper86_copies625 a h).2.2.2.1
  have e_311_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row311 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_311_6
  simp only [← c20001, ← c20002, ← c20003] at e_311_6
  have hr := e_311_6
  linear_combination hr

theorem publicBatchWrapper86_f5870 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 311 31) = a (.wire 19 79) * a (.virt 3961) := by
  have c20004 := (publicBatchWrapper86_copies625 a h).2.2.2.2.1
  have c20005 := (publicBatchWrapper86_copies625 a h).2.2.2.2.2.1
  have c20006 := (publicBatchWrapper86_copies625 a h).2.2.2.2.2.2.1
  have e_311_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row311 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_311_7
  simp only [← c20004, ← c20005, ← c20006] at e_311_7
  have hr := e_311_7
  linear_combination hr

theorem publicBatchWrapper86_f5871 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 311 35) = a (.wire 19 79) * a (.virt 3962) := by
  have c20007 := (publicBatchWrapper86_copies625 a h).2.2.2.2.2.2.2.1
  have c20008 := (publicBatchWrapper86_copies625 a h).2.2.2.2.2.2.2.2.1
  have c20009 := (publicBatchWrapper86_copies625 a h).2.2.2.2.2.2.2.2.2.1
  have e_311_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row311 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_311_8
  simp only [← c20007, ← c20008, ← c20009] at e_311_8
  have hr := e_311_8
  linear_combination hr

theorem publicBatchWrapper86_f5872 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 311 39) = a (.wire 19 79) * a (.virt 3963) := by
  have c20010 := (publicBatchWrapper86_copies625 a h).2.2.2.2.2.2.2.2.2.2.1
  have c20011 := (publicBatchWrapper86_copies625 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c20012 := (publicBatchWrapper86_copies625 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_311_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row311 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_311_9
  simp only [← c20010, ← c20011, ← c20012] at e_311_9
  have hr := e_311_9
  linear_combination hr

theorem publicBatchWrapper86_f5873 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 311 43) = a (.wire 19 79) * a (.virt 3964) := by
  have c20013 := (publicBatchWrapper86_copies625 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20014 := (publicBatchWrapper86_copies625 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20015 := (publicBatchWrapper86_copies625 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_311_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row311 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_311_10
  simp only [← c20013, ← c20014, ← c20015] at e_311_10
  have hr := e_311_10
  linear_combination hr

theorem publicBatchWrapper86_f5874 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 311 47) = a (.wire 19 79) * a (.virt 3965) := by
  have c20016 := (publicBatchWrapper86_copies625 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20017 := (publicBatchWrapper86_copies625 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20018 := (publicBatchWrapper86_copies625 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_311_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row311 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_311_11
  simp only [← c20016, ← c20017, ← c20018] at e_311_11
  have hr := e_311_11
  linear_combination hr

theorem publicBatchWrapper86_f5875 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 311 51) = a (.wire 19 79) * a (.virt 3966) := by
  have c20019 := (publicBatchWrapper86_copies625 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20020 := (publicBatchWrapper86_copies625 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20021 := (publicBatchWrapper86_copies625 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_311_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row311 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_311_12
  simp only [← c20019, ← c20020, ← c20021] at e_311_12
  have hr := e_311_12
  linear_combination hr

theorem publicBatchWrapper86_f5876 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 311 55) = a (.wire 19 79) * a (.virt 3967) := by
  have c20022 := (publicBatchWrapper86_copies625 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20023 := (publicBatchWrapper86_copies625 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20024 := (publicBatchWrapper86_copies625 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_311_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row311 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_311_13
  simp only [← c20022, ← c20023, ← c20024] at e_311_13
  have hr := e_311_13
  linear_combination hr

theorem publicBatchWrapper86_f5877 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 311 59) = a (.wire 19 79) * a (.virt 3968) := by
  have c20025 := (publicBatchWrapper86_copies625 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20026 := (publicBatchWrapper86_copies625 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20027 := (publicBatchWrapper86_copies625 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_311_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row311 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_311_14
  simp only [← c20025, ← c20026, ← c20027] at e_311_14
  have hr := e_311_14
  linear_combination hr

theorem publicBatchWrapper86_f5878 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 311 63) = a (.wire 19 79) * a (.virt 3969) := by
  have c20028 := (publicBatchWrapper86_copies625 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20029 := (publicBatchWrapper86_copies625 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20030 := (publicBatchWrapper86_copies625 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_311_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row311 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_311_15
  simp only [← c20028, ← c20029, ← c20030] at e_311_15
  have hr := e_311_15
  linear_combination hr

theorem publicBatchWrapper86_f5879 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 311 67) = a (.wire 21 35) * a (.virt 4010) := by
  have c20031 := (publicBatchWrapper86_copies625 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c20032 := (publicBatchWrapper86_copies626 a h).1
  have c20033 := (publicBatchWrapper86_copies626 a h).2.1
  have e_311_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row311 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_311_16
  simp only [← c20031, ← c20032, ← c20033] at e_311_16
  have hr := e_311_16
  linear_combination hr

theorem publicBatchWrapper86_f5880 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 311 71) = a (.wire 21 35) * a (.virt 4011) := by
  have c20034 := (publicBatchWrapper86_copies626 a h).2.2.1
  have c20035 := (publicBatchWrapper86_copies626 a h).2.2.2.1
  have c20036 := (publicBatchWrapper86_copies626 a h).2.2.2.2.1
  have e_311_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row311 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_311_17
  simp only [← c20034, ← c20035, ← c20036] at e_311_17
  have hr := e_311_17
  linear_combination hr

theorem publicBatchWrapper86_f5881 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 311 75) = a (.wire 21 35) * a (.virt 4012) := by
  have c20037 := (publicBatchWrapper86_copies626 a h).2.2.2.2.2.1
  have c20038 := (publicBatchWrapper86_copies626 a h).2.2.2.2.2.2.1
  have c20039 := (publicBatchWrapper86_copies626 a h).2.2.2.2.2.2.2.1
  have e_311_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row311 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_311_18
  simp only [← c20037, ← c20038, ← c20039] at e_311_18
  have hr := e_311_18
  linear_combination hr

theorem publicBatchWrapper86_f5882 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 311 79) = a (.wire 21 35) * a (.virt 4013) := by
  have c20040 := (publicBatchWrapper86_copies626 a h).2.2.2.2.2.2.2.2.1
  have c20041 := (publicBatchWrapper86_copies626 a h).2.2.2.2.2.2.2.2.2.1
  have c20042 := (publicBatchWrapper86_copies626 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_311_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row311 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_311_19
  simp only [← c20040, ← c20041, ← c20042] at e_311_19
  have hr := e_311_19
  linear_combination hr

theorem publicBatchWrapper86_f5883 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 312 3) = a (.wire 21 35) * a (.virt 4014) := by
  have c20043 := (publicBatchWrapper86_copies626 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c20044 := (publicBatchWrapper86_copies626 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20045 := (publicBatchWrapper86_copies626 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_312_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row312 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_312_0
  simp only [← c20043, ← c20044, ← c20045] at e_312_0
  have hr := e_312_0
  linear_combination hr

theorem publicBatchWrapper86_f5884 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 312 7) = a (.wire 21 35) * a (.virt 4015) := by
  have c20046 := (publicBatchWrapper86_copies626 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20047 := (publicBatchWrapper86_copies626 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20048 := (publicBatchWrapper86_copies626 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_312_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row312 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_312_1
  simp only [← c20046, ← c20047, ← c20048] at e_312_1
  have hr := e_312_1
  linear_combination hr

theorem publicBatchWrapper86_f5885 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 312 11) = a (.wire 21 35) * a (.virt 4016) := by
  have c20049 := (publicBatchWrapper86_copies626 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20050 := (publicBatchWrapper86_copies626 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20051 := (publicBatchWrapper86_copies626 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_312_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row312 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_312_2
  simp only [← c20049, ← c20050, ← c20051] at e_312_2
  have hr := e_312_2
  linear_combination hr

theorem publicBatchWrapper86_f5886 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 312 15) = a (.wire 21 35) * a (.virt 4017) := by
  have c20052 := (publicBatchWrapper86_copies626 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20053 := (publicBatchWrapper86_copies626 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20054 := (publicBatchWrapper86_copies626 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_312_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row312 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_312_3
  simp only [← c20052, ← c20053, ← c20054] at e_312_3
  have hr := e_312_3
  linear_combination hr

theorem publicBatchWrapper86_f5887 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 312 19) = a (.wire 21 35) * a (.virt 4018) := by
  have c20055 := (publicBatchWrapper86_copies626 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20056 := (publicBatchWrapper86_copies626 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20057 := (publicBatchWrapper86_copies626 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_312_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row312 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_312_4
  simp only [← c20055, ← c20056, ← c20057] at e_312_4
  have hr := e_312_4
  linear_combination hr

theorem publicBatchWrapper86_f5888 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 312 23) = a (.wire 21 35) * a (.virt 4019) := by
  have c20058 := (publicBatchWrapper86_copies626 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20059 := (publicBatchWrapper86_copies626 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20060 := (publicBatchWrapper86_copies626 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_312_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row312 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_312_5
  simp only [← c20058, ← c20059, ← c20060] at e_312_5
  have hr := e_312_5
  linear_combination hr

theorem publicBatchWrapper86_f5889 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 312 27) = a (.wire 21 35) * a (.virt 4020) := by
  have c20061 := (publicBatchWrapper86_copies626 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20062 := (publicBatchWrapper86_copies626 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20063 := (publicBatchWrapper86_copies626 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_312_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row312 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_312_6
  simp only [← c20061, ← c20062, ← c20063] at e_312_6
  have hr := e_312_6
  linear_combination hr

theorem publicBatchWrapper86_f5890 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 312 31) = a (.wire 21 35) * a (.virt 4021) := by
  have c20064 := (publicBatchWrapper86_copies627 a h).1
  have c20065 := (publicBatchWrapper86_copies627 a h).2.1
  have c20066 := (publicBatchWrapper86_copies627 a h).2.2.1
  have e_312_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row312 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_312_7
  simp only [← c20064, ← c20065, ← c20066] at e_312_7
  have hr := e_312_7
  linear_combination hr

theorem publicBatchWrapper86_f5891 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 312 35) = a (.wire 21 35) * a (.virt 4022) := by
  have c20067 := (publicBatchWrapper86_copies627 a h).2.2.2.1
  have c20068 := (publicBatchWrapper86_copies627 a h).2.2.2.2.1
  have c20069 := (publicBatchWrapper86_copies627 a h).2.2.2.2.2.1
  have e_312_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row312 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_312_8
  simp only [← c20067, ← c20068, ← c20069] at e_312_8
  have hr := e_312_8
  linear_combination hr

theorem publicBatchWrapper86_f5892 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 312 39) = a (.wire 21 35) * a (.virt 4023) := by
  have c20070 := (publicBatchWrapper86_copies627 a h).2.2.2.2.2.2.1
  have c20071 := (publicBatchWrapper86_copies627 a h).2.2.2.2.2.2.2.1
  have c20072 := (publicBatchWrapper86_copies627 a h).2.2.2.2.2.2.2.2.1
  have e_312_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row312 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_312_9
  simp only [← c20070, ← c20071, ← c20072] at e_312_9
  have hr := e_312_9
  linear_combination hr

theorem publicBatchWrapper86_f5893 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 312 43) = a (.wire 21 35) * a (.virt 4024) := by
  have c20073 := (publicBatchWrapper86_copies627 a h).2.2.2.2.2.2.2.2.2.1
  have c20074 := (publicBatchWrapper86_copies627 a h).2.2.2.2.2.2.2.2.2.2.1
  have c20075 := (publicBatchWrapper86_copies627 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_312_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row312 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_312_10
  simp only [← c20073, ← c20074, ← c20075] at e_312_10
  have hr := e_312_10
  linear_combination hr

theorem publicBatchWrapper86_f5894 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 312 47) = a (.wire 21 35) * a (.virt 4025) := by
  have c20076 := (publicBatchWrapper86_copies627 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20077 := (publicBatchWrapper86_copies627 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20078 := (publicBatchWrapper86_copies627 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_312_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row312 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_312_11
  simp only [← c20076, ← c20077, ← c20078] at e_312_11
  have hr := e_312_11
  linear_combination hr

theorem publicBatchWrapper86_f5895 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 312 51) = a (.wire 21 35) * a (.virt 4026) := by
  have c20079 := (publicBatchWrapper86_copies627 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20080 := (publicBatchWrapper86_copies627 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20081 := (publicBatchWrapper86_copies627 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_312_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row312 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_312_12
  simp only [← c20079, ← c20080, ← c20081] at e_312_12
  have hr := e_312_12
  linear_combination hr

theorem publicBatchWrapper86_f5896 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 312 55) = a (.wire 21 35) * a (.virt 4027) := by
  have c20082 := (publicBatchWrapper86_copies627 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20083 := (publicBatchWrapper86_copies627 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20084 := (publicBatchWrapper86_copies627 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_312_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row312 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_312_13
  simp only [← c20082, ← c20083, ← c20084] at e_312_13
  have hr := e_312_13
  linear_combination hr

theorem publicBatchWrapper86_f5897 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 312 59) = a (.wire 21 35) * a (.virt 4028) := by
  have c20085 := (publicBatchWrapper86_copies627 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20086 := (publicBatchWrapper86_copies627 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20087 := (publicBatchWrapper86_copies627 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_312_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row312 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_312_14
  simp only [← c20085, ← c20086, ← c20087] at e_312_14
  have hr := e_312_14
  linear_combination hr

theorem publicBatchWrapper86_f5898 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 312 63) = a (.wire 21 35) * a (.virt 4029) := by
  have c20088 := (publicBatchWrapper86_copies627 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20089 := (publicBatchWrapper86_copies627 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20090 := (publicBatchWrapper86_copies627 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_312_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row312 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_312_15
  simp only [← c20088, ← c20089, ← c20090] at e_312_15
  have hr := e_312_15
  linear_combination hr

theorem publicBatchWrapper86_f5899 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 312 67) = a (.wire 21 35) * a (.virt 4030) := by
  have c20091 := (publicBatchWrapper86_copies627 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20092 := (publicBatchWrapper86_copies627 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20093 := (publicBatchWrapper86_copies627 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_312_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row312 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_312_16
  simp only [← c20091, ← c20092, ← c20093] at e_312_16
  have hr := e_312_16
  linear_combination hr

theorem publicBatchWrapper86_f5900 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 312 71) = a (.wire 21 35) * a (.virt 4031) := by
  have c20094 := (publicBatchWrapper86_copies627 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20095 := (publicBatchWrapper86_copies627 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c20096 := (publicBatchWrapper86_copies628 a h).1
  have e_312_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row312 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_312_17
  simp only [← c20094, ← c20095, ← c20096] at e_312_17
  have hr := e_312_17
  linear_combination hr

theorem publicBatchWrapper86_f5901 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 312 75) = a (.wire 21 35) * a (.virt 4032) := by
  have c20097 := (publicBatchWrapper86_copies628 a h).2.1
  have c20098 := (publicBatchWrapper86_copies628 a h).2.2.1
  have c20099 := (publicBatchWrapper86_copies628 a h).2.2.2.1
  have e_312_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row312 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_312_18
  simp only [← c20097, ← c20098, ← c20099] at e_312_18
  have hr := e_312_18
  linear_combination hr

theorem publicBatchWrapper86_f5902 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 312 79) = a (.wire 21 35) * a (.virt 4033) := by
  have c20100 := (publicBatchWrapper86_copies628 a h).2.2.2.2.1
  have c20101 := (publicBatchWrapper86_copies628 a h).2.2.2.2.2.1
  have c20102 := (publicBatchWrapper86_copies628 a h).2.2.2.2.2.2.1
  have e_312_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row312 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_312_19
  simp only [← c20100, ← c20101, ← c20102] at e_312_19
  have hr := e_312_19
  linear_combination hr

theorem publicBatchWrapper86_f5903 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 313 3) = a (.wire 21 35) * a (.virt 4034) := by
  have c20103 := (publicBatchWrapper86_copies628 a h).2.2.2.2.2.2.2.1
  have c20104 := (publicBatchWrapper86_copies628 a h).2.2.2.2.2.2.2.2.1
  have c20105 := (publicBatchWrapper86_copies628 a h).2.2.2.2.2.2.2.2.2.1
  have e_313_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row313 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_313_0
  simp only [← c20103, ← c20104, ← c20105] at e_313_0
  have hr := e_313_0
  linear_combination hr

theorem publicBatchWrapper86_f5904 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 313 7) = a (.wire 21 35) * a (.virt 4035) := by
  have c20106 := (publicBatchWrapper86_copies628 a h).2.2.2.2.2.2.2.2.2.2.1
  have c20107 := (publicBatchWrapper86_copies628 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c20108 := (publicBatchWrapper86_copies628 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_313_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row313 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_313_1
  simp only [← c20106, ← c20107, ← c20108] at e_313_1
  have hr := e_313_1
  linear_combination hr

theorem publicBatchWrapper86_f5905 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 313 11) = a (.wire 21 35) * a (.virt 4036) := by
  have c20109 := (publicBatchWrapper86_copies628 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20110 := (publicBatchWrapper86_copies628 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20111 := (publicBatchWrapper86_copies628 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_313_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row313 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_313_2
  simp only [← c20109, ← c20110, ← c20111] at e_313_2
  have hr := e_313_2
  linear_combination hr

theorem publicBatchWrapper86_f5906 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 313 15) = a (.wire 21 35) * a (.virt 4037) := by
  have c20112 := (publicBatchWrapper86_copies628 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20113 := (publicBatchWrapper86_copies628 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20114 := (publicBatchWrapper86_copies628 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_313_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row313 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_313_3
  simp only [← c20112, ← c20113, ← c20114] at e_313_3
  have hr := e_313_3
  linear_combination hr

theorem publicBatchWrapper86_f5907 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 313 19) = a (.wire 21 35) * a (.virt 4038) := by
  have c20115 := (publicBatchWrapper86_copies628 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20116 := (publicBatchWrapper86_copies628 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20117 := (publicBatchWrapper86_copies628 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_313_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row313 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_313_4
  simp only [← c20115, ← c20116, ← c20117] at e_313_4
  have hr := e_313_4
  linear_combination hr

theorem publicBatchWrapper86_f5908 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 313 23) = a (.wire 21 35) * a (.virt 4039) := by
  have c20118 := (publicBatchWrapper86_copies628 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20119 := (publicBatchWrapper86_copies628 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20120 := (publicBatchWrapper86_copies628 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_313_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row313 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_313_5
  simp only [← c20118, ← c20119, ← c20120] at e_313_5
  have hr := e_313_5
  linear_combination hr

theorem publicBatchWrapper86_f5909 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 313 27) = a (.wire 21 35) * a (.virt 4040) := by
  have c20121 := (publicBatchWrapper86_copies628 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20122 := (publicBatchWrapper86_copies628 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20123 := (publicBatchWrapper86_copies628 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_313_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row313 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_313_6
  simp only [← c20121, ← c20122, ← c20123] at e_313_6
  have hr := e_313_6
  linear_combination hr

theorem publicBatchWrapper86_f5910 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 313 31) = a (.wire 21 35) * a (.virt 4041) := by
  have c20124 := (publicBatchWrapper86_copies628 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20125 := (publicBatchWrapper86_copies628 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20126 := (publicBatchWrapper86_copies628 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_313_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row313 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_313_7
  simp only [← c20124, ← c20125, ← c20126] at e_313_7
  have hr := e_313_7
  linear_combination hr

theorem publicBatchWrapper86_f5911 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 313 35) = a (.wire 21 35) * a (.virt 4042) := by
  have c20127 := (publicBatchWrapper86_copies628 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c20128 := (publicBatchWrapper86_copies629 a h).1
  have c20129 := (publicBatchWrapper86_copies629 a h).2.1
  have e_313_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row313 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_313_8
  simp only [← c20127, ← c20128, ← c20129] at e_313_8
  have hr := e_313_8
  linear_combination hr

theorem publicBatchWrapper86_f5912 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 313 39) = a (.wire 21 35) * a (.virt 4043) := by
  have c20130 := (publicBatchWrapper86_copies629 a h).2.2.1
  have c20131 := (publicBatchWrapper86_copies629 a h).2.2.2.1
  have c20132 := (publicBatchWrapper86_copies629 a h).2.2.2.2.1
  have e_313_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row313 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_313_9
  simp only [← c20130, ← c20131, ← c20132] at e_313_9
  have hr := e_313_9
  linear_combination hr

theorem publicBatchWrapper86_f5913 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 313 43) = a (.wire 21 35) * a (.virt 4044) := by
  have c20133 := (publicBatchWrapper86_copies629 a h).2.2.2.2.2.1
  have c20134 := (publicBatchWrapper86_copies629 a h).2.2.2.2.2.2.1
  have c20135 := (publicBatchWrapper86_copies629 a h).2.2.2.2.2.2.2.1
  have e_313_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row313 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_313_10
  simp only [← c20133, ← c20134, ← c20135] at e_313_10
  have hr := e_313_10
  linear_combination hr

theorem publicBatchWrapper86_f5914 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 313 47) = a (.wire 21 35) * a (.virt 4045) := by
  have c20136 := (publicBatchWrapper86_copies629 a h).2.2.2.2.2.2.2.2.1
  have c20137 := (publicBatchWrapper86_copies629 a h).2.2.2.2.2.2.2.2.2.1
  have c20138 := (publicBatchWrapper86_copies629 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_313_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row313 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_313_11
  simp only [← c20136, ← c20137, ← c20138] at e_313_11
  have hr := e_313_11
  linear_combination hr

theorem publicBatchWrapper86_f5915 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 313 51) = a (.wire 21 35) * a (.virt 4046) := by
  have c20139 := (publicBatchWrapper86_copies629 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c20140 := (publicBatchWrapper86_copies629 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20141 := (publicBatchWrapper86_copies629 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_313_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row313 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_313_12
  simp only [← c20139, ← c20140, ← c20141] at e_313_12
  have hr := e_313_12
  linear_combination hr

theorem publicBatchWrapper86_f5916 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 313 55) = a (.wire 21 35) * a (.virt 4047) := by
  have c20142 := (publicBatchWrapper86_copies629 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20143 := (publicBatchWrapper86_copies629 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20144 := (publicBatchWrapper86_copies629 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_313_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row313 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_313_13
  simp only [← c20142, ← c20143, ← c20144] at e_313_13
  have hr := e_313_13
  linear_combination hr

theorem publicBatchWrapper86_f5917 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 313 59) = a (.wire 21 35) * a (.virt 4048) := by
  have c20145 := (publicBatchWrapper86_copies629 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20146 := (publicBatchWrapper86_copies629 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20147 := (publicBatchWrapper86_copies629 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_313_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row313 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_313_14
  simp only [← c20145, ← c20146, ← c20147] at e_313_14
  have hr := e_313_14
  linear_combination hr

theorem publicBatchWrapper86_f5918 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 313 63) = a (.wire 21 35) * a (.virt 4049) := by
  have c20148 := (publicBatchWrapper86_copies629 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20149 := (publicBatchWrapper86_copies629 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20150 := (publicBatchWrapper86_copies629 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_313_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row313 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_313_15
  simp only [← c20148, ← c20149, ← c20150] at e_313_15
  have hr := e_313_15
  linear_combination hr

theorem publicBatchWrapper86_f5919 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 313 67) = a (.wire 21 35) * a (.virt 4050) := by
  have c20151 := (publicBatchWrapper86_copies629 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20152 := (publicBatchWrapper86_copies629 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20153 := (publicBatchWrapper86_copies629 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_313_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row313 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_313_16
  simp only [← c20151, ← c20152, ← c20153] at e_313_16
  have hr := e_313_16
  linear_combination hr

theorem publicBatchWrapper86_f5920 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 313 71) = a (.wire 21 35) * a (.virt 4051) := by
  have c20154 := (publicBatchWrapper86_copies629 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20155 := (publicBatchWrapper86_copies629 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20156 := (publicBatchWrapper86_copies629 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_313_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row313 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_313_17
  simp only [← c20154, ← c20155, ← c20156] at e_313_17
  have hr := e_313_17
  linear_combination hr

theorem publicBatchWrapper86_f5921 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 313 75) = a (.wire 21 35) * a (.virt 4052) := by
  have c20157 := (publicBatchWrapper86_copies629 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20158 := (publicBatchWrapper86_copies629 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20159 := (publicBatchWrapper86_copies629 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_313_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row313 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_313_18
  simp only [← c20157, ← c20158, ← c20159] at e_313_18
  have hr := e_313_18
  linear_combination hr

theorem publicBatchWrapper86_f5922 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 313 79) = a (.wire 21 35) * a (.virt 4053) := by
  have c20160 := (publicBatchWrapper86_copies630 a h).1
  have c20161 := (publicBatchWrapper86_copies630 a h).2.1
  have c20162 := (publicBatchWrapper86_copies630 a h).2.2.1
  have e_313_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row313 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_313_19
  simp only [← c20160, ← c20161, ← c20162] at e_313_19
  have hr := e_313_19
  linear_combination hr

theorem publicBatchWrapper86_f5923 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 314 3) = a (.wire 21 35) * a (.virt 4054) := by
  have c20163 := (publicBatchWrapper86_copies630 a h).2.2.2.1
  have c20164 := (publicBatchWrapper86_copies630 a h).2.2.2.2.1
  have c20165 := (publicBatchWrapper86_copies630 a h).2.2.2.2.2.1
  have e_314_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row314 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_314_0
  simp only [← c20163, ← c20164, ← c20165] at e_314_0
  have hr := e_314_0
  linear_combination hr

theorem publicBatchWrapper86_f5924 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 314 7) = a (.wire 21 35) * a (.virt 4055) := by
  have c20166 := (publicBatchWrapper86_copies630 a h).2.2.2.2.2.2.1
  have c20167 := (publicBatchWrapper86_copies630 a h).2.2.2.2.2.2.2.1
  have c20168 := (publicBatchWrapper86_copies630 a h).2.2.2.2.2.2.2.2.1
  have e_314_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row314 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_314_1
  simp only [← c20166, ← c20167, ← c20168] at e_314_1
  have hr := e_314_1
  linear_combination hr

theorem publicBatchWrapper86_f5925 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 314 11) = a (.wire 21 35) * a (.virt 4056) := by
  have c20169 := (publicBatchWrapper86_copies630 a h).2.2.2.2.2.2.2.2.2.1
  have c20170 := (publicBatchWrapper86_copies630 a h).2.2.2.2.2.2.2.2.2.2.1
  have c20171 := (publicBatchWrapper86_copies630 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_314_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row314 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_314_2
  simp only [← c20169, ← c20170, ← c20171] at e_314_2
  have hr := e_314_2
  linear_combination hr

theorem publicBatchWrapper86_f5926 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 314 15) = a (.wire 21 35) * a (.virt 4057) := by
  have c20172 := (publicBatchWrapper86_copies630 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20173 := (publicBatchWrapper86_copies630 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20174 := (publicBatchWrapper86_copies630 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_314_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row314 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_314_3
  simp only [← c20172, ← c20173, ← c20174] at e_314_3
  have hr := e_314_3
  linear_combination hr

theorem publicBatchWrapper86_f5927 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 314 19) = a (.wire 21 35) * a (.virt 4058) := by
  have c20175 := (publicBatchWrapper86_copies630 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20176 := (publicBatchWrapper86_copies630 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20177 := (publicBatchWrapper86_copies630 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_314_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row314 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_314_4
  simp only [← c20175, ← c20176, ← c20177] at e_314_4
  have hr := e_314_4
  linear_combination hr

theorem publicBatchWrapper86_f5928 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 314 23) = a (.wire 21 35) * a (.virt 4059) := by
  have c20178 := (publicBatchWrapper86_copies630 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20179 := (publicBatchWrapper86_copies630 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20180 := (publicBatchWrapper86_copies630 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_314_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row314 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_314_5
  simp only [← c20178, ← c20179, ← c20180] at e_314_5
  have hr := e_314_5
  linear_combination hr

theorem publicBatchWrapper86_f5929 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 314 27) = a (.wire 21 35) * a (.virt 4060) := by
  have c20181 := (publicBatchWrapper86_copies630 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20182 := (publicBatchWrapper86_copies630 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20183 := (publicBatchWrapper86_copies630 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_314_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row314 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_314_6
  simp only [← c20181, ← c20182, ← c20183] at e_314_6
  have hr := e_314_6
  linear_combination hr

theorem publicBatchWrapper86_f5930 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 314 31) = a (.wire 21 35) * a (.virt 4061) := by
  have c20184 := (publicBatchWrapper86_copies630 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20185 := (publicBatchWrapper86_copies630 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20186 := (publicBatchWrapper86_copies630 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_314_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row314 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_314_7
  simp only [← c20184, ← c20185, ← c20186] at e_314_7
  have hr := e_314_7
  linear_combination hr

theorem publicBatchWrapper86_f5931 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 314 35) = a (.wire 21 35) * a (.virt 4062) := by
  have c20187 := (publicBatchWrapper86_copies630 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20188 := (publicBatchWrapper86_copies630 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20189 := (publicBatchWrapper86_copies630 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_314_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row314 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_314_8
  simp only [← c20187, ← c20188, ← c20189] at e_314_8
  have hr := e_314_8
  linear_combination hr

theorem publicBatchWrapper86_f5932 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 314 39) = a (.wire 21 35) * a (.virt 4063) := by
  have c20190 := (publicBatchWrapper86_copies630 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20191 := (publicBatchWrapper86_copies630 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c20192 := (publicBatchWrapper86_copies631 a h).1
  have e_314_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row314 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_314_9
  simp only [← c20190, ← c20191, ← c20192] at e_314_9
  have hr := e_314_9
  linear_combination hr

theorem publicBatchWrapper86_f5933 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 314 43) = a (.wire 21 35) * a (.virt 4064) := by
  have c20193 := (publicBatchWrapper86_copies631 a h).2.1
  have c20194 := (publicBatchWrapper86_copies631 a h).2.2.1
  have c20195 := (publicBatchWrapper86_copies631 a h).2.2.2.1
  have e_314_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row314 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_314_10
  simp only [← c20193, ← c20194, ← c20195] at e_314_10
  have hr := e_314_10
  linear_combination hr

theorem publicBatchWrapper86_f5934 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 314 47) = a (.wire 21 35) * a (.virt 4065) := by
  have c20196 := (publicBatchWrapper86_copies631 a h).2.2.2.2.1
  have c20197 := (publicBatchWrapper86_copies631 a h).2.2.2.2.2.1
  have c20198 := (publicBatchWrapper86_copies631 a h).2.2.2.2.2.2.1
  have e_314_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row314 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_314_11
  simp only [← c20196, ← c20197, ← c20198] at e_314_11
  have hr := e_314_11
  linear_combination hr

theorem publicBatchWrapper86_f5935 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 314 51) = a (.wire 21 35) * a (.virt 4066) := by
  have c20199 := (publicBatchWrapper86_copies631 a h).2.2.2.2.2.2.2.1
  have c20200 := (publicBatchWrapper86_copies631 a h).2.2.2.2.2.2.2.2.1
  have c20201 := (publicBatchWrapper86_copies631 a h).2.2.2.2.2.2.2.2.2.1
  have e_314_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row314 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_314_12
  simp only [← c20199, ← c20200, ← c20201] at e_314_12
  have hr := e_314_12
  linear_combination hr

theorem publicBatchWrapper86_f5936 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 314 55) = a (.wire 21 35) * a (.virt 4067) := by
  have c20202 := (publicBatchWrapper86_copies631 a h).2.2.2.2.2.2.2.2.2.2.1
  have c20203 := (publicBatchWrapper86_copies631 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c20204 := (publicBatchWrapper86_copies631 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_314_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row314 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_314_13
  simp only [← c20202, ← c20203, ← c20204] at e_314_13
  have hr := e_314_13
  linear_combination hr

theorem publicBatchWrapper86_f5937 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 314 59) = a (.wire 21 35) * a (.virt 4068) := by
  have c20205 := (publicBatchWrapper86_copies631 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20206 := (publicBatchWrapper86_copies631 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20207 := (publicBatchWrapper86_copies631 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_314_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row314 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_314_14
  simp only [← c20205, ← c20206, ← c20207] at e_314_14
  have hr := e_314_14
  linear_combination hr

theorem publicBatchWrapper86_f5938 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 314 63) = a (.wire 21 35) * a (.virt 4069) := by
  have c20208 := (publicBatchWrapper86_copies631 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20209 := (publicBatchWrapper86_copies631 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20210 := (publicBatchWrapper86_copies631 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_314_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row314 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_314_15
  simp only [← c20208, ← c20209, ← c20210] at e_314_15
  have hr := e_314_15
  linear_combination hr

theorem publicBatchWrapper86_f5939 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 314 67) = a (.wire 21 35) * a (.virt 4070) := by
  have c20211 := (publicBatchWrapper86_copies631 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20212 := (publicBatchWrapper86_copies631 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20213 := (publicBatchWrapper86_copies631 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_314_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row314 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_314_16
  simp only [← c20211, ← c20212, ← c20213] at e_314_16
  have hr := e_314_16
  linear_combination hr

theorem publicBatchWrapper86_f5940 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 314 71) = a (.wire 21 35) * a (.virt 4071) := by
  have c20214 := (publicBatchWrapper86_copies631 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20215 := (publicBatchWrapper86_copies631 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20216 := (publicBatchWrapper86_copies631 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_314_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row314 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_314_17
  simp only [← c20214, ← c20215, ← c20216] at e_314_17
  have hr := e_314_17
  linear_combination hr

theorem publicBatchWrapper86_f5941 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 314 75) = a (.wire 21 35) * a (.virt 4072) := by
  have c20217 := (publicBatchWrapper86_copies631 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20218 := (publicBatchWrapper86_copies631 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20219 := (publicBatchWrapper86_copies631 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_314_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row314 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_314_18
  simp only [← c20217, ← c20218, ← c20219] at e_314_18
  have hr := e_314_18
  linear_combination hr

theorem publicBatchWrapper86_f5942 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 314 79) = a (.wire 21 35) * a (.virt 4073) := by
  have c20220 := (publicBatchWrapper86_copies631 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20221 := (publicBatchWrapper86_copies631 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20222 := (publicBatchWrapper86_copies631 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_314_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row314 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_314_19
  simp only [← c20220, ← c20221, ← c20222] at e_314_19
  have hr := e_314_19
  linear_combination hr

theorem publicBatchWrapper86_f5943 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 315 3) = a (.wire 21 35) * a (.virt 4074) := by
  have c20223 := (publicBatchWrapper86_copies631 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c20224 := (publicBatchWrapper86_copies632 a h).1
  have c20225 := (publicBatchWrapper86_copies632 a h).2.1
  have e_315_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row315 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_315_0
  simp only [← c20223, ← c20224, ← c20225] at e_315_0
  have hr := e_315_0
  linear_combination hr

theorem publicBatchWrapper86_f5944 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 315 7) = a (.wire 21 35) * a (.virt 4075) := by
  have c20226 := (publicBatchWrapper86_copies632 a h).2.2.1
  have c20227 := (publicBatchWrapper86_copies632 a h).2.2.2.1
  have c20228 := (publicBatchWrapper86_copies632 a h).2.2.2.2.1
  have e_315_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row315 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_315_1
  simp only [← c20226, ← c20227, ← c20228] at e_315_1
  have hr := e_315_1
  linear_combination hr

theorem publicBatchWrapper86_f5945 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 315 11) = a (.wire 21 35) * a (.virt 4076) := by
  have c20229 := (publicBatchWrapper86_copies632 a h).2.2.2.2.2.1
  have c20230 := (publicBatchWrapper86_copies632 a h).2.2.2.2.2.2.1
  have c20231 := (publicBatchWrapper86_copies632 a h).2.2.2.2.2.2.2.1
  have e_315_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row315 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_315_2
  simp only [← c20229, ← c20230, ← c20231] at e_315_2
  have hr := e_315_2
  linear_combination hr

theorem publicBatchWrapper86_f5946 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 315 15) = a (.wire 21 35) * a (.virt 4077) := by
  have c20232 := (publicBatchWrapper86_copies632 a h).2.2.2.2.2.2.2.2.1
  have c20233 := (publicBatchWrapper86_copies632 a h).2.2.2.2.2.2.2.2.2.1
  have c20234 := (publicBatchWrapper86_copies632 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_315_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row315 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_315_3
  simp only [← c20232, ← c20233, ← c20234] at e_315_3
  have hr := e_315_3
  linear_combination hr

theorem publicBatchWrapper86_f5947 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 315 19) = a (.wire 21 35) * a (.virt 4078) := by
  have c20235 := (publicBatchWrapper86_copies632 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c20236 := (publicBatchWrapper86_copies632 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20237 := (publicBatchWrapper86_copies632 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_315_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row315 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_315_4
  simp only [← c20235, ← c20236, ← c20237] at e_315_4
  have hr := e_315_4
  linear_combination hr

theorem publicBatchWrapper86_f5948 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 315 23) = a (.wire 21 35) * a (.virt 4079) := by
  have c20238 := (publicBatchWrapper86_copies632 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20239 := (publicBatchWrapper86_copies632 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20240 := (publicBatchWrapper86_copies632 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_315_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row315 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_315_5
  simp only [← c20238, ← c20239, ← c20240] at e_315_5
  have hr := e_315_5
  linear_combination hr

theorem publicBatchWrapper86_f5949 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 315 27) = a (.wire 21 35) * a (.virt 4080) := by
  have c20241 := (publicBatchWrapper86_copies632 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20242 := (publicBatchWrapper86_copies632 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20243 := (publicBatchWrapper86_copies632 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_315_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row315 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_315_6
  simp only [← c20241, ← c20242, ← c20243] at e_315_6
  have hr := e_315_6
  linear_combination hr

theorem publicBatchWrapper86_f5950 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 315 31) = a (.wire 21 35) * a (.virt 4081) := by
  have c20244 := (publicBatchWrapper86_copies632 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20245 := (publicBatchWrapper86_copies632 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20246 := (publicBatchWrapper86_copies632 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_315_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row315 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_315_7
  simp only [← c20244, ← c20245, ← c20246] at e_315_7
  have hr := e_315_7
  linear_combination hr

theorem publicBatchWrapper86_f5951 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 315 35) = a (.wire 21 35) * a (.virt 4082) := by
  have c20247 := (publicBatchWrapper86_copies632 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20248 := (publicBatchWrapper86_copies632 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20249 := (publicBatchWrapper86_copies632 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_315_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row315 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_315_8
  simp only [← c20247, ← c20248, ← c20249] at e_315_8
  have hr := e_315_8
  linear_combination hr

theorem publicBatchWrapper86_f5952 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 315 39) = a (.wire 21 35) * a (.virt 4083) := by
  have c20250 := (publicBatchWrapper86_copies632 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20251 := (publicBatchWrapper86_copies632 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20252 := (publicBatchWrapper86_copies632 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_315_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row315 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_315_9
  simp only [← c20250, ← c20251, ← c20252] at e_315_9
  have hr := e_315_9
  linear_combination hr

theorem publicBatchWrapper86_f5953 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 315 43) = a (.wire 21 35) * a (.virt 4084) := by
  have c20253 := (publicBatchWrapper86_copies632 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20254 := (publicBatchWrapper86_copies632 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20255 := (publicBatchWrapper86_copies632 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_315_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row315 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_315_10
  simp only [← c20253, ← c20254, ← c20255] at e_315_10
  have hr := e_315_10
  linear_combination hr

theorem publicBatchWrapper86_f5954 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 315 47) = a (.wire 21 35) * a (.virt 4085) := by
  have c20256 := (publicBatchWrapper86_copies633 a h).1
  have c20257 := (publicBatchWrapper86_copies633 a h).2.1
  have c20258 := (publicBatchWrapper86_copies633 a h).2.2.1
  have e_315_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row315 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_315_11
  simp only [← c20256, ← c20257, ← c20258] at e_315_11
  have hr := e_315_11
  linear_combination hr

theorem publicBatchWrapper86_f5955 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 315 51) = a (.wire 21 35) * a (.virt 4086) := by
  have c20259 := (publicBatchWrapper86_copies633 a h).2.2.2.1
  have c20260 := (publicBatchWrapper86_copies633 a h).2.2.2.2.1
  have c20261 := (publicBatchWrapper86_copies633 a h).2.2.2.2.2.1
  have e_315_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row315 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_315_12
  simp only [← c20259, ← c20260, ← c20261] at e_315_12
  have hr := e_315_12
  linear_combination hr

theorem publicBatchWrapper86_f5956 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 315 55) = a (.wire 21 35) * a (.virt 4087) := by
  have c20262 := (publicBatchWrapper86_copies633 a h).2.2.2.2.2.2.1
  have c20263 := (publicBatchWrapper86_copies633 a h).2.2.2.2.2.2.2.1
  have c20264 := (publicBatchWrapper86_copies633 a h).2.2.2.2.2.2.2.2.1
  have e_315_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row315 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_315_13
  simp only [← c20262, ← c20263, ← c20264] at e_315_13
  have hr := e_315_13
  linear_combination hr

theorem publicBatchWrapper86_f5957 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 315 59) = a (.wire 21 35) * a (.virt 4088) := by
  have c20265 := (publicBatchWrapper86_copies633 a h).2.2.2.2.2.2.2.2.2.1
  have c20266 := (publicBatchWrapper86_copies633 a h).2.2.2.2.2.2.2.2.2.2.1
  have c20267 := (publicBatchWrapper86_copies633 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_315_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row315 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_315_14
  simp only [← c20265, ← c20266, ← c20267] at e_315_14
  have hr := e_315_14
  linear_combination hr

theorem publicBatchWrapper86_f5958 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 315 63) = a (.wire 21 35) * a (.virt 4089) := by
  have c20268 := (publicBatchWrapper86_copies633 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20269 := (publicBatchWrapper86_copies633 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20270 := (publicBatchWrapper86_copies633 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_315_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row315 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_315_15
  simp only [← c20268, ← c20269, ← c20270] at e_315_15
  have hr := e_315_15
  linear_combination hr

theorem publicBatchWrapper86_f5959 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 315 67) = a (.wire 21 35) * a (.virt 4090) := by
  have c20271 := (publicBatchWrapper86_copies633 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20272 := (publicBatchWrapper86_copies633 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20273 := (publicBatchWrapper86_copies633 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_315_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row315 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_315_16
  simp only [← c20271, ← c20272, ← c20273] at e_315_16
  have hr := e_315_16
  linear_combination hr

theorem publicBatchWrapper86_f5960 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 315 71) = a (.wire 21 35) * a (.virt 4091) := by
  have c20274 := (publicBatchWrapper86_copies633 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20275 := (publicBatchWrapper86_copies633 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20276 := (publicBatchWrapper86_copies633 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_315_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row315 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_315_17
  simp only [← c20274, ← c20275, ← c20276] at e_315_17
  have hr := e_315_17
  linear_combination hr

theorem publicBatchWrapper86_f5961 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 315 75) = a (.wire 21 35) * a (.virt 4092) := by
  have c20277 := (publicBatchWrapper86_copies633 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20278 := (publicBatchWrapper86_copies633 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20279 := (publicBatchWrapper86_copies633 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_315_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row315 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_315_18
  simp only [← c20277, ← c20278, ← c20279] at e_315_18
  have hr := e_315_18
  linear_combination hr

theorem publicBatchWrapper86_f5962 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 315 79) = a (.wire 21 35) * a (.virt 4093) := by
  have c20280 := (publicBatchWrapper86_copies633 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20281 := (publicBatchWrapper86_copies633 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20282 := (publicBatchWrapper86_copies633 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_315_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row315 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_315_19
  simp only [← c20280, ← c20281, ← c20282] at e_315_19
  have hr := e_315_19
  linear_combination hr

theorem publicBatchWrapper86_f5963 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 316 3) = a (.wire 21 35) * a (.virt 4094) := by
  have c20283 := (publicBatchWrapper86_copies633 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20284 := (publicBatchWrapper86_copies633 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20285 := (publicBatchWrapper86_copies633 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_316_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row316 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_316_0
  simp only [← c20283, ← c20284, ← c20285] at e_316_0
  have hr := e_316_0
  linear_combination hr

theorem publicBatchWrapper86_f5964 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 316 7) = a (.wire 21 35) * a (.virt 4095) := by
  have c20286 := (publicBatchWrapper86_copies633 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20287 := (publicBatchWrapper86_copies633 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c20288 := (publicBatchWrapper86_copies634 a h).1
  have e_316_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row316 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_316_1
  simp only [← c20286, ← c20287, ← c20288] at e_316_1
  have hr := e_316_1
  linear_combination hr

theorem publicBatchWrapper86_f5965 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 316 11) = a (.wire 21 35) * a (.virt 4096) := by
  have c20289 := (publicBatchWrapper86_copies634 a h).2.1
  have c20290 := (publicBatchWrapper86_copies634 a h).2.2.1
  have c20291 := (publicBatchWrapper86_copies634 a h).2.2.2.1
  have e_316_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row316 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_316_2
  simp only [← c20289, ← c20290, ← c20291] at e_316_2
  have hr := e_316_2
  linear_combination hr

theorem publicBatchWrapper86_f5966 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 316 15) = a (.wire 21 35) * a (.virt 4097) := by
  have c20292 := (publicBatchWrapper86_copies634 a h).2.2.2.2.1
  have c20293 := (publicBatchWrapper86_copies634 a h).2.2.2.2.2.1
  have c20294 := (publicBatchWrapper86_copies634 a h).2.2.2.2.2.2.1
  have e_316_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row316 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_316_3
  simp only [← c20292, ← c20293, ← c20294] at e_316_3
  have hr := e_316_3
  linear_combination hr

theorem publicBatchWrapper86_f5967 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 316 19) = a (.wire 21 35) * a (.virt 4098) := by
  have c20295 := (publicBatchWrapper86_copies634 a h).2.2.2.2.2.2.2.1
  have c20296 := (publicBatchWrapper86_copies634 a h).2.2.2.2.2.2.2.2.1
  have c20297 := (publicBatchWrapper86_copies634 a h).2.2.2.2.2.2.2.2.2.1
  have e_316_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row316 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_316_4
  simp only [← c20295, ← c20296, ← c20297] at e_316_4
  have hr := e_316_4
  linear_combination hr

theorem publicBatchWrapper86_f5968 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 316 23) = a (.wire 21 35) * a (.virt 4099) := by
  have c20298 := (publicBatchWrapper86_copies634 a h).2.2.2.2.2.2.2.2.2.2.1
  have c20299 := (publicBatchWrapper86_copies634 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c20300 := (publicBatchWrapper86_copies634 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_316_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row316 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_316_5
  simp only [← c20298, ← c20299, ← c20300] at e_316_5
  have hr := e_316_5
  linear_combination hr

theorem publicBatchWrapper86_f5969 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 316 27) = a (.wire 21 35) * a (.virt 4100) := by
  have c20301 := (publicBatchWrapper86_copies634 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20302 := (publicBatchWrapper86_copies634 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20303 := (publicBatchWrapper86_copies634 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_316_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row316 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_316_6
  simp only [← c20301, ← c20302, ← c20303] at e_316_6
  have hr := e_316_6
  linear_combination hr

theorem publicBatchWrapper86_f5970 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 316 31) = a (.wire 21 35) * a (.virt 4101) := by
  have c20304 := (publicBatchWrapper86_copies634 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20305 := (publicBatchWrapper86_copies634 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20306 := (publicBatchWrapper86_copies634 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_316_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row316 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_316_7
  simp only [← c20304, ← c20305, ← c20306] at e_316_7
  have hr := e_316_7
  linear_combination hr

theorem publicBatchWrapper86_f5971 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 316 35) = a (.wire 21 35) * a (.virt 4102) := by
  have c20307 := (publicBatchWrapper86_copies634 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20308 := (publicBatchWrapper86_copies634 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20309 := (publicBatchWrapper86_copies634 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_316_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row316 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_316_8
  simp only [← c20307, ← c20308, ← c20309] at e_316_8
  have hr := e_316_8
  linear_combination hr

theorem publicBatchWrapper86_f5972 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 316 39) = a (.wire 21 35) * a (.virt 4103) := by
  have c20310 := (publicBatchWrapper86_copies634 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20311 := (publicBatchWrapper86_copies634 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20312 := (publicBatchWrapper86_copies634 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_316_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row316 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_316_9
  simp only [← c20310, ← c20311, ← c20312] at e_316_9
  have hr := e_316_9
  linear_combination hr

theorem publicBatchWrapper86_f5973 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 316 43) = a (.wire 21 35) * a (.virt 4104) := by
  have c20313 := (publicBatchWrapper86_copies634 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20314 := (publicBatchWrapper86_copies634 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20315 := (publicBatchWrapper86_copies634 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_316_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row316 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_316_10
  simp only [← c20313, ← c20314, ← c20315] at e_316_10
  have hr := e_316_10
  linear_combination hr

theorem publicBatchWrapper86_f5974 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 316 47) = a (.wire 21 35) * a (.virt 4105) := by
  have c20316 := (publicBatchWrapper86_copies634 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20317 := (publicBatchWrapper86_copies634 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20318 := (publicBatchWrapper86_copies634 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_316_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row316 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_316_11
  simp only [← c20316, ← c20317, ← c20318] at e_316_11
  have hr := e_316_11
  linear_combination hr

theorem publicBatchWrapper86_f5975 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 316 51) = a (.wire 21 35) * a (.virt 4106) := by
  have c20319 := (publicBatchWrapper86_copies634 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c20320 := (publicBatchWrapper86_copies635 a h).1
  have c20321 := (publicBatchWrapper86_copies635 a h).2.1
  have e_316_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row316 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_316_12
  simp only [← c20319, ← c20320, ← c20321] at e_316_12
  have hr := e_316_12
  linear_combination hr

theorem publicBatchWrapper86_f5976 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 316 55) = a (.wire 21 35) * a (.virt 4107) := by
  have c20322 := (publicBatchWrapper86_copies635 a h).2.2.1
  have c20323 := (publicBatchWrapper86_copies635 a h).2.2.2.1
  have c20324 := (publicBatchWrapper86_copies635 a h).2.2.2.2.1
  have e_316_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row316 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_316_13
  simp only [← c20322, ← c20323, ← c20324] at e_316_13
  have hr := e_316_13
  linear_combination hr

theorem publicBatchWrapper86_f5977 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 316 59) = a (.wire 21 35) * a (.virt 4108) := by
  have c20325 := (publicBatchWrapper86_copies635 a h).2.2.2.2.2.1
  have c20326 := (publicBatchWrapper86_copies635 a h).2.2.2.2.2.2.1
  have c20327 := (publicBatchWrapper86_copies635 a h).2.2.2.2.2.2.2.1
  have e_316_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row316 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_316_14
  simp only [← c20325, ← c20326, ← c20327] at e_316_14
  have hr := e_316_14
  linear_combination hr

theorem publicBatchWrapper86_f5978 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 316 63) = a (.wire 21 35) * a (.virt 4109) := by
  have c20328 := (publicBatchWrapper86_copies635 a h).2.2.2.2.2.2.2.2.1
  have c20329 := (publicBatchWrapper86_copies635 a h).2.2.2.2.2.2.2.2.2.1
  have c20330 := (publicBatchWrapper86_copies635 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_316_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row316 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_316_15
  simp only [← c20328, ← c20329, ← c20330] at e_316_15
  have hr := e_316_15
  linear_combination hr

theorem publicBatchWrapper86_f5979 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 316 67) = a (.wire 21 35) * a (.virt 4110) := by
  have c20331 := (publicBatchWrapper86_copies635 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c20332 := (publicBatchWrapper86_copies635 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20333 := (publicBatchWrapper86_copies635 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_316_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row316 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_316_16
  simp only [← c20331, ← c20332, ← c20333] at e_316_16
  have hr := e_316_16
  linear_combination hr

theorem publicBatchWrapper86_f5980 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 316 71) = a (.wire 21 35) * a (.virt 4111) := by
  have c20334 := (publicBatchWrapper86_copies635 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20335 := (publicBatchWrapper86_copies635 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20336 := (publicBatchWrapper86_copies635 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_316_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row316 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_316_17
  simp only [← c20334, ← c20335, ← c20336] at e_316_17
  have hr := e_316_17
  linear_combination hr

theorem publicBatchWrapper86_f5981 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 316 75) = a (.wire 21 35) * a (.virt 4112) := by
  have c20337 := (publicBatchWrapper86_copies635 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20338 := (publicBatchWrapper86_copies635 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20339 := (publicBatchWrapper86_copies635 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_316_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row316 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_316_18
  simp only [← c20337, ← c20338, ← c20339] at e_316_18
  have hr := e_316_18
  linear_combination hr

theorem publicBatchWrapper86_f5982 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 316 79) = a (.wire 21 35) * a (.virt 4113) := by
  have c20340 := (publicBatchWrapper86_copies635 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20341 := (publicBatchWrapper86_copies635 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20342 := (publicBatchWrapper86_copies635 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_316_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row316 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_316_19
  simp only [← c20340, ← c20341, ← c20342] at e_316_19
  have hr := e_316_19
  linear_combination hr

theorem publicBatchWrapper86_f5983 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 317 3) = a (.wire 21 35) * a (.virt 4114) := by
  have c20343 := (publicBatchWrapper86_copies635 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20344 := (publicBatchWrapper86_copies635 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20345 := (publicBatchWrapper86_copies635 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_317_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row317 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_317_0
  simp only [← c20343, ← c20344, ← c20345] at e_317_0
  have hr := e_317_0
  linear_combination hr

theorem publicBatchWrapper86_f5984 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 317 7) = a (.wire 21 35) * a (.virt 4115) := by
  have c20346 := (publicBatchWrapper86_copies635 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20347 := (publicBatchWrapper86_copies635 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20348 := (publicBatchWrapper86_copies635 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_317_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row317 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_317_1
  simp only [← c20346, ← c20347, ← c20348] at e_317_1
  have hr := e_317_1
  linear_combination hr

theorem publicBatchWrapper86_f5985 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 317 11) = a (.wire 21 35) * a (.virt 4116) := by
  have c20349 := (publicBatchWrapper86_copies635 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20350 := (publicBatchWrapper86_copies635 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20351 := (publicBatchWrapper86_copies635 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_317_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row317 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_317_2
  simp only [← c20349, ← c20350, ← c20351] at e_317_2
  have hr := e_317_2
  linear_combination hr

theorem publicBatchWrapper86_f5986 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 317 15) = a (.wire 21 35) * a (.virt 4117) := by
  have c20352 := (publicBatchWrapper86_copies636 a h).1
  have c20353 := (publicBatchWrapper86_copies636 a h).2.1
  have c20354 := (publicBatchWrapper86_copies636 a h).2.2.1
  have e_317_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row317 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_317_3
  simp only [← c20352, ← c20353, ← c20354] at e_317_3
  have hr := e_317_3
  linear_combination hr

theorem publicBatchWrapper86_f5987 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 317 19) = a (.wire 21 35) * a (.virt 4118) := by
  have c20355 := (publicBatchWrapper86_copies636 a h).2.2.2.1
  have c20356 := (publicBatchWrapper86_copies636 a h).2.2.2.2.1
  have c20357 := (publicBatchWrapper86_copies636 a h).2.2.2.2.2.1
  have e_317_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row317 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_317_4
  simp only [← c20355, ← c20356, ← c20357] at e_317_4
  have hr := e_317_4
  linear_combination hr

theorem publicBatchWrapper86_f5988 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 317 23) = a (.wire 21 35) * a (.virt 4119) := by
  have c20358 := (publicBatchWrapper86_copies636 a h).2.2.2.2.2.2.1
  have c20359 := (publicBatchWrapper86_copies636 a h).2.2.2.2.2.2.2.1
  have c20360 := (publicBatchWrapper86_copies636 a h).2.2.2.2.2.2.2.2.1
  have e_317_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row317 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_317_5
  simp only [← c20358, ← c20359, ← c20360] at e_317_5
  have hr := e_317_5
  linear_combination hr

theorem publicBatchWrapper86_f5989 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 317 27) = a (.wire 21 35) * a (.virt 4120) := by
  have c20361 := (publicBatchWrapper86_copies636 a h).2.2.2.2.2.2.2.2.2.1
  have c20362 := (publicBatchWrapper86_copies636 a h).2.2.2.2.2.2.2.2.2.2.1
  have c20363 := (publicBatchWrapper86_copies636 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_317_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row317 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_317_6
  simp only [← c20361, ← c20362, ← c20363] at e_317_6
  have hr := e_317_6
  linear_combination hr

theorem publicBatchWrapper86_f5990 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 317 31) = a (.wire 21 35) * a (.virt 4121) := by
  have c20364 := (publicBatchWrapper86_copies636 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20365 := (publicBatchWrapper86_copies636 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20366 := (publicBatchWrapper86_copies636 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_317_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row317 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_317_7
  simp only [← c20364, ← c20365, ← c20366] at e_317_7
  have hr := e_317_7
  linear_combination hr

theorem publicBatchWrapper86_f5991 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 317 35) = a (.wire 21 35) * a (.virt 4122) := by
  have c20367 := (publicBatchWrapper86_copies636 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20368 := (publicBatchWrapper86_copies636 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20369 := (publicBatchWrapper86_copies636 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_317_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row317 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_317_8
  simp only [← c20367, ← c20368, ← c20369] at e_317_8
  have hr := e_317_8
  linear_combination hr

theorem publicBatchWrapper86_f5992 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 317 39) = a (.wire 21 35) * a (.virt 4123) := by
  have c20370 := (publicBatchWrapper86_copies636 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20371 := (publicBatchWrapper86_copies636 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20372 := (publicBatchWrapper86_copies636 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_317_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row317 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_317_9
  simp only [← c20370, ← c20371, ← c20372] at e_317_9
  have hr := e_317_9
  linear_combination hr

theorem publicBatchWrapper86_f5993 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 317 43) = a (.wire 21 35) * a (.virt 4124) := by
  have c20373 := (publicBatchWrapper86_copies636 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20374 := (publicBatchWrapper86_copies636 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20375 := (publicBatchWrapper86_copies636 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_317_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row317 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_317_10
  simp only [← c20373, ← c20374, ← c20375] at e_317_10
  have hr := e_317_10
  linear_combination hr

theorem publicBatchWrapper86_f5994 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 317 47) = a (.wire 21 35) * a (.virt 4125) := by
  have c20376 := (publicBatchWrapper86_copies636 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20377 := (publicBatchWrapper86_copies636 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20378 := (publicBatchWrapper86_copies636 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_317_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row317 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_317_11
  simp only [← c20376, ← c20377, ← c20378] at e_317_11
  have hr := e_317_11
  linear_combination hr

theorem publicBatchWrapper86_f5995 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 317 51) = a (.wire 21 35) * a (.virt 4126) := by
  have c20379 := (publicBatchWrapper86_copies636 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20380 := (publicBatchWrapper86_copies636 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20381 := (publicBatchWrapper86_copies636 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_317_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row317 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_317_12
  simp only [← c20379, ← c20380, ← c20381] at e_317_12
  have hr := e_317_12
  linear_combination hr

theorem publicBatchWrapper86_f5996 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 317 55) = a (.wire 21 35) * a (.virt 4127) := by
  have c20382 := (publicBatchWrapper86_copies636 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20383 := (publicBatchWrapper86_copies636 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c20384 := (publicBatchWrapper86_copies637 a h).1
  have e_317_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row317 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_317_13
  simp only [← c20382, ← c20383, ← c20384] at e_317_13
  have hr := e_317_13
  linear_combination hr

theorem publicBatchWrapper86_f5997 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 317 59) = a (.wire 21 35) * a (.virt 4128) := by
  have c20385 := (publicBatchWrapper86_copies637 a h).2.1
  have c20386 := (publicBatchWrapper86_copies637 a h).2.2.1
  have c20387 := (publicBatchWrapper86_copies637 a h).2.2.2.1
  have e_317_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row317 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_317_14
  simp only [← c20385, ← c20386, ← c20387] at e_317_14
  have hr := e_317_14
  linear_combination hr

theorem publicBatchWrapper86_f5998 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 317 63) = a (.wire 21 35) * a (.virt 4129) := by
  have c20388 := (publicBatchWrapper86_copies637 a h).2.2.2.2.1
  have c20389 := (publicBatchWrapper86_copies637 a h).2.2.2.2.2.1
  have c20390 := (publicBatchWrapper86_copies637 a h).2.2.2.2.2.2.1
  have e_317_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row317 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_317_15
  simp only [← c20388, ← c20389, ← c20390] at e_317_15
  have hr := e_317_15
  linear_combination hr

theorem publicBatchWrapper86_f5999 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 317 67) = a (.wire 21 35) * a (.virt 4130) := by
  have c20391 := (publicBatchWrapper86_copies637 a h).2.2.2.2.2.2.2.1
  have c20392 := (publicBatchWrapper86_copies637 a h).2.2.2.2.2.2.2.2.1
  have c20393 := (publicBatchWrapper86_copies637 a h).2.2.2.2.2.2.2.2.2.1
  have e_317_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row317 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_317_16
  simp only [← c20391, ← c20392, ← c20393] at e_317_16
  have hr := e_317_16
  linear_combination hr

theorem publicBatchWrapper86_f6000 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 317 71) = a (.wire 21 35) * a (.virt 4131) := by
  have c20394 := (publicBatchWrapper86_copies637 a h).2.2.2.2.2.2.2.2.2.2.1
  have c20395 := (publicBatchWrapper86_copies637 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c20396 := (publicBatchWrapper86_copies637 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_317_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row317 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_317_17
  simp only [← c20394, ← c20395, ← c20396] at e_317_17
  have hr := e_317_17
  linear_combination hr

theorem publicBatchWrapper86_f6001 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 317 75) = a (.wire 21 35) * a (.virt 4132) := by
  have c20397 := (publicBatchWrapper86_copies637 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20398 := (publicBatchWrapper86_copies637 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20399 := (publicBatchWrapper86_copies637 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_317_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row317 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_317_18
  simp only [← c20397, ← c20398, ← c20399] at e_317_18
  have hr := e_317_18
  linear_combination hr

theorem publicBatchWrapper86_f6002 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 317 79) = a (.wire 21 35) * a (.virt 4133) := by
  have c20400 := (publicBatchWrapper86_copies637 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20401 := (publicBatchWrapper86_copies637 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20402 := (publicBatchWrapper86_copies637 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_317_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row317 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_317_19
  simp only [← c20400, ← c20401, ← c20402] at e_317_19
  have hr := e_317_19
  linear_combination hr

theorem publicBatchWrapper86_f6003 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 318 3) = a (.wire 21 35) * a (.virt 4134) := by
  have c20403 := (publicBatchWrapper86_copies637 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20404 := (publicBatchWrapper86_copies637 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20405 := (publicBatchWrapper86_copies637 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_318_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row318 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_318_0
  simp only [← c20403, ← c20404, ← c20405] at e_318_0
  have hr := e_318_0
  linear_combination hr

theorem publicBatchWrapper86_f6004 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 318 7) = a (.wire 21 35) * a (.virt 4135) := by
  have c20406 := (publicBatchWrapper86_copies637 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20407 := (publicBatchWrapper86_copies637 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20408 := (publicBatchWrapper86_copies637 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_318_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row318 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_318_1
  simp only [← c20406, ← c20407, ← c20408] at e_318_1
  have hr := e_318_1
  linear_combination hr

theorem publicBatchWrapper86_f6005 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 318 11) = a (.wire 21 35) * a (.virt 4136) := by
  have c20409 := (publicBatchWrapper86_copies637 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20410 := (publicBatchWrapper86_copies637 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20411 := (publicBatchWrapper86_copies637 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_318_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row318 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_318_2
  simp only [← c20409, ← c20410, ← c20411] at e_318_2
  have hr := e_318_2
  linear_combination hr

theorem publicBatchWrapper86_f6006 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 318 15) = a (.wire 21 35) * a (.virt 4137) := by
  have c20412 := (publicBatchWrapper86_copies637 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20413 := (publicBatchWrapper86_copies637 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20414 := (publicBatchWrapper86_copies637 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_318_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row318 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_318_3
  simp only [← c20412, ← c20413, ← c20414] at e_318_3
  have hr := e_318_3
  linear_combination hr

theorem publicBatchWrapper86_f6007 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 318 19) = a (.wire 21 35) * a (.virt 4138) := by
  have c20415 := (publicBatchWrapper86_copies637 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c20416 := (publicBatchWrapper86_copies638 a h).1
  have c20417 := (publicBatchWrapper86_copies638 a h).2.1
  have e_318_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row318 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_318_4
  simp only [← c20415, ← c20416, ← c20417] at e_318_4
  have hr := e_318_4
  linear_combination hr

theorem publicBatchWrapper86_f6008 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 318 23) = a (.wire 21 35) * a (.virt 4139) := by
  have c20418 := (publicBatchWrapper86_copies638 a h).2.2.1
  have c20419 := (publicBatchWrapper86_copies638 a h).2.2.2.1
  have c20420 := (publicBatchWrapper86_copies638 a h).2.2.2.2.1
  have e_318_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row318 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_318_5
  simp only [← c20418, ← c20419, ← c20420] at e_318_5
  have hr := e_318_5
  linear_combination hr

theorem publicBatchWrapper86_f6009 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 318 27) = a (.wire 21 35) * a (.virt 4140) := by
  have c20421 := (publicBatchWrapper86_copies638 a h).2.2.2.2.2.1
  have c20422 := (publicBatchWrapper86_copies638 a h).2.2.2.2.2.2.1
  have c20423 := (publicBatchWrapper86_copies638 a h).2.2.2.2.2.2.2.1
  have e_318_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row318 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_318_6
  simp only [← c20421, ← c20422, ← c20423] at e_318_6
  have hr := e_318_6
  linear_combination hr

theorem publicBatchWrapper86_f6010 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 318 31) = a (.wire 21 35) * a (.virt 4141) := by
  have c20424 := (publicBatchWrapper86_copies638 a h).2.2.2.2.2.2.2.2.1
  have c20425 := (publicBatchWrapper86_copies638 a h).2.2.2.2.2.2.2.2.2.1
  have c20426 := (publicBatchWrapper86_copies638 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_318_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row318 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_318_7
  simp only [← c20424, ← c20425, ← c20426] at e_318_7
  have hr := e_318_7
  linear_combination hr

theorem publicBatchWrapper86_f6011 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 318 35) = a (.wire 21 35) * a (.virt 4142) := by
  have c20427 := (publicBatchWrapper86_copies638 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c20428 := (publicBatchWrapper86_copies638 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20429 := (publicBatchWrapper86_copies638 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_318_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row318 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_318_8
  simp only [← c20427, ← c20428, ← c20429] at e_318_8
  have hr := e_318_8
  linear_combination hr

theorem publicBatchWrapper86_f6012 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 318 39) = a (.wire 21 35) * a (.virt 4143) := by
  have c20430 := (publicBatchWrapper86_copies638 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20431 := (publicBatchWrapper86_copies638 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20432 := (publicBatchWrapper86_copies638 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_318_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row318 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_318_9
  simp only [← c20430, ← c20431, ← c20432] at e_318_9
  have hr := e_318_9
  linear_combination hr

theorem publicBatchWrapper86_f6013 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 318 43) = a (.wire 21 35) * a (.virt 4144) := by
  have c20433 := (publicBatchWrapper86_copies638 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20434 := (publicBatchWrapper86_copies638 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20435 := (publicBatchWrapper86_copies638 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_318_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row318 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_318_10
  simp only [← c20433, ← c20434, ← c20435] at e_318_10
  have hr := e_318_10
  linear_combination hr

theorem publicBatchWrapper86_f6014 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 318 47) = a (.wire 21 35) * a (.virt 4145) := by
  have c20436 := (publicBatchWrapper86_copies638 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20437 := (publicBatchWrapper86_copies638 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20438 := (publicBatchWrapper86_copies638 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_318_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row318 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_318_11
  simp only [← c20436, ← c20437, ← c20438] at e_318_11
  have hr := e_318_11
  linear_combination hr

theorem publicBatchWrapper86_f6015 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 318 51) = a (.wire 21 35) * a (.virt 4146) := by
  have c20439 := (publicBatchWrapper86_copies638 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20440 := (publicBatchWrapper86_copies638 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20441 := (publicBatchWrapper86_copies638 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_318_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row318 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_318_12
  simp only [← c20439, ← c20440, ← c20441] at e_318_12
  have hr := e_318_12
  linear_combination hr

theorem publicBatchWrapper86_f6016 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 318 55) = a (.wire 21 35) * a (.virt 4147) := by
  have c20442 := (publicBatchWrapper86_copies638 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20443 := (publicBatchWrapper86_copies638 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20444 := (publicBatchWrapper86_copies638 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_318_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row318 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_318_13
  simp only [← c20442, ← c20443, ← c20444] at e_318_13
  have hr := e_318_13
  linear_combination hr

theorem publicBatchWrapper86_f6017 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 318 59) = a (.wire 21 35) * a (.virt 4148) := by
  have c20445 := (publicBatchWrapper86_copies638 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20446 := (publicBatchWrapper86_copies638 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20447 := (publicBatchWrapper86_copies638 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_318_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row318 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_318_14
  simp only [← c20445, ← c20446, ← c20447] at e_318_14
  have hr := e_318_14
  linear_combination hr

theorem publicBatchWrapper86_f6018 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 318 63) = a (.wire 21 35) * a (.virt 4149) := by
  have c20448 := (publicBatchWrapper86_copies639 a h).1
  have c20449 := (publicBatchWrapper86_copies639 a h).2.1
  have c20450 := (publicBatchWrapper86_copies639 a h).2.2.1
  have e_318_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row318 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_318_15
  simp only [← c20448, ← c20449, ← c20450] at e_318_15
  have hr := e_318_15
  linear_combination hr

theorem publicBatchWrapper86_f6019 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 318 67) = a (.wire 21 35) * a (.virt 4150) := by
  have c20451 := (publicBatchWrapper86_copies639 a h).2.2.2.1
  have c20452 := (publicBatchWrapper86_copies639 a h).2.2.2.2.1
  have c20453 := (publicBatchWrapper86_copies639 a h).2.2.2.2.2.1
  have e_318_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row318 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_318_16
  simp only [← c20451, ← c20452, ← c20453] at e_318_16
  have hr := e_318_16
  linear_combination hr

theorem publicBatchWrapper86_f6020 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 318 71) = a (.wire 21 35) * a (.virt 4151) := by
  have c20454 := (publicBatchWrapper86_copies639 a h).2.2.2.2.2.2.1
  have c20455 := (publicBatchWrapper86_copies639 a h).2.2.2.2.2.2.2.1
  have c20456 := (publicBatchWrapper86_copies639 a h).2.2.2.2.2.2.2.2.1
  have e_318_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row318 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_318_17
  simp only [← c20454, ← c20455, ← c20456] at e_318_17
  have hr := e_318_17
  linear_combination hr

theorem publicBatchWrapper86_f6021 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 318 75) = a (.wire 21 35) * a (.virt 4152) := by
  have c20457 := (publicBatchWrapper86_copies639 a h).2.2.2.2.2.2.2.2.2.1
  have c20458 := (publicBatchWrapper86_copies639 a h).2.2.2.2.2.2.2.2.2.2.1
  have c20459 := (publicBatchWrapper86_copies639 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_318_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row318 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_318_18
  simp only [← c20457, ← c20458, ← c20459] at e_318_18
  have hr := e_318_18
  linear_combination hr

theorem publicBatchWrapper86_f6022 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 318 79) = a (.wire 21 35) * a (.virt 4153) := by
  have c20460 := (publicBatchWrapper86_copies639 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20461 := (publicBatchWrapper86_copies639 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20462 := (publicBatchWrapper86_copies639 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_318_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row318 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_318_19
  simp only [← c20460, ← c20461, ← c20462] at e_318_19
  have hr := e_318_19
  linear_combination hr

theorem publicBatchWrapper86_f6023 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 319 3) = a (.wire 21 35) * a (.virt 4154) := by
  have c20463 := (publicBatchWrapper86_copies639 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20464 := (publicBatchWrapper86_copies639 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20465 := (publicBatchWrapper86_copies639 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_319_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row319 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_319_0
  simp only [← c20463, ← c20464, ← c20465] at e_319_0
  have hr := e_319_0
  linear_combination hr

theorem publicBatchWrapper86_f6024 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 319 7) = a (.wire 21 35) * a (.virt 4155) := by
  have c20466 := (publicBatchWrapper86_copies639 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20467 := (publicBatchWrapper86_copies639 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20468 := (publicBatchWrapper86_copies639 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_319_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row319 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_319_1
  simp only [← c20466, ← c20467, ← c20468] at e_319_1
  have hr := e_319_1
  linear_combination hr

theorem publicBatchWrapper86_f6025 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 319 11) = a (.wire 21 35) * a (.virt 4156) := by
  have c20469 := (publicBatchWrapper86_copies639 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20470 := (publicBatchWrapper86_copies639 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20471 := (publicBatchWrapper86_copies639 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_319_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row319 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_319_2
  simp only [← c20469, ← c20470, ← c20471] at e_319_2
  have hr := e_319_2
  linear_combination hr

theorem publicBatchWrapper86_f6026 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 319 15) = a (.wire 21 35) * a (.virt 4157) := by
  have c20472 := (publicBatchWrapper86_copies639 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20473 := (publicBatchWrapper86_copies639 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20474 := (publicBatchWrapper86_copies639 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_319_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row319 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_319_3
  simp only [← c20472, ← c20473, ← c20474] at e_319_3
  have hr := e_319_3
  linear_combination hr

theorem publicBatchWrapper86_f6027 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 319 19) = a (.wire 21 35) * a (.virt 4158) := by
  have c20475 := (publicBatchWrapper86_copies639 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20476 := (publicBatchWrapper86_copies639 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20477 := (publicBatchWrapper86_copies639 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_319_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row319 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_319_4
  simp only [← c20475, ← c20476, ← c20477] at e_319_4
  have hr := e_319_4
  linear_combination hr

theorem publicBatchWrapper86_f6028 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 319 23) = a (.wire 21 35) * a (.virt 4159) := by
  have c20478 := (publicBatchWrapper86_copies639 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20479 := (publicBatchWrapper86_copies639 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c20480 := (publicBatchWrapper86_copies640 a h).1
  have e_319_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row319 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_319_5
  simp only [← c20478, ← c20479, ← c20480] at e_319_5
  have hr := e_319_5
  linear_combination hr

theorem publicBatchWrapper86_f6029 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 319 27) = a (.wire 21 35) * a (.virt 4160) := by
  have c20481 := (publicBatchWrapper86_copies640 a h).2.1
  have c20482 := (publicBatchWrapper86_copies640 a h).2.2.1
  have c20483 := (publicBatchWrapper86_copies640 a h).2.2.2.1
  have e_319_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row319 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_319_6
  simp only [← c20481, ← c20482, ← c20483] at e_319_6
  have hr := e_319_6
  linear_combination hr

theorem publicBatchWrapper86_f6030 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 319 31) = a (.wire 21 35) * a (.virt 4161) := by
  have c20484 := (publicBatchWrapper86_copies640 a h).2.2.2.2.1
  have c20485 := (publicBatchWrapper86_copies640 a h).2.2.2.2.2.1
  have c20486 := (publicBatchWrapper86_copies640 a h).2.2.2.2.2.2.1
  have e_319_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row319 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_319_7
  simp only [← c20484, ← c20485, ← c20486] at e_319_7
  have hr := e_319_7
  linear_combination hr

theorem publicBatchWrapper86_f6031 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 319 35) = a (.wire 21 35) * a (.virt 4162) := by
  have c20487 := (publicBatchWrapper86_copies640 a h).2.2.2.2.2.2.2.1
  have c20488 := (publicBatchWrapper86_copies640 a h).2.2.2.2.2.2.2.2.1
  have c20489 := (publicBatchWrapper86_copies640 a h).2.2.2.2.2.2.2.2.2.1
  have e_319_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row319 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_319_8
  simp only [← c20487, ← c20488, ← c20489] at e_319_8
  have hr := e_319_8
  linear_combination hr

theorem publicBatchWrapper86_f6032 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 319 39) = a (.wire 21 35) * a (.virt 4163) := by
  have c20490 := (publicBatchWrapper86_copies640 a h).2.2.2.2.2.2.2.2.2.2.1
  have c20491 := (publicBatchWrapper86_copies640 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c20492 := (publicBatchWrapper86_copies640 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_319_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row319 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_319_9
  simp only [← c20490, ← c20491, ← c20492] at e_319_9
  have hr := e_319_9
  linear_combination hr

theorem publicBatchWrapper86_f6033 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 319 43) = a (.wire 21 35) * a (.virt 4164) := by
  have c20493 := (publicBatchWrapper86_copies640 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20494 := (publicBatchWrapper86_copies640 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20495 := (publicBatchWrapper86_copies640 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_319_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row319 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_319_10
  simp only [← c20493, ← c20494, ← c20495] at e_319_10
  have hr := e_319_10
  linear_combination hr

theorem publicBatchWrapper86_f6034 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 319 47) = a (.wire 21 35) * a (.virt 4165) := by
  have c20496 := (publicBatchWrapper86_copies640 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20497 := (publicBatchWrapper86_copies640 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20498 := (publicBatchWrapper86_copies640 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_319_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row319 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_319_11
  simp only [← c20496, ← c20497, ← c20498] at e_319_11
  have hr := e_319_11
  linear_combination hr

theorem publicBatchWrapper86_f6035 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 319 51) = a (.wire 21 35) * a (.virt 4166) := by
  have c20499 := (publicBatchWrapper86_copies640 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20500 := (publicBatchWrapper86_copies640 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20501 := (publicBatchWrapper86_copies640 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_319_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row319 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_319_12
  simp only [← c20499, ← c20500, ← c20501] at e_319_12
  have hr := e_319_12
  linear_combination hr

theorem publicBatchWrapper86_f6036 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 319 55) = a (.wire 21 35) * a (.virt 4167) := by
  have c20502 := (publicBatchWrapper86_copies640 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20503 := (publicBatchWrapper86_copies640 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20504 := (publicBatchWrapper86_copies640 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_319_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row319 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_319_13
  simp only [← c20502, ← c20503, ← c20504] at e_319_13
  have hr := e_319_13
  linear_combination hr

theorem publicBatchWrapper86_f6037 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 319 59) = a (.wire 21 35) * a (.virt 4168) := by
  have c20505 := (publicBatchWrapper86_copies640 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20506 := (publicBatchWrapper86_copies640 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20507 := (publicBatchWrapper86_copies640 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_319_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row319 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_319_14
  simp only [← c20505, ← c20506, ← c20507] at e_319_14
  have hr := e_319_14
  linear_combination hr

theorem publicBatchWrapper86_f6038 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 319 63) = a (.wire 21 35) * a (.virt 4169) := by
  have c20508 := (publicBatchWrapper86_copies640 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20509 := (publicBatchWrapper86_copies640 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20510 := (publicBatchWrapper86_copies640 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_319_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row319 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_319_15
  simp only [← c20508, ← c20509, ← c20510] at e_319_15
  have hr := e_319_15
  linear_combination hr

theorem publicBatchWrapper86_f6039 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 319 67) = a (.wire 21 71) * a (.virt 4210) := by
  have c20511 := (publicBatchWrapper86_copies640 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c20512 := (publicBatchWrapper86_copies641 a h).1
  have c20513 := (publicBatchWrapper86_copies641 a h).2.1
  have e_319_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row319 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_319_16
  simp only [← c20511, ← c20512, ← c20513] at e_319_16
  have hr := e_319_16
  linear_combination hr

theorem publicBatchWrapper86_f6040 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 319 71) = a (.wire 21 71) * a (.virt 4211) := by
  have c20514 := (publicBatchWrapper86_copies641 a h).2.2.1
  have c20515 := (publicBatchWrapper86_copies641 a h).2.2.2.1
  have c20516 := (publicBatchWrapper86_copies641 a h).2.2.2.2.1
  have e_319_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row319 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_319_17
  simp only [← c20514, ← c20515, ← c20516] at e_319_17
  have hr := e_319_17
  linear_combination hr

theorem publicBatchWrapper86_f6041 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 319 75) = a (.wire 21 71) * a (.virt 4212) := by
  have c20517 := (publicBatchWrapper86_copies641 a h).2.2.2.2.2.1
  have c20518 := (publicBatchWrapper86_copies641 a h).2.2.2.2.2.2.1
  have c20519 := (publicBatchWrapper86_copies641 a h).2.2.2.2.2.2.2.1
  have e_319_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row319 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_319_18
  simp only [← c20517, ← c20518, ← c20519] at e_319_18
  have hr := e_319_18
  linear_combination hr

theorem publicBatchWrapper86_f6042 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 319 79) = a (.wire 21 71) * a (.virt 4213) := by
  have c20520 := (publicBatchWrapper86_copies641 a h).2.2.2.2.2.2.2.2.1
  have c20521 := (publicBatchWrapper86_copies641 a h).2.2.2.2.2.2.2.2.2.1
  have c20522 := (publicBatchWrapper86_copies641 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_319_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row319 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_319_19
  simp only [← c20520, ← c20521, ← c20522] at e_319_19
  have hr := e_319_19
  linear_combination hr

theorem publicBatchWrapper86_f6043 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 320 3) = a (.wire 21 71) * a (.virt 4214) := by
  have c20523 := (publicBatchWrapper86_copies641 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c20524 := (publicBatchWrapper86_copies641 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20525 := (publicBatchWrapper86_copies641 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_320_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row320 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_320_0
  simp only [← c20523, ← c20524, ← c20525] at e_320_0
  have hr := e_320_0
  linear_combination hr

theorem publicBatchWrapper86_f6044 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 320 7) = a (.wire 21 71) * a (.virt 4215) := by
  have c20526 := (publicBatchWrapper86_copies641 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20527 := (publicBatchWrapper86_copies641 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20528 := (publicBatchWrapper86_copies641 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_320_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row320 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_320_1
  simp only [← c20526, ← c20527, ← c20528] at e_320_1
  have hr := e_320_1
  linear_combination hr

theorem publicBatchWrapper86_f6045 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 320 11) = a (.wire 21 71) * a (.virt 4216) := by
  have c20529 := (publicBatchWrapper86_copies641 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20530 := (publicBatchWrapper86_copies641 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20531 := (publicBatchWrapper86_copies641 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_320_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row320 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_320_2
  simp only [← c20529, ← c20530, ← c20531] at e_320_2
  have hr := e_320_2
  linear_combination hr

theorem publicBatchWrapper86_f6046 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 320 15) = a (.wire 21 71) * a (.virt 4217) := by
  have c20532 := (publicBatchWrapper86_copies641 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20533 := (publicBatchWrapper86_copies641 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20534 := (publicBatchWrapper86_copies641 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_320_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row320 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_320_3
  simp only [← c20532, ← c20533, ← c20534] at e_320_3
  have hr := e_320_3
  linear_combination hr

theorem publicBatchWrapper86_f6047 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 320 19) = a (.wire 21 71) * a (.virt 4218) := by
  have c20535 := (publicBatchWrapper86_copies641 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20536 := (publicBatchWrapper86_copies641 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20537 := (publicBatchWrapper86_copies641 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_320_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row320 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_320_4
  simp only [← c20535, ← c20536, ← c20537] at e_320_4
  have hr := e_320_4
  linear_combination hr

theorem publicBatchWrapper86_f6048 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 320 23) = a (.wire 21 71) * a (.virt 4219) := by
  have c20538 := (publicBatchWrapper86_copies641 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20539 := (publicBatchWrapper86_copies641 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20540 := (publicBatchWrapper86_copies641 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_320_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row320 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_320_5
  simp only [← c20538, ← c20539, ← c20540] at e_320_5
  have hr := e_320_5
  linear_combination hr

theorem publicBatchWrapper86_f6049 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 320 27) = a (.wire 21 71) * a (.virt 4220) := by
  have c20541 := (publicBatchWrapper86_copies641 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20542 := (publicBatchWrapper86_copies641 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20543 := (publicBatchWrapper86_copies641 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_320_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row320 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_320_6
  simp only [← c20541, ← c20542, ← c20543] at e_320_6
  have hr := e_320_6
  linear_combination hr

theorem publicBatchWrapper86_f6050 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 320 31) = a (.wire 21 71) * a (.virt 4221) := by
  have c20544 := (publicBatchWrapper86_copies642 a h).1
  have c20545 := (publicBatchWrapper86_copies642 a h).2.1
  have c20546 := (publicBatchWrapper86_copies642 a h).2.2.1
  have e_320_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row320 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_320_7
  simp only [← c20544, ← c20545, ← c20546] at e_320_7
  have hr := e_320_7
  linear_combination hr

theorem publicBatchWrapper86_f6051 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 320 35) = a (.wire 21 71) * a (.virt 4222) := by
  have c20547 := (publicBatchWrapper86_copies642 a h).2.2.2.1
  have c20548 := (publicBatchWrapper86_copies642 a h).2.2.2.2.1
  have c20549 := (publicBatchWrapper86_copies642 a h).2.2.2.2.2.1
  have e_320_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row320 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_320_8
  simp only [← c20547, ← c20548, ← c20549] at e_320_8
  have hr := e_320_8
  linear_combination hr

theorem publicBatchWrapper86_f6052 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 320 39) = a (.wire 21 71) * a (.virt 4223) := by
  have c20550 := (publicBatchWrapper86_copies642 a h).2.2.2.2.2.2.1
  have c20551 := (publicBatchWrapper86_copies642 a h).2.2.2.2.2.2.2.1
  have c20552 := (publicBatchWrapper86_copies642 a h).2.2.2.2.2.2.2.2.1
  have e_320_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row320 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_320_9
  simp only [← c20550, ← c20551, ← c20552] at e_320_9
  have hr := e_320_9
  linear_combination hr

theorem publicBatchWrapper86_f6053 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 320 43) = a (.wire 21 71) * a (.virt 4224) := by
  have c20553 := (publicBatchWrapper86_copies642 a h).2.2.2.2.2.2.2.2.2.1
  have c20554 := (publicBatchWrapper86_copies642 a h).2.2.2.2.2.2.2.2.2.2.1
  have c20555 := (publicBatchWrapper86_copies642 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_320_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row320 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_320_10
  simp only [← c20553, ← c20554, ← c20555] at e_320_10
  have hr := e_320_10
  linear_combination hr

theorem publicBatchWrapper86_f6054 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 320 47) = a (.wire 21 71) * a (.virt 4225) := by
  have c20556 := (publicBatchWrapper86_copies642 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20557 := (publicBatchWrapper86_copies642 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20558 := (publicBatchWrapper86_copies642 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_320_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row320 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_320_11
  simp only [← c20556, ← c20557, ← c20558] at e_320_11
  have hr := e_320_11
  linear_combination hr

theorem publicBatchWrapper86_f6055 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 320 51) = a (.wire 21 71) * a (.virt 4226) := by
  have c20559 := (publicBatchWrapper86_copies642 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20560 := (publicBatchWrapper86_copies642 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20561 := (publicBatchWrapper86_copies642 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_320_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row320 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_320_12
  simp only [← c20559, ← c20560, ← c20561] at e_320_12
  have hr := e_320_12
  linear_combination hr

theorem publicBatchWrapper86_f6056 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 320 55) = a (.wire 21 71) * a (.virt 4227) := by
  have c20562 := (publicBatchWrapper86_copies642 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20563 := (publicBatchWrapper86_copies642 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20564 := (publicBatchWrapper86_copies642 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_320_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row320 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_320_13
  simp only [← c20562, ← c20563, ← c20564] at e_320_13
  have hr := e_320_13
  linear_combination hr

theorem publicBatchWrapper86_f6057 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 320 59) = a (.wire 21 71) * a (.virt 4228) := by
  have c20565 := (publicBatchWrapper86_copies642 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20566 := (publicBatchWrapper86_copies642 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20567 := (publicBatchWrapper86_copies642 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_320_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row320 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_320_14
  simp only [← c20565, ← c20566, ← c20567] at e_320_14
  have hr := e_320_14
  linear_combination hr

theorem publicBatchWrapper86_f6058 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 320 63) = a (.wire 21 71) * a (.virt 4229) := by
  have c20568 := (publicBatchWrapper86_copies642 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20569 := (publicBatchWrapper86_copies642 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20570 := (publicBatchWrapper86_copies642 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_320_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row320 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_320_15
  simp only [← c20568, ← c20569, ← c20570] at e_320_15
  have hr := e_320_15
  linear_combination hr

theorem publicBatchWrapper86_f6059 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 320 67) = a (.wire 21 71) * a (.virt 4230) := by
  have c20571 := (publicBatchWrapper86_copies642 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20572 := (publicBatchWrapper86_copies642 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20573 := (publicBatchWrapper86_copies642 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_320_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row320 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_320_16
  simp only [← c20571, ← c20572, ← c20573] at e_320_16
  have hr := e_320_16
  linear_combination hr

theorem publicBatchWrapper86_f6060 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 320 71) = a (.wire 21 71) * a (.virt 4231) := by
  have c20574 := (publicBatchWrapper86_copies642 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20575 := (publicBatchWrapper86_copies642 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c20576 := (publicBatchWrapper86_copies643 a h).1
  have e_320_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row320 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_320_17
  simp only [← c20574, ← c20575, ← c20576] at e_320_17
  have hr := e_320_17
  linear_combination hr

theorem publicBatchWrapper86_f6061 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 320 75) = a (.wire 21 71) * a (.virt 4232) := by
  have c20577 := (publicBatchWrapper86_copies643 a h).2.1
  have c20578 := (publicBatchWrapper86_copies643 a h).2.2.1
  have c20579 := (publicBatchWrapper86_copies643 a h).2.2.2.1
  have e_320_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row320 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_320_18
  simp only [← c20577, ← c20578, ← c20579] at e_320_18
  have hr := e_320_18
  linear_combination hr

theorem publicBatchWrapper86_f6062 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 320 79) = a (.wire 21 71) * a (.virt 4233) := by
  have c20580 := (publicBatchWrapper86_copies643 a h).2.2.2.2.1
  have c20581 := (publicBatchWrapper86_copies643 a h).2.2.2.2.2.1
  have c20582 := (publicBatchWrapper86_copies643 a h).2.2.2.2.2.2.1
  have e_320_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row320 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_320_19
  simp only [← c20580, ← c20581, ← c20582] at e_320_19
  have hr := e_320_19
  linear_combination hr

theorem publicBatchWrapper86_f6063 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 321 3) = a (.wire 21 71) * a (.virt 4234) := by
  have c20583 := (publicBatchWrapper86_copies643 a h).2.2.2.2.2.2.2.1
  have c20584 := (publicBatchWrapper86_copies643 a h).2.2.2.2.2.2.2.2.1
  have c20585 := (publicBatchWrapper86_copies643 a h).2.2.2.2.2.2.2.2.2.1
  have e_321_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row321 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_321_0
  simp only [← c20583, ← c20584, ← c20585] at e_321_0
  have hr := e_321_0
  linear_combination hr

theorem publicBatchWrapper86_f6064 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 321 7) = a (.wire 21 71) * a (.virt 4235) := by
  have c20586 := (publicBatchWrapper86_copies643 a h).2.2.2.2.2.2.2.2.2.2.1
  have c20587 := (publicBatchWrapper86_copies643 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c20588 := (publicBatchWrapper86_copies643 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_321_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row321 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_321_1
  simp only [← c20586, ← c20587, ← c20588] at e_321_1
  have hr := e_321_1
  linear_combination hr

theorem publicBatchWrapper86_f6065 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 321 11) = a (.wire 21 71) * a (.virt 4236) := by
  have c20589 := (publicBatchWrapper86_copies643 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20590 := (publicBatchWrapper86_copies643 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20591 := (publicBatchWrapper86_copies643 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_321_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row321 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_321_2
  simp only [← c20589, ← c20590, ← c20591] at e_321_2
  have hr := e_321_2
  linear_combination hr

theorem publicBatchWrapper86_f6066 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 321 15) = a (.wire 21 71) * a (.virt 4237) := by
  have c20592 := (publicBatchWrapper86_copies643 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20593 := (publicBatchWrapper86_copies643 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20594 := (publicBatchWrapper86_copies643 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_321_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row321 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_321_3
  simp only [← c20592, ← c20593, ← c20594] at e_321_3
  have hr := e_321_3
  linear_combination hr

theorem publicBatchWrapper86_f6067 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 321 19) = a (.wire 21 71) * a (.virt 4238) := by
  have c20595 := (publicBatchWrapper86_copies643 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20596 := (publicBatchWrapper86_copies643 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20597 := (publicBatchWrapper86_copies643 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_321_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row321 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_321_4
  simp only [← c20595, ← c20596, ← c20597] at e_321_4
  have hr := e_321_4
  linear_combination hr

theorem publicBatchWrapper86_f6068 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 321 23) = a (.wire 21 71) * a (.virt 4239) := by
  have c20598 := (publicBatchWrapper86_copies643 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20599 := (publicBatchWrapper86_copies643 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20600 := (publicBatchWrapper86_copies643 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_321_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row321 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_321_5
  simp only [← c20598, ← c20599, ← c20600] at e_321_5
  have hr := e_321_5
  linear_combination hr

theorem publicBatchWrapper86_f6069 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 321 27) = a (.wire 21 71) * a (.virt 4240) := by
  have c20601 := (publicBatchWrapper86_copies643 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20602 := (publicBatchWrapper86_copies643 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20603 := (publicBatchWrapper86_copies643 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_321_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row321 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_321_6
  simp only [← c20601, ← c20602, ← c20603] at e_321_6
  have hr := e_321_6
  linear_combination hr

theorem publicBatchWrapper86_f6070 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 321 31) = a (.wire 21 71) * a (.virt 4241) := by
  have c20604 := (publicBatchWrapper86_copies643 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20605 := (publicBatchWrapper86_copies643 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20606 := (publicBatchWrapper86_copies643 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_321_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row321 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_321_7
  simp only [← c20604, ← c20605, ← c20606] at e_321_7
  have hr := e_321_7
  linear_combination hr

theorem publicBatchWrapper86_f6071 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 321 35) = a (.wire 21 71) * a (.virt 4242) := by
  have c20607 := (publicBatchWrapper86_copies643 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c20608 := (publicBatchWrapper86_copies644 a h).1
  have c20609 := (publicBatchWrapper86_copies644 a h).2.1
  have e_321_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row321 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_321_8
  simp only [← c20607, ← c20608, ← c20609] at e_321_8
  have hr := e_321_8
  linear_combination hr

theorem publicBatchWrapper86_f6072 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 321 39) = a (.wire 21 71) * a (.virt 4243) := by
  have c20610 := (publicBatchWrapper86_copies644 a h).2.2.1
  have c20611 := (publicBatchWrapper86_copies644 a h).2.2.2.1
  have c20612 := (publicBatchWrapper86_copies644 a h).2.2.2.2.1
  have e_321_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row321 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_321_9
  simp only [← c20610, ← c20611, ← c20612] at e_321_9
  have hr := e_321_9
  linear_combination hr

theorem publicBatchWrapper86_f6073 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 321 43) = a (.wire 21 71) * a (.virt 4244) := by
  have c20613 := (publicBatchWrapper86_copies644 a h).2.2.2.2.2.1
  have c20614 := (publicBatchWrapper86_copies644 a h).2.2.2.2.2.2.1
  have c20615 := (publicBatchWrapper86_copies644 a h).2.2.2.2.2.2.2.1
  have e_321_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row321 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_321_10
  simp only [← c20613, ← c20614, ← c20615] at e_321_10
  have hr := e_321_10
  linear_combination hr

theorem publicBatchWrapper86_f6074 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 321 47) = a (.wire 21 71) * a (.virt 4245) := by
  have c20616 := (publicBatchWrapper86_copies644 a h).2.2.2.2.2.2.2.2.1
  have c20617 := (publicBatchWrapper86_copies644 a h).2.2.2.2.2.2.2.2.2.1
  have c20618 := (publicBatchWrapper86_copies644 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_321_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row321 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_321_11
  simp only [← c20616, ← c20617, ← c20618] at e_321_11
  have hr := e_321_11
  linear_combination hr

theorem publicBatchWrapper86_f6075 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 321 51) = a (.wire 21 71) * a (.virt 4246) := by
  have c20619 := (publicBatchWrapper86_copies644 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c20620 := (publicBatchWrapper86_copies644 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20621 := (publicBatchWrapper86_copies644 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_321_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row321 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_321_12
  simp only [← c20619, ← c20620, ← c20621] at e_321_12
  have hr := e_321_12
  linear_combination hr

theorem publicBatchWrapper86_f6076 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 321 55) = a (.wire 21 71) * a (.virt 4247) := by
  have c20622 := (publicBatchWrapper86_copies644 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20623 := (publicBatchWrapper86_copies644 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20624 := (publicBatchWrapper86_copies644 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_321_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row321 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_321_13
  simp only [← c20622, ← c20623, ← c20624] at e_321_13
  have hr := e_321_13
  linear_combination hr

theorem publicBatchWrapper86_f6077 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 321 59) = a (.wire 21 71) * a (.virt 4248) := by
  have c20625 := (publicBatchWrapper86_copies644 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20626 := (publicBatchWrapper86_copies644 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20627 := (publicBatchWrapper86_copies644 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_321_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row321 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_321_14
  simp only [← c20625, ← c20626, ← c20627] at e_321_14
  have hr := e_321_14
  linear_combination hr

theorem publicBatchWrapper86_f6078 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 321 63) = a (.wire 21 71) * a (.virt 4249) := by
  have c20628 := (publicBatchWrapper86_copies644 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20629 := (publicBatchWrapper86_copies644 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20630 := (publicBatchWrapper86_copies644 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_321_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row321 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_321_15
  simp only [← c20628, ← c20629, ← c20630] at e_321_15
  have hr := e_321_15
  linear_combination hr

theorem publicBatchWrapper86_f6079 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 321 67) = a (.wire 21 71) * a (.virt 4250) := by
  have c20631 := (publicBatchWrapper86_copies644 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20632 := (publicBatchWrapper86_copies644 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20633 := (publicBatchWrapper86_copies644 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_321_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row321 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_321_16
  simp only [← c20631, ← c20632, ← c20633] at e_321_16
  have hr := e_321_16
  linear_combination hr

theorem publicBatchWrapper86_f6080 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 321 71) = a (.wire 21 71) * a (.virt 4251) := by
  have c20634 := (publicBatchWrapper86_copies644 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20635 := (publicBatchWrapper86_copies644 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20636 := (publicBatchWrapper86_copies644 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_321_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row321 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_321_17
  simp only [← c20634, ← c20635, ← c20636] at e_321_17
  have hr := e_321_17
  linear_combination hr

theorem publicBatchWrapper86_f6081 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 321 75) = a (.wire 21 71) * a (.virt 4252) := by
  have c20637 := (publicBatchWrapper86_copies644 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20638 := (publicBatchWrapper86_copies644 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20639 := (publicBatchWrapper86_copies644 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_321_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row321 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_321_18
  simp only [← c20637, ← c20638, ← c20639] at e_321_18
  have hr := e_321_18
  linear_combination hr

theorem publicBatchWrapper86_f6082 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 321 79) = a (.wire 21 71) * a (.virt 4253) := by
  have c20640 := (publicBatchWrapper86_copies645 a h).1
  have c20641 := (publicBatchWrapper86_copies645 a h).2.1
  have c20642 := (publicBatchWrapper86_copies645 a h).2.2.1
  have e_321_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row321 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_321_19
  simp only [← c20640, ← c20641, ← c20642] at e_321_19
  have hr := e_321_19
  linear_combination hr

theorem publicBatchWrapper86_f6083 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 322 3) = a (.wire 21 71) * a (.virt 4254) := by
  have c20643 := (publicBatchWrapper86_copies645 a h).2.2.2.1
  have c20644 := (publicBatchWrapper86_copies645 a h).2.2.2.2.1
  have c20645 := (publicBatchWrapper86_copies645 a h).2.2.2.2.2.1
  have e_322_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row322 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_322_0
  simp only [← c20643, ← c20644, ← c20645] at e_322_0
  have hr := e_322_0
  linear_combination hr

theorem publicBatchWrapper86_f6084 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 322 7) = a (.wire 21 71) * a (.virt 4255) := by
  have c20646 := (publicBatchWrapper86_copies645 a h).2.2.2.2.2.2.1
  have c20647 := (publicBatchWrapper86_copies645 a h).2.2.2.2.2.2.2.1
  have c20648 := (publicBatchWrapper86_copies645 a h).2.2.2.2.2.2.2.2.1
  have e_322_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row322 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_322_1
  simp only [← c20646, ← c20647, ← c20648] at e_322_1
  have hr := e_322_1
  linear_combination hr

theorem publicBatchWrapper86_f6085 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 322 11) = a (.wire 21 71) * a (.virt 4256) := by
  have c20649 := (publicBatchWrapper86_copies645 a h).2.2.2.2.2.2.2.2.2.1
  have c20650 := (publicBatchWrapper86_copies645 a h).2.2.2.2.2.2.2.2.2.2.1
  have c20651 := (publicBatchWrapper86_copies645 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_322_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row322 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_322_2
  simp only [← c20649, ← c20650, ← c20651] at e_322_2
  have hr := e_322_2
  linear_combination hr

theorem publicBatchWrapper86_f6086 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 322 15) = a (.wire 21 71) * a (.virt 4257) := by
  have c20652 := (publicBatchWrapper86_copies645 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20653 := (publicBatchWrapper86_copies645 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20654 := (publicBatchWrapper86_copies645 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_322_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row322 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_322_3
  simp only [← c20652, ← c20653, ← c20654] at e_322_3
  have hr := e_322_3
  linear_combination hr

theorem publicBatchWrapper86_f6087 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 322 19) = a (.wire 21 71) * a (.virt 4258) := by
  have c20655 := (publicBatchWrapper86_copies645 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20656 := (publicBatchWrapper86_copies645 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20657 := (publicBatchWrapper86_copies645 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_322_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row322 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_322_4
  simp only [← c20655, ← c20656, ← c20657] at e_322_4
  have hr := e_322_4
  linear_combination hr

theorem publicBatchWrapper86_f6088 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 322 23) = a (.wire 21 71) * a (.virt 4259) := by
  have c20658 := (publicBatchWrapper86_copies645 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20659 := (publicBatchWrapper86_copies645 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20660 := (publicBatchWrapper86_copies645 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_322_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row322 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_322_5
  simp only [← c20658, ← c20659, ← c20660] at e_322_5
  have hr := e_322_5
  linear_combination hr

theorem publicBatchWrapper86_f6089 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 322 27) = a (.wire 21 71) * a (.virt 4260) := by
  have c20661 := (publicBatchWrapper86_copies645 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20662 := (publicBatchWrapper86_copies645 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20663 := (publicBatchWrapper86_copies645 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_322_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row322 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_322_6
  simp only [← c20661, ← c20662, ← c20663] at e_322_6
  have hr := e_322_6
  linear_combination hr

theorem publicBatchWrapper86_f6090 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 322 31) = a (.wire 21 71) * a (.virt 4261) := by
  have c20664 := (publicBatchWrapper86_copies645 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20665 := (publicBatchWrapper86_copies645 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20666 := (publicBatchWrapper86_copies645 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_322_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row322 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_322_7
  simp only [← c20664, ← c20665, ← c20666] at e_322_7
  have hr := e_322_7
  linear_combination hr

theorem publicBatchWrapper86_f6091 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 322 35) = a (.wire 21 71) * a (.virt 4262) := by
  have c20667 := (publicBatchWrapper86_copies645 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20668 := (publicBatchWrapper86_copies645 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20669 := (publicBatchWrapper86_copies645 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_322_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row322 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_322_8
  simp only [← c20667, ← c20668, ← c20669] at e_322_8
  have hr := e_322_8
  linear_combination hr

theorem publicBatchWrapper86_f6092 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 322 39) = a (.wire 21 71) * a (.virt 4263) := by
  have c20670 := (publicBatchWrapper86_copies645 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20671 := (publicBatchWrapper86_copies645 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c20672 := (publicBatchWrapper86_copies646 a h).1
  have e_322_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row322 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_322_9
  simp only [← c20670, ← c20671, ← c20672] at e_322_9
  have hr := e_322_9
  linear_combination hr

theorem publicBatchWrapper86_f6093 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 322 43) = a (.wire 21 71) * a (.virt 4264) := by
  have c20673 := (publicBatchWrapper86_copies646 a h).2.1
  have c20674 := (publicBatchWrapper86_copies646 a h).2.2.1
  have c20675 := (publicBatchWrapper86_copies646 a h).2.2.2.1
  have e_322_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row322 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_322_10
  simp only [← c20673, ← c20674, ← c20675] at e_322_10
  have hr := e_322_10
  linear_combination hr

theorem publicBatchWrapper86_f6094 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 322 47) = a (.wire 21 71) * a (.virt 4265) := by
  have c20676 := (publicBatchWrapper86_copies646 a h).2.2.2.2.1
  have c20677 := (publicBatchWrapper86_copies646 a h).2.2.2.2.2.1
  have c20678 := (publicBatchWrapper86_copies646 a h).2.2.2.2.2.2.1
  have e_322_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row322 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_322_11
  simp only [← c20676, ← c20677, ← c20678] at e_322_11
  have hr := e_322_11
  linear_combination hr

theorem publicBatchWrapper86_f6095 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 322 51) = a (.wire 21 71) * a (.virt 4266) := by
  have c20679 := (publicBatchWrapper86_copies646 a h).2.2.2.2.2.2.2.1
  have c20680 := (publicBatchWrapper86_copies646 a h).2.2.2.2.2.2.2.2.1
  have c20681 := (publicBatchWrapper86_copies646 a h).2.2.2.2.2.2.2.2.2.1
  have e_322_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row322 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_322_12
  simp only [← c20679, ← c20680, ← c20681] at e_322_12
  have hr := e_322_12
  linear_combination hr

theorem publicBatchWrapper86_f6096 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 322 55) = a (.wire 21 71) * a (.virt 4267) := by
  have c20682 := (publicBatchWrapper86_copies646 a h).2.2.2.2.2.2.2.2.2.2.1
  have c20683 := (publicBatchWrapper86_copies646 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c20684 := (publicBatchWrapper86_copies646 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_322_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row322 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_322_13
  simp only [← c20682, ← c20683, ← c20684] at e_322_13
  have hr := e_322_13
  linear_combination hr

theorem publicBatchWrapper86_f6097 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 322 59) = a (.wire 21 71) * a (.virt 4268) := by
  have c20685 := (publicBatchWrapper86_copies646 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20686 := (publicBatchWrapper86_copies646 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20687 := (publicBatchWrapper86_copies646 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_322_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row322 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_322_14
  simp only [← c20685, ← c20686, ← c20687] at e_322_14
  have hr := e_322_14
  linear_combination hr

theorem publicBatchWrapper86_f6098 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 322 63) = a (.wire 21 71) * a (.virt 4269) := by
  have c20688 := (publicBatchWrapper86_copies646 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20689 := (publicBatchWrapper86_copies646 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20690 := (publicBatchWrapper86_copies646 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_322_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row322 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_322_15
  simp only [← c20688, ← c20689, ← c20690] at e_322_15
  have hr := e_322_15
  linear_combination hr

theorem publicBatchWrapper86_f6099 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 322 67) = a (.wire 21 71) * a (.virt 4270) := by
  have c20691 := (publicBatchWrapper86_copies646 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20692 := (publicBatchWrapper86_copies646 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20693 := (publicBatchWrapper86_copies646 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_322_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row322 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_322_16
  simp only [← c20691, ← c20692, ← c20693] at e_322_16
  have hr := e_322_16
  linear_combination hr

theorem publicBatchWrapper86_f6100 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 322 71) = a (.wire 21 71) * a (.virt 4271) := by
  have c20694 := (publicBatchWrapper86_copies646 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20695 := (publicBatchWrapper86_copies646 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20696 := (publicBatchWrapper86_copies646 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_322_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row322 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_322_17
  simp only [← c20694, ← c20695, ← c20696] at e_322_17
  have hr := e_322_17
  linear_combination hr

theorem publicBatchWrapper86_f6101 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 322 75) = a (.wire 21 71) * a (.virt 4272) := by
  have c20697 := (publicBatchWrapper86_copies646 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20698 := (publicBatchWrapper86_copies646 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20699 := (publicBatchWrapper86_copies646 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_322_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row322 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_322_18
  simp only [← c20697, ← c20698, ← c20699] at e_322_18
  have hr := e_322_18
  linear_combination hr

theorem publicBatchWrapper86_f6102 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 322 79) = a (.wire 21 71) * a (.virt 4273) := by
  have c20700 := (publicBatchWrapper86_copies646 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20701 := (publicBatchWrapper86_copies646 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20702 := (publicBatchWrapper86_copies646 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_322_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row322 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_322_19
  simp only [← c20700, ← c20701, ← c20702] at e_322_19
  have hr := e_322_19
  linear_combination hr

theorem publicBatchWrapper86_f6103 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 323 3) = a (.wire 21 71) * a (.virt 4274) := by
  have c20703 := (publicBatchWrapper86_copies646 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c20704 := (publicBatchWrapper86_copies647 a h).1
  have c20705 := (publicBatchWrapper86_copies647 a h).2.1
  have e_323_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row323 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_323_0
  simp only [← c20703, ← c20704, ← c20705] at e_323_0
  have hr := e_323_0
  linear_combination hr

theorem publicBatchWrapper86_f6104 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 323 7) = a (.wire 21 71) * a (.virt 4275) := by
  have c20706 := (publicBatchWrapper86_copies647 a h).2.2.1
  have c20707 := (publicBatchWrapper86_copies647 a h).2.2.2.1
  have c20708 := (publicBatchWrapper86_copies647 a h).2.2.2.2.1
  have e_323_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row323 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_323_1
  simp only [← c20706, ← c20707, ← c20708] at e_323_1
  have hr := e_323_1
  linear_combination hr

theorem publicBatchWrapper86_f6105 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 323 11) = a (.wire 21 71) * a (.virt 4276) := by
  have c20709 := (publicBatchWrapper86_copies647 a h).2.2.2.2.2.1
  have c20710 := (publicBatchWrapper86_copies647 a h).2.2.2.2.2.2.1
  have c20711 := (publicBatchWrapper86_copies647 a h).2.2.2.2.2.2.2.1
  have e_323_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row323 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_323_2
  simp only [← c20709, ← c20710, ← c20711] at e_323_2
  have hr := e_323_2
  linear_combination hr

theorem publicBatchWrapper86_f6106 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 323 15) = a (.wire 21 71) * a (.virt 4277) := by
  have c20712 := (publicBatchWrapper86_copies647 a h).2.2.2.2.2.2.2.2.1
  have c20713 := (publicBatchWrapper86_copies647 a h).2.2.2.2.2.2.2.2.2.1
  have c20714 := (publicBatchWrapper86_copies647 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_323_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row323 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_323_3
  simp only [← c20712, ← c20713, ← c20714] at e_323_3
  have hr := e_323_3
  linear_combination hr

theorem publicBatchWrapper86_f6107 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 323 19) = a (.wire 21 71) * a (.virt 4278) := by
  have c20715 := (publicBatchWrapper86_copies647 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c20716 := (publicBatchWrapper86_copies647 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20717 := (publicBatchWrapper86_copies647 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_323_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row323 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_323_4
  simp only [← c20715, ← c20716, ← c20717] at e_323_4
  have hr := e_323_4
  linear_combination hr

theorem publicBatchWrapper86_f6108 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 323 23) = a (.wire 21 71) * a (.virt 4279) := by
  have c20718 := (publicBatchWrapper86_copies647 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20719 := (publicBatchWrapper86_copies647 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20720 := (publicBatchWrapper86_copies647 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_323_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row323 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_323_5
  simp only [← c20718, ← c20719, ← c20720] at e_323_5
  have hr := e_323_5
  linear_combination hr

theorem publicBatchWrapper86_f6109 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 323 27) = a (.wire 21 71) * a (.virt 4280) := by
  have c20721 := (publicBatchWrapper86_copies647 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20722 := (publicBatchWrapper86_copies647 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20723 := (publicBatchWrapper86_copies647 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_323_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row323 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_323_6
  simp only [← c20721, ← c20722, ← c20723] at e_323_6
  have hr := e_323_6
  linear_combination hr

theorem publicBatchWrapper86_f6110 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 323 31) = a (.wire 21 71) * a (.virt 4281) := by
  have c20724 := (publicBatchWrapper86_copies647 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20725 := (publicBatchWrapper86_copies647 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20726 := (publicBatchWrapper86_copies647 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_323_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row323 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_323_7
  simp only [← c20724, ← c20725, ← c20726] at e_323_7
  have hr := e_323_7
  linear_combination hr

theorem publicBatchWrapper86_f6111 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 323 35) = a (.wire 21 71) * a (.virt 4282) := by
  have c20727 := (publicBatchWrapper86_copies647 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20728 := (publicBatchWrapper86_copies647 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20729 := (publicBatchWrapper86_copies647 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_323_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row323 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_323_8
  simp only [← c20727, ← c20728, ← c20729] at e_323_8
  have hr := e_323_8
  linear_combination hr

theorem publicBatchWrapper86_f6112 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 323 39) = a (.wire 21 71) * a (.virt 4283) := by
  have c20730 := (publicBatchWrapper86_copies647 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20731 := (publicBatchWrapper86_copies647 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20732 := (publicBatchWrapper86_copies647 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_323_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row323 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_323_9
  simp only [← c20730, ← c20731, ← c20732] at e_323_9
  have hr := e_323_9
  linear_combination hr

theorem publicBatchWrapper86_f6113 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 323 43) = a (.wire 21 71) * a (.virt 4284) := by
  have c20733 := (publicBatchWrapper86_copies647 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20734 := (publicBatchWrapper86_copies647 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20735 := (publicBatchWrapper86_copies647 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_323_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row323 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_323_10
  simp only [← c20733, ← c20734, ← c20735] at e_323_10
  have hr := e_323_10
  linear_combination hr

theorem publicBatchWrapper86_f6114 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 323 47) = a (.wire 21 71) * a (.virt 4285) := by
  have c20736 := (publicBatchWrapper86_copies648 a h).1
  have c20737 := (publicBatchWrapper86_copies648 a h).2.1
  have c20738 := (publicBatchWrapper86_copies648 a h).2.2.1
  have e_323_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row323 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_323_11
  simp only [← c20736, ← c20737, ← c20738] at e_323_11
  have hr := e_323_11
  linear_combination hr

theorem publicBatchWrapper86_f6115 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 323 51) = a (.wire 21 71) * a (.virt 4286) := by
  have c20739 := (publicBatchWrapper86_copies648 a h).2.2.2.1
  have c20740 := (publicBatchWrapper86_copies648 a h).2.2.2.2.1
  have c20741 := (publicBatchWrapper86_copies648 a h).2.2.2.2.2.1
  have e_323_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row323 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_323_12
  simp only [← c20739, ← c20740, ← c20741] at e_323_12
  have hr := e_323_12
  linear_combination hr

theorem publicBatchWrapper86_f6116 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 323 55) = a (.wire 21 71) * a (.virt 4287) := by
  have c20742 := (publicBatchWrapper86_copies648 a h).2.2.2.2.2.2.1
  have c20743 := (publicBatchWrapper86_copies648 a h).2.2.2.2.2.2.2.1
  have c20744 := (publicBatchWrapper86_copies648 a h).2.2.2.2.2.2.2.2.1
  have e_323_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row323 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_323_13
  simp only [← c20742, ← c20743, ← c20744] at e_323_13
  have hr := e_323_13
  linear_combination hr

theorem publicBatchWrapper86_f6117 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 323 59) = a (.wire 21 71) * a (.virt 4288) := by
  have c20745 := (publicBatchWrapper86_copies648 a h).2.2.2.2.2.2.2.2.2.1
  have c20746 := (publicBatchWrapper86_copies648 a h).2.2.2.2.2.2.2.2.2.2.1
  have c20747 := (publicBatchWrapper86_copies648 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_323_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row323 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_323_14
  simp only [← c20745, ← c20746, ← c20747] at e_323_14
  have hr := e_323_14
  linear_combination hr

theorem publicBatchWrapper86_f6118 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 323 63) = a (.wire 21 71) * a (.virt 4289) := by
  have c20748 := (publicBatchWrapper86_copies648 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20749 := (publicBatchWrapper86_copies648 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20750 := (publicBatchWrapper86_copies648 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_323_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row323 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_323_15
  simp only [← c20748, ← c20749, ← c20750] at e_323_15
  have hr := e_323_15
  linear_combination hr

theorem publicBatchWrapper86_f6119 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 323 67) = a (.wire 21 71) * a (.virt 4290) := by
  have c20751 := (publicBatchWrapper86_copies648 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20752 := (publicBatchWrapper86_copies648 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20753 := (publicBatchWrapper86_copies648 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_323_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row323 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_323_16
  simp only [← c20751, ← c20752, ← c20753] at e_323_16
  have hr := e_323_16
  linear_combination hr

theorem publicBatchWrapper86_f6120 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 323 71) = a (.wire 21 71) * a (.virt 4291) := by
  have c20754 := (publicBatchWrapper86_copies648 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20755 := (publicBatchWrapper86_copies648 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20756 := (publicBatchWrapper86_copies648 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_323_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row323 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_323_17
  simp only [← c20754, ← c20755, ← c20756] at e_323_17
  have hr := e_323_17
  linear_combination hr

theorem publicBatchWrapper86_f6121 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 323 75) = a (.wire 21 71) * a (.virt 4292) := by
  have c20757 := (publicBatchWrapper86_copies648 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20758 := (publicBatchWrapper86_copies648 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20759 := (publicBatchWrapper86_copies648 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_323_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row323 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_323_18
  simp only [← c20757, ← c20758, ← c20759] at e_323_18
  have hr := e_323_18
  linear_combination hr

theorem publicBatchWrapper86_f6122 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 323 79) = a (.wire 21 71) * a (.virt 4293) := by
  have c20760 := (publicBatchWrapper86_copies648 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20761 := (publicBatchWrapper86_copies648 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20762 := (publicBatchWrapper86_copies648 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_323_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row323 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_323_19
  simp only [← c20760, ← c20761, ← c20762] at e_323_19
  have hr := e_323_19
  linear_combination hr

theorem publicBatchWrapper86_f6123 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 324 3) = a (.wire 21 71) * a (.virt 4294) := by
  have c20763 := (publicBatchWrapper86_copies648 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20764 := (publicBatchWrapper86_copies648 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20765 := (publicBatchWrapper86_copies648 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_324_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row324 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_324_0
  simp only [← c20763, ← c20764, ← c20765] at e_324_0
  have hr := e_324_0
  linear_combination hr

theorem publicBatchWrapper86_f6124 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 324 7) = a (.wire 21 71) * a (.virt 4295) := by
  have c20766 := (publicBatchWrapper86_copies648 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20767 := (publicBatchWrapper86_copies648 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c20768 := (publicBatchWrapper86_copies649 a h).1
  have e_324_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row324 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_324_1
  simp only [← c20766, ← c20767, ← c20768] at e_324_1
  have hr := e_324_1
  linear_combination hr

theorem publicBatchWrapper86_f6125 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 324 11) = a (.wire 21 71) * a (.virt 4296) := by
  have c20769 := (publicBatchWrapper86_copies649 a h).2.1
  have c20770 := (publicBatchWrapper86_copies649 a h).2.2.1
  have c20771 := (publicBatchWrapper86_copies649 a h).2.2.2.1
  have e_324_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row324 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_324_2
  simp only [← c20769, ← c20770, ← c20771] at e_324_2
  have hr := e_324_2
  linear_combination hr

theorem publicBatchWrapper86_f6126 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 324 15) = a (.wire 21 71) * a (.virt 4297) := by
  have c20772 := (publicBatchWrapper86_copies649 a h).2.2.2.2.1
  have c20773 := (publicBatchWrapper86_copies649 a h).2.2.2.2.2.1
  have c20774 := (publicBatchWrapper86_copies649 a h).2.2.2.2.2.2.1
  have e_324_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row324 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_324_3
  simp only [← c20772, ← c20773, ← c20774] at e_324_3
  have hr := e_324_3
  linear_combination hr

theorem publicBatchWrapper86_f6127 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 324 19) = a (.wire 21 71) * a (.virt 4298) := by
  have c20775 := (publicBatchWrapper86_copies649 a h).2.2.2.2.2.2.2.1
  have c20776 := (publicBatchWrapper86_copies649 a h).2.2.2.2.2.2.2.2.1
  have c20777 := (publicBatchWrapper86_copies649 a h).2.2.2.2.2.2.2.2.2.1
  have e_324_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row324 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_324_4
  simp only [← c20775, ← c20776, ← c20777] at e_324_4
  have hr := e_324_4
  linear_combination hr

theorem publicBatchWrapper86_f6128 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 324 23) = a (.wire 21 71) * a (.virt 4299) := by
  have c20778 := (publicBatchWrapper86_copies649 a h).2.2.2.2.2.2.2.2.2.2.1
  have c20779 := (publicBatchWrapper86_copies649 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c20780 := (publicBatchWrapper86_copies649 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_324_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row324 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_324_5
  simp only [← c20778, ← c20779, ← c20780] at e_324_5
  have hr := e_324_5
  linear_combination hr

theorem publicBatchWrapper86_f6129 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 324 27) = a (.wire 21 71) * a (.virt 4300) := by
  have c20781 := (publicBatchWrapper86_copies649 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20782 := (publicBatchWrapper86_copies649 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20783 := (publicBatchWrapper86_copies649 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_324_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row324 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_324_6
  simp only [← c20781, ← c20782, ← c20783] at e_324_6
  have hr := e_324_6
  linear_combination hr

theorem publicBatchWrapper86_f6130 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 324 31) = a (.wire 21 71) * a (.virt 4301) := by
  have c20784 := (publicBatchWrapper86_copies649 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20785 := (publicBatchWrapper86_copies649 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20786 := (publicBatchWrapper86_copies649 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_324_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row324 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_324_7
  simp only [← c20784, ← c20785, ← c20786] at e_324_7
  have hr := e_324_7
  linear_combination hr

theorem publicBatchWrapper86_f6131 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 324 35) = a (.wire 21 71) * a (.virt 4302) := by
  have c20787 := (publicBatchWrapper86_copies649 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20788 := (publicBatchWrapper86_copies649 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20789 := (publicBatchWrapper86_copies649 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_324_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row324 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_324_8
  simp only [← c20787, ← c20788, ← c20789] at e_324_8
  have hr := e_324_8
  linear_combination hr

theorem publicBatchWrapper86_f6132 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 324 39) = a (.wire 21 71) * a (.virt 4303) := by
  have c20790 := (publicBatchWrapper86_copies649 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20791 := (publicBatchWrapper86_copies649 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20792 := (publicBatchWrapper86_copies649 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_324_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row324 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_324_9
  simp only [← c20790, ← c20791, ← c20792] at e_324_9
  have hr := e_324_9
  linear_combination hr

theorem publicBatchWrapper86_f6133 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 324 43) = a (.wire 21 71) * a (.virt 4304) := by
  have c20793 := (publicBatchWrapper86_copies649 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20794 := (publicBatchWrapper86_copies649 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20795 := (publicBatchWrapper86_copies649 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_324_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row324 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_324_10
  simp only [← c20793, ← c20794, ← c20795] at e_324_10
  have hr := e_324_10
  linear_combination hr

theorem publicBatchWrapper86_f6134 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 324 47) = a (.wire 21 71) * a (.virt 4305) := by
  have c20796 := (publicBatchWrapper86_copies649 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20797 := (publicBatchWrapper86_copies649 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20798 := (publicBatchWrapper86_copies649 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_324_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row324 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_324_11
  simp only [← c20796, ← c20797, ← c20798] at e_324_11
  have hr := e_324_11
  linear_combination hr

theorem publicBatchWrapper86_f6135 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 324 51) = a (.wire 21 71) * a (.virt 4306) := by
  have c20799 := (publicBatchWrapper86_copies649 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c20800 := (publicBatchWrapper86_copies650 a h).1
  have c20801 := (publicBatchWrapper86_copies650 a h).2.1
  have e_324_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row324 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_324_12
  simp only [← c20799, ← c20800, ← c20801] at e_324_12
  have hr := e_324_12
  linear_combination hr

theorem publicBatchWrapper86_f6136 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 324 55) = a (.wire 21 71) * a (.virt 4307) := by
  have c20802 := (publicBatchWrapper86_copies650 a h).2.2.1
  have c20803 := (publicBatchWrapper86_copies650 a h).2.2.2.1
  have c20804 := (publicBatchWrapper86_copies650 a h).2.2.2.2.1
  have e_324_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row324 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_324_13
  simp only [← c20802, ← c20803, ← c20804] at e_324_13
  have hr := e_324_13
  linear_combination hr

theorem publicBatchWrapper86_f6137 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 324 59) = a (.wire 21 71) * a (.virt 4308) := by
  have c20805 := (publicBatchWrapper86_copies650 a h).2.2.2.2.2.1
  have c20806 := (publicBatchWrapper86_copies650 a h).2.2.2.2.2.2.1
  have c20807 := (publicBatchWrapper86_copies650 a h).2.2.2.2.2.2.2.1
  have e_324_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row324 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_324_14
  simp only [← c20805, ← c20806, ← c20807] at e_324_14
  have hr := e_324_14
  linear_combination hr

theorem publicBatchWrapper86_f6138 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 324 63) = a (.wire 21 71) * a (.virt 4309) := by
  have c20808 := (publicBatchWrapper86_copies650 a h).2.2.2.2.2.2.2.2.1
  have c20809 := (publicBatchWrapper86_copies650 a h).2.2.2.2.2.2.2.2.2.1
  have c20810 := (publicBatchWrapper86_copies650 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_324_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row324 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_324_15
  simp only [← c20808, ← c20809, ← c20810] at e_324_15
  have hr := e_324_15
  linear_combination hr

theorem publicBatchWrapper86_f6139 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 324 67) = a (.wire 21 71) * a (.virt 4310) := by
  have c20811 := (publicBatchWrapper86_copies650 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c20812 := (publicBatchWrapper86_copies650 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20813 := (publicBatchWrapper86_copies650 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_324_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row324 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_324_16
  simp only [← c20811, ← c20812, ← c20813] at e_324_16
  have hr := e_324_16
  linear_combination hr

theorem publicBatchWrapper86_f6140 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 324 71) = a (.wire 21 71) * a (.virt 4311) := by
  have c20814 := (publicBatchWrapper86_copies650 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20815 := (publicBatchWrapper86_copies650 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20816 := (publicBatchWrapper86_copies650 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_324_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row324 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_324_17
  simp only [← c20814, ← c20815, ← c20816] at e_324_17
  have hr := e_324_17
  linear_combination hr

theorem publicBatchWrapper86_f6141 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 324 75) = a (.wire 21 71) * a (.virt 4312) := by
  have c20817 := (publicBatchWrapper86_copies650 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20818 := (publicBatchWrapper86_copies650 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20819 := (publicBatchWrapper86_copies650 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_324_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row324 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_324_18
  simp only [← c20817, ← c20818, ← c20819] at e_324_18
  have hr := e_324_18
  linear_combination hr

theorem publicBatchWrapper86_f6142 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 324 79) = a (.wire 21 71) * a (.virt 4313) := by
  have c20820 := (publicBatchWrapper86_copies650 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20821 := (publicBatchWrapper86_copies650 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20822 := (publicBatchWrapper86_copies650 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_324_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row324 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_324_19
  simp only [← c20820, ← c20821, ← c20822] at e_324_19
  have hr := e_324_19
  linear_combination hr

theorem publicBatchWrapper86_f6143 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 325 3) = a (.wire 21 71) * a (.virt 4314) := by
  have c20823 := (publicBatchWrapper86_copies650 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20824 := (publicBatchWrapper86_copies650 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20825 := (publicBatchWrapper86_copies650 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_325_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row325 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_325_0
  simp only [← c20823, ← c20824, ← c20825] at e_325_0
  have hr := e_325_0
  linear_combination hr

theorem publicBatchWrapper86_f6144 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 325 7) = a (.wire 21 71) * a (.virt 4315) := by
  have c20826 := (publicBatchWrapper86_copies650 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20827 := (publicBatchWrapper86_copies650 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20828 := (publicBatchWrapper86_copies650 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_325_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row325 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_325_1
  simp only [← c20826, ← c20827, ← c20828] at e_325_1
  have hr := e_325_1
  linear_combination hr

theorem publicBatchWrapper86_f6145 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 325 11) = a (.wire 21 71) * a (.virt 4316) := by
  have c20829 := (publicBatchWrapper86_copies650 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20830 := (publicBatchWrapper86_copies650 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20831 := (publicBatchWrapper86_copies650 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_325_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row325 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_325_2
  simp only [← c20829, ← c20830, ← c20831] at e_325_2
  have hr := e_325_2
  linear_combination hr

theorem publicBatchWrapper86_f6146 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 325 15) = a (.wire 21 71) * a (.virt 4317) := by
  have c20832 := (publicBatchWrapper86_copies651 a h).1
  have c20833 := (publicBatchWrapper86_copies651 a h).2.1
  have c20834 := (publicBatchWrapper86_copies651 a h).2.2.1
  have e_325_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row325 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_325_3
  simp only [← c20832, ← c20833, ← c20834] at e_325_3
  have hr := e_325_3
  linear_combination hr

theorem publicBatchWrapper86_f6147 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 325 19) = a (.wire 21 71) * a (.virt 4318) := by
  have c20835 := (publicBatchWrapper86_copies651 a h).2.2.2.1
  have c20836 := (publicBatchWrapper86_copies651 a h).2.2.2.2.1
  have c20837 := (publicBatchWrapper86_copies651 a h).2.2.2.2.2.1
  have e_325_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row325 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_325_4
  simp only [← c20835, ← c20836, ← c20837] at e_325_4
  have hr := e_325_4
  linear_combination hr

theorem publicBatchWrapper86_f6148 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 325 23) = a (.wire 21 71) * a (.virt 4319) := by
  have c20838 := (publicBatchWrapper86_copies651 a h).2.2.2.2.2.2.1
  have c20839 := (publicBatchWrapper86_copies651 a h).2.2.2.2.2.2.2.1
  have c20840 := (publicBatchWrapper86_copies651 a h).2.2.2.2.2.2.2.2.1
  have e_325_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row325 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_325_5
  simp only [← c20838, ← c20839, ← c20840] at e_325_5
  have hr := e_325_5
  linear_combination hr

theorem publicBatchWrapper86_f6149 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 325 27) = a (.wire 21 71) * a (.virt 4320) := by
  have c20841 := (publicBatchWrapper86_copies651 a h).2.2.2.2.2.2.2.2.2.1
  have c20842 := (publicBatchWrapper86_copies651 a h).2.2.2.2.2.2.2.2.2.2.1
  have c20843 := (publicBatchWrapper86_copies651 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_325_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row325 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_325_6
  simp only [← c20841, ← c20842, ← c20843] at e_325_6
  have hr := e_325_6
  linear_combination hr

theorem publicBatchWrapper86_f6150 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 325 31) = a (.wire 21 71) * a (.virt 4321) := by
  have c20844 := (publicBatchWrapper86_copies651 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20845 := (publicBatchWrapper86_copies651 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20846 := (publicBatchWrapper86_copies651 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_325_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row325 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_325_7
  simp only [← c20844, ← c20845, ← c20846] at e_325_7
  have hr := e_325_7
  linear_combination hr

theorem publicBatchWrapper86_f6151 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 325 35) = a (.wire 21 71) * a (.virt 4322) := by
  have c20847 := (publicBatchWrapper86_copies651 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20848 := (publicBatchWrapper86_copies651 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20849 := (publicBatchWrapper86_copies651 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_325_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row325 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_325_8
  simp only [← c20847, ← c20848, ← c20849] at e_325_8
  have hr := e_325_8
  linear_combination hr

theorem publicBatchWrapper86_f6152 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 325 39) = a (.wire 21 71) * a (.virt 4323) := by
  have c20850 := (publicBatchWrapper86_copies651 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20851 := (publicBatchWrapper86_copies651 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20852 := (publicBatchWrapper86_copies651 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_325_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row325 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_325_9
  simp only [← c20850, ← c20851, ← c20852] at e_325_9
  have hr := e_325_9
  linear_combination hr

theorem publicBatchWrapper86_f6153 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 325 43) = a (.wire 21 71) * a (.virt 4324) := by
  have c20853 := (publicBatchWrapper86_copies651 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20854 := (publicBatchWrapper86_copies651 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20855 := (publicBatchWrapper86_copies651 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_325_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row325 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_325_10
  simp only [← c20853, ← c20854, ← c20855] at e_325_10
  have hr := e_325_10
  linear_combination hr

theorem publicBatchWrapper86_f6154 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 325 47) = a (.wire 21 71) * a (.virt 4325) := by
  have c20856 := (publicBatchWrapper86_copies651 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20857 := (publicBatchWrapper86_copies651 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20858 := (publicBatchWrapper86_copies651 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_325_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row325 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_325_11
  simp only [← c20856, ← c20857, ← c20858] at e_325_11
  have hr := e_325_11
  linear_combination hr

theorem publicBatchWrapper86_f6155 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 325 51) = a (.wire 21 71) * a (.virt 4326) := by
  have c20859 := (publicBatchWrapper86_copies651 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20860 := (publicBatchWrapper86_copies651 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20861 := (publicBatchWrapper86_copies651 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_325_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row325 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_325_12
  simp only [← c20859, ← c20860, ← c20861] at e_325_12
  have hr := e_325_12
  linear_combination hr

theorem publicBatchWrapper86_f6156 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 325 55) = a (.wire 21 71) * a (.virt 4327) := by
  have c20862 := (publicBatchWrapper86_copies651 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20863 := (publicBatchWrapper86_copies651 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c20864 := (publicBatchWrapper86_copies652 a h).1
  have e_325_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row325 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_325_13
  simp only [← c20862, ← c20863, ← c20864] at e_325_13
  have hr := e_325_13
  linear_combination hr

theorem publicBatchWrapper86_f6157 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 325 59) = a (.wire 21 71) * a (.virt 4328) := by
  have c20865 := (publicBatchWrapper86_copies652 a h).2.1
  have c20866 := (publicBatchWrapper86_copies652 a h).2.2.1
  have c20867 := (publicBatchWrapper86_copies652 a h).2.2.2.1
  have e_325_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row325 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_325_14
  simp only [← c20865, ← c20866, ← c20867] at e_325_14
  have hr := e_325_14
  linear_combination hr

theorem publicBatchWrapper86_f6158 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 325 63) = a (.wire 21 71) * a (.virt 4329) := by
  have c20868 := (publicBatchWrapper86_copies652 a h).2.2.2.2.1
  have c20869 := (publicBatchWrapper86_copies652 a h).2.2.2.2.2.1
  have c20870 := (publicBatchWrapper86_copies652 a h).2.2.2.2.2.2.1
  have e_325_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row325 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_325_15
  simp only [← c20868, ← c20869, ← c20870] at e_325_15
  have hr := e_325_15
  linear_combination hr

theorem publicBatchWrapper86_f6159 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 325 67) = a (.wire 21 71) * a (.virt 4330) := by
  have c20871 := (publicBatchWrapper86_copies652 a h).2.2.2.2.2.2.2.1
  have c20872 := (publicBatchWrapper86_copies652 a h).2.2.2.2.2.2.2.2.1
  have c20873 := (publicBatchWrapper86_copies652 a h).2.2.2.2.2.2.2.2.2.1
  have e_325_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row325 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_325_16
  simp only [← c20871, ← c20872, ← c20873] at e_325_16
  have hr := e_325_16
  linear_combination hr

theorem publicBatchWrapper86_f6160 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 325 71) = a (.wire 21 71) * a (.virt 4331) := by
  have c20874 := (publicBatchWrapper86_copies652 a h).2.2.2.2.2.2.2.2.2.2.1
  have c20875 := (publicBatchWrapper86_copies652 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c20876 := (publicBatchWrapper86_copies652 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_325_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row325 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_325_17
  simp only [← c20874, ← c20875, ← c20876] at e_325_17
  have hr := e_325_17
  linear_combination hr

theorem publicBatchWrapper86_f6161 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 325 75) = a (.wire 21 71) * a (.virt 4332) := by
  have c20877 := (publicBatchWrapper86_copies652 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20878 := (publicBatchWrapper86_copies652 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20879 := (publicBatchWrapper86_copies652 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_325_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row325 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_325_18
  simp only [← c20877, ← c20878, ← c20879] at e_325_18
  have hr := e_325_18
  linear_combination hr

theorem publicBatchWrapper86_f6162 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 325 79) = a (.wire 21 71) * a (.virt 4333) := by
  have c20880 := (publicBatchWrapper86_copies652 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20881 := (publicBatchWrapper86_copies652 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20882 := (publicBatchWrapper86_copies652 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_325_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row325 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_325_19
  simp only [← c20880, ← c20881, ← c20882] at e_325_19
  have hr := e_325_19
  linear_combination hr

theorem publicBatchWrapper86_f6163 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 326 3) = a (.wire 21 71) * a (.virt 4334) := by
  have c20883 := (publicBatchWrapper86_copies652 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20884 := (publicBatchWrapper86_copies652 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20885 := (publicBatchWrapper86_copies652 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_326_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row326 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_326_0
  simp only [← c20883, ← c20884, ← c20885] at e_326_0
  have hr := e_326_0
  linear_combination hr

theorem publicBatchWrapper86_f6164 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 326 7) = a (.wire 21 71) * a (.virt 4335) := by
  have c20886 := (publicBatchWrapper86_copies652 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20887 := (publicBatchWrapper86_copies652 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20888 := (publicBatchWrapper86_copies652 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_326_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row326 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_326_1
  simp only [← c20886, ← c20887, ← c20888] at e_326_1
  have hr := e_326_1
  linear_combination hr

theorem publicBatchWrapper86_f6165 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 326 11) = a (.wire 21 71) * a (.virt 4336) := by
  have c20889 := (publicBatchWrapper86_copies652 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20890 := (publicBatchWrapper86_copies652 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20891 := (publicBatchWrapper86_copies652 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_326_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row326 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_326_2
  simp only [← c20889, ← c20890, ← c20891] at e_326_2
  have hr := e_326_2
  linear_combination hr

theorem publicBatchWrapper86_f6166 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 326 15) = a (.wire 21 71) * a (.virt 4337) := by
  have c20892 := (publicBatchWrapper86_copies652 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20893 := (publicBatchWrapper86_copies652 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20894 := (publicBatchWrapper86_copies652 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_326_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row326 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_326_3
  simp only [← c20892, ← c20893, ← c20894] at e_326_3
  have hr := e_326_3
  linear_combination hr

theorem publicBatchWrapper86_f6167 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 326 19) = a (.wire 21 71) * a (.virt 4338) := by
  have c20895 := (publicBatchWrapper86_copies652 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c20896 := (publicBatchWrapper86_copies653 a h).1
  have c20897 := (publicBatchWrapper86_copies653 a h).2.1
  have e_326_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row326 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_326_4
  simp only [← c20895, ← c20896, ← c20897] at e_326_4
  have hr := e_326_4
  linear_combination hr

theorem publicBatchWrapper86_f6168 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 326 23) = a (.wire 21 71) * a (.virt 4339) := by
  have c20898 := (publicBatchWrapper86_copies653 a h).2.2.1
  have c20899 := (publicBatchWrapper86_copies653 a h).2.2.2.1
  have c20900 := (publicBatchWrapper86_copies653 a h).2.2.2.2.1
  have e_326_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row326 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_326_5
  simp only [← c20898, ← c20899, ← c20900] at e_326_5
  have hr := e_326_5
  linear_combination hr

theorem publicBatchWrapper86_f6169 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 326 27) = a (.wire 21 71) * a (.virt 4340) := by
  have c20901 := (publicBatchWrapper86_copies653 a h).2.2.2.2.2.1
  have c20902 := (publicBatchWrapper86_copies653 a h).2.2.2.2.2.2.1
  have c20903 := (publicBatchWrapper86_copies653 a h).2.2.2.2.2.2.2.1
  have e_326_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row326 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_326_6
  simp only [← c20901, ← c20902, ← c20903] at e_326_6
  have hr := e_326_6
  linear_combination hr

theorem publicBatchWrapper86_f6170 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 326 31) = a (.wire 21 71) * a (.virt 4341) := by
  have c20904 := (publicBatchWrapper86_copies653 a h).2.2.2.2.2.2.2.2.1
  have c20905 := (publicBatchWrapper86_copies653 a h).2.2.2.2.2.2.2.2.2.1
  have c20906 := (publicBatchWrapper86_copies653 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_326_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row326 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_326_7
  simp only [← c20904, ← c20905, ← c20906] at e_326_7
  have hr := e_326_7
  linear_combination hr

theorem publicBatchWrapper86_f6171 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 326 35) = a (.wire 21 71) * a (.virt 4342) := by
  have c20907 := (publicBatchWrapper86_copies653 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c20908 := (publicBatchWrapper86_copies653 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20909 := (publicBatchWrapper86_copies653 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_326_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row326 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_326_8
  simp only [← c20907, ← c20908, ← c20909] at e_326_8
  have hr := e_326_8
  linear_combination hr

theorem publicBatchWrapper86_f6172 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 326 39) = a (.wire 21 71) * a (.virt 4343) := by
  have c20910 := (publicBatchWrapper86_copies653 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20911 := (publicBatchWrapper86_copies653 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20912 := (publicBatchWrapper86_copies653 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_326_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row326 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_326_9
  simp only [← c20910, ← c20911, ← c20912] at e_326_9
  have hr := e_326_9
  linear_combination hr

theorem publicBatchWrapper86_f6173 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 326 43) = a (.wire 21 71) * a (.virt 4344) := by
  have c20913 := (publicBatchWrapper86_copies653 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20914 := (publicBatchWrapper86_copies653 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20915 := (publicBatchWrapper86_copies653 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_326_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row326 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_326_10
  simp only [← c20913, ← c20914, ← c20915] at e_326_10
  have hr := e_326_10
  linear_combination hr

theorem publicBatchWrapper86_f6174 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 326 47) = a (.wire 21 71) * a (.virt 4345) := by
  have c20916 := (publicBatchWrapper86_copies653 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20917 := (publicBatchWrapper86_copies653 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20918 := (publicBatchWrapper86_copies653 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_326_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row326 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_326_11
  simp only [← c20916, ← c20917, ← c20918] at e_326_11
  have hr := e_326_11
  linear_combination hr

theorem publicBatchWrapper86_f6175 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 326 51) = a (.wire 21 71) * a (.virt 4346) := by
  have c20919 := (publicBatchWrapper86_copies653 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20920 := (publicBatchWrapper86_copies653 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20921 := (publicBatchWrapper86_copies653 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_326_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row326 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_326_12
  simp only [← c20919, ← c20920, ← c20921] at e_326_12
  have hr := e_326_12
  linear_combination hr

theorem publicBatchWrapper86_f6176 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 326 55) = a (.wire 21 71) * a (.virt 4347) := by
  have c20922 := (publicBatchWrapper86_copies653 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20923 := (publicBatchWrapper86_copies653 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20924 := (publicBatchWrapper86_copies653 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_326_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row326 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_326_13
  simp only [← c20922, ← c20923, ← c20924] at e_326_13
  have hr := e_326_13
  linear_combination hr

theorem publicBatchWrapper86_f6177 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 326 59) = a (.wire 21 71) * a (.virt 4348) := by
  have c20925 := (publicBatchWrapper86_copies653 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20926 := (publicBatchWrapper86_copies653 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20927 := (publicBatchWrapper86_copies653 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_326_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row326 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_326_14
  simp only [← c20925, ← c20926, ← c20927] at e_326_14
  have hr := e_326_14
  linear_combination hr

theorem publicBatchWrapper86_f6178 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 326 63) = a (.wire 21 71) * a (.virt 4349) := by
  have c20928 := (publicBatchWrapper86_copies654 a h).1
  have c20929 := (publicBatchWrapper86_copies654 a h).2.1
  have c20930 := (publicBatchWrapper86_copies654 a h).2.2.1
  have e_326_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row326 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_326_15
  simp only [← c20928, ← c20929, ← c20930] at e_326_15
  have hr := e_326_15
  linear_combination hr

theorem publicBatchWrapper86_f6179 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 326 67) = a (.wire 21 71) * a (.virt 4350) := by
  have c20931 := (publicBatchWrapper86_copies654 a h).2.2.2.1
  have c20932 := (publicBatchWrapper86_copies654 a h).2.2.2.2.1
  have c20933 := (publicBatchWrapper86_copies654 a h).2.2.2.2.2.1
  have e_326_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row326 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_326_16
  simp only [← c20931, ← c20932, ← c20933] at e_326_16
  have hr := e_326_16
  linear_combination hr

theorem publicBatchWrapper86_f6180 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 326 71) = a (.wire 21 71) * a (.virt 4351) := by
  have c20934 := (publicBatchWrapper86_copies654 a h).2.2.2.2.2.2.1
  have c20935 := (publicBatchWrapper86_copies654 a h).2.2.2.2.2.2.2.1
  have c20936 := (publicBatchWrapper86_copies654 a h).2.2.2.2.2.2.2.2.1
  have e_326_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row326 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_326_17
  simp only [← c20934, ← c20935, ← c20936] at e_326_17
  have hr := e_326_17
  linear_combination hr

theorem publicBatchWrapper86_f6181 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 326 75) = a (.wire 21 71) * a (.virt 4352) := by
  have c20937 := (publicBatchWrapper86_copies654 a h).2.2.2.2.2.2.2.2.2.1
  have c20938 := (publicBatchWrapper86_copies654 a h).2.2.2.2.2.2.2.2.2.2.1
  have c20939 := (publicBatchWrapper86_copies654 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_326_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row326 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_326_18
  simp only [← c20937, ← c20938, ← c20939] at e_326_18
  have hr := e_326_18
  linear_combination hr

theorem publicBatchWrapper86_f6182 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 326 79) = a (.wire 21 71) * a (.virt 4353) := by
  have c20940 := (publicBatchWrapper86_copies654 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20941 := (publicBatchWrapper86_copies654 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20942 := (publicBatchWrapper86_copies654 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_326_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row326 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_326_19
  simp only [← c20940, ← c20941, ← c20942] at e_326_19
  have hr := e_326_19
  linear_combination hr

theorem publicBatchWrapper86_f6183 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 327 3) = a (.wire 21 71) * a (.virt 4354) := by
  have c20943 := (publicBatchWrapper86_copies654 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20944 := (publicBatchWrapper86_copies654 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20945 := (publicBatchWrapper86_copies654 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_327_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row327 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_327_0
  simp only [← c20943, ← c20944, ← c20945] at e_327_0
  have hr := e_327_0
  linear_combination hr

theorem publicBatchWrapper86_f6184 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 327 7) = a (.wire 21 71) * a (.virt 4355) := by
  have c20946 := (publicBatchWrapper86_copies654 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20947 := (publicBatchWrapper86_copies654 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20948 := (publicBatchWrapper86_copies654 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_327_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row327 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_327_1
  simp only [← c20946, ← c20947, ← c20948] at e_327_1
  have hr := e_327_1
  linear_combination hr

theorem publicBatchWrapper86_f6185 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 327 11) = a (.wire 21 71) * a (.virt 4356) := by
  have c20949 := (publicBatchWrapper86_copies654 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20950 := (publicBatchWrapper86_copies654 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20951 := (publicBatchWrapper86_copies654 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_327_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row327 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_327_2
  simp only [← c20949, ← c20950, ← c20951] at e_327_2
  have hr := e_327_2
  linear_combination hr

theorem publicBatchWrapper86_f6186 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 327 15) = a (.wire 21 71) * a (.virt 4357) := by
  have c20952 := (publicBatchWrapper86_copies654 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20953 := (publicBatchWrapper86_copies654 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20954 := (publicBatchWrapper86_copies654 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_327_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row327 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_327_3
  simp only [← c20952, ← c20953, ← c20954] at e_327_3
  have hr := e_327_3
  linear_combination hr

theorem publicBatchWrapper86_f6187 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 327 19) = a (.wire 21 71) * a (.virt 4358) := by
  have c20955 := (publicBatchWrapper86_copies654 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20956 := (publicBatchWrapper86_copies654 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20957 := (publicBatchWrapper86_copies654 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_327_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row327 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_327_4
  simp only [← c20955, ← c20956, ← c20957] at e_327_4
  have hr := e_327_4
  linear_combination hr

theorem publicBatchWrapper86_f6188 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 327 23) = a (.wire 21 71) * a (.virt 4359) := by
  have c20958 := (publicBatchWrapper86_copies654 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20959 := (publicBatchWrapper86_copies654 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c20960 := (publicBatchWrapper86_copies655 a h).1
  have e_327_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row327 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_327_5
  simp only [← c20958, ← c20959, ← c20960] at e_327_5
  have hr := e_327_5
  linear_combination hr

theorem publicBatchWrapper86_f6189 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 327 27) = a (.wire 21 71) * a (.virt 4360) := by
  have c20961 := (publicBatchWrapper86_copies655 a h).2.1
  have c20962 := (publicBatchWrapper86_copies655 a h).2.2.1
  have c20963 := (publicBatchWrapper86_copies655 a h).2.2.2.1
  have e_327_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row327 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_327_6
  simp only [← c20961, ← c20962, ← c20963] at e_327_6
  have hr := e_327_6
  linear_combination hr

theorem publicBatchWrapper86_f6190 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 327 31) = a (.wire 21 71) * a (.virt 4361) := by
  have c20964 := (publicBatchWrapper86_copies655 a h).2.2.2.2.1
  have c20965 := (publicBatchWrapper86_copies655 a h).2.2.2.2.2.1
  have c20966 := (publicBatchWrapper86_copies655 a h).2.2.2.2.2.2.1
  have e_327_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row327 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_327_7
  simp only [← c20964, ← c20965, ← c20966] at e_327_7
  have hr := e_327_7
  linear_combination hr

theorem publicBatchWrapper86_f6191 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 327 35) = a (.wire 21 71) * a (.virt 4362) := by
  have c20967 := (publicBatchWrapper86_copies655 a h).2.2.2.2.2.2.2.1
  have c20968 := (publicBatchWrapper86_copies655 a h).2.2.2.2.2.2.2.2.1
  have c20969 := (publicBatchWrapper86_copies655 a h).2.2.2.2.2.2.2.2.2.1
  have e_327_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row327 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_327_8
  simp only [← c20967, ← c20968, ← c20969] at e_327_8
  have hr := e_327_8
  linear_combination hr

theorem publicBatchWrapper86_f6192 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 327 39) = a (.wire 21 71) * a (.virt 4363) := by
  have c20970 := (publicBatchWrapper86_copies655 a h).2.2.2.2.2.2.2.2.2.2.1
  have c20971 := (publicBatchWrapper86_copies655 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c20972 := (publicBatchWrapper86_copies655 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_327_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row327 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_327_9
  simp only [← c20970, ← c20971, ← c20972] at e_327_9
  have hr := e_327_9
  linear_combination hr

theorem publicBatchWrapper86_f6193 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 327 43) = a (.wire 21 71) * a (.virt 4364) := by
  have c20973 := (publicBatchWrapper86_copies655 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20974 := (publicBatchWrapper86_copies655 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20975 := (publicBatchWrapper86_copies655 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_327_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row327 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_327_10
  simp only [← c20973, ← c20974, ← c20975] at e_327_10
  have hr := e_327_10
  linear_combination hr

theorem publicBatchWrapper86_f6194 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 327 47) = a (.wire 21 71) * a (.virt 4365) := by
  have c20976 := (publicBatchWrapper86_copies655 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20977 := (publicBatchWrapper86_copies655 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20978 := (publicBatchWrapper86_copies655 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_327_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row327 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_327_11
  simp only [← c20976, ← c20977, ← c20978] at e_327_11
  have hr := e_327_11
  linear_combination hr

theorem publicBatchWrapper86_f6195 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 327 51) = a (.wire 21 71) * a (.virt 4366) := by
  have c20979 := (publicBatchWrapper86_copies655 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20980 := (publicBatchWrapper86_copies655 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20981 := (publicBatchWrapper86_copies655 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_327_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row327 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_327_12
  simp only [← c20979, ← c20980, ← c20981] at e_327_12
  have hr := e_327_12
  linear_combination hr

theorem publicBatchWrapper86_f6196 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 327 55) = a (.wire 21 71) * a (.virt 4367) := by
  have c20982 := (publicBatchWrapper86_copies655 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20983 := (publicBatchWrapper86_copies655 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20984 := (publicBatchWrapper86_copies655 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_327_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row327 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_327_13
  simp only [← c20982, ← c20983, ← c20984] at e_327_13
  have hr := e_327_13
  linear_combination hr

theorem publicBatchWrapper86_f6197 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 327 59) = a (.wire 21 71) * a (.virt 4368) := by
  have c20985 := (publicBatchWrapper86_copies655 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20986 := (publicBatchWrapper86_copies655 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20987 := (publicBatchWrapper86_copies655 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_327_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row327 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_327_14
  simp only [← c20985, ← c20986, ← c20987] at e_327_14
  have hr := e_327_14
  linear_combination hr

theorem publicBatchWrapper86_f6198 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 327 63) = a (.wire 21 71) * a (.virt 4369) := by
  have c20988 := (publicBatchWrapper86_copies655 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20989 := (publicBatchWrapper86_copies655 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c20990 := (publicBatchWrapper86_copies655 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_327_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row327 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_327_15
  simp only [← c20988, ← c20989, ← c20990] at e_327_15
  have hr := e_327_15
  linear_combination hr

theorem publicBatchWrapper86_f6199 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 327 67) = a (.wire 23 27) * a (.virt 4410) := by
  have c20991 := (publicBatchWrapper86_copies655 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c20992 := (publicBatchWrapper86_copies656 a h).1
  have c20993 := (publicBatchWrapper86_copies656 a h).2.1
  have e_327_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row327 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_327_16
  simp only [← c20991, ← c20992, ← c20993] at e_327_16
  have hr := e_327_16
  linear_combination hr

theorem publicBatchWrapper86_f6200 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 327 71) = a (.wire 23 27) * a (.virt 4411) := by
  have c20994 := (publicBatchWrapper86_copies656 a h).2.2.1
  have c20995 := (publicBatchWrapper86_copies656 a h).2.2.2.1
  have c20996 := (publicBatchWrapper86_copies656 a h).2.2.2.2.1
  have e_327_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row327 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_327_17
  simp only [← c20994, ← c20995, ← c20996] at e_327_17
  have hr := e_327_17
  linear_combination hr

theorem publicBatchWrapper86_f6201 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 327 75) = a (.wire 23 27) * a (.virt 4412) := by
  have c20997 := (publicBatchWrapper86_copies656 a h).2.2.2.2.2.1
  have c20998 := (publicBatchWrapper86_copies656 a h).2.2.2.2.2.2.1
  have c20999 := (publicBatchWrapper86_copies656 a h).2.2.2.2.2.2.2.1
  have e_327_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row327 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_327_18
  simp only [← c20997, ← c20998, ← c20999] at e_327_18
  have hr := e_327_18
  linear_combination hr

theorem publicBatchWrapper86_f6202 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 327 79) = a (.wire 23 27) * a (.virt 4413) := by
  have c21000 := (publicBatchWrapper86_copies656 a h).2.2.2.2.2.2.2.2.1
  have c21001 := (publicBatchWrapper86_copies656 a h).2.2.2.2.2.2.2.2.2.1
  have c21002 := (publicBatchWrapper86_copies656 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_327_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row327 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_327_19
  simp only [← c21000, ← c21001, ← c21002] at e_327_19
  have hr := e_327_19
  linear_combination hr

theorem publicBatchWrapper86_f6203 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 328 3) = a (.wire 23 27) * a (.virt 4414) := by
  have c21003 := (publicBatchWrapper86_copies656 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c21004 := (publicBatchWrapper86_copies656 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21005 := (publicBatchWrapper86_copies656 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_328_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row328 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_328_0
  simp only [← c21003, ← c21004, ← c21005] at e_328_0
  have hr := e_328_0
  linear_combination hr

theorem publicBatchWrapper86_f6204 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 328 7) = a (.wire 23 27) * a (.virt 4415) := by
  have c21006 := (publicBatchWrapper86_copies656 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21007 := (publicBatchWrapper86_copies656 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21008 := (publicBatchWrapper86_copies656 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_328_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row328 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_328_1
  simp only [← c21006, ← c21007, ← c21008] at e_328_1
  have hr := e_328_1
  linear_combination hr

theorem publicBatchWrapper86_f6205 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 328 11) = a (.wire 23 27) * a (.virt 4416) := by
  have c21009 := (publicBatchWrapper86_copies656 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21010 := (publicBatchWrapper86_copies656 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21011 := (publicBatchWrapper86_copies656 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_328_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row328 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_328_2
  simp only [← c21009, ← c21010, ← c21011] at e_328_2
  have hr := e_328_2
  linear_combination hr

theorem publicBatchWrapper86_f6206 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 328 15) = a (.wire 23 27) * a (.virt 4417) := by
  have c21012 := (publicBatchWrapper86_copies656 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21013 := (publicBatchWrapper86_copies656 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21014 := (publicBatchWrapper86_copies656 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_328_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row328 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_328_3
  simp only [← c21012, ← c21013, ← c21014] at e_328_3
  have hr := e_328_3
  linear_combination hr

theorem publicBatchWrapper86_f6207 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 328 19) = a (.wire 23 27) * a (.virt 4418) := by
  have c21015 := (publicBatchWrapper86_copies656 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21016 := (publicBatchWrapper86_copies656 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21017 := (publicBatchWrapper86_copies656 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_328_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row328 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_328_4
  simp only [← c21015, ← c21016, ← c21017] at e_328_4
  have hr := e_328_4
  linear_combination hr

theorem publicBatchWrapper86_f6208 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 328 23) = a (.wire 23 27) * a (.virt 4419) := by
  have c21018 := (publicBatchWrapper86_copies656 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21019 := (publicBatchWrapper86_copies656 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21020 := (publicBatchWrapper86_copies656 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_328_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row328 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_328_5
  simp only [← c21018, ← c21019, ← c21020] at e_328_5
  have hr := e_328_5
  linear_combination hr

theorem publicBatchWrapper86_f6209 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 328 27) = a (.wire 23 27) * a (.virt 4420) := by
  have c21021 := (publicBatchWrapper86_copies656 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21022 := (publicBatchWrapper86_copies656 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21023 := (publicBatchWrapper86_copies656 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_328_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row328 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_328_6
  simp only [← c21021, ← c21022, ← c21023] at e_328_6
  have hr := e_328_6
  linear_combination hr

theorem publicBatchWrapper86_f6210 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 328 31) = a (.wire 23 27) * a (.virt 4421) := by
  have c21024 := (publicBatchWrapper86_copies657 a h).1
  have c21025 := (publicBatchWrapper86_copies657 a h).2.1
  have c21026 := (publicBatchWrapper86_copies657 a h).2.2.1
  have e_328_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row328 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_328_7
  simp only [← c21024, ← c21025, ← c21026] at e_328_7
  have hr := e_328_7
  linear_combination hr

theorem publicBatchWrapper86_f6211 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 328 35) = a (.wire 23 27) * a (.virt 4422) := by
  have c21027 := (publicBatchWrapper86_copies657 a h).2.2.2.1
  have c21028 := (publicBatchWrapper86_copies657 a h).2.2.2.2.1
  have c21029 := (publicBatchWrapper86_copies657 a h).2.2.2.2.2.1
  have e_328_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row328 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_328_8
  simp only [← c21027, ← c21028, ← c21029] at e_328_8
  have hr := e_328_8
  linear_combination hr

theorem publicBatchWrapper86_f6212 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 328 39) = a (.wire 23 27) * a (.virt 4423) := by
  have c21030 := (publicBatchWrapper86_copies657 a h).2.2.2.2.2.2.1
  have c21031 := (publicBatchWrapper86_copies657 a h).2.2.2.2.2.2.2.1
  have c21032 := (publicBatchWrapper86_copies657 a h).2.2.2.2.2.2.2.2.1
  have e_328_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row328 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_328_9
  simp only [← c21030, ← c21031, ← c21032] at e_328_9
  have hr := e_328_9
  linear_combination hr

theorem publicBatchWrapper86_f6213 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 328 43) = a (.wire 23 27) * a (.virt 4424) := by
  have c21033 := (publicBatchWrapper86_copies657 a h).2.2.2.2.2.2.2.2.2.1
  have c21034 := (publicBatchWrapper86_copies657 a h).2.2.2.2.2.2.2.2.2.2.1
  have c21035 := (publicBatchWrapper86_copies657 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_328_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row328 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_328_10
  simp only [← c21033, ← c21034, ← c21035] at e_328_10
  have hr := e_328_10
  linear_combination hr

theorem publicBatchWrapper86_f6214 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 328 47) = a (.wire 23 27) * a (.virt 4425) := by
  have c21036 := (publicBatchWrapper86_copies657 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21037 := (publicBatchWrapper86_copies657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21038 := (publicBatchWrapper86_copies657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_328_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row328 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_328_11
  simp only [← c21036, ← c21037, ← c21038] at e_328_11
  have hr := e_328_11
  linear_combination hr

theorem publicBatchWrapper86_f6215 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 328 51) = a (.wire 23 27) * a (.virt 4426) := by
  have c21039 := (publicBatchWrapper86_copies657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21040 := (publicBatchWrapper86_copies657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21041 := (publicBatchWrapper86_copies657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_328_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row328 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_328_12
  simp only [← c21039, ← c21040, ← c21041] at e_328_12
  have hr := e_328_12
  linear_combination hr

theorem publicBatchWrapper86_f6216 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 328 55) = a (.wire 23 27) * a (.virt 4427) := by
  have c21042 := (publicBatchWrapper86_copies657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21043 := (publicBatchWrapper86_copies657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21044 := (publicBatchWrapper86_copies657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_328_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row328 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_328_13
  simp only [← c21042, ← c21043, ← c21044] at e_328_13
  have hr := e_328_13
  linear_combination hr

theorem publicBatchWrapper86_f6217 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 328 59) = a (.wire 23 27) * a (.virt 4428) := by
  have c21045 := (publicBatchWrapper86_copies657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21046 := (publicBatchWrapper86_copies657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21047 := (publicBatchWrapper86_copies657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_328_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row328 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_328_14
  simp only [← c21045, ← c21046, ← c21047] at e_328_14
  have hr := e_328_14
  linear_combination hr

theorem publicBatchWrapper86_f6218 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 328 63) = a (.wire 23 27) * a (.virt 4429) := by
  have c21048 := (publicBatchWrapper86_copies657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21049 := (publicBatchWrapper86_copies657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21050 := (publicBatchWrapper86_copies657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_328_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row328 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_328_15
  simp only [← c21048, ← c21049, ← c21050] at e_328_15
  have hr := e_328_15
  linear_combination hr

theorem publicBatchWrapper86_f6219 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 328 67) = a (.wire 23 27) * a (.virt 4430) := by
  have c21051 := (publicBatchWrapper86_copies657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21052 := (publicBatchWrapper86_copies657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21053 := (publicBatchWrapper86_copies657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_328_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row328 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_328_16
  simp only [← c21051, ← c21052, ← c21053] at e_328_16
  have hr := e_328_16
  linear_combination hr

theorem publicBatchWrapper86_f6220 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 328 71) = a (.wire 23 27) * a (.virt 4431) := by
  have c21054 := (publicBatchWrapper86_copies657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21055 := (publicBatchWrapper86_copies657 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c21056 := (publicBatchWrapper86_copies658 a h).1
  have e_328_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row328 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_328_17
  simp only [← c21054, ← c21055, ← c21056] at e_328_17
  have hr := e_328_17
  linear_combination hr

theorem publicBatchWrapper86_f6221 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 328 75) = a (.wire 23 27) * a (.virt 4432) := by
  have c21057 := (publicBatchWrapper86_copies658 a h).2.1
  have c21058 := (publicBatchWrapper86_copies658 a h).2.2.1
  have c21059 := (publicBatchWrapper86_copies658 a h).2.2.2.1
  have e_328_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row328 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_328_18
  simp only [← c21057, ← c21058, ← c21059] at e_328_18
  have hr := e_328_18
  linear_combination hr

theorem publicBatchWrapper86_f6222 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 328 79) = a (.wire 23 27) * a (.virt 4433) := by
  have c21060 := (publicBatchWrapper86_copies658 a h).2.2.2.2.1
  have c21061 := (publicBatchWrapper86_copies658 a h).2.2.2.2.2.1
  have c21062 := (publicBatchWrapper86_copies658 a h).2.2.2.2.2.2.1
  have e_328_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row328 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_328_19
  simp only [← c21060, ← c21061, ← c21062] at e_328_19
  have hr := e_328_19
  linear_combination hr

theorem publicBatchWrapper86_f6223 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 329 3) = a (.wire 23 27) * a (.virt 4434) := by
  have c21063 := (publicBatchWrapper86_copies658 a h).2.2.2.2.2.2.2.1
  have c21064 := (publicBatchWrapper86_copies658 a h).2.2.2.2.2.2.2.2.1
  have c21065 := (publicBatchWrapper86_copies658 a h).2.2.2.2.2.2.2.2.2.1
  have e_329_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row329 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_329_0
  simp only [← c21063, ← c21064, ← c21065] at e_329_0
  have hr := e_329_0
  linear_combination hr

theorem publicBatchWrapper86_f6224 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 329 7) = a (.wire 23 27) * a (.virt 4435) := by
  have c21066 := (publicBatchWrapper86_copies658 a h).2.2.2.2.2.2.2.2.2.2.1
  have c21067 := (publicBatchWrapper86_copies658 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c21068 := (publicBatchWrapper86_copies658 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_329_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row329 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_329_1
  simp only [← c21066, ← c21067, ← c21068] at e_329_1
  have hr := e_329_1
  linear_combination hr

theorem publicBatchWrapper86_f6225 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 329 11) = a (.wire 23 27) * a (.virt 4436) := by
  have c21069 := (publicBatchWrapper86_copies658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21070 := (publicBatchWrapper86_copies658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21071 := (publicBatchWrapper86_copies658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_329_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row329 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_329_2
  simp only [← c21069, ← c21070, ← c21071] at e_329_2
  have hr := e_329_2
  linear_combination hr

theorem publicBatchWrapper86_f6226 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 329 15) = a (.wire 23 27) * a (.virt 4437) := by
  have c21072 := (publicBatchWrapper86_copies658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21073 := (publicBatchWrapper86_copies658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21074 := (publicBatchWrapper86_copies658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_329_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row329 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_329_3
  simp only [← c21072, ← c21073, ← c21074] at e_329_3
  have hr := e_329_3
  linear_combination hr

theorem publicBatchWrapper86_f6227 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 329 19) = a (.wire 23 27) * a (.virt 4438) := by
  have c21075 := (publicBatchWrapper86_copies658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21076 := (publicBatchWrapper86_copies658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21077 := (publicBatchWrapper86_copies658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_329_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row329 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_329_4
  simp only [← c21075, ← c21076, ← c21077] at e_329_4
  have hr := e_329_4
  linear_combination hr

theorem publicBatchWrapper86_f6228 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 329 23) = a (.wire 23 27) * a (.virt 4439) := by
  have c21078 := (publicBatchWrapper86_copies658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21079 := (publicBatchWrapper86_copies658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21080 := (publicBatchWrapper86_copies658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_329_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row329 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_329_5
  simp only [← c21078, ← c21079, ← c21080] at e_329_5
  have hr := e_329_5
  linear_combination hr

theorem publicBatchWrapper86_f6229 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 329 27) = a (.wire 23 27) * a (.virt 4440) := by
  have c21081 := (publicBatchWrapper86_copies658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21082 := (publicBatchWrapper86_copies658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21083 := (publicBatchWrapper86_copies658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_329_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row329 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_329_6
  simp only [← c21081, ← c21082, ← c21083] at e_329_6
  have hr := e_329_6
  linear_combination hr

theorem publicBatchWrapper86_f6230 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 329 31) = a (.wire 23 27) * a (.virt 4441) := by
  have c21084 := (publicBatchWrapper86_copies658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21085 := (publicBatchWrapper86_copies658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21086 := (publicBatchWrapper86_copies658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_329_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row329 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_329_7
  simp only [← c21084, ← c21085, ← c21086] at e_329_7
  have hr := e_329_7
  linear_combination hr

theorem publicBatchWrapper86_f6231 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 329 35) = a (.wire 23 27) * a (.virt 4442) := by
  have c21087 := (publicBatchWrapper86_copies658 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c21088 := (publicBatchWrapper86_copies659 a h).1
  have c21089 := (publicBatchWrapper86_copies659 a h).2.1
  have e_329_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row329 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_329_8
  simp only [← c21087, ← c21088, ← c21089] at e_329_8
  have hr := e_329_8
  linear_combination hr

theorem publicBatchWrapper86_f6232 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 329 39) = a (.wire 23 27) * a (.virt 4443) := by
  have c21090 := (publicBatchWrapper86_copies659 a h).2.2.1
  have c21091 := (publicBatchWrapper86_copies659 a h).2.2.2.1
  have c21092 := (publicBatchWrapper86_copies659 a h).2.2.2.2.1
  have e_329_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row329 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_329_9
  simp only [← c21090, ← c21091, ← c21092] at e_329_9
  have hr := e_329_9
  linear_combination hr

theorem publicBatchWrapper86_f6233 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 329 43) = a (.wire 23 27) * a (.virt 4444) := by
  have c21093 := (publicBatchWrapper86_copies659 a h).2.2.2.2.2.1
  have c21094 := (publicBatchWrapper86_copies659 a h).2.2.2.2.2.2.1
  have c21095 := (publicBatchWrapper86_copies659 a h).2.2.2.2.2.2.2.1
  have e_329_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row329 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_329_10
  simp only [← c21093, ← c21094, ← c21095] at e_329_10
  have hr := e_329_10
  linear_combination hr

theorem publicBatchWrapper86_f6234 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 329 47) = a (.wire 23 27) * a (.virt 4445) := by
  have c21096 := (publicBatchWrapper86_copies659 a h).2.2.2.2.2.2.2.2.1
  have c21097 := (publicBatchWrapper86_copies659 a h).2.2.2.2.2.2.2.2.2.1
  have c21098 := (publicBatchWrapper86_copies659 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_329_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row329 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_329_11
  simp only [← c21096, ← c21097, ← c21098] at e_329_11
  have hr := e_329_11
  linear_combination hr

theorem publicBatchWrapper86_f6235 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 329 51) = a (.wire 23 27) * a (.virt 4446) := by
  have c21099 := (publicBatchWrapper86_copies659 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c21100 := (publicBatchWrapper86_copies659 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21101 := (publicBatchWrapper86_copies659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_329_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row329 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_329_12
  simp only [← c21099, ← c21100, ← c21101] at e_329_12
  have hr := e_329_12
  linear_combination hr

theorem publicBatchWrapper86_f6236 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 329 55) = a (.wire 23 27) * a (.virt 4447) := by
  have c21102 := (publicBatchWrapper86_copies659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21103 := (publicBatchWrapper86_copies659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21104 := (publicBatchWrapper86_copies659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_329_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row329 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_329_13
  simp only [← c21102, ← c21103, ← c21104] at e_329_13
  have hr := e_329_13
  linear_combination hr

theorem publicBatchWrapper86_f6237 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 329 59) = a (.wire 23 27) * a (.virt 4448) := by
  have c21105 := (publicBatchWrapper86_copies659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21106 := (publicBatchWrapper86_copies659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21107 := (publicBatchWrapper86_copies659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_329_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row329 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_329_14
  simp only [← c21105, ← c21106, ← c21107] at e_329_14
  have hr := e_329_14
  linear_combination hr

theorem publicBatchWrapper86_f6238 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 329 63) = a (.wire 23 27) * a (.virt 4449) := by
  have c21108 := (publicBatchWrapper86_copies659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21109 := (publicBatchWrapper86_copies659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21110 := (publicBatchWrapper86_copies659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_329_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row329 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_329_15
  simp only [← c21108, ← c21109, ← c21110] at e_329_15
  have hr := e_329_15
  linear_combination hr

theorem publicBatchWrapper86_f6239 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 329 67) = a (.wire 23 27) * a (.virt 4450) := by
  have c21111 := (publicBatchWrapper86_copies659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21112 := (publicBatchWrapper86_copies659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21113 := (publicBatchWrapper86_copies659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_329_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row329 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_329_16
  simp only [← c21111, ← c21112, ← c21113] at e_329_16
  have hr := e_329_16
  linear_combination hr

theorem publicBatchWrapper86_f6240 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 329 71) = a (.wire 23 27) * a (.virt 4451) := by
  have c21114 := (publicBatchWrapper86_copies659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21115 := (publicBatchWrapper86_copies659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21116 := (publicBatchWrapper86_copies659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_329_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row329 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_329_17
  simp only [← c21114, ← c21115, ← c21116] at e_329_17
  have hr := e_329_17
  linear_combination hr

theorem publicBatchWrapper86_f6241 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 329 75) = a (.wire 23 27) * a (.virt 4452) := by
  have c21117 := (publicBatchWrapper86_copies659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21118 := (publicBatchWrapper86_copies659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21119 := (publicBatchWrapper86_copies659 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_329_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row329 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_329_18
  simp only [← c21117, ← c21118, ← c21119] at e_329_18
  have hr := e_329_18
  linear_combination hr

theorem publicBatchWrapper86_f6242 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 329 79) = a (.wire 23 27) * a (.virt 4453) := by
  have c21120 := (publicBatchWrapper86_copies660 a h).1
  have c21121 := (publicBatchWrapper86_copies660 a h).2.1
  have c21122 := (publicBatchWrapper86_copies660 a h).2.2.1
  have e_329_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row329 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_329_19
  simp only [← c21120, ← c21121, ← c21122] at e_329_19
  have hr := e_329_19
  linear_combination hr

theorem publicBatchWrapper86_f6243 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 330 3) = a (.wire 23 27) * a (.virt 4454) := by
  have c21123 := (publicBatchWrapper86_copies660 a h).2.2.2.1
  have c21124 := (publicBatchWrapper86_copies660 a h).2.2.2.2.1
  have c21125 := (publicBatchWrapper86_copies660 a h).2.2.2.2.2.1
  have e_330_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row330 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_330_0
  simp only [← c21123, ← c21124, ← c21125] at e_330_0
  have hr := e_330_0
  linear_combination hr

theorem publicBatchWrapper86_f6244 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 330 7) = a (.wire 23 27) * a (.virt 4455) := by
  have c21126 := (publicBatchWrapper86_copies660 a h).2.2.2.2.2.2.1
  have c21127 := (publicBatchWrapper86_copies660 a h).2.2.2.2.2.2.2.1
  have c21128 := (publicBatchWrapper86_copies660 a h).2.2.2.2.2.2.2.2.1
  have e_330_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row330 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_330_1
  simp only [← c21126, ← c21127, ← c21128] at e_330_1
  have hr := e_330_1
  linear_combination hr

theorem publicBatchWrapper86_f6245 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 330 11) = a (.wire 23 27) * a (.virt 4456) := by
  have c21129 := (publicBatchWrapper86_copies660 a h).2.2.2.2.2.2.2.2.2.1
  have c21130 := (publicBatchWrapper86_copies660 a h).2.2.2.2.2.2.2.2.2.2.1
  have c21131 := (publicBatchWrapper86_copies660 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_330_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row330 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_330_2
  simp only [← c21129, ← c21130, ← c21131] at e_330_2
  have hr := e_330_2
  linear_combination hr

theorem publicBatchWrapper86_f6246 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 330 15) = a (.wire 23 27) * a (.virt 4457) := by
  have c21132 := (publicBatchWrapper86_copies660 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21133 := (publicBatchWrapper86_copies660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21134 := (publicBatchWrapper86_copies660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_330_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row330 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_330_3
  simp only [← c21132, ← c21133, ← c21134] at e_330_3
  have hr := e_330_3
  linear_combination hr

theorem publicBatchWrapper86_f6247 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 330 19) = a (.wire 23 27) * a (.virt 4458) := by
  have c21135 := (publicBatchWrapper86_copies660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21136 := (publicBatchWrapper86_copies660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21137 := (publicBatchWrapper86_copies660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_330_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row330 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_330_4
  simp only [← c21135, ← c21136, ← c21137] at e_330_4
  have hr := e_330_4
  linear_combination hr

theorem publicBatchWrapper86_f6248 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 330 23) = a (.wire 23 27) * a (.virt 4459) := by
  have c21138 := (publicBatchWrapper86_copies660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21139 := (publicBatchWrapper86_copies660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21140 := (publicBatchWrapper86_copies660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_330_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row330 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_330_5
  simp only [← c21138, ← c21139, ← c21140] at e_330_5
  have hr := e_330_5
  linear_combination hr

theorem publicBatchWrapper86_f6249 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 330 27) = a (.wire 23 27) * a (.virt 4460) := by
  have c21141 := (publicBatchWrapper86_copies660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21142 := (publicBatchWrapper86_copies660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21143 := (publicBatchWrapper86_copies660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_330_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row330 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_330_6
  simp only [← c21141, ← c21142, ← c21143] at e_330_6
  have hr := e_330_6
  linear_combination hr

theorem publicBatchWrapper86_f6250 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 330 31) = a (.wire 23 27) * a (.virt 4461) := by
  have c21144 := (publicBatchWrapper86_copies660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21145 := (publicBatchWrapper86_copies660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21146 := (publicBatchWrapper86_copies660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_330_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row330 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_330_7
  simp only [← c21144, ← c21145, ← c21146] at e_330_7
  have hr := e_330_7
  linear_combination hr

theorem publicBatchWrapper86_f6251 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 330 35) = a (.wire 23 27) * a (.virt 4462) := by
  have c21147 := (publicBatchWrapper86_copies660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21148 := (publicBatchWrapper86_copies660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21149 := (publicBatchWrapper86_copies660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_330_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row330 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_330_8
  simp only [← c21147, ← c21148, ← c21149] at e_330_8
  have hr := e_330_8
  linear_combination hr

theorem publicBatchWrapper86_f6252 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 330 39) = a (.wire 23 27) * a (.virt 4463) := by
  have c21150 := (publicBatchWrapper86_copies660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21151 := (publicBatchWrapper86_copies660 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c21152 := (publicBatchWrapper86_copies661 a h).1
  have e_330_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row330 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_330_9
  simp only [← c21150, ← c21151, ← c21152] at e_330_9
  have hr := e_330_9
  linear_combination hr

theorem publicBatchWrapper86_f6253 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 330 43) = a (.wire 23 27) * a (.virt 4464) := by
  have c21153 := (publicBatchWrapper86_copies661 a h).2.1
  have c21154 := (publicBatchWrapper86_copies661 a h).2.2.1
  have c21155 := (publicBatchWrapper86_copies661 a h).2.2.2.1
  have e_330_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row330 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_330_10
  simp only [← c21153, ← c21154, ← c21155] at e_330_10
  have hr := e_330_10
  linear_combination hr

theorem publicBatchWrapper86_f6254 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 330 47) = a (.wire 23 27) * a (.virt 4465) := by
  have c21156 := (publicBatchWrapper86_copies661 a h).2.2.2.2.1
  have c21157 := (publicBatchWrapper86_copies661 a h).2.2.2.2.2.1
  have c21158 := (publicBatchWrapper86_copies661 a h).2.2.2.2.2.2.1
  have e_330_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row330 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_330_11
  simp only [← c21156, ← c21157, ← c21158] at e_330_11
  have hr := e_330_11
  linear_combination hr

theorem publicBatchWrapper86_f6255 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 330 51) = a (.wire 23 27) * a (.virt 4466) := by
  have c21159 := (publicBatchWrapper86_copies661 a h).2.2.2.2.2.2.2.1
  have c21160 := (publicBatchWrapper86_copies661 a h).2.2.2.2.2.2.2.2.1
  have c21161 := (publicBatchWrapper86_copies661 a h).2.2.2.2.2.2.2.2.2.1
  have e_330_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row330 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_330_12
  simp only [← c21159, ← c21160, ← c21161] at e_330_12
  have hr := e_330_12
  linear_combination hr

theorem publicBatchWrapper86_f6256 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 330 55) = a (.wire 23 27) * a (.virt 4467) := by
  have c21162 := (publicBatchWrapper86_copies661 a h).2.2.2.2.2.2.2.2.2.2.1
  have c21163 := (publicBatchWrapper86_copies661 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c21164 := (publicBatchWrapper86_copies661 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_330_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row330 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_330_13
  simp only [← c21162, ← c21163, ← c21164] at e_330_13
  have hr := e_330_13
  linear_combination hr

theorem publicBatchWrapper86_f6257 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 330 59) = a (.wire 23 27) * a (.virt 4468) := by
  have c21165 := (publicBatchWrapper86_copies661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21166 := (publicBatchWrapper86_copies661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21167 := (publicBatchWrapper86_copies661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_330_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row330 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_330_14
  simp only [← c21165, ← c21166, ← c21167] at e_330_14
  have hr := e_330_14
  linear_combination hr

theorem publicBatchWrapper86_f6258 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 330 63) = a (.wire 23 27) * a (.virt 4469) := by
  have c21168 := (publicBatchWrapper86_copies661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21169 := (publicBatchWrapper86_copies661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21170 := (publicBatchWrapper86_copies661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_330_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row330 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_330_15
  simp only [← c21168, ← c21169, ← c21170] at e_330_15
  have hr := e_330_15
  linear_combination hr

theorem publicBatchWrapper86_f6259 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 330 67) = a (.wire 23 27) * a (.virt 4470) := by
  have c21171 := (publicBatchWrapper86_copies661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21172 := (publicBatchWrapper86_copies661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21173 := (publicBatchWrapper86_copies661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_330_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row330 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_330_16
  simp only [← c21171, ← c21172, ← c21173] at e_330_16
  have hr := e_330_16
  linear_combination hr

theorem publicBatchWrapper86_f6260 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 330 71) = a (.wire 23 27) * a (.virt 4471) := by
  have c21174 := (publicBatchWrapper86_copies661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21175 := (publicBatchWrapper86_copies661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21176 := (publicBatchWrapper86_copies661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_330_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row330 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_330_17
  simp only [← c21174, ← c21175, ← c21176] at e_330_17
  have hr := e_330_17
  linear_combination hr

theorem publicBatchWrapper86_f6261 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 330 75) = a (.wire 23 27) * a (.virt 4472) := by
  have c21177 := (publicBatchWrapper86_copies661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21178 := (publicBatchWrapper86_copies661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21179 := (publicBatchWrapper86_copies661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_330_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row330 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_330_18
  simp only [← c21177, ← c21178, ← c21179] at e_330_18
  have hr := e_330_18
  linear_combination hr

theorem publicBatchWrapper86_f6262 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 330 79) = a (.wire 23 27) * a (.virt 4473) := by
  have c21180 := (publicBatchWrapper86_copies661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21181 := (publicBatchWrapper86_copies661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21182 := (publicBatchWrapper86_copies661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_330_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row330 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_330_19
  simp only [← c21180, ← c21181, ← c21182] at e_330_19
  have hr := e_330_19
  linear_combination hr

theorem publicBatchWrapper86_f6263 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 331 3) = a (.wire 23 27) * a (.virt 4474) := by
  have c21183 := (publicBatchWrapper86_copies661 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c21184 := (publicBatchWrapper86_copies662 a h).1
  have c21185 := (publicBatchWrapper86_copies662 a h).2.1
  have e_331_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row331 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_331_0
  simp only [← c21183, ← c21184, ← c21185] at e_331_0
  have hr := e_331_0
  linear_combination hr

theorem publicBatchWrapper86_f6264 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 331 7) = a (.wire 23 27) * a (.virt 4475) := by
  have c21186 := (publicBatchWrapper86_copies662 a h).2.2.1
  have c21187 := (publicBatchWrapper86_copies662 a h).2.2.2.1
  have c21188 := (publicBatchWrapper86_copies662 a h).2.2.2.2.1
  have e_331_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row331 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_331_1
  simp only [← c21186, ← c21187, ← c21188] at e_331_1
  have hr := e_331_1
  linear_combination hr

theorem publicBatchWrapper86_f6265 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 331 11) = a (.wire 23 27) * a (.virt 4476) := by
  have c21189 := (publicBatchWrapper86_copies662 a h).2.2.2.2.2.1
  have c21190 := (publicBatchWrapper86_copies662 a h).2.2.2.2.2.2.1
  have c21191 := (publicBatchWrapper86_copies662 a h).2.2.2.2.2.2.2.1
  have e_331_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row331 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_331_2
  simp only [← c21189, ← c21190, ← c21191] at e_331_2
  have hr := e_331_2
  linear_combination hr

theorem publicBatchWrapper86_f6266 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 331 15) = a (.wire 23 27) * a (.virt 4477) := by
  have c21192 := (publicBatchWrapper86_copies662 a h).2.2.2.2.2.2.2.2.1
  have c21193 := (publicBatchWrapper86_copies662 a h).2.2.2.2.2.2.2.2.2.1
  have c21194 := (publicBatchWrapper86_copies662 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_331_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row331 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_331_3
  simp only [← c21192, ← c21193, ← c21194] at e_331_3
  have hr := e_331_3
  linear_combination hr

theorem publicBatchWrapper86_f6267 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 331 19) = a (.wire 23 27) * a (.virt 4478) := by
  have c21195 := (publicBatchWrapper86_copies662 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c21196 := (publicBatchWrapper86_copies662 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21197 := (publicBatchWrapper86_copies662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_331_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row331 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_331_4
  simp only [← c21195, ← c21196, ← c21197] at e_331_4
  have hr := e_331_4
  linear_combination hr

theorem publicBatchWrapper86_f6268 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 331 23) = a (.wire 23 27) * a (.virt 4479) := by
  have c21198 := (publicBatchWrapper86_copies662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21199 := (publicBatchWrapper86_copies662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21200 := (publicBatchWrapper86_copies662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_331_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row331 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_331_5
  simp only [← c21198, ← c21199, ← c21200] at e_331_5
  have hr := e_331_5
  linear_combination hr

theorem publicBatchWrapper86_f6269 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 331 27) = a (.wire 23 27) * a (.virt 4480) := by
  have c21201 := (publicBatchWrapper86_copies662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21202 := (publicBatchWrapper86_copies662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21203 := (publicBatchWrapper86_copies662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_331_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row331 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_331_6
  simp only [← c21201, ← c21202, ← c21203] at e_331_6
  have hr := e_331_6
  linear_combination hr

theorem publicBatchWrapper86_f6270 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 331 31) = a (.wire 23 27) * a (.virt 4481) := by
  have c21204 := (publicBatchWrapper86_copies662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21205 := (publicBatchWrapper86_copies662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21206 := (publicBatchWrapper86_copies662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_331_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row331 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_331_7
  simp only [← c21204, ← c21205, ← c21206] at e_331_7
  have hr := e_331_7
  linear_combination hr

theorem publicBatchWrapper86_f6271 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 331 35) = a (.wire 23 27) * a (.virt 4482) := by
  have c21207 := (publicBatchWrapper86_copies662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21208 := (publicBatchWrapper86_copies662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21209 := (publicBatchWrapper86_copies662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_331_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row331 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_331_8
  simp only [← c21207, ← c21208, ← c21209] at e_331_8
  have hr := e_331_8
  linear_combination hr

theorem publicBatchWrapper86_f6272 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 331 39) = a (.wire 23 27) * a (.virt 4483) := by
  have c21210 := (publicBatchWrapper86_copies662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21211 := (publicBatchWrapper86_copies662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21212 := (publicBatchWrapper86_copies662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_331_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row331 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_331_9
  simp only [← c21210, ← c21211, ← c21212] at e_331_9
  have hr := e_331_9
  linear_combination hr

theorem publicBatchWrapper86_f6273 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 331 43) = a (.wire 23 27) * a (.virt 4484) := by
  have c21213 := (publicBatchWrapper86_copies662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21214 := (publicBatchWrapper86_copies662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21215 := (publicBatchWrapper86_copies662 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_331_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row331 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_331_10
  simp only [← c21213, ← c21214, ← c21215] at e_331_10
  have hr := e_331_10
  linear_combination hr

theorem publicBatchWrapper86_f6274 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 331 47) = a (.wire 23 27) * a (.virt 4485) := by
  have c21216 := (publicBatchWrapper86_copies663 a h).1
  have c21217 := (publicBatchWrapper86_copies663 a h).2.1
  have c21218 := (publicBatchWrapper86_copies663 a h).2.2.1
  have e_331_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row331 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_331_11
  simp only [← c21216, ← c21217, ← c21218] at e_331_11
  have hr := e_331_11
  linear_combination hr

theorem publicBatchWrapper86_f6275 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 331 51) = a (.wire 23 27) * a (.virt 4486) := by
  have c21219 := (publicBatchWrapper86_copies663 a h).2.2.2.1
  have c21220 := (publicBatchWrapper86_copies663 a h).2.2.2.2.1
  have c21221 := (publicBatchWrapper86_copies663 a h).2.2.2.2.2.1
  have e_331_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row331 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_331_12
  simp only [← c21219, ← c21220, ← c21221] at e_331_12
  have hr := e_331_12
  linear_combination hr

theorem publicBatchWrapper86_f6276 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 331 55) = a (.wire 23 27) * a (.virt 4487) := by
  have c21222 := (publicBatchWrapper86_copies663 a h).2.2.2.2.2.2.1
  have c21223 := (publicBatchWrapper86_copies663 a h).2.2.2.2.2.2.2.1
  have c21224 := (publicBatchWrapper86_copies663 a h).2.2.2.2.2.2.2.2.1
  have e_331_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row331 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_331_13
  simp only [← c21222, ← c21223, ← c21224] at e_331_13
  have hr := e_331_13
  linear_combination hr

theorem publicBatchWrapper86_f6277 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 331 59) = a (.wire 23 27) * a (.virt 4488) := by
  have c21225 := (publicBatchWrapper86_copies663 a h).2.2.2.2.2.2.2.2.2.1
  have c21226 := (publicBatchWrapper86_copies663 a h).2.2.2.2.2.2.2.2.2.2.1
  have c21227 := (publicBatchWrapper86_copies663 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_331_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row331 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_331_14
  simp only [← c21225, ← c21226, ← c21227] at e_331_14
  have hr := e_331_14
  linear_combination hr

theorem publicBatchWrapper86_f6278 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 331 63) = a (.wire 23 27) * a (.virt 4489) := by
  have c21228 := (publicBatchWrapper86_copies663 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21229 := (publicBatchWrapper86_copies663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21230 := (publicBatchWrapper86_copies663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_331_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row331 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_331_15
  simp only [← c21228, ← c21229, ← c21230] at e_331_15
  have hr := e_331_15
  linear_combination hr

theorem publicBatchWrapper86_f6279 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 331 67) = a (.wire 23 27) * a (.virt 4490) := by
  have c21231 := (publicBatchWrapper86_copies663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21232 := (publicBatchWrapper86_copies663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21233 := (publicBatchWrapper86_copies663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_331_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row331 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_331_16
  simp only [← c21231, ← c21232, ← c21233] at e_331_16
  have hr := e_331_16
  linear_combination hr

theorem publicBatchWrapper86_f6280 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 331 71) = a (.wire 23 27) * a (.virt 4491) := by
  have c21234 := (publicBatchWrapper86_copies663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21235 := (publicBatchWrapper86_copies663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21236 := (publicBatchWrapper86_copies663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_331_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row331 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_331_17
  simp only [← c21234, ← c21235, ← c21236] at e_331_17
  have hr := e_331_17
  linear_combination hr

theorem publicBatchWrapper86_f6281 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 331 75) = a (.wire 23 27) * a (.virt 4492) := by
  have c21237 := (publicBatchWrapper86_copies663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21238 := (publicBatchWrapper86_copies663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21239 := (publicBatchWrapper86_copies663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_331_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row331 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_331_18
  simp only [← c21237, ← c21238, ← c21239] at e_331_18
  have hr := e_331_18
  linear_combination hr

theorem publicBatchWrapper86_f6282 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 331 79) = a (.wire 23 27) * a (.virt 4493) := by
  have c21240 := (publicBatchWrapper86_copies663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21241 := (publicBatchWrapper86_copies663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21242 := (publicBatchWrapper86_copies663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_331_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row331 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_331_19
  simp only [← c21240, ← c21241, ← c21242] at e_331_19
  have hr := e_331_19
  linear_combination hr

theorem publicBatchWrapper86_f6283 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 332 3) = a (.wire 23 27) * a (.virt 4494) := by
  have c21243 := (publicBatchWrapper86_copies663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21244 := (publicBatchWrapper86_copies663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21245 := (publicBatchWrapper86_copies663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_332_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row332 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_332_0
  simp only [← c21243, ← c21244, ← c21245] at e_332_0
  have hr := e_332_0
  linear_combination hr

theorem publicBatchWrapper86_f6284 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 332 7) = a (.wire 23 27) * a (.virt 4495) := by
  have c21246 := (publicBatchWrapper86_copies663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21247 := (publicBatchWrapper86_copies663 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c21248 := (publicBatchWrapper86_copies664 a h).1
  have e_332_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row332 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_332_1
  simp only [← c21246, ← c21247, ← c21248] at e_332_1
  have hr := e_332_1
  linear_combination hr

theorem publicBatchWrapper86_f6285 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 332 11) = a (.wire 23 27) * a (.virt 4496) := by
  have c21249 := (publicBatchWrapper86_copies664 a h).2.1
  have c21250 := (publicBatchWrapper86_copies664 a h).2.2.1
  have c21251 := (publicBatchWrapper86_copies664 a h).2.2.2.1
  have e_332_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row332 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_332_2
  simp only [← c21249, ← c21250, ← c21251] at e_332_2
  have hr := e_332_2
  linear_combination hr

theorem publicBatchWrapper86_f6286 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 332 15) = a (.wire 23 27) * a (.virt 4497) := by
  have c21252 := (publicBatchWrapper86_copies664 a h).2.2.2.2.1
  have c21253 := (publicBatchWrapper86_copies664 a h).2.2.2.2.2.1
  have c21254 := (publicBatchWrapper86_copies664 a h).2.2.2.2.2.2.1
  have e_332_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row332 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_332_3
  simp only [← c21252, ← c21253, ← c21254] at e_332_3
  have hr := e_332_3
  linear_combination hr

theorem publicBatchWrapper86_f6287 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 332 19) = a (.wire 23 27) * a (.virt 4498) := by
  have c21255 := (publicBatchWrapper86_copies664 a h).2.2.2.2.2.2.2.1
  have c21256 := (publicBatchWrapper86_copies664 a h).2.2.2.2.2.2.2.2.1
  have c21257 := (publicBatchWrapper86_copies664 a h).2.2.2.2.2.2.2.2.2.1
  have e_332_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row332 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_332_4
  simp only [← c21255, ← c21256, ← c21257] at e_332_4
  have hr := e_332_4
  linear_combination hr

theorem publicBatchWrapper86_f6288 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 332 23) = a (.wire 23 27) * a (.virt 4499) := by
  have c21258 := (publicBatchWrapper86_copies664 a h).2.2.2.2.2.2.2.2.2.2.1
  have c21259 := (publicBatchWrapper86_copies664 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c21260 := (publicBatchWrapper86_copies664 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_332_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row332 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_332_5
  simp only [← c21258, ← c21259, ← c21260] at e_332_5
  have hr := e_332_5
  linear_combination hr

theorem publicBatchWrapper86_f6289 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 332 27) = a (.wire 23 27) * a (.virt 4500) := by
  have c21261 := (publicBatchWrapper86_copies664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21262 := (publicBatchWrapper86_copies664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21263 := (publicBatchWrapper86_copies664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_332_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row332 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_332_6
  simp only [← c21261, ← c21262, ← c21263] at e_332_6
  have hr := e_332_6
  linear_combination hr

theorem publicBatchWrapper86_f6290 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 332 31) = a (.wire 23 27) * a (.virt 4501) := by
  have c21264 := (publicBatchWrapper86_copies664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21265 := (publicBatchWrapper86_copies664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21266 := (publicBatchWrapper86_copies664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_332_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row332 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_332_7
  simp only [← c21264, ← c21265, ← c21266] at e_332_7
  have hr := e_332_7
  linear_combination hr

theorem publicBatchWrapper86_f6291 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 332 35) = a (.wire 23 27) * a (.virt 4502) := by
  have c21267 := (publicBatchWrapper86_copies664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21268 := (publicBatchWrapper86_copies664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21269 := (publicBatchWrapper86_copies664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_332_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row332 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_332_8
  simp only [← c21267, ← c21268, ← c21269] at e_332_8
  have hr := e_332_8
  linear_combination hr

theorem publicBatchWrapper86_f6292 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 332 39) = a (.wire 23 27) * a (.virt 4503) := by
  have c21270 := (publicBatchWrapper86_copies664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21271 := (publicBatchWrapper86_copies664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21272 := (publicBatchWrapper86_copies664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_332_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row332 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_332_9
  simp only [← c21270, ← c21271, ← c21272] at e_332_9
  have hr := e_332_9
  linear_combination hr

theorem publicBatchWrapper86_f6293 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 332 43) = a (.wire 23 27) * a (.virt 4504) := by
  have c21273 := (publicBatchWrapper86_copies664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21274 := (publicBatchWrapper86_copies664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21275 := (publicBatchWrapper86_copies664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_332_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row332 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_332_10
  simp only [← c21273, ← c21274, ← c21275] at e_332_10
  have hr := e_332_10
  linear_combination hr

theorem publicBatchWrapper86_f6294 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 332 47) = a (.wire 23 27) * a (.virt 4505) := by
  have c21276 := (publicBatchWrapper86_copies664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21277 := (publicBatchWrapper86_copies664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21278 := (publicBatchWrapper86_copies664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_332_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row332 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_332_11
  simp only [← c21276, ← c21277, ← c21278] at e_332_11
  have hr := e_332_11
  linear_combination hr

theorem publicBatchWrapper86_f6295 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 332 51) = a (.wire 23 27) * a (.virt 4506) := by
  have c21279 := (publicBatchWrapper86_copies664 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c21280 := (publicBatchWrapper86_copies665 a h).1
  have c21281 := (publicBatchWrapper86_copies665 a h).2.1
  have e_332_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row332 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_332_12
  simp only [← c21279, ← c21280, ← c21281] at e_332_12
  have hr := e_332_12
  linear_combination hr

theorem publicBatchWrapper86_f6296 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 332 55) = a (.wire 23 27) * a (.virt 4507) := by
  have c21282 := (publicBatchWrapper86_copies665 a h).2.2.1
  have c21283 := (publicBatchWrapper86_copies665 a h).2.2.2.1
  have c21284 := (publicBatchWrapper86_copies665 a h).2.2.2.2.1
  have e_332_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row332 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_332_13
  simp only [← c21282, ← c21283, ← c21284] at e_332_13
  have hr := e_332_13
  linear_combination hr

theorem publicBatchWrapper86_f6297 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 332 59) = a (.wire 23 27) * a (.virt 4508) := by
  have c21285 := (publicBatchWrapper86_copies665 a h).2.2.2.2.2.1
  have c21286 := (publicBatchWrapper86_copies665 a h).2.2.2.2.2.2.1
  have c21287 := (publicBatchWrapper86_copies665 a h).2.2.2.2.2.2.2.1
  have e_332_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row332 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_332_14
  simp only [← c21285, ← c21286, ← c21287] at e_332_14
  have hr := e_332_14
  linear_combination hr

theorem publicBatchWrapper86_f6298 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 332 63) = a (.wire 23 27) * a (.virt 4509) := by
  have c21288 := (publicBatchWrapper86_copies665 a h).2.2.2.2.2.2.2.2.1
  have c21289 := (publicBatchWrapper86_copies665 a h).2.2.2.2.2.2.2.2.2.1
  have c21290 := (publicBatchWrapper86_copies665 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_332_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row332 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_332_15
  simp only [← c21288, ← c21289, ← c21290] at e_332_15
  have hr := e_332_15
  linear_combination hr

theorem publicBatchWrapper86_f6299 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 332 67) = a (.wire 23 27) * a (.virt 4510) := by
  have c21291 := (publicBatchWrapper86_copies665 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c21292 := (publicBatchWrapper86_copies665 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21293 := (publicBatchWrapper86_copies665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_332_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row332 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_332_16
  simp only [← c21291, ← c21292, ← c21293] at e_332_16
  have hr := e_332_16
  linear_combination hr

theorem publicBatchWrapper86_f6300 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 332 71) = a (.wire 23 27) * a (.virt 4511) := by
  have c21294 := (publicBatchWrapper86_copies665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21295 := (publicBatchWrapper86_copies665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21296 := (publicBatchWrapper86_copies665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_332_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row332 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_332_17
  simp only [← c21294, ← c21295, ← c21296] at e_332_17
  have hr := e_332_17
  linear_combination hr

theorem publicBatchWrapper86_f6301 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 332 75) = a (.wire 23 27) * a (.virt 4512) := by
  have c21297 := (publicBatchWrapper86_copies665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21298 := (publicBatchWrapper86_copies665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21299 := (publicBatchWrapper86_copies665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_332_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row332 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_332_18
  simp only [← c21297, ← c21298, ← c21299] at e_332_18
  have hr := e_332_18
  linear_combination hr

theorem publicBatchWrapper86_f6302 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 332 79) = a (.wire 23 27) * a (.virt 4513) := by
  have c21300 := (publicBatchWrapper86_copies665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21301 := (publicBatchWrapper86_copies665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21302 := (publicBatchWrapper86_copies665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_332_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row332 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_332_19
  simp only [← c21300, ← c21301, ← c21302] at e_332_19
  have hr := e_332_19
  linear_combination hr

theorem publicBatchWrapper86_f6303 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 333 3) = a (.wire 23 27) * a (.virt 4514) := by
  have c21303 := (publicBatchWrapper86_copies665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21304 := (publicBatchWrapper86_copies665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21305 := (publicBatchWrapper86_copies665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_333_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row333 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_333_0
  simp only [← c21303, ← c21304, ← c21305] at e_333_0
  have hr := e_333_0
  linear_combination hr

theorem publicBatchWrapper86_f6304 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 333 7) = a (.wire 23 27) * a (.virt 4515) := by
  have c21306 := (publicBatchWrapper86_copies665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21307 := (publicBatchWrapper86_copies665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21308 := (publicBatchWrapper86_copies665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_333_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row333 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_333_1
  simp only [← c21306, ← c21307, ← c21308] at e_333_1
  have hr := e_333_1
  linear_combination hr

theorem publicBatchWrapper86_f6305 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 333 11) = a (.wire 23 27) * a (.virt 4516) := by
  have c21309 := (publicBatchWrapper86_copies665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21310 := (publicBatchWrapper86_copies665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21311 := (publicBatchWrapper86_copies665 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_333_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row333 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_333_2
  simp only [← c21309, ← c21310, ← c21311] at e_333_2
  have hr := e_333_2
  linear_combination hr

theorem publicBatchWrapper86_f6306 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 333 15) = a (.wire 23 27) * a (.virt 4517) := by
  have c21312 := (publicBatchWrapper86_copies666 a h).1
  have c21313 := (publicBatchWrapper86_copies666 a h).2.1
  have c21314 := (publicBatchWrapper86_copies666 a h).2.2.1
  have e_333_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row333 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_333_3
  simp only [← c21312, ← c21313, ← c21314] at e_333_3
  have hr := e_333_3
  linear_combination hr

theorem publicBatchWrapper86_f6307 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 333 19) = a (.wire 23 27) * a (.virt 4518) := by
  have c21315 := (publicBatchWrapper86_copies666 a h).2.2.2.1
  have c21316 := (publicBatchWrapper86_copies666 a h).2.2.2.2.1
  have c21317 := (publicBatchWrapper86_copies666 a h).2.2.2.2.2.1
  have e_333_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row333 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_333_4
  simp only [← c21315, ← c21316, ← c21317] at e_333_4
  have hr := e_333_4
  linear_combination hr

theorem publicBatchWrapper86_f6308 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 333 23) = a (.wire 23 27) * a (.virt 4519) := by
  have c21318 := (publicBatchWrapper86_copies666 a h).2.2.2.2.2.2.1
  have c21319 := (publicBatchWrapper86_copies666 a h).2.2.2.2.2.2.2.1
  have c21320 := (publicBatchWrapper86_copies666 a h).2.2.2.2.2.2.2.2.1
  have e_333_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row333 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_333_5
  simp only [← c21318, ← c21319, ← c21320] at e_333_5
  have hr := e_333_5
  linear_combination hr

theorem publicBatchWrapper86_f6309 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 333 27) = a (.wire 23 27) * a (.virt 4520) := by
  have c21321 := (publicBatchWrapper86_copies666 a h).2.2.2.2.2.2.2.2.2.1
  have c21322 := (publicBatchWrapper86_copies666 a h).2.2.2.2.2.2.2.2.2.2.1
  have c21323 := (publicBatchWrapper86_copies666 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_333_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row333 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_333_6
  simp only [← c21321, ← c21322, ← c21323] at e_333_6
  have hr := e_333_6
  linear_combination hr

theorem publicBatchWrapper86_f6310 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 333 31) = a (.wire 23 27) * a (.virt 4521) := by
  have c21324 := (publicBatchWrapper86_copies666 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21325 := (publicBatchWrapper86_copies666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21326 := (publicBatchWrapper86_copies666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_333_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row333 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_333_7
  simp only [← c21324, ← c21325, ← c21326] at e_333_7
  have hr := e_333_7
  linear_combination hr

theorem publicBatchWrapper86_f6311 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 333 35) = a (.wire 23 27) * a (.virt 4522) := by
  have c21327 := (publicBatchWrapper86_copies666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21328 := (publicBatchWrapper86_copies666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21329 := (publicBatchWrapper86_copies666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_333_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row333 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_333_8
  simp only [← c21327, ← c21328, ← c21329] at e_333_8
  have hr := e_333_8
  linear_combination hr

theorem publicBatchWrapper86_f6312 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 333 39) = a (.wire 23 27) * a (.virt 4523) := by
  have c21330 := (publicBatchWrapper86_copies666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21331 := (publicBatchWrapper86_copies666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21332 := (publicBatchWrapper86_copies666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_333_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row333 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_333_9
  simp only [← c21330, ← c21331, ← c21332] at e_333_9
  have hr := e_333_9
  linear_combination hr

theorem publicBatchWrapper86_f6313 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 333 43) = a (.wire 23 27) * a (.virt 4524) := by
  have c21333 := (publicBatchWrapper86_copies666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21334 := (publicBatchWrapper86_copies666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21335 := (publicBatchWrapper86_copies666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_333_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row333 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_333_10
  simp only [← c21333, ← c21334, ← c21335] at e_333_10
  have hr := e_333_10
  linear_combination hr

theorem publicBatchWrapper86_f6314 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 333 47) = a (.wire 23 27) * a (.virt 4525) := by
  have c21336 := (publicBatchWrapper86_copies666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21337 := (publicBatchWrapper86_copies666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21338 := (publicBatchWrapper86_copies666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_333_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row333 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_333_11
  simp only [← c21336, ← c21337, ← c21338] at e_333_11
  have hr := e_333_11
  linear_combination hr

theorem publicBatchWrapper86_f6315 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 333 51) = a (.wire 23 27) * a (.virt 4526) := by
  have c21339 := (publicBatchWrapper86_copies666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21340 := (publicBatchWrapper86_copies666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21341 := (publicBatchWrapper86_copies666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_333_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row333 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_333_12
  simp only [← c21339, ← c21340, ← c21341] at e_333_12
  have hr := e_333_12
  linear_combination hr

theorem publicBatchWrapper86_f6316 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 333 55) = a (.wire 23 27) * a (.virt 4527) := by
  have c21342 := (publicBatchWrapper86_copies666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21343 := (publicBatchWrapper86_copies666 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c21344 := (publicBatchWrapper86_copies667 a h).1
  have e_333_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row333 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_333_13
  simp only [← c21342, ← c21343, ← c21344] at e_333_13
  have hr := e_333_13
  linear_combination hr

theorem publicBatchWrapper86_f6317 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 333 59) = a (.wire 23 27) * a (.virt 4528) := by
  have c21345 := (publicBatchWrapper86_copies667 a h).2.1
  have c21346 := (publicBatchWrapper86_copies667 a h).2.2.1
  have c21347 := (publicBatchWrapper86_copies667 a h).2.2.2.1
  have e_333_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row333 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_333_14
  simp only [← c21345, ← c21346, ← c21347] at e_333_14
  have hr := e_333_14
  linear_combination hr

theorem publicBatchWrapper86_f6318 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 333 63) = a (.wire 23 27) * a (.virt 4529) := by
  have c21348 := (publicBatchWrapper86_copies667 a h).2.2.2.2.1
  have c21349 := (publicBatchWrapper86_copies667 a h).2.2.2.2.2.1
  have c21350 := (publicBatchWrapper86_copies667 a h).2.2.2.2.2.2.1
  have e_333_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row333 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_333_15
  simp only [← c21348, ← c21349, ← c21350] at e_333_15
  have hr := e_333_15
  linear_combination hr

theorem publicBatchWrapper86_f6319 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 333 67) = a (.wire 23 27) * a (.virt 4530) := by
  have c21351 := (publicBatchWrapper86_copies667 a h).2.2.2.2.2.2.2.1
  have c21352 := (publicBatchWrapper86_copies667 a h).2.2.2.2.2.2.2.2.1
  have c21353 := (publicBatchWrapper86_copies667 a h).2.2.2.2.2.2.2.2.2.1
  have e_333_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row333 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_333_16
  simp only [← c21351, ← c21352, ← c21353] at e_333_16
  have hr := e_333_16
  linear_combination hr

theorem publicBatchWrapper86_f6320 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 333 71) = a (.wire 23 27) * a (.virt 4531) := by
  have c21354 := (publicBatchWrapper86_copies667 a h).2.2.2.2.2.2.2.2.2.2.1
  have c21355 := (publicBatchWrapper86_copies667 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c21356 := (publicBatchWrapper86_copies667 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_333_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row333 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_333_17
  simp only [← c21354, ← c21355, ← c21356] at e_333_17
  have hr := e_333_17
  linear_combination hr

theorem publicBatchWrapper86_f6321 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 333 75) = a (.wire 23 27) * a (.virt 4532) := by
  have c21357 := (publicBatchWrapper86_copies667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21358 := (publicBatchWrapper86_copies667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21359 := (publicBatchWrapper86_copies667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_333_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row333 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_333_18
  simp only [← c21357, ← c21358, ← c21359] at e_333_18
  have hr := e_333_18
  linear_combination hr

theorem publicBatchWrapper86_f6322 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 333 79) = a (.wire 23 27) * a (.virt 4533) := by
  have c21360 := (publicBatchWrapper86_copies667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21361 := (publicBatchWrapper86_copies667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21362 := (publicBatchWrapper86_copies667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_333_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row333 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_333_19
  simp only [← c21360, ← c21361, ← c21362] at e_333_19
  have hr := e_333_19
  linear_combination hr

theorem publicBatchWrapper86_f6323 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 334 3) = a (.wire 23 27) * a (.virt 4534) := by
  have c21363 := (publicBatchWrapper86_copies667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21364 := (publicBatchWrapper86_copies667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21365 := (publicBatchWrapper86_copies667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_334_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row334 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_334_0
  simp only [← c21363, ← c21364, ← c21365] at e_334_0
  have hr := e_334_0
  linear_combination hr

theorem publicBatchWrapper86_f6324 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 334 7) = a (.wire 23 27) * a (.virt 4535) := by
  have c21366 := (publicBatchWrapper86_copies667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21367 := (publicBatchWrapper86_copies667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21368 := (publicBatchWrapper86_copies667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_334_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row334 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_334_1
  simp only [← c21366, ← c21367, ← c21368] at e_334_1
  have hr := e_334_1
  linear_combination hr

theorem publicBatchWrapper86_f6325 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 334 11) = a (.wire 23 27) * a (.virt 4536) := by
  have c21369 := (publicBatchWrapper86_copies667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21370 := (publicBatchWrapper86_copies667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21371 := (publicBatchWrapper86_copies667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_334_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row334 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_334_2
  simp only [← c21369, ← c21370, ← c21371] at e_334_2
  have hr := e_334_2
  linear_combination hr

theorem publicBatchWrapper86_f6326 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 334 15) = a (.wire 23 27) * a (.virt 4537) := by
  have c21372 := (publicBatchWrapper86_copies667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21373 := (publicBatchWrapper86_copies667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21374 := (publicBatchWrapper86_copies667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_334_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row334 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_334_3
  simp only [← c21372, ← c21373, ← c21374] at e_334_3
  have hr := e_334_3
  linear_combination hr

theorem publicBatchWrapper86_f6327 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 334 19) = a (.wire 23 27) * a (.virt 4538) := by
  have c21375 := (publicBatchWrapper86_copies667 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c21376 := (publicBatchWrapper86_copies668 a h).1
  have c21377 := (publicBatchWrapper86_copies668 a h).2.1
  have e_334_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row334 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_334_4
  simp only [← c21375, ← c21376, ← c21377] at e_334_4
  have hr := e_334_4
  linear_combination hr

theorem publicBatchWrapper86_f6328 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 334 23) = a (.wire 23 27) * a (.virt 4539) := by
  have c21378 := (publicBatchWrapper86_copies668 a h).2.2.1
  have c21379 := (publicBatchWrapper86_copies668 a h).2.2.2.1
  have c21380 := (publicBatchWrapper86_copies668 a h).2.2.2.2.1
  have e_334_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row334 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_334_5
  simp only [← c21378, ← c21379, ← c21380] at e_334_5
  have hr := e_334_5
  linear_combination hr

theorem publicBatchWrapper86_f6329 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 334 27) = a (.wire 23 27) * a (.virt 4540) := by
  have c21381 := (publicBatchWrapper86_copies668 a h).2.2.2.2.2.1
  have c21382 := (publicBatchWrapper86_copies668 a h).2.2.2.2.2.2.1
  have c21383 := (publicBatchWrapper86_copies668 a h).2.2.2.2.2.2.2.1
  have e_334_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row334 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_334_6
  simp only [← c21381, ← c21382, ← c21383] at e_334_6
  have hr := e_334_6
  linear_combination hr

theorem publicBatchWrapper86_f6330 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 334 31) = a (.wire 23 27) * a (.virt 4541) := by
  have c21384 := (publicBatchWrapper86_copies668 a h).2.2.2.2.2.2.2.2.1
  have c21385 := (publicBatchWrapper86_copies668 a h).2.2.2.2.2.2.2.2.2.1
  have c21386 := (publicBatchWrapper86_copies668 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_334_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row334 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_334_7
  simp only [← c21384, ← c21385, ← c21386] at e_334_7
  have hr := e_334_7
  linear_combination hr

theorem publicBatchWrapper86_f6331 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 334 35) = a (.wire 23 27) * a (.virt 4542) := by
  have c21387 := (publicBatchWrapper86_copies668 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c21388 := (publicBatchWrapper86_copies668 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21389 := (publicBatchWrapper86_copies668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_334_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row334 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_334_8
  simp only [← c21387, ← c21388, ← c21389] at e_334_8
  have hr := e_334_8
  linear_combination hr

theorem publicBatchWrapper86_f6332 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 334 39) = a (.wire 23 27) * a (.virt 4543) := by
  have c21390 := (publicBatchWrapper86_copies668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21391 := (publicBatchWrapper86_copies668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21392 := (publicBatchWrapper86_copies668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_334_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row334 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_334_9
  simp only [← c21390, ← c21391, ← c21392] at e_334_9
  have hr := e_334_9
  linear_combination hr

theorem publicBatchWrapper86_f6333 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 334 43) = a (.wire 23 27) * a (.virt 4544) := by
  have c21393 := (publicBatchWrapper86_copies668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21394 := (publicBatchWrapper86_copies668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21395 := (publicBatchWrapper86_copies668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_334_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row334 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_334_10
  simp only [← c21393, ← c21394, ← c21395] at e_334_10
  have hr := e_334_10
  linear_combination hr

theorem publicBatchWrapper86_f6334 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 334 47) = a (.wire 23 27) * a (.virt 4545) := by
  have c21396 := (publicBatchWrapper86_copies668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21397 := (publicBatchWrapper86_copies668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21398 := (publicBatchWrapper86_copies668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_334_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row334 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_334_11
  simp only [← c21396, ← c21397, ← c21398] at e_334_11
  have hr := e_334_11
  linear_combination hr

theorem publicBatchWrapper86_f6335 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 334 51) = a (.wire 23 27) * a (.virt 4546) := by
  have c21399 := (publicBatchWrapper86_copies668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21400 := (publicBatchWrapper86_copies668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21401 := (publicBatchWrapper86_copies668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_334_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row334 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_334_12
  simp only [← c21399, ← c21400, ← c21401] at e_334_12
  have hr := e_334_12
  linear_combination hr

theorem publicBatchWrapper86_f6336 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 334 55) = a (.wire 23 27) * a (.virt 4547) := by
  have c21402 := (publicBatchWrapper86_copies668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21403 := (publicBatchWrapper86_copies668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21404 := (publicBatchWrapper86_copies668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_334_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row334 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_334_13
  simp only [← c21402, ← c21403, ← c21404] at e_334_13
  have hr := e_334_13
  linear_combination hr

theorem publicBatchWrapper86_f6337 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 334 59) = a (.wire 23 27) * a (.virt 4548) := by
  have c21405 := (publicBatchWrapper86_copies668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21406 := (publicBatchWrapper86_copies668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21407 := (publicBatchWrapper86_copies668 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_334_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row334 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_334_14
  simp only [← c21405, ← c21406, ← c21407] at e_334_14
  have hr := e_334_14
  linear_combination hr

theorem publicBatchWrapper86_f6338 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 334 63) = a (.wire 23 27) * a (.virt 4549) := by
  have c21408 := (publicBatchWrapper86_copies669 a h).1
  have c21409 := (publicBatchWrapper86_copies669 a h).2.1
  have c21410 := (publicBatchWrapper86_copies669 a h).2.2.1
  have e_334_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row334 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_334_15
  simp only [← c21408, ← c21409, ← c21410] at e_334_15
  have hr := e_334_15
  linear_combination hr

theorem publicBatchWrapper86_f6339 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 334 67) = a (.wire 23 27) * a (.virt 4550) := by
  have c21411 := (publicBatchWrapper86_copies669 a h).2.2.2.1
  have c21412 := (publicBatchWrapper86_copies669 a h).2.2.2.2.1
  have c21413 := (publicBatchWrapper86_copies669 a h).2.2.2.2.2.1
  have e_334_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row334 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_334_16
  simp only [← c21411, ← c21412, ← c21413] at e_334_16
  have hr := e_334_16
  linear_combination hr

theorem publicBatchWrapper86_f6340 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 334 71) = a (.wire 23 27) * a (.virt 4551) := by
  have c21414 := (publicBatchWrapper86_copies669 a h).2.2.2.2.2.2.1
  have c21415 := (publicBatchWrapper86_copies669 a h).2.2.2.2.2.2.2.1
  have c21416 := (publicBatchWrapper86_copies669 a h).2.2.2.2.2.2.2.2.1
  have e_334_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row334 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_334_17
  simp only [← c21414, ← c21415, ← c21416] at e_334_17
  have hr := e_334_17
  linear_combination hr

theorem publicBatchWrapper86_f6341 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 334 75) = a (.wire 23 27) * a (.virt 4552) := by
  have c21417 := (publicBatchWrapper86_copies669 a h).2.2.2.2.2.2.2.2.2.1
  have c21418 := (publicBatchWrapper86_copies669 a h).2.2.2.2.2.2.2.2.2.2.1
  have c21419 := (publicBatchWrapper86_copies669 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_334_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row334 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_334_18
  simp only [← c21417, ← c21418, ← c21419] at e_334_18
  have hr := e_334_18
  linear_combination hr

theorem publicBatchWrapper86_f6342 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 334 79) = a (.wire 23 27) * a (.virt 4553) := by
  have c21420 := (publicBatchWrapper86_copies669 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21421 := (publicBatchWrapper86_copies669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21422 := (publicBatchWrapper86_copies669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_334_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row334 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_334_19
  simp only [← c21420, ← c21421, ← c21422] at e_334_19
  have hr := e_334_19
  linear_combination hr

theorem publicBatchWrapper86_f6343 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 335 3) = a (.wire 23 27) * a (.virt 4554) := by
  have c21423 := (publicBatchWrapper86_copies669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21424 := (publicBatchWrapper86_copies669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21425 := (publicBatchWrapper86_copies669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_335_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row335 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_335_0
  simp only [← c21423, ← c21424, ← c21425] at e_335_0
  have hr := e_335_0
  linear_combination hr

theorem publicBatchWrapper86_f6344 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 335 7) = a (.wire 23 27) * a (.virt 4555) := by
  have c21426 := (publicBatchWrapper86_copies669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21427 := (publicBatchWrapper86_copies669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21428 := (publicBatchWrapper86_copies669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_335_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row335 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_335_1
  simp only [← c21426, ← c21427, ← c21428] at e_335_1
  have hr := e_335_1
  linear_combination hr

theorem publicBatchWrapper86_f6345 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 335 11) = a (.wire 23 27) * a (.virt 4556) := by
  have c21429 := (publicBatchWrapper86_copies669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21430 := (publicBatchWrapper86_copies669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21431 := (publicBatchWrapper86_copies669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_335_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row335 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_335_2
  simp only [← c21429, ← c21430, ← c21431] at e_335_2
  have hr := e_335_2
  linear_combination hr

theorem publicBatchWrapper86_f6346 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 335 15) = a (.wire 23 27) * a (.virt 4557) := by
  have c21432 := (publicBatchWrapper86_copies669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21433 := (publicBatchWrapper86_copies669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21434 := (publicBatchWrapper86_copies669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_335_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row335 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_335_3
  simp only [← c21432, ← c21433, ← c21434] at e_335_3
  have hr := e_335_3
  linear_combination hr

theorem publicBatchWrapper86_f6347 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 335 19) = a (.wire 23 27) * a (.virt 4558) := by
  have c21435 := (publicBatchWrapper86_copies669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21436 := (publicBatchWrapper86_copies669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21437 := (publicBatchWrapper86_copies669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_335_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row335 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_335_4
  simp only [← c21435, ← c21436, ← c21437] at e_335_4
  have hr := e_335_4
  linear_combination hr

theorem publicBatchWrapper86_f6348 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 335 23) = a (.wire 23 27) * a (.virt 4559) := by
  have c21438 := (publicBatchWrapper86_copies669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21439 := (publicBatchWrapper86_copies669 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c21440 := (publicBatchWrapper86_copies670 a h).1
  have e_335_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row335 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_335_5
  simp only [← c21438, ← c21439, ← c21440] at e_335_5
  have hr := e_335_5
  linear_combination hr

theorem publicBatchWrapper86_f6349 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 335 27) = a (.wire 23 27) * a (.virt 4560) := by
  have c21441 := (publicBatchWrapper86_copies670 a h).2.1
  have c21442 := (publicBatchWrapper86_copies670 a h).2.2.1
  have c21443 := (publicBatchWrapper86_copies670 a h).2.2.2.1
  have e_335_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row335 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_335_6
  simp only [← c21441, ← c21442, ← c21443] at e_335_6
  have hr := e_335_6
  linear_combination hr

theorem publicBatchWrapper86_f6350 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 335 31) = a (.wire 23 27) * a (.virt 4561) := by
  have c21444 := (publicBatchWrapper86_copies670 a h).2.2.2.2.1
  have c21445 := (publicBatchWrapper86_copies670 a h).2.2.2.2.2.1
  have c21446 := (publicBatchWrapper86_copies670 a h).2.2.2.2.2.2.1
  have e_335_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row335 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_335_7
  simp only [← c21444, ← c21445, ← c21446] at e_335_7
  have hr := e_335_7
  linear_combination hr

theorem publicBatchWrapper86_f6351 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 335 35) = a (.wire 23 27) * a (.virt 4562) := by
  have c21447 := (publicBatchWrapper86_copies670 a h).2.2.2.2.2.2.2.1
  have c21448 := (publicBatchWrapper86_copies670 a h).2.2.2.2.2.2.2.2.1
  have c21449 := (publicBatchWrapper86_copies670 a h).2.2.2.2.2.2.2.2.2.1
  have e_335_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row335 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_335_8
  simp only [← c21447, ← c21448, ← c21449] at e_335_8
  have hr := e_335_8
  linear_combination hr

theorem publicBatchWrapper86_f6352 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 335 39) = a (.wire 23 27) * a (.virt 4563) := by
  have c21450 := (publicBatchWrapper86_copies670 a h).2.2.2.2.2.2.2.2.2.2.1
  have c21451 := (publicBatchWrapper86_copies670 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c21452 := (publicBatchWrapper86_copies670 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_335_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row335 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_335_9
  simp only [← c21450, ← c21451, ← c21452] at e_335_9
  have hr := e_335_9
  linear_combination hr

theorem publicBatchWrapper86_f6353 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 335 43) = a (.wire 23 27) * a (.virt 4564) := by
  have c21453 := (publicBatchWrapper86_copies670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21454 := (publicBatchWrapper86_copies670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21455 := (publicBatchWrapper86_copies670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_335_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row335 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_335_10
  simp only [← c21453, ← c21454, ← c21455] at e_335_10
  have hr := e_335_10
  linear_combination hr

theorem publicBatchWrapper86_f6354 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 335 47) = a (.wire 23 27) * a (.virt 4565) := by
  have c21456 := (publicBatchWrapper86_copies670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21457 := (publicBatchWrapper86_copies670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21458 := (publicBatchWrapper86_copies670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_335_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row335 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_335_11
  simp only [← c21456, ← c21457, ← c21458] at e_335_11
  have hr := e_335_11
  linear_combination hr

theorem publicBatchWrapper86_f6355 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 335 51) = a (.wire 23 27) * a (.virt 4566) := by
  have c21459 := (publicBatchWrapper86_copies670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21460 := (publicBatchWrapper86_copies670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21461 := (publicBatchWrapper86_copies670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_335_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row335 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_335_12
  simp only [← c21459, ← c21460, ← c21461] at e_335_12
  have hr := e_335_12
  linear_combination hr

theorem publicBatchWrapper86_f6356 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 335 55) = a (.wire 23 27) * a (.virt 4567) := by
  have c21462 := (publicBatchWrapper86_copies670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21463 := (publicBatchWrapper86_copies670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21464 := (publicBatchWrapper86_copies670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_335_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row335 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_335_13
  simp only [← c21462, ← c21463, ← c21464] at e_335_13
  have hr := e_335_13
  linear_combination hr

theorem publicBatchWrapper86_f6357 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 335 59) = a (.wire 23 27) * a (.virt 4568) := by
  have c21465 := (publicBatchWrapper86_copies670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21466 := (publicBatchWrapper86_copies670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21467 := (publicBatchWrapper86_copies670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_335_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row335 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_335_14
  simp only [← c21465, ← c21466, ← c21467] at e_335_14
  have hr := e_335_14
  linear_combination hr

theorem publicBatchWrapper86_f6358 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 335 63) = a (.wire 23 27) * a (.virt 4569) := by
  have c21468 := (publicBatchWrapper86_copies670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21469 := (publicBatchWrapper86_copies670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21470 := (publicBatchWrapper86_copies670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_335_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row335 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_335_15
  simp only [← c21468, ← c21469, ← c21470] at e_335_15
  have hr := e_335_15
  linear_combination hr

theorem publicBatchWrapper86_f6359 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 335 67) = a (.wire 23 63) * a (.virt 4610) := by
  have c21471 := (publicBatchWrapper86_copies670 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c21472 := (publicBatchWrapper86_copies671 a h).1
  have c21473 := (publicBatchWrapper86_copies671 a h).2.1
  have e_335_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row335 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_335_16
  simp only [← c21471, ← c21472, ← c21473] at e_335_16
  have hr := e_335_16
  linear_combination hr

theorem publicBatchWrapper86_f6360 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 335 71) = a (.wire 23 63) * a (.virt 4611) := by
  have c21474 := (publicBatchWrapper86_copies671 a h).2.2.1
  have c21475 := (publicBatchWrapper86_copies671 a h).2.2.2.1
  have c21476 := (publicBatchWrapper86_copies671 a h).2.2.2.2.1
  have e_335_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row335 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_335_17
  simp only [← c21474, ← c21475, ← c21476] at e_335_17
  have hr := e_335_17
  linear_combination hr

theorem publicBatchWrapper86_f6361 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 335 75) = a (.wire 23 63) * a (.virt 4612) := by
  have c21477 := (publicBatchWrapper86_copies671 a h).2.2.2.2.2.1
  have c21478 := (publicBatchWrapper86_copies671 a h).2.2.2.2.2.2.1
  have c21479 := (publicBatchWrapper86_copies671 a h).2.2.2.2.2.2.2.1
  have e_335_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row335 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_335_18
  simp only [← c21477, ← c21478, ← c21479] at e_335_18
  have hr := e_335_18
  linear_combination hr

theorem publicBatchWrapper86_f6362 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 335 79) = a (.wire 23 63) * a (.virt 4613) := by
  have c21480 := (publicBatchWrapper86_copies671 a h).2.2.2.2.2.2.2.2.1
  have c21481 := (publicBatchWrapper86_copies671 a h).2.2.2.2.2.2.2.2.2.1
  have c21482 := (publicBatchWrapper86_copies671 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_335_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row335 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_335_19
  simp only [← c21480, ← c21481, ← c21482] at e_335_19
  have hr := e_335_19
  linear_combination hr

theorem publicBatchWrapper86_f6363 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 336 3) = a (.wire 23 63) * a (.virt 4614) := by
  have c21483 := (publicBatchWrapper86_copies671 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c21484 := (publicBatchWrapper86_copies671 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21485 := (publicBatchWrapper86_copies671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_336_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row336 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_336_0
  simp only [← c21483, ← c21484, ← c21485] at e_336_0
  have hr := e_336_0
  linear_combination hr

theorem publicBatchWrapper86_f6364 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 336 7) = a (.wire 23 63) * a (.virt 4615) := by
  have c21486 := (publicBatchWrapper86_copies671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21487 := (publicBatchWrapper86_copies671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21488 := (publicBatchWrapper86_copies671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_336_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row336 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_336_1
  simp only [← c21486, ← c21487, ← c21488] at e_336_1
  have hr := e_336_1
  linear_combination hr

theorem publicBatchWrapper86_f6365 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 336 11) = a (.wire 23 63) * a (.virt 4616) := by
  have c21489 := (publicBatchWrapper86_copies671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21490 := (publicBatchWrapper86_copies671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21491 := (publicBatchWrapper86_copies671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_336_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row336 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_336_2
  simp only [← c21489, ← c21490, ← c21491] at e_336_2
  have hr := e_336_2
  linear_combination hr

theorem publicBatchWrapper86_f6366 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 336 15) = a (.wire 23 63) * a (.virt 4617) := by
  have c21492 := (publicBatchWrapper86_copies671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21493 := (publicBatchWrapper86_copies671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21494 := (publicBatchWrapper86_copies671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_336_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row336 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_336_3
  simp only [← c21492, ← c21493, ← c21494] at e_336_3
  have hr := e_336_3
  linear_combination hr

theorem publicBatchWrapper86_f6367 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 336 19) = a (.wire 23 63) * a (.virt 4618) := by
  have c21495 := (publicBatchWrapper86_copies671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21496 := (publicBatchWrapper86_copies671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21497 := (publicBatchWrapper86_copies671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_336_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row336 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_336_4
  simp only [← c21495, ← c21496, ← c21497] at e_336_4
  have hr := e_336_4
  linear_combination hr

theorem publicBatchWrapper86_f6368 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 336 23) = a (.wire 23 63) * a (.virt 4619) := by
  have c21498 := (publicBatchWrapper86_copies671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21499 := (publicBatchWrapper86_copies671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21500 := (publicBatchWrapper86_copies671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_336_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row336 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_336_5
  simp only [← c21498, ← c21499, ← c21500] at e_336_5
  have hr := e_336_5
  linear_combination hr

theorem publicBatchWrapper86_f6369 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 336 27) = a (.wire 23 63) * a (.virt 4620) := by
  have c21501 := (publicBatchWrapper86_copies671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21502 := (publicBatchWrapper86_copies671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21503 := (publicBatchWrapper86_copies671 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_336_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row336 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_336_6
  simp only [← c21501, ← c21502, ← c21503] at e_336_6
  have hr := e_336_6
  linear_combination hr

theorem publicBatchWrapper86_f6370 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 336 31) = a (.wire 23 63) * a (.virt 4621) := by
  have c21504 := (publicBatchWrapper86_copies672 a h).1
  have c21505 := (publicBatchWrapper86_copies672 a h).2.1
  have c21506 := (publicBatchWrapper86_copies672 a h).2.2.1
  have e_336_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row336 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_336_7
  simp only [← c21504, ← c21505, ← c21506] at e_336_7
  have hr := e_336_7
  linear_combination hr

theorem publicBatchWrapper86_f6371 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 336 35) = a (.wire 23 63) * a (.virt 4622) := by
  have c21507 := (publicBatchWrapper86_copies672 a h).2.2.2.1
  have c21508 := (publicBatchWrapper86_copies672 a h).2.2.2.2.1
  have c21509 := (publicBatchWrapper86_copies672 a h).2.2.2.2.2.1
  have e_336_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row336 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_336_8
  simp only [← c21507, ← c21508, ← c21509] at e_336_8
  have hr := e_336_8
  linear_combination hr

theorem publicBatchWrapper86_f6372 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 336 39) = a (.wire 23 63) * a (.virt 4623) := by
  have c21510 := (publicBatchWrapper86_copies672 a h).2.2.2.2.2.2.1
  have c21511 := (publicBatchWrapper86_copies672 a h).2.2.2.2.2.2.2.1
  have c21512 := (publicBatchWrapper86_copies672 a h).2.2.2.2.2.2.2.2.1
  have e_336_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row336 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_336_9
  simp only [← c21510, ← c21511, ← c21512] at e_336_9
  have hr := e_336_9
  linear_combination hr

theorem publicBatchWrapper86_f6373 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 336 43) = a (.wire 23 63) * a (.virt 4624) := by
  have c21513 := (publicBatchWrapper86_copies672 a h).2.2.2.2.2.2.2.2.2.1
  have c21514 := (publicBatchWrapper86_copies672 a h).2.2.2.2.2.2.2.2.2.2.1
  have c21515 := (publicBatchWrapper86_copies672 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_336_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row336 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_336_10
  simp only [← c21513, ← c21514, ← c21515] at e_336_10
  have hr := e_336_10
  linear_combination hr

theorem publicBatchWrapper86_f6374 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 336 47) = a (.wire 23 63) * a (.virt 4625) := by
  have c21516 := (publicBatchWrapper86_copies672 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21517 := (publicBatchWrapper86_copies672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21518 := (publicBatchWrapper86_copies672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_336_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row336 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_336_11
  simp only [← c21516, ← c21517, ← c21518] at e_336_11
  have hr := e_336_11
  linear_combination hr

theorem publicBatchWrapper86_f6375 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 336 51) = a (.wire 23 63) * a (.virt 4626) := by
  have c21519 := (publicBatchWrapper86_copies672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21520 := (publicBatchWrapper86_copies672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21521 := (publicBatchWrapper86_copies672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_336_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row336 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_336_12
  simp only [← c21519, ← c21520, ← c21521] at e_336_12
  have hr := e_336_12
  linear_combination hr

theorem publicBatchWrapper86_f6376 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 336 55) = a (.wire 23 63) * a (.virt 4627) := by
  have c21522 := (publicBatchWrapper86_copies672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21523 := (publicBatchWrapper86_copies672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21524 := (publicBatchWrapper86_copies672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_336_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row336 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_336_13
  simp only [← c21522, ← c21523, ← c21524] at e_336_13
  have hr := e_336_13
  linear_combination hr

theorem publicBatchWrapper86_f6377 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 336 59) = a (.wire 23 63) * a (.virt 4628) := by
  have c21525 := (publicBatchWrapper86_copies672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21526 := (publicBatchWrapper86_copies672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21527 := (publicBatchWrapper86_copies672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_336_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row336 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_336_14
  simp only [← c21525, ← c21526, ← c21527] at e_336_14
  have hr := e_336_14
  linear_combination hr

theorem publicBatchWrapper86_f6378 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 336 63) = a (.wire 23 63) * a (.virt 4629) := by
  have c21528 := (publicBatchWrapper86_copies672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21529 := (publicBatchWrapper86_copies672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21530 := (publicBatchWrapper86_copies672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_336_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row336 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_336_15
  simp only [← c21528, ← c21529, ← c21530] at e_336_15
  have hr := e_336_15
  linear_combination hr

theorem publicBatchWrapper86_f6379 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 336 67) = a (.wire 23 63) * a (.virt 4630) := by
  have c21531 := (publicBatchWrapper86_copies672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21532 := (publicBatchWrapper86_copies672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21533 := (publicBatchWrapper86_copies672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_336_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row336 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_336_16
  simp only [← c21531, ← c21532, ← c21533] at e_336_16
  have hr := e_336_16
  linear_combination hr

theorem publicBatchWrapper86_f6380 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 336 71) = a (.wire 23 63) * a (.virt 4631) := by
  have c21534 := (publicBatchWrapper86_copies672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21535 := (publicBatchWrapper86_copies672 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c21536 := (publicBatchWrapper86_copies673 a h).1
  have e_336_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row336 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_336_17
  simp only [← c21534, ← c21535, ← c21536] at e_336_17
  have hr := e_336_17
  linear_combination hr

theorem publicBatchWrapper86_f6381 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 336 75) = a (.wire 23 63) * a (.virt 4632) := by
  have c21537 := (publicBatchWrapper86_copies673 a h).2.1
  have c21538 := (publicBatchWrapper86_copies673 a h).2.2.1
  have c21539 := (publicBatchWrapper86_copies673 a h).2.2.2.1
  have e_336_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row336 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_336_18
  simp only [← c21537, ← c21538, ← c21539] at e_336_18
  have hr := e_336_18
  linear_combination hr

theorem publicBatchWrapper86_f6382 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 336 79) = a (.wire 23 63) * a (.virt 4633) := by
  have c21540 := (publicBatchWrapper86_copies673 a h).2.2.2.2.1
  have c21541 := (publicBatchWrapper86_copies673 a h).2.2.2.2.2.1
  have c21542 := (publicBatchWrapper86_copies673 a h).2.2.2.2.2.2.1
  have e_336_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row336 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_336_19
  simp only [← c21540, ← c21541, ← c21542] at e_336_19
  have hr := e_336_19
  linear_combination hr

theorem publicBatchWrapper86_f6383 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 337 3) = a (.wire 23 63) * a (.virt 4634) := by
  have c21543 := (publicBatchWrapper86_copies673 a h).2.2.2.2.2.2.2.1
  have c21544 := (publicBatchWrapper86_copies673 a h).2.2.2.2.2.2.2.2.1
  have c21545 := (publicBatchWrapper86_copies673 a h).2.2.2.2.2.2.2.2.2.1
  have e_337_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row337 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_337_0
  simp only [← c21543, ← c21544, ← c21545] at e_337_0
  have hr := e_337_0
  linear_combination hr

theorem publicBatchWrapper86_f6384 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 337 7) = a (.wire 23 63) * a (.virt 4635) := by
  have c21546 := (publicBatchWrapper86_copies673 a h).2.2.2.2.2.2.2.2.2.2.1
  have c21547 := (publicBatchWrapper86_copies673 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c21548 := (publicBatchWrapper86_copies673 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_337_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row337 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_337_1
  simp only [← c21546, ← c21547, ← c21548] at e_337_1
  have hr := e_337_1
  linear_combination hr

theorem publicBatchWrapper86_f6385 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 337 11) = a (.wire 23 63) * a (.virt 4636) := by
  have c21549 := (publicBatchWrapper86_copies673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21550 := (publicBatchWrapper86_copies673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21551 := (publicBatchWrapper86_copies673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_337_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row337 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_337_2
  simp only [← c21549, ← c21550, ← c21551] at e_337_2
  have hr := e_337_2
  linear_combination hr

theorem publicBatchWrapper86_f6386 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 337 15) = a (.wire 23 63) * a (.virt 4637) := by
  have c21552 := (publicBatchWrapper86_copies673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21553 := (publicBatchWrapper86_copies673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21554 := (publicBatchWrapper86_copies673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_337_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row337 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_337_3
  simp only [← c21552, ← c21553, ← c21554] at e_337_3
  have hr := e_337_3
  linear_combination hr

theorem publicBatchWrapper86_f6387 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 337 19) = a (.wire 23 63) * a (.virt 4638) := by
  have c21555 := (publicBatchWrapper86_copies673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21556 := (publicBatchWrapper86_copies673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21557 := (publicBatchWrapper86_copies673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_337_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row337 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_337_4
  simp only [← c21555, ← c21556, ← c21557] at e_337_4
  have hr := e_337_4
  linear_combination hr

theorem publicBatchWrapper86_f6388 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 337 23) = a (.wire 23 63) * a (.virt 4639) := by
  have c21558 := (publicBatchWrapper86_copies673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21559 := (publicBatchWrapper86_copies673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21560 := (publicBatchWrapper86_copies673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_337_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row337 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_337_5
  simp only [← c21558, ← c21559, ← c21560] at e_337_5
  have hr := e_337_5
  linear_combination hr

theorem publicBatchWrapper86_f6389 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 337 27) = a (.wire 23 63) * a (.virt 4640) := by
  have c21561 := (publicBatchWrapper86_copies673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21562 := (publicBatchWrapper86_copies673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21563 := (publicBatchWrapper86_copies673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_337_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row337 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_337_6
  simp only [← c21561, ← c21562, ← c21563] at e_337_6
  have hr := e_337_6
  linear_combination hr

theorem publicBatchWrapper86_f6390 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 337 31) = a (.wire 23 63) * a (.virt 4641) := by
  have c21564 := (publicBatchWrapper86_copies673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21565 := (publicBatchWrapper86_copies673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21566 := (publicBatchWrapper86_copies673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_337_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row337 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_337_7
  simp only [← c21564, ← c21565, ← c21566] at e_337_7
  have hr := e_337_7
  linear_combination hr

theorem publicBatchWrapper86_f6391 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 337 35) = a (.wire 23 63) * a (.virt 4642) := by
  have c21567 := (publicBatchWrapper86_copies673 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c21568 := (publicBatchWrapper86_copies674 a h).1
  have c21569 := (publicBatchWrapper86_copies674 a h).2.1
  have e_337_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row337 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_337_8
  simp only [← c21567, ← c21568, ← c21569] at e_337_8
  have hr := e_337_8
  linear_combination hr

theorem publicBatchWrapper86_f6392 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 337 39) = a (.wire 23 63) * a (.virt 4643) := by
  have c21570 := (publicBatchWrapper86_copies674 a h).2.2.1
  have c21571 := (publicBatchWrapper86_copies674 a h).2.2.2.1
  have c21572 := (publicBatchWrapper86_copies674 a h).2.2.2.2.1
  have e_337_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row337 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_337_9
  simp only [← c21570, ← c21571, ← c21572] at e_337_9
  have hr := e_337_9
  linear_combination hr

theorem publicBatchWrapper86_f6393 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 337 43) = a (.wire 23 63) * a (.virt 4644) := by
  have c21573 := (publicBatchWrapper86_copies674 a h).2.2.2.2.2.1
  have c21574 := (publicBatchWrapper86_copies674 a h).2.2.2.2.2.2.1
  have c21575 := (publicBatchWrapper86_copies674 a h).2.2.2.2.2.2.2.1
  have e_337_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row337 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_337_10
  simp only [← c21573, ← c21574, ← c21575] at e_337_10
  have hr := e_337_10
  linear_combination hr

theorem publicBatchWrapper86_f6394 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 337 47) = a (.wire 23 63) * a (.virt 4645) := by
  have c21576 := (publicBatchWrapper86_copies674 a h).2.2.2.2.2.2.2.2.1
  have c21577 := (publicBatchWrapper86_copies674 a h).2.2.2.2.2.2.2.2.2.1
  have c21578 := (publicBatchWrapper86_copies674 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_337_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row337 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_337_11
  simp only [← c21576, ← c21577, ← c21578] at e_337_11
  have hr := e_337_11
  linear_combination hr

theorem publicBatchWrapper86_f6395 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 337 51) = a (.wire 23 63) * a (.virt 4646) := by
  have c21579 := (publicBatchWrapper86_copies674 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c21580 := (publicBatchWrapper86_copies674 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21581 := (publicBatchWrapper86_copies674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_337_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row337 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_337_12
  simp only [← c21579, ← c21580, ← c21581] at e_337_12
  have hr := e_337_12
  linear_combination hr

theorem publicBatchWrapper86_f6396 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 337 55) = a (.wire 23 63) * a (.virt 4647) := by
  have c21582 := (publicBatchWrapper86_copies674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21583 := (publicBatchWrapper86_copies674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21584 := (publicBatchWrapper86_copies674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_337_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row337 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_337_13
  simp only [← c21582, ← c21583, ← c21584] at e_337_13
  have hr := e_337_13
  linear_combination hr

theorem publicBatchWrapper86_f6397 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 337 59) = a (.wire 23 63) * a (.virt 4648) := by
  have c21585 := (publicBatchWrapper86_copies674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21586 := (publicBatchWrapper86_copies674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21587 := (publicBatchWrapper86_copies674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_337_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row337 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_337_14
  simp only [← c21585, ← c21586, ← c21587] at e_337_14
  have hr := e_337_14
  linear_combination hr

theorem publicBatchWrapper86_f6398 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 337 63) = a (.wire 23 63) * a (.virt 4649) := by
  have c21588 := (publicBatchWrapper86_copies674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21589 := (publicBatchWrapper86_copies674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21590 := (publicBatchWrapper86_copies674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_337_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row337 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_337_15
  simp only [← c21588, ← c21589, ← c21590] at e_337_15
  have hr := e_337_15
  linear_combination hr

theorem publicBatchWrapper86_f6399 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 337 67) = a (.wire 23 63) * a (.virt 4650) := by
  have c21591 := (publicBatchWrapper86_copies674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21592 := (publicBatchWrapper86_copies674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21593 := (publicBatchWrapper86_copies674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_337_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row337 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_337_16
  simp only [← c21591, ← c21592, ← c21593] at e_337_16
  have hr := e_337_16
  linear_combination hr

theorem publicBatchWrapper86_f6400 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 337 71) = a (.wire 23 63) * a (.virt 4651) := by
  have c21594 := (publicBatchWrapper86_copies674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21595 := (publicBatchWrapper86_copies674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21596 := (publicBatchWrapper86_copies674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_337_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row337 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_337_17
  simp only [← c21594, ← c21595, ← c21596] at e_337_17
  have hr := e_337_17
  linear_combination hr

theorem publicBatchWrapper86_f6401 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 337 75) = a (.wire 23 63) * a (.virt 4652) := by
  have c21597 := (publicBatchWrapper86_copies674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21598 := (publicBatchWrapper86_copies674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21599 := (publicBatchWrapper86_copies674 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_337_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row337 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_337_18
  simp only [← c21597, ← c21598, ← c21599] at e_337_18
  have hr := e_337_18
  linear_combination hr

theorem publicBatchWrapper86_f6402 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 337 79) = a (.wire 23 63) * a (.virt 4653) := by
  have c21600 := (publicBatchWrapper86_copies675 a h).1
  have c21601 := (publicBatchWrapper86_copies675 a h).2.1
  have c21602 := (publicBatchWrapper86_copies675 a h).2.2.1
  have e_337_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row337 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_337_19
  simp only [← c21600, ← c21601, ← c21602] at e_337_19
  have hr := e_337_19
  linear_combination hr

theorem publicBatchWrapper86_f6403 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 338 3) = a (.wire 23 63) * a (.virt 4654) := by
  have c21603 := (publicBatchWrapper86_copies675 a h).2.2.2.1
  have c21604 := (publicBatchWrapper86_copies675 a h).2.2.2.2.1
  have c21605 := (publicBatchWrapper86_copies675 a h).2.2.2.2.2.1
  have e_338_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row338 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_338_0
  simp only [← c21603, ← c21604, ← c21605] at e_338_0
  have hr := e_338_0
  linear_combination hr

theorem publicBatchWrapper86_f6404 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 338 7) = a (.wire 23 63) * a (.virt 4655) := by
  have c21606 := (publicBatchWrapper86_copies675 a h).2.2.2.2.2.2.1
  have c21607 := (publicBatchWrapper86_copies675 a h).2.2.2.2.2.2.2.1
  have c21608 := (publicBatchWrapper86_copies675 a h).2.2.2.2.2.2.2.2.1
  have e_338_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row338 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_338_1
  simp only [← c21606, ← c21607, ← c21608] at e_338_1
  have hr := e_338_1
  linear_combination hr

theorem publicBatchWrapper86_f6405 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 338 11) = a (.wire 23 63) * a (.virt 4656) := by
  have c21609 := (publicBatchWrapper86_copies675 a h).2.2.2.2.2.2.2.2.2.1
  have c21610 := (publicBatchWrapper86_copies675 a h).2.2.2.2.2.2.2.2.2.2.1
  have c21611 := (publicBatchWrapper86_copies675 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_338_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row338 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_338_2
  simp only [← c21609, ← c21610, ← c21611] at e_338_2
  have hr := e_338_2
  linear_combination hr

theorem publicBatchWrapper86_f6406 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 338 15) = a (.wire 23 63) * a (.virt 4657) := by
  have c21612 := (publicBatchWrapper86_copies675 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21613 := (publicBatchWrapper86_copies675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21614 := (publicBatchWrapper86_copies675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_338_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row338 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_338_3
  simp only [← c21612, ← c21613, ← c21614] at e_338_3
  have hr := e_338_3
  linear_combination hr

theorem publicBatchWrapper86_f6407 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 338 19) = a (.wire 23 63) * a (.virt 4658) := by
  have c21615 := (publicBatchWrapper86_copies675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21616 := (publicBatchWrapper86_copies675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21617 := (publicBatchWrapper86_copies675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_338_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row338 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_338_4
  simp only [← c21615, ← c21616, ← c21617] at e_338_4
  have hr := e_338_4
  linear_combination hr

theorem publicBatchWrapper86_f6408 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 338 23) = a (.wire 23 63) * a (.virt 4659) := by
  have c21618 := (publicBatchWrapper86_copies675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21619 := (publicBatchWrapper86_copies675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21620 := (publicBatchWrapper86_copies675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_338_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row338 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_338_5
  simp only [← c21618, ← c21619, ← c21620] at e_338_5
  have hr := e_338_5
  linear_combination hr

theorem publicBatchWrapper86_f6409 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 338 27) = a (.wire 23 63) * a (.virt 4660) := by
  have c21621 := (publicBatchWrapper86_copies675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21622 := (publicBatchWrapper86_copies675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21623 := (publicBatchWrapper86_copies675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_338_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row338 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_338_6
  simp only [← c21621, ← c21622, ← c21623] at e_338_6
  have hr := e_338_6
  linear_combination hr

theorem publicBatchWrapper86_f6410 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 338 31) = a (.wire 23 63) * a (.virt 4661) := by
  have c21624 := (publicBatchWrapper86_copies675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21625 := (publicBatchWrapper86_copies675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21626 := (publicBatchWrapper86_copies675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_338_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row338 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_338_7
  simp only [← c21624, ← c21625, ← c21626] at e_338_7
  have hr := e_338_7
  linear_combination hr

theorem publicBatchWrapper86_f6411 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 338 35) = a (.wire 23 63) * a (.virt 4662) := by
  have c21627 := (publicBatchWrapper86_copies675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21628 := (publicBatchWrapper86_copies675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21629 := (publicBatchWrapper86_copies675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_338_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row338 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_338_8
  simp only [← c21627, ← c21628, ← c21629] at e_338_8
  have hr := e_338_8
  linear_combination hr

theorem publicBatchWrapper86_f6412 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 338 39) = a (.wire 23 63) * a (.virt 4663) := by
  have c21630 := (publicBatchWrapper86_copies675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21631 := (publicBatchWrapper86_copies675 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c21632 := (publicBatchWrapper86_copies676 a h).1
  have e_338_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row338 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_338_9
  simp only [← c21630, ← c21631, ← c21632] at e_338_9
  have hr := e_338_9
  linear_combination hr

theorem publicBatchWrapper86_f6413 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 338 43) = a (.wire 23 63) * a (.virt 4664) := by
  have c21633 := (publicBatchWrapper86_copies676 a h).2.1
  have c21634 := (publicBatchWrapper86_copies676 a h).2.2.1
  have c21635 := (publicBatchWrapper86_copies676 a h).2.2.2.1
  have e_338_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row338 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_338_10
  simp only [← c21633, ← c21634, ← c21635] at e_338_10
  have hr := e_338_10
  linear_combination hr

theorem publicBatchWrapper86_f6414 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 338 47) = a (.wire 23 63) * a (.virt 4665) := by
  have c21636 := (publicBatchWrapper86_copies676 a h).2.2.2.2.1
  have c21637 := (publicBatchWrapper86_copies676 a h).2.2.2.2.2.1
  have c21638 := (publicBatchWrapper86_copies676 a h).2.2.2.2.2.2.1
  have e_338_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row338 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_338_11
  simp only [← c21636, ← c21637, ← c21638] at e_338_11
  have hr := e_338_11
  linear_combination hr

theorem publicBatchWrapper86_f6415 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 338 51) = a (.wire 23 63) * a (.virt 4666) := by
  have c21639 := (publicBatchWrapper86_copies676 a h).2.2.2.2.2.2.2.1
  have c21640 := (publicBatchWrapper86_copies676 a h).2.2.2.2.2.2.2.2.1
  have c21641 := (publicBatchWrapper86_copies676 a h).2.2.2.2.2.2.2.2.2.1
  have e_338_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row338 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_338_12
  simp only [← c21639, ← c21640, ← c21641] at e_338_12
  have hr := e_338_12
  linear_combination hr

theorem publicBatchWrapper86_f6416 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 338 55) = a (.wire 23 63) * a (.virt 4667) := by
  have c21642 := (publicBatchWrapper86_copies676 a h).2.2.2.2.2.2.2.2.2.2.1
  have c21643 := (publicBatchWrapper86_copies676 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c21644 := (publicBatchWrapper86_copies676 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_338_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row338 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_338_13
  simp only [← c21642, ← c21643, ← c21644] at e_338_13
  have hr := e_338_13
  linear_combination hr

theorem publicBatchWrapper86_f6417 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 338 59) = a (.wire 23 63) * a (.virt 4668) := by
  have c21645 := (publicBatchWrapper86_copies676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21646 := (publicBatchWrapper86_copies676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21647 := (publicBatchWrapper86_copies676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_338_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row338 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_338_14
  simp only [← c21645, ← c21646, ← c21647] at e_338_14
  have hr := e_338_14
  linear_combination hr

theorem publicBatchWrapper86_f6418 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 338 63) = a (.wire 23 63) * a (.virt 4669) := by
  have c21648 := (publicBatchWrapper86_copies676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21649 := (publicBatchWrapper86_copies676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21650 := (publicBatchWrapper86_copies676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_338_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row338 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_338_15
  simp only [← c21648, ← c21649, ← c21650] at e_338_15
  have hr := e_338_15
  linear_combination hr

theorem publicBatchWrapper86_f6419 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 338 67) = a (.wire 23 63) * a (.virt 4670) := by
  have c21651 := (publicBatchWrapper86_copies676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21652 := (publicBatchWrapper86_copies676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21653 := (publicBatchWrapper86_copies676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_338_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row338 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_338_16
  simp only [← c21651, ← c21652, ← c21653] at e_338_16
  have hr := e_338_16
  linear_combination hr

theorem publicBatchWrapper86_f6420 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 338 71) = a (.wire 23 63) * a (.virt 4671) := by
  have c21654 := (publicBatchWrapper86_copies676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21655 := (publicBatchWrapper86_copies676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21656 := (publicBatchWrapper86_copies676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_338_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row338 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_338_17
  simp only [← c21654, ← c21655, ← c21656] at e_338_17
  have hr := e_338_17
  linear_combination hr

theorem publicBatchWrapper86_f6421 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 338 75) = a (.wire 23 63) * a (.virt 4672) := by
  have c21657 := (publicBatchWrapper86_copies676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21658 := (publicBatchWrapper86_copies676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21659 := (publicBatchWrapper86_copies676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_338_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row338 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_338_18
  simp only [← c21657, ← c21658, ← c21659] at e_338_18
  have hr := e_338_18
  linear_combination hr

theorem publicBatchWrapper86_f6422 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 338 79) = a (.wire 23 63) * a (.virt 4673) := by
  have c21660 := (publicBatchWrapper86_copies676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21661 := (publicBatchWrapper86_copies676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21662 := (publicBatchWrapper86_copies676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_338_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row338 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_338_19
  simp only [← c21660, ← c21661, ← c21662] at e_338_19
  have hr := e_338_19
  linear_combination hr

theorem publicBatchWrapper86_f6423 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 339 3) = a (.wire 23 63) * a (.virt 4674) := by
  have c21663 := (publicBatchWrapper86_copies676 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c21664 := (publicBatchWrapper86_copies677 a h).1
  have c21665 := (publicBatchWrapper86_copies677 a h).2.1
  have e_339_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row339 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_339_0
  simp only [← c21663, ← c21664, ← c21665] at e_339_0
  have hr := e_339_0
  linear_combination hr

theorem publicBatchWrapper86_f6424 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 339 7) = a (.wire 23 63) * a (.virt 4675) := by
  have c21666 := (publicBatchWrapper86_copies677 a h).2.2.1
  have c21667 := (publicBatchWrapper86_copies677 a h).2.2.2.1
  have c21668 := (publicBatchWrapper86_copies677 a h).2.2.2.2.1
  have e_339_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row339 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_339_1
  simp only [← c21666, ← c21667, ← c21668] at e_339_1
  have hr := e_339_1
  linear_combination hr

theorem publicBatchWrapper86_f6425 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 339 11) = a (.wire 23 63) * a (.virt 4676) := by
  have c21669 := (publicBatchWrapper86_copies677 a h).2.2.2.2.2.1
  have c21670 := (publicBatchWrapper86_copies677 a h).2.2.2.2.2.2.1
  have c21671 := (publicBatchWrapper86_copies677 a h).2.2.2.2.2.2.2.1
  have e_339_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row339 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_339_2
  simp only [← c21669, ← c21670, ← c21671] at e_339_2
  have hr := e_339_2
  linear_combination hr

theorem publicBatchWrapper86_f6426 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 339 15) = a (.wire 23 63) * a (.virt 4677) := by
  have c21672 := (publicBatchWrapper86_copies677 a h).2.2.2.2.2.2.2.2.1
  have c21673 := (publicBatchWrapper86_copies677 a h).2.2.2.2.2.2.2.2.2.1
  have c21674 := (publicBatchWrapper86_copies677 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_339_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row339 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_339_3
  simp only [← c21672, ← c21673, ← c21674] at e_339_3
  have hr := e_339_3
  linear_combination hr

theorem publicBatchWrapper86_f6427 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 339 19) = a (.wire 23 63) * a (.virt 4678) := by
  have c21675 := (publicBatchWrapper86_copies677 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c21676 := (publicBatchWrapper86_copies677 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21677 := (publicBatchWrapper86_copies677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_339_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row339 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_339_4
  simp only [← c21675, ← c21676, ← c21677] at e_339_4
  have hr := e_339_4
  linear_combination hr

theorem publicBatchWrapper86_f6428 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 339 23) = a (.wire 23 63) * a (.virt 4679) := by
  have c21678 := (publicBatchWrapper86_copies677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21679 := (publicBatchWrapper86_copies677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21680 := (publicBatchWrapper86_copies677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_339_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row339 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_339_5
  simp only [← c21678, ← c21679, ← c21680] at e_339_5
  have hr := e_339_5
  linear_combination hr

theorem publicBatchWrapper86_f6429 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 339 27) = a (.wire 23 63) * a (.virt 4680) := by
  have c21681 := (publicBatchWrapper86_copies677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21682 := (publicBatchWrapper86_copies677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21683 := (publicBatchWrapper86_copies677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_339_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row339 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_339_6
  simp only [← c21681, ← c21682, ← c21683] at e_339_6
  have hr := e_339_6
  linear_combination hr

theorem publicBatchWrapper86_f6430 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 339 31) = a (.wire 23 63) * a (.virt 4681) := by
  have c21684 := (publicBatchWrapper86_copies677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21685 := (publicBatchWrapper86_copies677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21686 := (publicBatchWrapper86_copies677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_339_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row339 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_339_7
  simp only [← c21684, ← c21685, ← c21686] at e_339_7
  have hr := e_339_7
  linear_combination hr

theorem publicBatchWrapper86_f6431 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 339 35) = a (.wire 23 63) * a (.virt 4682) := by
  have c21687 := (publicBatchWrapper86_copies677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21688 := (publicBatchWrapper86_copies677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21689 := (publicBatchWrapper86_copies677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_339_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row339 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_339_8
  simp only [← c21687, ← c21688, ← c21689] at e_339_8
  have hr := e_339_8
  linear_combination hr

theorem publicBatchWrapper86_f6432 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 339 39) = a (.wire 23 63) * a (.virt 4683) := by
  have c21690 := (publicBatchWrapper86_copies677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21691 := (publicBatchWrapper86_copies677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21692 := (publicBatchWrapper86_copies677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_339_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row339 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_339_9
  simp only [← c21690, ← c21691, ← c21692] at e_339_9
  have hr := e_339_9
  linear_combination hr

theorem publicBatchWrapper86_f6433 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 339 43) = a (.wire 23 63) * a (.virt 4684) := by
  have c21693 := (publicBatchWrapper86_copies677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21694 := (publicBatchWrapper86_copies677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21695 := (publicBatchWrapper86_copies677 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_339_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row339 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_339_10
  simp only [← c21693, ← c21694, ← c21695] at e_339_10
  have hr := e_339_10
  linear_combination hr

theorem publicBatchWrapper86_f6434 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 339 47) = a (.wire 23 63) * a (.virt 4685) := by
  have c21696 := (publicBatchWrapper86_copies678 a h).1
  have c21697 := (publicBatchWrapper86_copies678 a h).2.1
  have c21698 := (publicBatchWrapper86_copies678 a h).2.2.1
  have e_339_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row339 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_339_11
  simp only [← c21696, ← c21697, ← c21698] at e_339_11
  have hr := e_339_11
  linear_combination hr

theorem publicBatchWrapper86_f6435 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 339 51) = a (.wire 23 63) * a (.virt 4686) := by
  have c21699 := (publicBatchWrapper86_copies678 a h).2.2.2.1
  have c21700 := (publicBatchWrapper86_copies678 a h).2.2.2.2.1
  have c21701 := (publicBatchWrapper86_copies678 a h).2.2.2.2.2.1
  have e_339_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row339 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_339_12
  simp only [← c21699, ← c21700, ← c21701] at e_339_12
  have hr := e_339_12
  linear_combination hr

theorem publicBatchWrapper86_f6436 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 339 55) = a (.wire 23 63) * a (.virt 4687) := by
  have c21702 := (publicBatchWrapper86_copies678 a h).2.2.2.2.2.2.1
  have c21703 := (publicBatchWrapper86_copies678 a h).2.2.2.2.2.2.2.1
  have c21704 := (publicBatchWrapper86_copies678 a h).2.2.2.2.2.2.2.2.1
  have e_339_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row339 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_339_13
  simp only [← c21702, ← c21703, ← c21704] at e_339_13
  have hr := e_339_13
  linear_combination hr

theorem publicBatchWrapper86_f6437 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 339 59) = a (.wire 23 63) * a (.virt 4688) := by
  have c21705 := (publicBatchWrapper86_copies678 a h).2.2.2.2.2.2.2.2.2.1
  have c21706 := (publicBatchWrapper86_copies678 a h).2.2.2.2.2.2.2.2.2.2.1
  have c21707 := (publicBatchWrapper86_copies678 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_339_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row339 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_339_14
  simp only [← c21705, ← c21706, ← c21707] at e_339_14
  have hr := e_339_14
  linear_combination hr

theorem publicBatchWrapper86_f6438 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 339 63) = a (.wire 23 63) * a (.virt 4689) := by
  have c21708 := (publicBatchWrapper86_copies678 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21709 := (publicBatchWrapper86_copies678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21710 := (publicBatchWrapper86_copies678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_339_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row339 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_339_15
  simp only [← c21708, ← c21709, ← c21710] at e_339_15
  have hr := e_339_15
  linear_combination hr

theorem publicBatchWrapper86_f6439 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 339 67) = a (.wire 23 63) * a (.virt 4690) := by
  have c21711 := (publicBatchWrapper86_copies678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21712 := (publicBatchWrapper86_copies678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21713 := (publicBatchWrapper86_copies678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_339_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row339 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_339_16
  simp only [← c21711, ← c21712, ← c21713] at e_339_16
  have hr := e_339_16
  linear_combination hr

theorem publicBatchWrapper86_f6440 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 339 71) = a (.wire 23 63) * a (.virt 4691) := by
  have c21714 := (publicBatchWrapper86_copies678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21715 := (publicBatchWrapper86_copies678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21716 := (publicBatchWrapper86_copies678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_339_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row339 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_339_17
  simp only [← c21714, ← c21715, ← c21716] at e_339_17
  have hr := e_339_17
  linear_combination hr

theorem publicBatchWrapper86_f6441 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 339 75) = a (.wire 23 63) * a (.virt 4692) := by
  have c21717 := (publicBatchWrapper86_copies678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21718 := (publicBatchWrapper86_copies678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21719 := (publicBatchWrapper86_copies678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_339_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row339 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_339_18
  simp only [← c21717, ← c21718, ← c21719] at e_339_18
  have hr := e_339_18
  linear_combination hr

theorem publicBatchWrapper86_f6442 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 339 79) = a (.wire 23 63) * a (.virt 4693) := by
  have c21720 := (publicBatchWrapper86_copies678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21721 := (publicBatchWrapper86_copies678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21722 := (publicBatchWrapper86_copies678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_339_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row339 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_339_19
  simp only [← c21720, ← c21721, ← c21722] at e_339_19
  have hr := e_339_19
  linear_combination hr

theorem publicBatchWrapper86_f6443 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 340 3) = a (.wire 23 63) * a (.virt 4694) := by
  have c21723 := (publicBatchWrapper86_copies678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21724 := (publicBatchWrapper86_copies678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21725 := (publicBatchWrapper86_copies678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_340_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row340 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_340_0
  simp only [← c21723, ← c21724, ← c21725] at e_340_0
  have hr := e_340_0
  linear_combination hr

theorem publicBatchWrapper86_f6444 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 340 7) = a (.wire 23 63) * a (.virt 4695) := by
  have c21726 := (publicBatchWrapper86_copies678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21727 := (publicBatchWrapper86_copies678 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c21728 := (publicBatchWrapper86_copies679 a h).1
  have e_340_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row340 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_340_1
  simp only [← c21726, ← c21727, ← c21728] at e_340_1
  have hr := e_340_1
  linear_combination hr

theorem publicBatchWrapper86_f6445 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 340 11) = a (.wire 23 63) * a (.virt 4696) := by
  have c21729 := (publicBatchWrapper86_copies679 a h).2.1
  have c21730 := (publicBatchWrapper86_copies679 a h).2.2.1
  have c21731 := (publicBatchWrapper86_copies679 a h).2.2.2.1
  have e_340_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row340 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_340_2
  simp only [← c21729, ← c21730, ← c21731] at e_340_2
  have hr := e_340_2
  linear_combination hr

theorem publicBatchWrapper86_f6446 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 340 15) = a (.wire 23 63) * a (.virt 4697) := by
  have c21732 := (publicBatchWrapper86_copies679 a h).2.2.2.2.1
  have c21733 := (publicBatchWrapper86_copies679 a h).2.2.2.2.2.1
  have c21734 := (publicBatchWrapper86_copies679 a h).2.2.2.2.2.2.1
  have e_340_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row340 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_340_3
  simp only [← c21732, ← c21733, ← c21734] at e_340_3
  have hr := e_340_3
  linear_combination hr

theorem publicBatchWrapper86_f6447 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 340 19) = a (.wire 23 63) * a (.virt 4698) := by
  have c21735 := (publicBatchWrapper86_copies679 a h).2.2.2.2.2.2.2.1
  have c21736 := (publicBatchWrapper86_copies679 a h).2.2.2.2.2.2.2.2.1
  have c21737 := (publicBatchWrapper86_copies679 a h).2.2.2.2.2.2.2.2.2.1
  have e_340_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row340 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_340_4
  simp only [← c21735, ← c21736, ← c21737] at e_340_4
  have hr := e_340_4
  linear_combination hr

theorem publicBatchWrapper86_f6448 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 340 23) = a (.wire 23 63) * a (.virt 4699) := by
  have c21738 := (publicBatchWrapper86_copies679 a h).2.2.2.2.2.2.2.2.2.2.1
  have c21739 := (publicBatchWrapper86_copies679 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c21740 := (publicBatchWrapper86_copies679 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_340_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row340 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_340_5
  simp only [← c21738, ← c21739, ← c21740] at e_340_5
  have hr := e_340_5
  linear_combination hr

theorem publicBatchWrapper86_f6449 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 340 27) = a (.wire 23 63) * a (.virt 4700) := by
  have c21741 := (publicBatchWrapper86_copies679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21742 := (publicBatchWrapper86_copies679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21743 := (publicBatchWrapper86_copies679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_340_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row340 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_340_6
  simp only [← c21741, ← c21742, ← c21743] at e_340_6
  have hr := e_340_6
  linear_combination hr

theorem publicBatchWrapper86_f6450 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 340 31) = a (.wire 23 63) * a (.virt 4701) := by
  have c21744 := (publicBatchWrapper86_copies679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21745 := (publicBatchWrapper86_copies679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21746 := (publicBatchWrapper86_copies679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_340_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row340 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_340_7
  simp only [← c21744, ← c21745, ← c21746] at e_340_7
  have hr := e_340_7
  linear_combination hr

theorem publicBatchWrapper86_f6451 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 340 35) = a (.wire 23 63) * a (.virt 4702) := by
  have c21747 := (publicBatchWrapper86_copies679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21748 := (publicBatchWrapper86_copies679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21749 := (publicBatchWrapper86_copies679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_340_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row340 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_340_8
  simp only [← c21747, ← c21748, ← c21749] at e_340_8
  have hr := e_340_8
  linear_combination hr

theorem publicBatchWrapper86_f6452 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 340 39) = a (.wire 23 63) * a (.virt 4703) := by
  have c21750 := (publicBatchWrapper86_copies679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21751 := (publicBatchWrapper86_copies679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21752 := (publicBatchWrapper86_copies679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_340_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row340 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_340_9
  simp only [← c21750, ← c21751, ← c21752] at e_340_9
  have hr := e_340_9
  linear_combination hr

theorem publicBatchWrapper86_f6453 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 340 43) = a (.wire 23 63) * a (.virt 4704) := by
  have c21753 := (publicBatchWrapper86_copies679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21754 := (publicBatchWrapper86_copies679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21755 := (publicBatchWrapper86_copies679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_340_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row340 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_340_10
  simp only [← c21753, ← c21754, ← c21755] at e_340_10
  have hr := e_340_10
  linear_combination hr

theorem publicBatchWrapper86_f6454 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 340 47) = a (.wire 23 63) * a (.virt 4705) := by
  have c21756 := (publicBatchWrapper86_copies679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21757 := (publicBatchWrapper86_copies679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21758 := (publicBatchWrapper86_copies679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_340_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row340 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_340_11
  simp only [← c21756, ← c21757, ← c21758] at e_340_11
  have hr := e_340_11
  linear_combination hr

theorem publicBatchWrapper86_f6455 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 340 51) = a (.wire 23 63) * a (.virt 4706) := by
  have c21759 := (publicBatchWrapper86_copies679 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c21760 := (publicBatchWrapper86_copies680 a h).1
  have c21761 := (publicBatchWrapper86_copies680 a h).2.1
  have e_340_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row340 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_340_12
  simp only [← c21759, ← c21760, ← c21761] at e_340_12
  have hr := e_340_12
  linear_combination hr

theorem publicBatchWrapper86_f6456 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 340 55) = a (.wire 23 63) * a (.virt 4707) := by
  have c21762 := (publicBatchWrapper86_copies680 a h).2.2.1
  have c21763 := (publicBatchWrapper86_copies680 a h).2.2.2.1
  have c21764 := (publicBatchWrapper86_copies680 a h).2.2.2.2.1
  have e_340_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row340 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_340_13
  simp only [← c21762, ← c21763, ← c21764] at e_340_13
  have hr := e_340_13
  linear_combination hr

theorem publicBatchWrapper86_f6457 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 340 59) = a (.wire 23 63) * a (.virt 4708) := by
  have c21765 := (publicBatchWrapper86_copies680 a h).2.2.2.2.2.1
  have c21766 := (publicBatchWrapper86_copies680 a h).2.2.2.2.2.2.1
  have c21767 := (publicBatchWrapper86_copies680 a h).2.2.2.2.2.2.2.1
  have e_340_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row340 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_340_14
  simp only [← c21765, ← c21766, ← c21767] at e_340_14
  have hr := e_340_14
  linear_combination hr

theorem publicBatchWrapper86_f6458 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 340 63) = a (.wire 23 63) * a (.virt 4709) := by
  have c21768 := (publicBatchWrapper86_copies680 a h).2.2.2.2.2.2.2.2.1
  have c21769 := (publicBatchWrapper86_copies680 a h).2.2.2.2.2.2.2.2.2.1
  have c21770 := (publicBatchWrapper86_copies680 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_340_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row340 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_340_15
  simp only [← c21768, ← c21769, ← c21770] at e_340_15
  have hr := e_340_15
  linear_combination hr

theorem publicBatchWrapper86_f6459 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 340 67) = a (.wire 23 63) * a (.virt 4710) := by
  have c21771 := (publicBatchWrapper86_copies680 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c21772 := (publicBatchWrapper86_copies680 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21773 := (publicBatchWrapper86_copies680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_340_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row340 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_340_16
  simp only [← c21771, ← c21772, ← c21773] at e_340_16
  have hr := e_340_16
  linear_combination hr

theorem publicBatchWrapper86_f6460 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 340 71) = a (.wire 23 63) * a (.virt 4711) := by
  have c21774 := (publicBatchWrapper86_copies680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21775 := (publicBatchWrapper86_copies680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21776 := (publicBatchWrapper86_copies680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_340_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row340 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_340_17
  simp only [← c21774, ← c21775, ← c21776] at e_340_17
  have hr := e_340_17
  linear_combination hr

theorem publicBatchWrapper86_f6461 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 340 75) = a (.wire 23 63) * a (.virt 4712) := by
  have c21777 := (publicBatchWrapper86_copies680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21778 := (publicBatchWrapper86_copies680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21779 := (publicBatchWrapper86_copies680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_340_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row340 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_340_18
  simp only [← c21777, ← c21778, ← c21779] at e_340_18
  have hr := e_340_18
  linear_combination hr

theorem publicBatchWrapper86_f6462 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 340 79) = a (.wire 23 63) * a (.virt 4713) := by
  have c21780 := (publicBatchWrapper86_copies680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21781 := (publicBatchWrapper86_copies680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21782 := (publicBatchWrapper86_copies680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_340_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row340 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_340_19
  simp only [← c21780, ← c21781, ← c21782] at e_340_19
  have hr := e_340_19
  linear_combination hr

theorem publicBatchWrapper86_f6463 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 341 3) = a (.wire 23 63) * a (.virt 4714) := by
  have c21783 := (publicBatchWrapper86_copies680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21784 := (publicBatchWrapper86_copies680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21785 := (publicBatchWrapper86_copies680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_341_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row341 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_341_0
  simp only [← c21783, ← c21784, ← c21785] at e_341_0
  have hr := e_341_0
  linear_combination hr

theorem publicBatchWrapper86_f6464 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 341 7) = a (.wire 23 63) * a (.virt 4715) := by
  have c21786 := (publicBatchWrapper86_copies680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21787 := (publicBatchWrapper86_copies680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21788 := (publicBatchWrapper86_copies680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_341_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row341 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_341_1
  simp only [← c21786, ← c21787, ← c21788] at e_341_1
  have hr := e_341_1
  linear_combination hr

theorem publicBatchWrapper86_f6465 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 341 11) = a (.wire 23 63) * a (.virt 4716) := by
  have c21789 := (publicBatchWrapper86_copies680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21790 := (publicBatchWrapper86_copies680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21791 := (publicBatchWrapper86_copies680 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_341_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row341 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_341_2
  simp only [← c21789, ← c21790, ← c21791] at e_341_2
  have hr := e_341_2
  linear_combination hr

theorem publicBatchWrapper86_f6466 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 341 15) = a (.wire 23 63) * a (.virt 4717) := by
  have c21792 := (publicBatchWrapper86_copies681 a h).1
  have c21793 := (publicBatchWrapper86_copies681 a h).2.1
  have c21794 := (publicBatchWrapper86_copies681 a h).2.2.1
  have e_341_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row341 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_341_3
  simp only [← c21792, ← c21793, ← c21794] at e_341_3
  have hr := e_341_3
  linear_combination hr

theorem publicBatchWrapper86_f6467 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 341 19) = a (.wire 23 63) * a (.virt 4718) := by
  have c21795 := (publicBatchWrapper86_copies681 a h).2.2.2.1
  have c21796 := (publicBatchWrapper86_copies681 a h).2.2.2.2.1
  have c21797 := (publicBatchWrapper86_copies681 a h).2.2.2.2.2.1
  have e_341_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row341 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_341_4
  simp only [← c21795, ← c21796, ← c21797] at e_341_4
  have hr := e_341_4
  linear_combination hr

theorem publicBatchWrapper86_f6468 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 341 23) = a (.wire 23 63) * a (.virt 4719) := by
  have c21798 := (publicBatchWrapper86_copies681 a h).2.2.2.2.2.2.1
  have c21799 := (publicBatchWrapper86_copies681 a h).2.2.2.2.2.2.2.1
  have c21800 := (publicBatchWrapper86_copies681 a h).2.2.2.2.2.2.2.2.1
  have e_341_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row341 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_341_5
  simp only [← c21798, ← c21799, ← c21800] at e_341_5
  have hr := e_341_5
  linear_combination hr

theorem publicBatchWrapper86_f6469 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 341 27) = a (.wire 23 63) * a (.virt 4720) := by
  have c21801 := (publicBatchWrapper86_copies681 a h).2.2.2.2.2.2.2.2.2.1
  have c21802 := (publicBatchWrapper86_copies681 a h).2.2.2.2.2.2.2.2.2.2.1
  have c21803 := (publicBatchWrapper86_copies681 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_341_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row341 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_341_6
  simp only [← c21801, ← c21802, ← c21803] at e_341_6
  have hr := e_341_6
  linear_combination hr

theorem publicBatchWrapper86_f6470 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 341 31) = a (.wire 23 63) * a (.virt 4721) := by
  have c21804 := (publicBatchWrapper86_copies681 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21805 := (publicBatchWrapper86_copies681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21806 := (publicBatchWrapper86_copies681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_341_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row341 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_341_7
  simp only [← c21804, ← c21805, ← c21806] at e_341_7
  have hr := e_341_7
  linear_combination hr

theorem publicBatchWrapper86_f6471 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 341 35) = a (.wire 23 63) * a (.virt 4722) := by
  have c21807 := (publicBatchWrapper86_copies681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21808 := (publicBatchWrapper86_copies681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21809 := (publicBatchWrapper86_copies681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_341_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row341 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_341_8
  simp only [← c21807, ← c21808, ← c21809] at e_341_8
  have hr := e_341_8
  linear_combination hr

theorem publicBatchWrapper86_f6472 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 341 39) = a (.wire 23 63) * a (.virt 4723) := by
  have c21810 := (publicBatchWrapper86_copies681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21811 := (publicBatchWrapper86_copies681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21812 := (publicBatchWrapper86_copies681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_341_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row341 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_341_9
  simp only [← c21810, ← c21811, ← c21812] at e_341_9
  have hr := e_341_9
  linear_combination hr

theorem publicBatchWrapper86_f6473 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 341 43) = a (.wire 23 63) * a (.virt 4724) := by
  have c21813 := (publicBatchWrapper86_copies681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21814 := (publicBatchWrapper86_copies681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21815 := (publicBatchWrapper86_copies681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_341_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row341 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_341_10
  simp only [← c21813, ← c21814, ← c21815] at e_341_10
  have hr := e_341_10
  linear_combination hr

theorem publicBatchWrapper86_f6474 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 341 47) = a (.wire 23 63) * a (.virt 4725) := by
  have c21816 := (publicBatchWrapper86_copies681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21817 := (publicBatchWrapper86_copies681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21818 := (publicBatchWrapper86_copies681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_341_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row341 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_341_11
  simp only [← c21816, ← c21817, ← c21818] at e_341_11
  have hr := e_341_11
  linear_combination hr

theorem publicBatchWrapper86_f6475 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 341 51) = a (.wire 23 63) * a (.virt 4726) := by
  have c21819 := (publicBatchWrapper86_copies681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21820 := (publicBatchWrapper86_copies681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21821 := (publicBatchWrapper86_copies681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_341_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row341 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_341_12
  simp only [← c21819, ← c21820, ← c21821] at e_341_12
  have hr := e_341_12
  linear_combination hr

theorem publicBatchWrapper86_f6476 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 341 55) = a (.wire 23 63) * a (.virt 4727) := by
  have c21822 := (publicBatchWrapper86_copies681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21823 := (publicBatchWrapper86_copies681 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c21824 := (publicBatchWrapper86_copies682 a h).1
  have e_341_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row341 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_341_13
  simp only [← c21822, ← c21823, ← c21824] at e_341_13
  have hr := e_341_13
  linear_combination hr

theorem publicBatchWrapper86_f6477 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 341 59) = a (.wire 23 63) * a (.virt 4728) := by
  have c21825 := (publicBatchWrapper86_copies682 a h).2.1
  have c21826 := (publicBatchWrapper86_copies682 a h).2.2.1
  have c21827 := (publicBatchWrapper86_copies682 a h).2.2.2.1
  have e_341_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row341 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_341_14
  simp only [← c21825, ← c21826, ← c21827] at e_341_14
  have hr := e_341_14
  linear_combination hr

theorem publicBatchWrapper86_f6478 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 341 63) = a (.wire 23 63) * a (.virt 4729) := by
  have c21828 := (publicBatchWrapper86_copies682 a h).2.2.2.2.1
  have c21829 := (publicBatchWrapper86_copies682 a h).2.2.2.2.2.1
  have c21830 := (publicBatchWrapper86_copies682 a h).2.2.2.2.2.2.1
  have e_341_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row341 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_341_15
  simp only [← c21828, ← c21829, ← c21830] at e_341_15
  have hr := e_341_15
  linear_combination hr

theorem publicBatchWrapper86_f6479 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 341 67) = a (.wire 23 63) * a (.virt 4730) := by
  have c21831 := (publicBatchWrapper86_copies682 a h).2.2.2.2.2.2.2.1
  have c21832 := (publicBatchWrapper86_copies682 a h).2.2.2.2.2.2.2.2.1
  have c21833 := (publicBatchWrapper86_copies682 a h).2.2.2.2.2.2.2.2.2.1
  have e_341_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row341 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_341_16
  simp only [← c21831, ← c21832, ← c21833] at e_341_16
  have hr := e_341_16
  linear_combination hr

theorem publicBatchWrapper86_f6480 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 341 71) = a (.wire 23 63) * a (.virt 4731) := by
  have c21834 := (publicBatchWrapper86_copies682 a h).2.2.2.2.2.2.2.2.2.2.1
  have c21835 := (publicBatchWrapper86_copies682 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c21836 := (publicBatchWrapper86_copies682 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_341_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row341 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_341_17
  simp only [← c21834, ← c21835, ← c21836] at e_341_17
  have hr := e_341_17
  linear_combination hr

theorem publicBatchWrapper86_f6481 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 341 75) = a (.wire 23 63) * a (.virt 4732) := by
  have c21837 := (publicBatchWrapper86_copies682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21838 := (publicBatchWrapper86_copies682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21839 := (publicBatchWrapper86_copies682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_341_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row341 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_341_18
  simp only [← c21837, ← c21838, ← c21839] at e_341_18
  have hr := e_341_18
  linear_combination hr

theorem publicBatchWrapper86_f6482 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 341 79) = a (.wire 23 63) * a (.virt 4733) := by
  have c21840 := (publicBatchWrapper86_copies682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21841 := (publicBatchWrapper86_copies682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21842 := (publicBatchWrapper86_copies682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_341_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row341 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_341_19
  simp only [← c21840, ← c21841, ← c21842] at e_341_19
  have hr := e_341_19
  linear_combination hr

theorem publicBatchWrapper86_f6483 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 342 3) = a (.wire 23 63) * a (.virt 4734) := by
  have c21843 := (publicBatchWrapper86_copies682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21844 := (publicBatchWrapper86_copies682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21845 := (publicBatchWrapper86_copies682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_342_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row342 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_342_0
  simp only [← c21843, ← c21844, ← c21845] at e_342_0
  have hr := e_342_0
  linear_combination hr

theorem publicBatchWrapper86_f6484 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 342 7) = a (.wire 23 63) * a (.virt 4735) := by
  have c21846 := (publicBatchWrapper86_copies682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21847 := (publicBatchWrapper86_copies682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21848 := (publicBatchWrapper86_copies682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_342_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row342 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_342_1
  simp only [← c21846, ← c21847, ← c21848] at e_342_1
  have hr := e_342_1
  linear_combination hr

theorem publicBatchWrapper86_f6485 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 342 11) = a (.wire 23 63) * a (.virt 4736) := by
  have c21849 := (publicBatchWrapper86_copies682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21850 := (publicBatchWrapper86_copies682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21851 := (publicBatchWrapper86_copies682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_342_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row342 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_342_2
  simp only [← c21849, ← c21850, ← c21851] at e_342_2
  have hr := e_342_2
  linear_combination hr

theorem publicBatchWrapper86_f6486 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 342 15) = a (.wire 23 63) * a (.virt 4737) := by
  have c21852 := (publicBatchWrapper86_copies682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21853 := (publicBatchWrapper86_copies682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21854 := (publicBatchWrapper86_copies682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_342_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row342 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_342_3
  simp only [← c21852, ← c21853, ← c21854] at e_342_3
  have hr := e_342_3
  linear_combination hr

theorem publicBatchWrapper86_f6487 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 342 19) = a (.wire 23 63) * a (.virt 4738) := by
  have c21855 := (publicBatchWrapper86_copies682 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c21856 := (publicBatchWrapper86_copies683 a h).1
  have c21857 := (publicBatchWrapper86_copies683 a h).2.1
  have e_342_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row342 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_342_4
  simp only [← c21855, ← c21856, ← c21857] at e_342_4
  have hr := e_342_4
  linear_combination hr

theorem publicBatchWrapper86_f6488 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 342 23) = a (.wire 23 63) * a (.virt 4739) := by
  have c21858 := (publicBatchWrapper86_copies683 a h).2.2.1
  have c21859 := (publicBatchWrapper86_copies683 a h).2.2.2.1
  have c21860 := (publicBatchWrapper86_copies683 a h).2.2.2.2.1
  have e_342_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row342 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_342_5
  simp only [← c21858, ← c21859, ← c21860] at e_342_5
  have hr := e_342_5
  linear_combination hr

theorem publicBatchWrapper86_f6489 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 342 27) = a (.wire 23 63) * a (.virt 4740) := by
  have c21861 := (publicBatchWrapper86_copies683 a h).2.2.2.2.2.1
  have c21862 := (publicBatchWrapper86_copies683 a h).2.2.2.2.2.2.1
  have c21863 := (publicBatchWrapper86_copies683 a h).2.2.2.2.2.2.2.1
  have e_342_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row342 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_342_6
  simp only [← c21861, ← c21862, ← c21863] at e_342_6
  have hr := e_342_6
  linear_combination hr

theorem publicBatchWrapper86_f6490 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 342 31) = a (.wire 23 63) * a (.virt 4741) := by
  have c21864 := (publicBatchWrapper86_copies683 a h).2.2.2.2.2.2.2.2.1
  have c21865 := (publicBatchWrapper86_copies683 a h).2.2.2.2.2.2.2.2.2.1
  have c21866 := (publicBatchWrapper86_copies683 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_342_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row342 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_342_7
  simp only [← c21864, ← c21865, ← c21866] at e_342_7
  have hr := e_342_7
  linear_combination hr

theorem publicBatchWrapper86_f6491 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 342 35) = a (.wire 23 63) * a (.virt 4742) := by
  have c21867 := (publicBatchWrapper86_copies683 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c21868 := (publicBatchWrapper86_copies683 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21869 := (publicBatchWrapper86_copies683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_342_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row342 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_342_8
  simp only [← c21867, ← c21868, ← c21869] at e_342_8
  have hr := e_342_8
  linear_combination hr

theorem publicBatchWrapper86_f6492 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 342 39) = a (.wire 23 63) * a (.virt 4743) := by
  have c21870 := (publicBatchWrapper86_copies683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21871 := (publicBatchWrapper86_copies683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21872 := (publicBatchWrapper86_copies683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_342_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row342 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_342_9
  simp only [← c21870, ← c21871, ← c21872] at e_342_9
  have hr := e_342_9
  linear_combination hr

theorem publicBatchWrapper86_f6493 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 342 43) = a (.wire 23 63) * a (.virt 4744) := by
  have c21873 := (publicBatchWrapper86_copies683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21874 := (publicBatchWrapper86_copies683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21875 := (publicBatchWrapper86_copies683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_342_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row342 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_342_10
  simp only [← c21873, ← c21874, ← c21875] at e_342_10
  have hr := e_342_10
  linear_combination hr

theorem publicBatchWrapper86_f6494 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 342 47) = a (.wire 23 63) * a (.virt 4745) := by
  have c21876 := (publicBatchWrapper86_copies683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21877 := (publicBatchWrapper86_copies683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21878 := (publicBatchWrapper86_copies683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_342_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row342 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_342_11
  simp only [← c21876, ← c21877, ← c21878] at e_342_11
  have hr := e_342_11
  linear_combination hr

theorem publicBatchWrapper86_f6495 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 342 51) = a (.wire 23 63) * a (.virt 4746) := by
  have c21879 := (publicBatchWrapper86_copies683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21880 := (publicBatchWrapper86_copies683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21881 := (publicBatchWrapper86_copies683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_342_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row342 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_342_12
  simp only [← c21879, ← c21880, ← c21881] at e_342_12
  have hr := e_342_12
  linear_combination hr

theorem publicBatchWrapper86_f6496 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 342 55) = a (.wire 23 63) * a (.virt 4747) := by
  have c21882 := (publicBatchWrapper86_copies683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21883 := (publicBatchWrapper86_copies683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21884 := (publicBatchWrapper86_copies683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_342_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row342 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_342_13
  simp only [← c21882, ← c21883, ← c21884] at e_342_13
  have hr := e_342_13
  linear_combination hr

theorem publicBatchWrapper86_f6497 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 342 59) = a (.wire 23 63) * a (.virt 4748) := by
  have c21885 := (publicBatchWrapper86_copies683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21886 := (publicBatchWrapper86_copies683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21887 := (publicBatchWrapper86_copies683 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_342_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row342 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_342_14
  simp only [← c21885, ← c21886, ← c21887] at e_342_14
  have hr := e_342_14
  linear_combination hr

theorem publicBatchWrapper86_f6498 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 342 63) = a (.wire 23 63) * a (.virt 4749) := by
  have c21888 := (publicBatchWrapper86_copies684 a h).1
  have c21889 := (publicBatchWrapper86_copies684 a h).2.1
  have c21890 := (publicBatchWrapper86_copies684 a h).2.2.1
  have e_342_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row342 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_342_15
  simp only [← c21888, ← c21889, ← c21890] at e_342_15
  have hr := e_342_15
  linear_combination hr

theorem publicBatchWrapper86_f6499 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 342 67) = a (.wire 23 63) * a (.virt 4750) := by
  have c21891 := (publicBatchWrapper86_copies684 a h).2.2.2.1
  have c21892 := (publicBatchWrapper86_copies684 a h).2.2.2.2.1
  have c21893 := (publicBatchWrapper86_copies684 a h).2.2.2.2.2.1
  have e_342_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row342 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_342_16
  simp only [← c21891, ← c21892, ← c21893] at e_342_16
  have hr := e_342_16
  linear_combination hr

theorem publicBatchWrapper86_f6500 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 342 71) = a (.wire 23 63) * a (.virt 4751) := by
  have c21894 := (publicBatchWrapper86_copies684 a h).2.2.2.2.2.2.1
  have c21895 := (publicBatchWrapper86_copies684 a h).2.2.2.2.2.2.2.1
  have c21896 := (publicBatchWrapper86_copies684 a h).2.2.2.2.2.2.2.2.1
  have e_342_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row342 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_342_17
  simp only [← c21894, ← c21895, ← c21896] at e_342_17
  have hr := e_342_17
  linear_combination hr

theorem publicBatchWrapper86_f6501 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 342 75) = a (.wire 23 63) * a (.virt 4752) := by
  have c21897 := (publicBatchWrapper86_copies684 a h).2.2.2.2.2.2.2.2.2.1
  have c21898 := (publicBatchWrapper86_copies684 a h).2.2.2.2.2.2.2.2.2.2.1
  have c21899 := (publicBatchWrapper86_copies684 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_342_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row342 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_342_18
  simp only [← c21897, ← c21898, ← c21899] at e_342_18
  have hr := e_342_18
  linear_combination hr

theorem publicBatchWrapper86_f6502 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 342 79) = a (.wire 23 63) * a (.virt 4753) := by
  have c21900 := (publicBatchWrapper86_copies684 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21901 := (publicBatchWrapper86_copies684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21902 := (publicBatchWrapper86_copies684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_342_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row342 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_342_19
  simp only [← c21900, ← c21901, ← c21902] at e_342_19
  have hr := e_342_19
  linear_combination hr

theorem publicBatchWrapper86_f6503 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 343 3) = a (.wire 23 63) * a (.virt 4754) := by
  have c21903 := (publicBatchWrapper86_copies684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21904 := (publicBatchWrapper86_copies684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21905 := (publicBatchWrapper86_copies684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_343_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row343 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_343_0
  simp only [← c21903, ← c21904, ← c21905] at e_343_0
  have hr := e_343_0
  linear_combination hr

theorem publicBatchWrapper86_f6504 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 343 7) = a (.wire 23 63) * a (.virt 4755) := by
  have c21906 := (publicBatchWrapper86_copies684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21907 := (publicBatchWrapper86_copies684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21908 := (publicBatchWrapper86_copies684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_343_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row343 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_343_1
  simp only [← c21906, ← c21907, ← c21908] at e_343_1
  have hr := e_343_1
  linear_combination hr

theorem publicBatchWrapper86_f6505 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 343 11) = a (.wire 23 63) * a (.virt 4756) := by
  have c21909 := (publicBatchWrapper86_copies684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21910 := (publicBatchWrapper86_copies684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21911 := (publicBatchWrapper86_copies684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_343_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row343 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_343_2
  simp only [← c21909, ← c21910, ← c21911] at e_343_2
  have hr := e_343_2
  linear_combination hr

theorem publicBatchWrapper86_f6506 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 343 15) = a (.wire 23 63) * a (.virt 4757) := by
  have c21912 := (publicBatchWrapper86_copies684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21913 := (publicBatchWrapper86_copies684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21914 := (publicBatchWrapper86_copies684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_343_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row343 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_343_3
  simp only [← c21912, ← c21913, ← c21914] at e_343_3
  have hr := e_343_3
  linear_combination hr

theorem publicBatchWrapper86_f6507 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 343 19) = a (.wire 23 63) * a (.virt 4758) := by
  have c21915 := (publicBatchWrapper86_copies684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21916 := (publicBatchWrapper86_copies684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21917 := (publicBatchWrapper86_copies684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_343_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row343 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_343_4
  simp only [← c21915, ← c21916, ← c21917] at e_343_4
  have hr := e_343_4
  linear_combination hr

theorem publicBatchWrapper86_f6508 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 343 23) = a (.wire 23 63) * a (.virt 4759) := by
  have c21918 := (publicBatchWrapper86_copies684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21919 := (publicBatchWrapper86_copies684 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c21920 := (publicBatchWrapper86_copies685 a h).1
  have e_343_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row343 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_343_5
  simp only [← c21918, ← c21919, ← c21920] at e_343_5
  have hr := e_343_5
  linear_combination hr

theorem publicBatchWrapper86_f6509 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 343 27) = a (.wire 23 63) * a (.virt 4760) := by
  have c21921 := (publicBatchWrapper86_copies685 a h).2.1
  have c21922 := (publicBatchWrapper86_copies685 a h).2.2.1
  have c21923 := (publicBatchWrapper86_copies685 a h).2.2.2.1
  have e_343_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row343 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_343_6
  simp only [← c21921, ← c21922, ← c21923] at e_343_6
  have hr := e_343_6
  linear_combination hr

theorem publicBatchWrapper86_f6510 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 343 31) = a (.wire 23 63) * a (.virt 4761) := by
  have c21924 := (publicBatchWrapper86_copies685 a h).2.2.2.2.1
  have c21925 := (publicBatchWrapper86_copies685 a h).2.2.2.2.2.1
  have c21926 := (publicBatchWrapper86_copies685 a h).2.2.2.2.2.2.1
  have e_343_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row343 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_343_7
  simp only [← c21924, ← c21925, ← c21926] at e_343_7
  have hr := e_343_7
  linear_combination hr

theorem publicBatchWrapper86_f6511 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 343 35) = a (.wire 23 63) * a (.virt 4762) := by
  have c21927 := (publicBatchWrapper86_copies685 a h).2.2.2.2.2.2.2.1
  have c21928 := (publicBatchWrapper86_copies685 a h).2.2.2.2.2.2.2.2.1
  have c21929 := (publicBatchWrapper86_copies685 a h).2.2.2.2.2.2.2.2.2.1
  have e_343_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row343 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_343_8
  simp only [← c21927, ← c21928, ← c21929] at e_343_8
  have hr := e_343_8
  linear_combination hr

theorem publicBatchWrapper86_f6512 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 343 39) = a (.wire 23 63) * a (.virt 4763) := by
  have c21930 := (publicBatchWrapper86_copies685 a h).2.2.2.2.2.2.2.2.2.2.1
  have c21931 := (publicBatchWrapper86_copies685 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c21932 := (publicBatchWrapper86_copies685 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_343_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row343 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_343_9
  simp only [← c21930, ← c21931, ← c21932] at e_343_9
  have hr := e_343_9
  linear_combination hr

theorem publicBatchWrapper86_f6513 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 343 43) = a (.wire 23 63) * a (.virt 4764) := by
  have c21933 := (publicBatchWrapper86_copies685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21934 := (publicBatchWrapper86_copies685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21935 := (publicBatchWrapper86_copies685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_343_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row343 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_343_10
  simp only [← c21933, ← c21934, ← c21935] at e_343_10
  have hr := e_343_10
  linear_combination hr

theorem publicBatchWrapper86_f6514 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 343 47) = a (.wire 23 63) * a (.virt 4765) := by
  have c21936 := (publicBatchWrapper86_copies685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21937 := (publicBatchWrapper86_copies685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21938 := (publicBatchWrapper86_copies685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_343_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row343 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_343_11
  simp only [← c21936, ← c21937, ← c21938] at e_343_11
  have hr := e_343_11
  linear_combination hr

theorem publicBatchWrapper86_f6515 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 343 51) = a (.wire 23 63) * a (.virt 4766) := by
  have c21939 := (publicBatchWrapper86_copies685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21940 := (publicBatchWrapper86_copies685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21941 := (publicBatchWrapper86_copies685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_343_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row343 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_343_12
  simp only [← c21939, ← c21940, ← c21941] at e_343_12
  have hr := e_343_12
  linear_combination hr

theorem publicBatchWrapper86_f6516 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 343 55) = a (.wire 23 63) * a (.virt 4767) := by
  have c21942 := (publicBatchWrapper86_copies685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21943 := (publicBatchWrapper86_copies685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21944 := (publicBatchWrapper86_copies685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_343_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row343 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_343_13
  simp only [← c21942, ← c21943, ← c21944] at e_343_13
  have hr := e_343_13
  linear_combination hr

theorem publicBatchWrapper86_f6517 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 343 59) = a (.wire 23 63) * a (.virt 4768) := by
  have c21945 := (publicBatchWrapper86_copies685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21946 := (publicBatchWrapper86_copies685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21947 := (publicBatchWrapper86_copies685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_343_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row343 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_343_14
  simp only [← c21945, ← c21946, ← c21947] at e_343_14
  have hr := e_343_14
  linear_combination hr

theorem publicBatchWrapper86_f6518 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 343 63) = a (.wire 23 63) * a (.virt 4769) := by
  have c21948 := (publicBatchWrapper86_copies685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21949 := (publicBatchWrapper86_copies685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21950 := (publicBatchWrapper86_copies685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_343_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row343 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_343_15
  simp only [← c21948, ← c21949, ← c21950] at e_343_15
  have hr := e_343_15
  linear_combination hr

theorem publicBatchWrapper86_f6519 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 343 67) = a (.wire 26 19) * a (.virt 4810) := by
  have c21951 := (publicBatchWrapper86_copies685 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c21952 := (publicBatchWrapper86_copies686 a h).1
  have c21953 := (publicBatchWrapper86_copies686 a h).2.1
  have e_343_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row343 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_343_16
  simp only [← c21951, ← c21952, ← c21953] at e_343_16
  have hr := e_343_16
  linear_combination hr

theorem publicBatchWrapper86_f6520 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 343 71) = a (.wire 26 19) * a (.virt 4811) := by
  have c21954 := (publicBatchWrapper86_copies686 a h).2.2.1
  have c21955 := (publicBatchWrapper86_copies686 a h).2.2.2.1
  have c21956 := (publicBatchWrapper86_copies686 a h).2.2.2.2.1
  have e_343_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row343 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_343_17
  simp only [← c21954, ← c21955, ← c21956] at e_343_17
  have hr := e_343_17
  linear_combination hr

theorem publicBatchWrapper86_f6521 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 343 75) = a (.wire 26 19) * a (.virt 4812) := by
  have c21957 := (publicBatchWrapper86_copies686 a h).2.2.2.2.2.1
  have c21958 := (publicBatchWrapper86_copies686 a h).2.2.2.2.2.2.1
  have c21959 := (publicBatchWrapper86_copies686 a h).2.2.2.2.2.2.2.1
  have e_343_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row343 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_343_18
  simp only [← c21957, ← c21958, ← c21959] at e_343_18
  have hr := e_343_18
  linear_combination hr

theorem publicBatchWrapper86_f6522 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 343 79) = a (.wire 26 19) * a (.virt 4813) := by
  have c21960 := (publicBatchWrapper86_copies686 a h).2.2.2.2.2.2.2.2.1
  have c21961 := (publicBatchWrapper86_copies686 a h).2.2.2.2.2.2.2.2.2.1
  have c21962 := (publicBatchWrapper86_copies686 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_343_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row343 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_343_19
  simp only [← c21960, ← c21961, ← c21962] at e_343_19
  have hr := e_343_19
  linear_combination hr

theorem publicBatchWrapper86_f6523 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 344 3) = a (.wire 26 19) * a (.virt 4814) := by
  have c21963 := (publicBatchWrapper86_copies686 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c21964 := (publicBatchWrapper86_copies686 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21965 := (publicBatchWrapper86_copies686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_344_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row344 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_344_0
  simp only [← c21963, ← c21964, ← c21965] at e_344_0
  have hr := e_344_0
  linear_combination hr

theorem publicBatchWrapper86_f6524 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 344 7) = a (.wire 26 19) * a (.virt 4815) := by
  have c21966 := (publicBatchWrapper86_copies686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21967 := (publicBatchWrapper86_copies686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21968 := (publicBatchWrapper86_copies686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_344_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row344 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_344_1
  simp only [← c21966, ← c21967, ← c21968] at e_344_1
  have hr := e_344_1
  linear_combination hr

theorem publicBatchWrapper86_f6525 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 344 11) = a (.wire 26 19) * a (.virt 4816) := by
  have c21969 := (publicBatchWrapper86_copies686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21970 := (publicBatchWrapper86_copies686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21971 := (publicBatchWrapper86_copies686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_344_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row344 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_344_2
  simp only [← c21969, ← c21970, ← c21971] at e_344_2
  have hr := e_344_2
  linear_combination hr

theorem publicBatchWrapper86_f6526 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 344 15) = a (.wire 26 19) * a (.virt 4817) := by
  have c21972 := (publicBatchWrapper86_copies686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21973 := (publicBatchWrapper86_copies686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21974 := (publicBatchWrapper86_copies686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_344_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row344 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_344_3
  simp only [← c21972, ← c21973, ← c21974] at e_344_3
  have hr := e_344_3
  linear_combination hr

theorem publicBatchWrapper86_f6527 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 344 19) = a (.wire 26 19) * a (.virt 4818) := by
  have c21975 := (publicBatchWrapper86_copies686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21976 := (publicBatchWrapper86_copies686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21977 := (publicBatchWrapper86_copies686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_344_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row344 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_344_4
  simp only [← c21975, ← c21976, ← c21977] at e_344_4
  have hr := e_344_4
  linear_combination hr

theorem publicBatchWrapper86_f6528 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 344 23) = a (.wire 26 19) * a (.virt 4819) := by
  have c21978 := (publicBatchWrapper86_copies686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21979 := (publicBatchWrapper86_copies686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21980 := (publicBatchWrapper86_copies686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_344_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row344 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_344_5
  simp only [← c21978, ← c21979, ← c21980] at e_344_5
  have hr := e_344_5
  linear_combination hr

theorem publicBatchWrapper86_f6529 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 344 27) = a (.wire 26 19) * a (.virt 4820) := by
  have c21981 := (publicBatchWrapper86_copies686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21982 := (publicBatchWrapper86_copies686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21983 := (publicBatchWrapper86_copies686 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_344_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row344 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_344_6
  simp only [← c21981, ← c21982, ← c21983] at e_344_6
  have hr := e_344_6
  linear_combination hr

theorem publicBatchWrapper86_f6530 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 344 31) = a (.wire 26 19) * a (.virt 4821) := by
  have c21984 := (publicBatchWrapper86_copies687 a h).1
  have c21985 := (publicBatchWrapper86_copies687 a h).2.1
  have c21986 := (publicBatchWrapper86_copies687 a h).2.2.1
  have e_344_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row344 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_344_7
  simp only [← c21984, ← c21985, ← c21986] at e_344_7
  have hr := e_344_7
  linear_combination hr

theorem publicBatchWrapper86_f6531 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 344 35) = a (.wire 26 19) * a (.virt 4822) := by
  have c21987 := (publicBatchWrapper86_copies687 a h).2.2.2.1
  have c21988 := (publicBatchWrapper86_copies687 a h).2.2.2.2.1
  have c21989 := (publicBatchWrapper86_copies687 a h).2.2.2.2.2.1
  have e_344_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row344 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_344_8
  simp only [← c21987, ← c21988, ← c21989] at e_344_8
  have hr := e_344_8
  linear_combination hr

theorem publicBatchWrapper86_f6532 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 344 39) = a (.wire 26 19) * a (.virt 4823) := by
  have c21990 := (publicBatchWrapper86_copies687 a h).2.2.2.2.2.2.1
  have c21991 := (publicBatchWrapper86_copies687 a h).2.2.2.2.2.2.2.1
  have c21992 := (publicBatchWrapper86_copies687 a h).2.2.2.2.2.2.2.2.1
  have e_344_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row344 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_344_9
  simp only [← c21990, ← c21991, ← c21992] at e_344_9
  have hr := e_344_9
  linear_combination hr

theorem publicBatchWrapper86_f6533 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 344 43) = a (.wire 26 19) * a (.virt 4824) := by
  have c21993 := (publicBatchWrapper86_copies687 a h).2.2.2.2.2.2.2.2.2.1
  have c21994 := (publicBatchWrapper86_copies687 a h).2.2.2.2.2.2.2.2.2.2.1
  have c21995 := (publicBatchWrapper86_copies687 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_344_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row344 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_344_10
  simp only [← c21993, ← c21994, ← c21995] at e_344_10
  have hr := e_344_10
  linear_combination hr

theorem publicBatchWrapper86_f6534 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 344 47) = a (.wire 26 19) * a (.virt 4825) := by
  have c21996 := (publicBatchWrapper86_copies687 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21997 := (publicBatchWrapper86_copies687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c21998 := (publicBatchWrapper86_copies687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_344_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row344 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_344_11
  simp only [← c21996, ← c21997, ← c21998] at e_344_11
  have hr := e_344_11
  linear_combination hr

theorem publicBatchWrapper86_f6535 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 344 51) = a (.wire 26 19) * a (.virt 4826) := by
  have c21999 := (publicBatchWrapper86_copies687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22000 := (publicBatchWrapper86_copies687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22001 := (publicBatchWrapper86_copies687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_344_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row344 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_344_12
  simp only [← c21999, ← c22000, ← c22001] at e_344_12
  have hr := e_344_12
  linear_combination hr

theorem publicBatchWrapper86_f6536 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 344 55) = a (.wire 26 19) * a (.virt 4827) := by
  have c22002 := (publicBatchWrapper86_copies687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22003 := (publicBatchWrapper86_copies687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22004 := (publicBatchWrapper86_copies687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_344_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row344 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_344_13
  simp only [← c22002, ← c22003, ← c22004] at e_344_13
  have hr := e_344_13
  linear_combination hr

theorem publicBatchWrapper86_f6537 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 344 59) = a (.wire 26 19) * a (.virt 4828) := by
  have c22005 := (publicBatchWrapper86_copies687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22006 := (publicBatchWrapper86_copies687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22007 := (publicBatchWrapper86_copies687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_344_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row344 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_344_14
  simp only [← c22005, ← c22006, ← c22007] at e_344_14
  have hr := e_344_14
  linear_combination hr

theorem publicBatchWrapper86_f6538 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 344 63) = a (.wire 26 19) * a (.virt 4829) := by
  have c22008 := (publicBatchWrapper86_copies687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22009 := (publicBatchWrapper86_copies687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22010 := (publicBatchWrapper86_copies687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_344_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row344 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_344_15
  simp only [← c22008, ← c22009, ← c22010] at e_344_15
  have hr := e_344_15
  linear_combination hr

theorem publicBatchWrapper86_f6539 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 344 67) = a (.wire 26 19) * a (.virt 4830) := by
  have c22011 := (publicBatchWrapper86_copies687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22012 := (publicBatchWrapper86_copies687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22013 := (publicBatchWrapper86_copies687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_344_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row344 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_344_16
  simp only [← c22011, ← c22012, ← c22013] at e_344_16
  have hr := e_344_16
  linear_combination hr

theorem publicBatchWrapper86_f6540 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 344 71) = a (.wire 26 19) * a (.virt 4831) := by
  have c22014 := (publicBatchWrapper86_copies687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22015 := (publicBatchWrapper86_copies687 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c22016 := (publicBatchWrapper86_copies688 a h).1
  have e_344_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row344 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_344_17
  simp only [← c22014, ← c22015, ← c22016] at e_344_17
  have hr := e_344_17
  linear_combination hr

theorem publicBatchWrapper86_f6541 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 344 75) = a (.wire 26 19) * a (.virt 4832) := by
  have c22017 := (publicBatchWrapper86_copies688 a h).2.1
  have c22018 := (publicBatchWrapper86_copies688 a h).2.2.1
  have c22019 := (publicBatchWrapper86_copies688 a h).2.2.2.1
  have e_344_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row344 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_344_18
  simp only [← c22017, ← c22018, ← c22019] at e_344_18
  have hr := e_344_18
  linear_combination hr

theorem publicBatchWrapper86_f6542 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 344 79) = a (.wire 26 19) * a (.virt 4833) := by
  have c22020 := (publicBatchWrapper86_copies688 a h).2.2.2.2.1
  have c22021 := (publicBatchWrapper86_copies688 a h).2.2.2.2.2.1
  have c22022 := (publicBatchWrapper86_copies688 a h).2.2.2.2.2.2.1
  have e_344_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row344 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_344_19
  simp only [← c22020, ← c22021, ← c22022] at e_344_19
  have hr := e_344_19
  linear_combination hr

theorem publicBatchWrapper86_f6543 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 345 3) = a (.wire 26 19) * a (.virt 4834) := by
  have c22023 := (publicBatchWrapper86_copies688 a h).2.2.2.2.2.2.2.1
  have c22024 := (publicBatchWrapper86_copies688 a h).2.2.2.2.2.2.2.2.1
  have c22025 := (publicBatchWrapper86_copies688 a h).2.2.2.2.2.2.2.2.2.1
  have e_345_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row345 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_345_0
  simp only [← c22023, ← c22024, ← c22025] at e_345_0
  have hr := e_345_0
  linear_combination hr

theorem publicBatchWrapper86_f6544 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 345 7) = a (.wire 26 19) * a (.virt 4835) := by
  have c22026 := (publicBatchWrapper86_copies688 a h).2.2.2.2.2.2.2.2.2.2.1
  have c22027 := (publicBatchWrapper86_copies688 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c22028 := (publicBatchWrapper86_copies688 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_345_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row345 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_345_1
  simp only [← c22026, ← c22027, ← c22028] at e_345_1
  have hr := e_345_1
  linear_combination hr

theorem publicBatchWrapper86_f6545 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 345 11) = a (.wire 26 19) * a (.virt 4836) := by
  have c22029 := (publicBatchWrapper86_copies688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22030 := (publicBatchWrapper86_copies688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22031 := (publicBatchWrapper86_copies688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_345_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row345 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_345_2
  simp only [← c22029, ← c22030, ← c22031] at e_345_2
  have hr := e_345_2
  linear_combination hr

theorem publicBatchWrapper86_f6546 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 345 15) = a (.wire 26 19) * a (.virt 4837) := by
  have c22032 := (publicBatchWrapper86_copies688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22033 := (publicBatchWrapper86_copies688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22034 := (publicBatchWrapper86_copies688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_345_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row345 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_345_3
  simp only [← c22032, ← c22033, ← c22034] at e_345_3
  have hr := e_345_3
  linear_combination hr

theorem publicBatchWrapper86_f6547 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 345 19) = a (.wire 26 19) * a (.virt 4838) := by
  have c22035 := (publicBatchWrapper86_copies688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22036 := (publicBatchWrapper86_copies688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22037 := (publicBatchWrapper86_copies688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_345_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row345 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_345_4
  simp only [← c22035, ← c22036, ← c22037] at e_345_4
  have hr := e_345_4
  linear_combination hr

theorem publicBatchWrapper86_f6548 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 345 23) = a (.wire 26 19) * a (.virt 4839) := by
  have c22038 := (publicBatchWrapper86_copies688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22039 := (publicBatchWrapper86_copies688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22040 := (publicBatchWrapper86_copies688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_345_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row345 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_345_5
  simp only [← c22038, ← c22039, ← c22040] at e_345_5
  have hr := e_345_5
  linear_combination hr

theorem publicBatchWrapper86_f6549 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 345 27) = a (.wire 26 19) * a (.virt 4840) := by
  have c22041 := (publicBatchWrapper86_copies688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22042 := (publicBatchWrapper86_copies688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22043 := (publicBatchWrapper86_copies688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_345_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row345 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_345_6
  simp only [← c22041, ← c22042, ← c22043] at e_345_6
  have hr := e_345_6
  linear_combination hr

theorem publicBatchWrapper86_f6550 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 345 31) = a (.wire 26 19) * a (.virt 4841) := by
  have c22044 := (publicBatchWrapper86_copies688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22045 := (publicBatchWrapper86_copies688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22046 := (publicBatchWrapper86_copies688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_345_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row345 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_345_7
  simp only [← c22044, ← c22045, ← c22046] at e_345_7
  have hr := e_345_7
  linear_combination hr

theorem publicBatchWrapper86_f6551 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 345 35) = a (.wire 26 19) * a (.virt 4842) := by
  have c22047 := (publicBatchWrapper86_copies688 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c22048 := (publicBatchWrapper86_copies689 a h).1
  have c22049 := (publicBatchWrapper86_copies689 a h).2.1
  have e_345_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row345 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_345_8
  simp only [← c22047, ← c22048, ← c22049] at e_345_8
  have hr := e_345_8
  linear_combination hr

theorem publicBatchWrapper86_f6552 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 345 39) = a (.wire 26 19) * a (.virt 4843) := by
  have c22050 := (publicBatchWrapper86_copies689 a h).2.2.1
  have c22051 := (publicBatchWrapper86_copies689 a h).2.2.2.1
  have c22052 := (publicBatchWrapper86_copies689 a h).2.2.2.2.1
  have e_345_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row345 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_345_9
  simp only [← c22050, ← c22051, ← c22052] at e_345_9
  have hr := e_345_9
  linear_combination hr

theorem publicBatchWrapper86_f6553 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 345 43) = a (.wire 26 19) * a (.virt 4844) := by
  have c22053 := (publicBatchWrapper86_copies689 a h).2.2.2.2.2.1
  have c22054 := (publicBatchWrapper86_copies689 a h).2.2.2.2.2.2.1
  have c22055 := (publicBatchWrapper86_copies689 a h).2.2.2.2.2.2.2.1
  have e_345_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row345 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_345_10
  simp only [← c22053, ← c22054, ← c22055] at e_345_10
  have hr := e_345_10
  linear_combination hr

theorem publicBatchWrapper86_f6554 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 345 47) = a (.wire 26 19) * a (.virt 4845) := by
  have c22056 := (publicBatchWrapper86_copies689 a h).2.2.2.2.2.2.2.2.1
  have c22057 := (publicBatchWrapper86_copies689 a h).2.2.2.2.2.2.2.2.2.1
  have c22058 := (publicBatchWrapper86_copies689 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_345_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row345 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_345_11
  simp only [← c22056, ← c22057, ← c22058] at e_345_11
  have hr := e_345_11
  linear_combination hr

theorem publicBatchWrapper86_f6555 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 345 51) = a (.wire 26 19) * a (.virt 4846) := by
  have c22059 := (publicBatchWrapper86_copies689 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c22060 := (publicBatchWrapper86_copies689 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22061 := (publicBatchWrapper86_copies689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_345_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row345 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_345_12
  simp only [← c22059, ← c22060, ← c22061] at e_345_12
  have hr := e_345_12
  linear_combination hr

theorem publicBatchWrapper86_f6556 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 345 55) = a (.wire 26 19) * a (.virt 4847) := by
  have c22062 := (publicBatchWrapper86_copies689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22063 := (publicBatchWrapper86_copies689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22064 := (publicBatchWrapper86_copies689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_345_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row345 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_345_13
  simp only [← c22062, ← c22063, ← c22064] at e_345_13
  have hr := e_345_13
  linear_combination hr

theorem publicBatchWrapper86_f6557 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 345 59) = a (.wire 26 19) * a (.virt 4848) := by
  have c22065 := (publicBatchWrapper86_copies689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22066 := (publicBatchWrapper86_copies689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22067 := (publicBatchWrapper86_copies689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_345_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row345 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_345_14
  simp only [← c22065, ← c22066, ← c22067] at e_345_14
  have hr := e_345_14
  linear_combination hr

theorem publicBatchWrapper86_f6558 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 345 63) = a (.wire 26 19) * a (.virt 4849) := by
  have c22068 := (publicBatchWrapper86_copies689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22069 := (publicBatchWrapper86_copies689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22070 := (publicBatchWrapper86_copies689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_345_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row345 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_345_15
  simp only [← c22068, ← c22069, ← c22070] at e_345_15
  have hr := e_345_15
  linear_combination hr

theorem publicBatchWrapper86_f6559 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 345 67) = a (.wire 26 19) * a (.virt 4850) := by
  have c22071 := (publicBatchWrapper86_copies689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22072 := (publicBatchWrapper86_copies689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22073 := (publicBatchWrapper86_copies689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_345_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row345 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_345_16
  simp only [← c22071, ← c22072, ← c22073] at e_345_16
  have hr := e_345_16
  linear_combination hr

theorem publicBatchWrapper86_f6560 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 345 71) = a (.wire 26 19) * a (.virt 4851) := by
  have c22074 := (publicBatchWrapper86_copies689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22075 := (publicBatchWrapper86_copies689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22076 := (publicBatchWrapper86_copies689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_345_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row345 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_345_17
  simp only [← c22074, ← c22075, ← c22076] at e_345_17
  have hr := e_345_17
  linear_combination hr

theorem publicBatchWrapper86_f6561 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 345 75) = a (.wire 26 19) * a (.virt 4852) := by
  have c22077 := (publicBatchWrapper86_copies689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22078 := (publicBatchWrapper86_copies689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22079 := (publicBatchWrapper86_copies689 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_345_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row345 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_345_18
  simp only [← c22077, ← c22078, ← c22079] at e_345_18
  have hr := e_345_18
  linear_combination hr

theorem publicBatchWrapper86_f6562 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 345 79) = a (.wire 26 19) * a (.virt 4853) := by
  have c22080 := (publicBatchWrapper86_copies690 a h).1
  have c22081 := (publicBatchWrapper86_copies690 a h).2.1
  have c22082 := (publicBatchWrapper86_copies690 a h).2.2.1
  have e_345_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row345 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_345_19
  simp only [← c22080, ← c22081, ← c22082] at e_345_19
  have hr := e_345_19
  linear_combination hr

theorem publicBatchWrapper86_f6563 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 346 3) = a (.wire 26 19) * a (.virt 4854) := by
  have c22083 := (publicBatchWrapper86_copies690 a h).2.2.2.1
  have c22084 := (publicBatchWrapper86_copies690 a h).2.2.2.2.1
  have c22085 := (publicBatchWrapper86_copies690 a h).2.2.2.2.2.1
  have e_346_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row346 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_346_0
  simp only [← c22083, ← c22084, ← c22085] at e_346_0
  have hr := e_346_0
  linear_combination hr

theorem publicBatchWrapper86_f6564 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 346 7) = a (.wire 26 19) * a (.virt 4855) := by
  have c22086 := (publicBatchWrapper86_copies690 a h).2.2.2.2.2.2.1
  have c22087 := (publicBatchWrapper86_copies690 a h).2.2.2.2.2.2.2.1
  have c22088 := (publicBatchWrapper86_copies690 a h).2.2.2.2.2.2.2.2.1
  have e_346_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row346 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_346_1
  simp only [← c22086, ← c22087, ← c22088] at e_346_1
  have hr := e_346_1
  linear_combination hr

theorem publicBatchWrapper86_f6565 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 346 11) = a (.wire 26 19) * a (.virt 4856) := by
  have c22089 := (publicBatchWrapper86_copies690 a h).2.2.2.2.2.2.2.2.2.1
  have c22090 := (publicBatchWrapper86_copies690 a h).2.2.2.2.2.2.2.2.2.2.1
  have c22091 := (publicBatchWrapper86_copies690 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_346_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row346 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_346_2
  simp only [← c22089, ← c22090, ← c22091] at e_346_2
  have hr := e_346_2
  linear_combination hr

theorem publicBatchWrapper86_f6566 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 346 15) = a (.wire 26 19) * a (.virt 4857) := by
  have c22092 := (publicBatchWrapper86_copies690 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22093 := (publicBatchWrapper86_copies690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22094 := (publicBatchWrapper86_copies690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_346_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row346 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_346_3
  simp only [← c22092, ← c22093, ← c22094] at e_346_3
  have hr := e_346_3
  linear_combination hr

theorem publicBatchWrapper86_f6567 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 346 19) = a (.wire 26 19) * a (.virt 4858) := by
  have c22095 := (publicBatchWrapper86_copies690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22096 := (publicBatchWrapper86_copies690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22097 := (publicBatchWrapper86_copies690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_346_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row346 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_346_4
  simp only [← c22095, ← c22096, ← c22097] at e_346_4
  have hr := e_346_4
  linear_combination hr

theorem publicBatchWrapper86_f6568 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 346 23) = a (.wire 26 19) * a (.virt 4859) := by
  have c22098 := (publicBatchWrapper86_copies690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22099 := (publicBatchWrapper86_copies690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22100 := (publicBatchWrapper86_copies690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_346_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row346 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_346_5
  simp only [← c22098, ← c22099, ← c22100] at e_346_5
  have hr := e_346_5
  linear_combination hr

theorem publicBatchWrapper86_f6569 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 346 27) = a (.wire 26 19) * a (.virt 4860) := by
  have c22101 := (publicBatchWrapper86_copies690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22102 := (publicBatchWrapper86_copies690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22103 := (publicBatchWrapper86_copies690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_346_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row346 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_346_6
  simp only [← c22101, ← c22102, ← c22103] at e_346_6
  have hr := e_346_6
  linear_combination hr

theorem publicBatchWrapper86_f6570 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 346 31) = a (.wire 26 19) * a (.virt 4861) := by
  have c22104 := (publicBatchWrapper86_copies690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22105 := (publicBatchWrapper86_copies690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22106 := (publicBatchWrapper86_copies690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_346_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row346 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_346_7
  simp only [← c22104, ← c22105, ← c22106] at e_346_7
  have hr := e_346_7
  linear_combination hr

theorem publicBatchWrapper86_f6571 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 346 35) = a (.wire 26 19) * a (.virt 4862) := by
  have c22107 := (publicBatchWrapper86_copies690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22108 := (publicBatchWrapper86_copies690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22109 := (publicBatchWrapper86_copies690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_346_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row346 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_346_8
  simp only [← c22107, ← c22108, ← c22109] at e_346_8
  have hr := e_346_8
  linear_combination hr

theorem publicBatchWrapper86_f6572 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 346 39) = a (.wire 26 19) * a (.virt 4863) := by
  have c22110 := (publicBatchWrapper86_copies690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22111 := (publicBatchWrapper86_copies690 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c22112 := (publicBatchWrapper86_copies691 a h).1
  have e_346_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row346 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_346_9
  simp only [← c22110, ← c22111, ← c22112] at e_346_9
  have hr := e_346_9
  linear_combination hr

theorem publicBatchWrapper86_f6573 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 346 43) = a (.wire 26 19) * a (.virt 4864) := by
  have c22113 := (publicBatchWrapper86_copies691 a h).2.1
  have c22114 := (publicBatchWrapper86_copies691 a h).2.2.1
  have c22115 := (publicBatchWrapper86_copies691 a h).2.2.2.1
  have e_346_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row346 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_346_10
  simp only [← c22113, ← c22114, ← c22115] at e_346_10
  have hr := e_346_10
  linear_combination hr

theorem publicBatchWrapper86_f6574 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 346 47) = a (.wire 26 19) * a (.virt 4865) := by
  have c22116 := (publicBatchWrapper86_copies691 a h).2.2.2.2.1
  have c22117 := (publicBatchWrapper86_copies691 a h).2.2.2.2.2.1
  have c22118 := (publicBatchWrapper86_copies691 a h).2.2.2.2.2.2.1
  have e_346_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row346 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_346_11
  simp only [← c22116, ← c22117, ← c22118] at e_346_11
  have hr := e_346_11
  linear_combination hr

theorem publicBatchWrapper86_f6575 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 346 51) = a (.wire 26 19) * a (.virt 4866) := by
  have c22119 := (publicBatchWrapper86_copies691 a h).2.2.2.2.2.2.2.1
  have c22120 := (publicBatchWrapper86_copies691 a h).2.2.2.2.2.2.2.2.1
  have c22121 := (publicBatchWrapper86_copies691 a h).2.2.2.2.2.2.2.2.2.1
  have e_346_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row346 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_346_12
  simp only [← c22119, ← c22120, ← c22121] at e_346_12
  have hr := e_346_12
  linear_combination hr

theorem publicBatchWrapper86_f6576 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 346 55) = a (.wire 26 19) * a (.virt 4867) := by
  have c22122 := (publicBatchWrapper86_copies691 a h).2.2.2.2.2.2.2.2.2.2.1
  have c22123 := (publicBatchWrapper86_copies691 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c22124 := (publicBatchWrapper86_copies691 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_346_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row346 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_346_13
  simp only [← c22122, ← c22123, ← c22124] at e_346_13
  have hr := e_346_13
  linear_combination hr

theorem publicBatchWrapper86_f6577 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 346 59) = a (.wire 26 19) * a (.virt 4868) := by
  have c22125 := (publicBatchWrapper86_copies691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22126 := (publicBatchWrapper86_copies691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22127 := (publicBatchWrapper86_copies691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_346_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row346 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_346_14
  simp only [← c22125, ← c22126, ← c22127] at e_346_14
  have hr := e_346_14
  linear_combination hr

theorem publicBatchWrapper86_f6578 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 346 63) = a (.wire 26 19) * a (.virt 4869) := by
  have c22128 := (publicBatchWrapper86_copies691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22129 := (publicBatchWrapper86_copies691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22130 := (publicBatchWrapper86_copies691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_346_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row346 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_346_15
  simp only [← c22128, ← c22129, ← c22130] at e_346_15
  have hr := e_346_15
  linear_combination hr

theorem publicBatchWrapper86_f6579 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 346 67) = a (.wire 26 19) * a (.virt 4870) := by
  have c22131 := (publicBatchWrapper86_copies691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22132 := (publicBatchWrapper86_copies691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22133 := (publicBatchWrapper86_copies691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_346_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row346 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_346_16
  simp only [← c22131, ← c22132, ← c22133] at e_346_16
  have hr := e_346_16
  linear_combination hr

theorem publicBatchWrapper86_f6580 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 346 71) = a (.wire 26 19) * a (.virt 4871) := by
  have c22134 := (publicBatchWrapper86_copies691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22135 := (publicBatchWrapper86_copies691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22136 := (publicBatchWrapper86_copies691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_346_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row346 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_346_17
  simp only [← c22134, ← c22135, ← c22136] at e_346_17
  have hr := e_346_17
  linear_combination hr

theorem publicBatchWrapper86_f6581 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 346 75) = a (.wire 26 19) * a (.virt 4872) := by
  have c22137 := (publicBatchWrapper86_copies691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22138 := (publicBatchWrapper86_copies691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22139 := (publicBatchWrapper86_copies691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_346_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row346 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_346_18
  simp only [← c22137, ← c22138, ← c22139] at e_346_18
  have hr := e_346_18
  linear_combination hr

theorem publicBatchWrapper86_f6582 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 346 79) = a (.wire 26 19) * a (.virt 4873) := by
  have c22140 := (publicBatchWrapper86_copies691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22141 := (publicBatchWrapper86_copies691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22142 := (publicBatchWrapper86_copies691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_346_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row346 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_346_19
  simp only [← c22140, ← c22141, ← c22142] at e_346_19
  have hr := e_346_19
  linear_combination hr

theorem publicBatchWrapper86_f6583 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 347 3) = a (.wire 26 19) * a (.virt 4874) := by
  have c22143 := (publicBatchWrapper86_copies691 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c22144 := (publicBatchWrapper86_copies692 a h).1
  have c22145 := (publicBatchWrapper86_copies692 a h).2.1
  have e_347_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row347 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_347_0
  simp only [← c22143, ← c22144, ← c22145] at e_347_0
  have hr := e_347_0
  linear_combination hr

theorem publicBatchWrapper86_f6584 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 347 7) = a (.wire 26 19) * a (.virt 4875) := by
  have c22146 := (publicBatchWrapper86_copies692 a h).2.2.1
  have c22147 := (publicBatchWrapper86_copies692 a h).2.2.2.1
  have c22148 := (publicBatchWrapper86_copies692 a h).2.2.2.2.1
  have e_347_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row347 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_347_1
  simp only [← c22146, ← c22147, ← c22148] at e_347_1
  have hr := e_347_1
  linear_combination hr

theorem publicBatchWrapper86_f6585 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 347 11) = a (.wire 26 19) * a (.virt 4876) := by
  have c22149 := (publicBatchWrapper86_copies692 a h).2.2.2.2.2.1
  have c22150 := (publicBatchWrapper86_copies692 a h).2.2.2.2.2.2.1
  have c22151 := (publicBatchWrapper86_copies692 a h).2.2.2.2.2.2.2.1
  have e_347_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row347 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_347_2
  simp only [← c22149, ← c22150, ← c22151] at e_347_2
  have hr := e_347_2
  linear_combination hr

theorem publicBatchWrapper86_f6586 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 347 15) = a (.wire 26 19) * a (.virt 4877) := by
  have c22152 := (publicBatchWrapper86_copies692 a h).2.2.2.2.2.2.2.2.1
  have c22153 := (publicBatchWrapper86_copies692 a h).2.2.2.2.2.2.2.2.2.1
  have c22154 := (publicBatchWrapper86_copies692 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_347_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row347 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_347_3
  simp only [← c22152, ← c22153, ← c22154] at e_347_3
  have hr := e_347_3
  linear_combination hr

theorem publicBatchWrapper86_f6587 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 347 19) = a (.wire 26 19) * a (.virt 4878) := by
  have c22155 := (publicBatchWrapper86_copies692 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c22156 := (publicBatchWrapper86_copies692 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22157 := (publicBatchWrapper86_copies692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_347_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row347 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_347_4
  simp only [← c22155, ← c22156, ← c22157] at e_347_4
  have hr := e_347_4
  linear_combination hr

theorem publicBatchWrapper86_f6588 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 347 23) = a (.wire 26 19) * a (.virt 4879) := by
  have c22158 := (publicBatchWrapper86_copies692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22159 := (publicBatchWrapper86_copies692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22160 := (publicBatchWrapper86_copies692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_347_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row347 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_347_5
  simp only [← c22158, ← c22159, ← c22160] at e_347_5
  have hr := e_347_5
  linear_combination hr

theorem publicBatchWrapper86_f6589 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 347 27) = a (.wire 26 19) * a (.virt 4880) := by
  have c22161 := (publicBatchWrapper86_copies692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22162 := (publicBatchWrapper86_copies692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22163 := (publicBatchWrapper86_copies692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_347_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row347 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_347_6
  simp only [← c22161, ← c22162, ← c22163] at e_347_6
  have hr := e_347_6
  linear_combination hr

theorem publicBatchWrapper86_f6590 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 347 31) = a (.wire 26 19) * a (.virt 4881) := by
  have c22164 := (publicBatchWrapper86_copies692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22165 := (publicBatchWrapper86_copies692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22166 := (publicBatchWrapper86_copies692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_347_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row347 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_347_7
  simp only [← c22164, ← c22165, ← c22166] at e_347_7
  have hr := e_347_7
  linear_combination hr

theorem publicBatchWrapper86_f6591 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 347 35) = a (.wire 26 19) * a (.virt 4882) := by
  have c22167 := (publicBatchWrapper86_copies692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22168 := (publicBatchWrapper86_copies692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22169 := (publicBatchWrapper86_copies692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_347_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row347 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_347_8
  simp only [← c22167, ← c22168, ← c22169] at e_347_8
  have hr := e_347_8
  linear_combination hr

theorem publicBatchWrapper86_f6592 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 347 39) = a (.wire 26 19) * a (.virt 4883) := by
  have c22170 := (publicBatchWrapper86_copies692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22171 := (publicBatchWrapper86_copies692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22172 := (publicBatchWrapper86_copies692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_347_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row347 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_347_9
  simp only [← c22170, ← c22171, ← c22172] at e_347_9
  have hr := e_347_9
  linear_combination hr

theorem publicBatchWrapper86_f6593 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 347 43) = a (.wire 26 19) * a (.virt 4884) := by
  have c22173 := (publicBatchWrapper86_copies692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22174 := (publicBatchWrapper86_copies692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22175 := (publicBatchWrapper86_copies692 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_347_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row347 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_347_10
  simp only [← c22173, ← c22174, ← c22175] at e_347_10
  have hr := e_347_10
  linear_combination hr

theorem publicBatchWrapper86_f6594 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 347 47) = a (.wire 26 19) * a (.virt 4885) := by
  have c22176 := (publicBatchWrapper86_copies693 a h).1
  have c22177 := (publicBatchWrapper86_copies693 a h).2.1
  have c22178 := (publicBatchWrapper86_copies693 a h).2.2.1
  have e_347_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row347 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_347_11
  simp only [← c22176, ← c22177, ← c22178] at e_347_11
  have hr := e_347_11
  linear_combination hr

theorem publicBatchWrapper86_f6595 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 347 51) = a (.wire 26 19) * a (.virt 4886) := by
  have c22179 := (publicBatchWrapper86_copies693 a h).2.2.2.1
  have c22180 := (publicBatchWrapper86_copies693 a h).2.2.2.2.1
  have c22181 := (publicBatchWrapper86_copies693 a h).2.2.2.2.2.1
  have e_347_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row347 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_347_12
  simp only [← c22179, ← c22180, ← c22181] at e_347_12
  have hr := e_347_12
  linear_combination hr

theorem publicBatchWrapper86_f6596 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 347 55) = a (.wire 26 19) * a (.virt 4887) := by
  have c22182 := (publicBatchWrapper86_copies693 a h).2.2.2.2.2.2.1
  have c22183 := (publicBatchWrapper86_copies693 a h).2.2.2.2.2.2.2.1
  have c22184 := (publicBatchWrapper86_copies693 a h).2.2.2.2.2.2.2.2.1
  have e_347_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row347 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_347_13
  simp only [← c22182, ← c22183, ← c22184] at e_347_13
  have hr := e_347_13
  linear_combination hr

theorem publicBatchWrapper86_f6597 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 347 59) = a (.wire 26 19) * a (.virt 4888) := by
  have c22185 := (publicBatchWrapper86_copies693 a h).2.2.2.2.2.2.2.2.2.1
  have c22186 := (publicBatchWrapper86_copies693 a h).2.2.2.2.2.2.2.2.2.2.1
  have c22187 := (publicBatchWrapper86_copies693 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_347_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row347 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_347_14
  simp only [← c22185, ← c22186, ← c22187] at e_347_14
  have hr := e_347_14
  linear_combination hr

theorem publicBatchWrapper86_f6598 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 347 63) = a (.wire 26 19) * a (.virt 4889) := by
  have c22188 := (publicBatchWrapper86_copies693 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22189 := (publicBatchWrapper86_copies693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22190 := (publicBatchWrapper86_copies693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_347_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row347 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_347_15
  simp only [← c22188, ← c22189, ← c22190] at e_347_15
  have hr := e_347_15
  linear_combination hr

theorem publicBatchWrapper86_f6599 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 347 67) = a (.wire 26 19) * a (.virt 4890) := by
  have c22191 := (publicBatchWrapper86_copies693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22192 := (publicBatchWrapper86_copies693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22193 := (publicBatchWrapper86_copies693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_347_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row347 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_347_16
  simp only [← c22191, ← c22192, ← c22193] at e_347_16
  have hr := e_347_16
  linear_combination hr

theorem publicBatchWrapper86_f6600 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 347 71) = a (.wire 26 19) * a (.virt 4891) := by
  have c22194 := (publicBatchWrapper86_copies693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22195 := (publicBatchWrapper86_copies693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22196 := (publicBatchWrapper86_copies693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_347_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row347 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_347_17
  simp only [← c22194, ← c22195, ← c22196] at e_347_17
  have hr := e_347_17
  linear_combination hr

theorem publicBatchWrapper86_f6601 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 347 75) = a (.wire 26 19) * a (.virt 4892) := by
  have c22197 := (publicBatchWrapper86_copies693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22198 := (publicBatchWrapper86_copies693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22199 := (publicBatchWrapper86_copies693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_347_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row347 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_347_18
  simp only [← c22197, ← c22198, ← c22199] at e_347_18
  have hr := e_347_18
  linear_combination hr

theorem publicBatchWrapper86_f6602 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 347 79) = a (.wire 26 19) * a (.virt 4893) := by
  have c22200 := (publicBatchWrapper86_copies693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22201 := (publicBatchWrapper86_copies693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22202 := (publicBatchWrapper86_copies693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_347_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row347 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_347_19
  simp only [← c22200, ← c22201, ← c22202] at e_347_19
  have hr := e_347_19
  linear_combination hr

theorem publicBatchWrapper86_f6603 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 348 3) = a (.wire 26 19) * a (.virt 4894) := by
  have c22203 := (publicBatchWrapper86_copies693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22204 := (publicBatchWrapper86_copies693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22205 := (publicBatchWrapper86_copies693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_348_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row348 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_348_0
  simp only [← c22203, ← c22204, ← c22205] at e_348_0
  have hr := e_348_0
  linear_combination hr

theorem publicBatchWrapper86_f6604 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 348 7) = a (.wire 26 19) * a (.virt 4895) := by
  have c22206 := (publicBatchWrapper86_copies693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22207 := (publicBatchWrapper86_copies693 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c22208 := (publicBatchWrapper86_copies694 a h).1
  have e_348_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row348 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_348_1
  simp only [← c22206, ← c22207, ← c22208] at e_348_1
  have hr := e_348_1
  linear_combination hr

theorem publicBatchWrapper86_f6605 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 348 11) = a (.wire 26 19) * a (.virt 4896) := by
  have c22209 := (publicBatchWrapper86_copies694 a h).2.1
  have c22210 := (publicBatchWrapper86_copies694 a h).2.2.1
  have c22211 := (publicBatchWrapper86_copies694 a h).2.2.2.1
  have e_348_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row348 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_348_2
  simp only [← c22209, ← c22210, ← c22211] at e_348_2
  have hr := e_348_2
  linear_combination hr

theorem publicBatchWrapper86_f6606 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 348 15) = a (.wire 26 19) * a (.virt 4897) := by
  have c22212 := (publicBatchWrapper86_copies694 a h).2.2.2.2.1
  have c22213 := (publicBatchWrapper86_copies694 a h).2.2.2.2.2.1
  have c22214 := (publicBatchWrapper86_copies694 a h).2.2.2.2.2.2.1
  have e_348_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row348 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_348_3
  simp only [← c22212, ← c22213, ← c22214] at e_348_3
  have hr := e_348_3
  linear_combination hr

theorem publicBatchWrapper86_f6607 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 348 19) = a (.wire 26 19) * a (.virt 4898) := by
  have c22215 := (publicBatchWrapper86_copies694 a h).2.2.2.2.2.2.2.1
  have c22216 := (publicBatchWrapper86_copies694 a h).2.2.2.2.2.2.2.2.1
  have c22217 := (publicBatchWrapper86_copies694 a h).2.2.2.2.2.2.2.2.2.1
  have e_348_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row348 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_348_4
  simp only [← c22215, ← c22216, ← c22217] at e_348_4
  have hr := e_348_4
  linear_combination hr

theorem publicBatchWrapper86_f6608 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 348 23) = a (.wire 26 19) * a (.virt 4899) := by
  have c22218 := (publicBatchWrapper86_copies694 a h).2.2.2.2.2.2.2.2.2.2.1
  have c22219 := (publicBatchWrapper86_copies694 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c22220 := (publicBatchWrapper86_copies694 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_348_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row348 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_348_5
  simp only [← c22218, ← c22219, ← c22220] at e_348_5
  have hr := e_348_5
  linear_combination hr

theorem publicBatchWrapper86_f6609 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 348 27) = a (.wire 26 19) * a (.virt 4900) := by
  have c22221 := (publicBatchWrapper86_copies694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22222 := (publicBatchWrapper86_copies694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22223 := (publicBatchWrapper86_copies694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_348_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row348 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_348_6
  simp only [← c22221, ← c22222, ← c22223] at e_348_6
  have hr := e_348_6
  linear_combination hr

theorem publicBatchWrapper86_f6610 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 348 31) = a (.wire 26 19) * a (.virt 4901) := by
  have c22224 := (publicBatchWrapper86_copies694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22225 := (publicBatchWrapper86_copies694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22226 := (publicBatchWrapper86_copies694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_348_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row348 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_348_7
  simp only [← c22224, ← c22225, ← c22226] at e_348_7
  have hr := e_348_7
  linear_combination hr

theorem publicBatchWrapper86_f6611 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 348 35) = a (.wire 26 19) * a (.virt 4902) := by
  have c22227 := (publicBatchWrapper86_copies694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22228 := (publicBatchWrapper86_copies694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22229 := (publicBatchWrapper86_copies694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_348_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row348 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_348_8
  simp only [← c22227, ← c22228, ← c22229] at e_348_8
  have hr := e_348_8
  linear_combination hr

theorem publicBatchWrapper86_f6612 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 348 39) = a (.wire 26 19) * a (.virt 4903) := by
  have c22230 := (publicBatchWrapper86_copies694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22231 := (publicBatchWrapper86_copies694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22232 := (publicBatchWrapper86_copies694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_348_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row348 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_348_9
  simp only [← c22230, ← c22231, ← c22232] at e_348_9
  have hr := e_348_9
  linear_combination hr

theorem publicBatchWrapper86_f6613 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 348 43) = a (.wire 26 19) * a (.virt 4904) := by
  have c22233 := (publicBatchWrapper86_copies694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22234 := (publicBatchWrapper86_copies694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22235 := (publicBatchWrapper86_copies694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_348_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row348 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_348_10
  simp only [← c22233, ← c22234, ← c22235] at e_348_10
  have hr := e_348_10
  linear_combination hr

theorem publicBatchWrapper86_f6614 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 348 47) = a (.wire 26 19) * a (.virt 4905) := by
  have c22236 := (publicBatchWrapper86_copies694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22237 := (publicBatchWrapper86_copies694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22238 := (publicBatchWrapper86_copies694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_348_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row348 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_348_11
  simp only [← c22236, ← c22237, ← c22238] at e_348_11
  have hr := e_348_11
  linear_combination hr

theorem publicBatchWrapper86_f6615 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 348 51) = a (.wire 26 19) * a (.virt 4906) := by
  have c22239 := (publicBatchWrapper86_copies694 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c22240 := (publicBatchWrapper86_copies695 a h).1
  have c22241 := (publicBatchWrapper86_copies695 a h).2.1
  have e_348_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row348 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_348_12
  simp only [← c22239, ← c22240, ← c22241] at e_348_12
  have hr := e_348_12
  linear_combination hr

theorem publicBatchWrapper86_f6616 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 348 55) = a (.wire 26 19) * a (.virt 4907) := by
  have c22242 := (publicBatchWrapper86_copies695 a h).2.2.1
  have c22243 := (publicBatchWrapper86_copies695 a h).2.2.2.1
  have c22244 := (publicBatchWrapper86_copies695 a h).2.2.2.2.1
  have e_348_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row348 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_348_13
  simp only [← c22242, ← c22243, ← c22244] at e_348_13
  have hr := e_348_13
  linear_combination hr

theorem publicBatchWrapper86_f6617 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 348 59) = a (.wire 26 19) * a (.virt 4908) := by
  have c22245 := (publicBatchWrapper86_copies695 a h).2.2.2.2.2.1
  have c22246 := (publicBatchWrapper86_copies695 a h).2.2.2.2.2.2.1
  have c22247 := (publicBatchWrapper86_copies695 a h).2.2.2.2.2.2.2.1
  have e_348_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row348 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_348_14
  simp only [← c22245, ← c22246, ← c22247] at e_348_14
  have hr := e_348_14
  linear_combination hr

theorem publicBatchWrapper86_f6618 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 348 63) = a (.wire 26 19) * a (.virt 4909) := by
  have c22248 := (publicBatchWrapper86_copies695 a h).2.2.2.2.2.2.2.2.1
  have c22249 := (publicBatchWrapper86_copies695 a h).2.2.2.2.2.2.2.2.2.1
  have c22250 := (publicBatchWrapper86_copies695 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_348_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row348 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_348_15
  simp only [← c22248, ← c22249, ← c22250] at e_348_15
  have hr := e_348_15
  linear_combination hr

theorem publicBatchWrapper86_f6619 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 348 67) = a (.wire 26 19) * a (.virt 4910) := by
  have c22251 := (publicBatchWrapper86_copies695 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c22252 := (publicBatchWrapper86_copies695 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22253 := (publicBatchWrapper86_copies695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_348_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row348 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_348_16
  simp only [← c22251, ← c22252, ← c22253] at e_348_16
  have hr := e_348_16
  linear_combination hr

theorem publicBatchWrapper86_f6620 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 348 71) = a (.wire 26 19) * a (.virt 4911) := by
  have c22254 := (publicBatchWrapper86_copies695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22255 := (publicBatchWrapper86_copies695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22256 := (publicBatchWrapper86_copies695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_348_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row348 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_348_17
  simp only [← c22254, ← c22255, ← c22256] at e_348_17
  have hr := e_348_17
  linear_combination hr

theorem publicBatchWrapper86_f6621 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 348 75) = a (.wire 26 19) * a (.virt 4912) := by
  have c22257 := (publicBatchWrapper86_copies695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22258 := (publicBatchWrapper86_copies695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22259 := (publicBatchWrapper86_copies695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_348_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row348 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_348_18
  simp only [← c22257, ← c22258, ← c22259] at e_348_18
  have hr := e_348_18
  linear_combination hr

theorem publicBatchWrapper86_f6622 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 348 79) = a (.wire 26 19) * a (.virt 4913) := by
  have c22260 := (publicBatchWrapper86_copies695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22261 := (publicBatchWrapper86_copies695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22262 := (publicBatchWrapper86_copies695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_348_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row348 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_348_19
  simp only [← c22260, ← c22261, ← c22262] at e_348_19
  have hr := e_348_19
  linear_combination hr

theorem publicBatchWrapper86_f6623 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 349 3) = a (.wire 26 19) * a (.virt 4914) := by
  have c22263 := (publicBatchWrapper86_copies695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22264 := (publicBatchWrapper86_copies695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22265 := (publicBatchWrapper86_copies695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_349_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row349 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_349_0
  simp only [← c22263, ← c22264, ← c22265] at e_349_0
  have hr := e_349_0
  linear_combination hr

theorem publicBatchWrapper86_f6624 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 349 7) = a (.wire 26 19) * a (.virt 4915) := by
  have c22266 := (publicBatchWrapper86_copies695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22267 := (publicBatchWrapper86_copies695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22268 := (publicBatchWrapper86_copies695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_349_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row349 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_349_1
  simp only [← c22266, ← c22267, ← c22268] at e_349_1
  have hr := e_349_1
  linear_combination hr

theorem publicBatchWrapper86_f6625 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 349 11) = a (.wire 26 19) * a (.virt 4916) := by
  have c22269 := (publicBatchWrapper86_copies695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22270 := (publicBatchWrapper86_copies695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22271 := (publicBatchWrapper86_copies695 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_349_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row349 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_349_2
  simp only [← c22269, ← c22270, ← c22271] at e_349_2
  have hr := e_349_2
  linear_combination hr

theorem publicBatchWrapper86_f6626 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 349 15) = a (.wire 26 19) * a (.virt 4917) := by
  have c22272 := (publicBatchWrapper86_copies696 a h).1
  have c22273 := (publicBatchWrapper86_copies696 a h).2.1
  have c22274 := (publicBatchWrapper86_copies696 a h).2.2.1
  have e_349_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row349 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_349_3
  simp only [← c22272, ← c22273, ← c22274] at e_349_3
  have hr := e_349_3
  linear_combination hr

theorem publicBatchWrapper86_f6627 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 349 19) = a (.wire 26 19) * a (.virt 4918) := by
  have c22275 := (publicBatchWrapper86_copies696 a h).2.2.2.1
  have c22276 := (publicBatchWrapper86_copies696 a h).2.2.2.2.1
  have c22277 := (publicBatchWrapper86_copies696 a h).2.2.2.2.2.1
  have e_349_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row349 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_349_4
  simp only [← c22275, ← c22276, ← c22277] at e_349_4
  have hr := e_349_4
  linear_combination hr

theorem publicBatchWrapper86_f6628 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 349 23) = a (.wire 26 19) * a (.virt 4919) := by
  have c22278 := (publicBatchWrapper86_copies696 a h).2.2.2.2.2.2.1
  have c22279 := (publicBatchWrapper86_copies696 a h).2.2.2.2.2.2.2.1
  have c22280 := (publicBatchWrapper86_copies696 a h).2.2.2.2.2.2.2.2.1
  have e_349_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row349 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_349_5
  simp only [← c22278, ← c22279, ← c22280] at e_349_5
  have hr := e_349_5
  linear_combination hr

theorem publicBatchWrapper86_f6629 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 349 27) = a (.wire 26 19) * a (.virt 4920) := by
  have c22281 := (publicBatchWrapper86_copies696 a h).2.2.2.2.2.2.2.2.2.1
  have c22282 := (publicBatchWrapper86_copies696 a h).2.2.2.2.2.2.2.2.2.2.1
  have c22283 := (publicBatchWrapper86_copies696 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_349_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row349 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_349_6
  simp only [← c22281, ← c22282, ← c22283] at e_349_6
  have hr := e_349_6
  linear_combination hr

theorem publicBatchWrapper86_f6630 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 349 31) = a (.wire 26 19) * a (.virt 4921) := by
  have c22284 := (publicBatchWrapper86_copies696 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22285 := (publicBatchWrapper86_copies696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22286 := (publicBatchWrapper86_copies696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_349_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row349 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_349_7
  simp only [← c22284, ← c22285, ← c22286] at e_349_7
  have hr := e_349_7
  linear_combination hr

theorem publicBatchWrapper86_f6631 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 349 35) = a (.wire 26 19) * a (.virt 4922) := by
  have c22287 := (publicBatchWrapper86_copies696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22288 := (publicBatchWrapper86_copies696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22289 := (publicBatchWrapper86_copies696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_349_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row349 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_349_8
  simp only [← c22287, ← c22288, ← c22289] at e_349_8
  have hr := e_349_8
  linear_combination hr

theorem publicBatchWrapper86_f6632 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 349 39) = a (.wire 26 19) * a (.virt 4923) := by
  have c22290 := (publicBatchWrapper86_copies696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22291 := (publicBatchWrapper86_copies696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22292 := (publicBatchWrapper86_copies696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_349_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row349 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_349_9
  simp only [← c22290, ← c22291, ← c22292] at e_349_9
  have hr := e_349_9
  linear_combination hr

theorem publicBatchWrapper86_f6633 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 349 43) = a (.wire 26 19) * a (.virt 4924) := by
  have c22293 := (publicBatchWrapper86_copies696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22294 := (publicBatchWrapper86_copies696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22295 := (publicBatchWrapper86_copies696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_349_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row349 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_349_10
  simp only [← c22293, ← c22294, ← c22295] at e_349_10
  have hr := e_349_10
  linear_combination hr

theorem publicBatchWrapper86_f6634 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 349 47) = a (.wire 26 19) * a (.virt 4925) := by
  have c22296 := (publicBatchWrapper86_copies696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22297 := (publicBatchWrapper86_copies696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22298 := (publicBatchWrapper86_copies696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_349_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row349 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_349_11
  simp only [← c22296, ← c22297, ← c22298] at e_349_11
  have hr := e_349_11
  linear_combination hr

theorem publicBatchWrapper86_f6635 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 349 51) = a (.wire 26 19) * a (.virt 4926) := by
  have c22299 := (publicBatchWrapper86_copies696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22300 := (publicBatchWrapper86_copies696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22301 := (publicBatchWrapper86_copies696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_349_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row349 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_349_12
  simp only [← c22299, ← c22300, ← c22301] at e_349_12
  have hr := e_349_12
  linear_combination hr

theorem publicBatchWrapper86_f6636 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 349 55) = a (.wire 26 19) * a (.virt 4927) := by
  have c22302 := (publicBatchWrapper86_copies696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22303 := (publicBatchWrapper86_copies696 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c22304 := (publicBatchWrapper86_copies697 a h).1
  have e_349_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row349 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_349_13
  simp only [← c22302, ← c22303, ← c22304] at e_349_13
  have hr := e_349_13
  linear_combination hr

theorem publicBatchWrapper86_f6637 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 349 59) = a (.wire 26 19) * a (.virt 4928) := by
  have c22305 := (publicBatchWrapper86_copies697 a h).2.1
  have c22306 := (publicBatchWrapper86_copies697 a h).2.2.1
  have c22307 := (publicBatchWrapper86_copies697 a h).2.2.2.1
  have e_349_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row349 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_349_14
  simp only [← c22305, ← c22306, ← c22307] at e_349_14
  have hr := e_349_14
  linear_combination hr

theorem publicBatchWrapper86_f6638 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 349 63) = a (.wire 26 19) * a (.virt 4929) := by
  have c22308 := (publicBatchWrapper86_copies697 a h).2.2.2.2.1
  have c22309 := (publicBatchWrapper86_copies697 a h).2.2.2.2.2.1
  have c22310 := (publicBatchWrapper86_copies697 a h).2.2.2.2.2.2.1
  have e_349_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row349 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_349_15
  simp only [← c22308, ← c22309, ← c22310] at e_349_15
  have hr := e_349_15
  linear_combination hr

theorem publicBatchWrapper86_f6639 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 349 67) = a (.wire 26 19) * a (.virt 4930) := by
  have c22311 := (publicBatchWrapper86_copies697 a h).2.2.2.2.2.2.2.1
  have c22312 := (publicBatchWrapper86_copies697 a h).2.2.2.2.2.2.2.2.1
  have c22313 := (publicBatchWrapper86_copies697 a h).2.2.2.2.2.2.2.2.2.1
  have e_349_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row349 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_349_16
  simp only [← c22311, ← c22312, ← c22313] at e_349_16
  have hr := e_349_16
  linear_combination hr

theorem publicBatchWrapper86_f6640 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 349 71) = a (.wire 26 19) * a (.virt 4931) := by
  have c22314 := (publicBatchWrapper86_copies697 a h).2.2.2.2.2.2.2.2.2.2.1
  have c22315 := (publicBatchWrapper86_copies697 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c22316 := (publicBatchWrapper86_copies697 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_349_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row349 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_349_17
  simp only [← c22314, ← c22315, ← c22316] at e_349_17
  have hr := e_349_17
  linear_combination hr

theorem publicBatchWrapper86_f6641 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 349 75) = a (.wire 26 19) * a (.virt 4932) := by
  have c22317 := (publicBatchWrapper86_copies697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22318 := (publicBatchWrapper86_copies697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22319 := (publicBatchWrapper86_copies697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_349_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row349 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_349_18
  simp only [← c22317, ← c22318, ← c22319] at e_349_18
  have hr := e_349_18
  linear_combination hr

theorem publicBatchWrapper86_f6642 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 349 79) = a (.wire 26 19) * a (.virt 4933) := by
  have c22320 := (publicBatchWrapper86_copies697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22321 := (publicBatchWrapper86_copies697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22322 := (publicBatchWrapper86_copies697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_349_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row349 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_349_19
  simp only [← c22320, ← c22321, ← c22322] at e_349_19
  have hr := e_349_19
  linear_combination hr

theorem publicBatchWrapper86_f6643 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 350 3) = a (.wire 26 19) * a (.virt 4934) := by
  have c22323 := (publicBatchWrapper86_copies697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22324 := (publicBatchWrapper86_copies697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22325 := (publicBatchWrapper86_copies697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_350_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row350 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_350_0
  simp only [← c22323, ← c22324, ← c22325] at e_350_0
  have hr := e_350_0
  linear_combination hr

theorem publicBatchWrapper86_f6644 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 350 7) = a (.wire 26 19) * a (.virt 4935) := by
  have c22326 := (publicBatchWrapper86_copies697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22327 := (publicBatchWrapper86_copies697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22328 := (publicBatchWrapper86_copies697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_350_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row350 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_350_1
  simp only [← c22326, ← c22327, ← c22328] at e_350_1
  have hr := e_350_1
  linear_combination hr

theorem publicBatchWrapper86_f6645 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 350 11) = a (.wire 26 19) * a (.virt 4936) := by
  have c22329 := (publicBatchWrapper86_copies697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22330 := (publicBatchWrapper86_copies697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22331 := (publicBatchWrapper86_copies697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_350_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row350 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_350_2
  simp only [← c22329, ← c22330, ← c22331] at e_350_2
  have hr := e_350_2
  linear_combination hr

theorem publicBatchWrapper86_f6646 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 350 15) = a (.wire 26 19) * a (.virt 4937) := by
  have c22332 := (publicBatchWrapper86_copies697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22333 := (publicBatchWrapper86_copies697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22334 := (publicBatchWrapper86_copies697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_350_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row350 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_350_3
  simp only [← c22332, ← c22333, ← c22334] at e_350_3
  have hr := e_350_3
  linear_combination hr

theorem publicBatchWrapper86_f6647 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 350 19) = a (.wire 26 19) * a (.virt 4938) := by
  have c22335 := (publicBatchWrapper86_copies697 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c22336 := (publicBatchWrapper86_copies698 a h).1
  have c22337 := (publicBatchWrapper86_copies698 a h).2.1
  have e_350_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row350 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_350_4
  simp only [← c22335, ← c22336, ← c22337] at e_350_4
  have hr := e_350_4
  linear_combination hr

theorem publicBatchWrapper86_f6648 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 350 23) = a (.wire 26 19) * a (.virt 4939) := by
  have c22338 := (publicBatchWrapper86_copies698 a h).2.2.1
  have c22339 := (publicBatchWrapper86_copies698 a h).2.2.2.1
  have c22340 := (publicBatchWrapper86_copies698 a h).2.2.2.2.1
  have e_350_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row350 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_350_5
  simp only [← c22338, ← c22339, ← c22340] at e_350_5
  have hr := e_350_5
  linear_combination hr

theorem publicBatchWrapper86_f6649 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 350 27) = a (.wire 26 19) * a (.virt 4940) := by
  have c22341 := (publicBatchWrapper86_copies698 a h).2.2.2.2.2.1
  have c22342 := (publicBatchWrapper86_copies698 a h).2.2.2.2.2.2.1
  have c22343 := (publicBatchWrapper86_copies698 a h).2.2.2.2.2.2.2.1
  have e_350_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row350 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_350_6
  simp only [← c22341, ← c22342, ← c22343] at e_350_6
  have hr := e_350_6
  linear_combination hr

theorem publicBatchWrapper86_f6650 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 350 31) = a (.wire 26 19) * a (.virt 4941) := by
  have c22344 := (publicBatchWrapper86_copies698 a h).2.2.2.2.2.2.2.2.1
  have c22345 := (publicBatchWrapper86_copies698 a h).2.2.2.2.2.2.2.2.2.1
  have c22346 := (publicBatchWrapper86_copies698 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_350_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row350 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_350_7
  simp only [← c22344, ← c22345, ← c22346] at e_350_7
  have hr := e_350_7
  linear_combination hr

theorem publicBatchWrapper86_f6651 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 350 35) = a (.wire 26 19) * a (.virt 4942) := by
  have c22347 := (publicBatchWrapper86_copies698 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c22348 := (publicBatchWrapper86_copies698 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22349 := (publicBatchWrapper86_copies698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_350_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row350 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_350_8
  simp only [← c22347, ← c22348, ← c22349] at e_350_8
  have hr := e_350_8
  linear_combination hr

theorem publicBatchWrapper86_f6652 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 350 39) = a (.wire 26 19) * a (.virt 4943) := by
  have c22350 := (publicBatchWrapper86_copies698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22351 := (publicBatchWrapper86_copies698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22352 := (publicBatchWrapper86_copies698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_350_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row350 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_350_9
  simp only [← c22350, ← c22351, ← c22352] at e_350_9
  have hr := e_350_9
  linear_combination hr

theorem publicBatchWrapper86_f6653 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 350 43) = a (.wire 26 19) * a (.virt 4944) := by
  have c22353 := (publicBatchWrapper86_copies698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22354 := (publicBatchWrapper86_copies698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22355 := (publicBatchWrapper86_copies698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_350_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row350 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_350_10
  simp only [← c22353, ← c22354, ← c22355] at e_350_10
  have hr := e_350_10
  linear_combination hr

theorem publicBatchWrapper86_f6654 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 350 47) = a (.wire 26 19) * a (.virt 4945) := by
  have c22356 := (publicBatchWrapper86_copies698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22357 := (publicBatchWrapper86_copies698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22358 := (publicBatchWrapper86_copies698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_350_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row350 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_350_11
  simp only [← c22356, ← c22357, ← c22358] at e_350_11
  have hr := e_350_11
  linear_combination hr

theorem publicBatchWrapper86_f6655 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 350 51) = a (.wire 26 19) * a (.virt 4946) := by
  have c22359 := (publicBatchWrapper86_copies698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22360 := (publicBatchWrapper86_copies698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22361 := (publicBatchWrapper86_copies698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_350_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row350 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_350_12
  simp only [← c22359, ← c22360, ← c22361] at e_350_12
  have hr := e_350_12
  linear_combination hr

theorem publicBatchWrapper86_f6656 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 350 55) = a (.wire 26 19) * a (.virt 4947) := by
  have c22362 := (publicBatchWrapper86_copies698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22363 := (publicBatchWrapper86_copies698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22364 := (publicBatchWrapper86_copies698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_350_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row350 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_350_13
  simp only [← c22362, ← c22363, ← c22364] at e_350_13
  have hr := e_350_13
  linear_combination hr

theorem publicBatchWrapper86_f6657 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 350 59) = a (.wire 26 19) * a (.virt 4948) := by
  have c22365 := (publicBatchWrapper86_copies698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22366 := (publicBatchWrapper86_copies698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22367 := (publicBatchWrapper86_copies698 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_350_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row350 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_350_14
  simp only [← c22365, ← c22366, ← c22367] at e_350_14
  have hr := e_350_14
  linear_combination hr

theorem publicBatchWrapper86_f6658 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 350 63) = a (.wire 26 19) * a (.virt 4949) := by
  have c22368 := (publicBatchWrapper86_copies699 a h).1
  have c22369 := (publicBatchWrapper86_copies699 a h).2.1
  have c22370 := (publicBatchWrapper86_copies699 a h).2.2.1
  have e_350_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row350 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_350_15
  simp only [← c22368, ← c22369, ← c22370] at e_350_15
  have hr := e_350_15
  linear_combination hr

theorem publicBatchWrapper86_f6659 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 350 67) = a (.wire 26 19) * a (.virt 4950) := by
  have c22371 := (publicBatchWrapper86_copies699 a h).2.2.2.1
  have c22372 := (publicBatchWrapper86_copies699 a h).2.2.2.2.1
  have c22373 := (publicBatchWrapper86_copies699 a h).2.2.2.2.2.1
  have e_350_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row350 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_350_16
  simp only [← c22371, ← c22372, ← c22373] at e_350_16
  have hr := e_350_16
  linear_combination hr

theorem publicBatchWrapper86_f6660 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 350 71) = a (.wire 26 19) * a (.virt 4951) := by
  have c22374 := (publicBatchWrapper86_copies699 a h).2.2.2.2.2.2.1
  have c22375 := (publicBatchWrapper86_copies699 a h).2.2.2.2.2.2.2.1
  have c22376 := (publicBatchWrapper86_copies699 a h).2.2.2.2.2.2.2.2.1
  have e_350_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row350 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_350_17
  simp only [← c22374, ← c22375, ← c22376] at e_350_17
  have hr := e_350_17
  linear_combination hr

theorem publicBatchWrapper86_f6661 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 350 75) = a (.wire 26 19) * a (.virt 4952) := by
  have c22377 := (publicBatchWrapper86_copies699 a h).2.2.2.2.2.2.2.2.2.1
  have c22378 := (publicBatchWrapper86_copies699 a h).2.2.2.2.2.2.2.2.2.2.1
  have c22379 := (publicBatchWrapper86_copies699 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_350_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row350 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_350_18
  simp only [← c22377, ← c22378, ← c22379] at e_350_18
  have hr := e_350_18
  linear_combination hr

theorem publicBatchWrapper86_f6662 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 350 79) = a (.wire 26 19) * a (.virt 4953) := by
  have c22380 := (publicBatchWrapper86_copies699 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22381 := (publicBatchWrapper86_copies699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22382 := (publicBatchWrapper86_copies699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_350_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row350 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_350_19
  simp only [← c22380, ← c22381, ← c22382] at e_350_19
  have hr := e_350_19
  linear_combination hr

theorem publicBatchWrapper86_f6663 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 351 3) = a (.wire 26 19) * a (.virt 4954) := by
  have c22383 := (publicBatchWrapper86_copies699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22384 := (publicBatchWrapper86_copies699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22385 := (publicBatchWrapper86_copies699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_351_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row351 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_351_0
  simp only [← c22383, ← c22384, ← c22385] at e_351_0
  have hr := e_351_0
  linear_combination hr

theorem publicBatchWrapper86_f6664 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 351 7) = a (.wire 26 19) * a (.virt 4955) := by
  have c22386 := (publicBatchWrapper86_copies699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22387 := (publicBatchWrapper86_copies699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22388 := (publicBatchWrapper86_copies699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_351_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row351 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_351_1
  simp only [← c22386, ← c22387, ← c22388] at e_351_1
  have hr := e_351_1
  linear_combination hr

theorem publicBatchWrapper86_f6665 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 351 11) = a (.wire 26 19) * a (.virt 4956) := by
  have c22389 := (publicBatchWrapper86_copies699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22390 := (publicBatchWrapper86_copies699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22391 := (publicBatchWrapper86_copies699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_351_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row351 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_351_2
  simp only [← c22389, ← c22390, ← c22391] at e_351_2
  have hr := e_351_2
  linear_combination hr

theorem publicBatchWrapper86_f6666 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 351 15) = a (.wire 26 19) * a (.virt 4957) := by
  have c22392 := (publicBatchWrapper86_copies699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22393 := (publicBatchWrapper86_copies699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22394 := (publicBatchWrapper86_copies699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_351_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row351 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_351_3
  simp only [← c22392, ← c22393, ← c22394] at e_351_3
  have hr := e_351_3
  linear_combination hr

theorem publicBatchWrapper86_f6667 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 351 19) = a (.wire 26 19) * a (.virt 4958) := by
  have c22395 := (publicBatchWrapper86_copies699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22396 := (publicBatchWrapper86_copies699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22397 := (publicBatchWrapper86_copies699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_351_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row351 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_351_4
  simp only [← c22395, ← c22396, ← c22397] at e_351_4
  have hr := e_351_4
  linear_combination hr

theorem publicBatchWrapper86_f6668 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 351 23) = a (.wire 26 19) * a (.virt 4959) := by
  have c22398 := (publicBatchWrapper86_copies699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22399 := (publicBatchWrapper86_copies699 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c22400 := (publicBatchWrapper86_copies700 a h).1
  have e_351_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row351 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_351_5
  simp only [← c22398, ← c22399, ← c22400] at e_351_5
  have hr := e_351_5
  linear_combination hr

theorem publicBatchWrapper86_f6669 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 351 27) = a (.wire 26 19) * a (.virt 4960) := by
  have c22401 := (publicBatchWrapper86_copies700 a h).2.1
  have c22402 := (publicBatchWrapper86_copies700 a h).2.2.1
  have c22403 := (publicBatchWrapper86_copies700 a h).2.2.2.1
  have e_351_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row351 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_351_6
  simp only [← c22401, ← c22402, ← c22403] at e_351_6
  have hr := e_351_6
  linear_combination hr

theorem publicBatchWrapper86_f6670 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 351 31) = a (.wire 26 19) * a (.virt 4961) := by
  have c22404 := (publicBatchWrapper86_copies700 a h).2.2.2.2.1
  have c22405 := (publicBatchWrapper86_copies700 a h).2.2.2.2.2.1
  have c22406 := (publicBatchWrapper86_copies700 a h).2.2.2.2.2.2.1
  have e_351_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row351 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_351_7
  simp only [← c22404, ← c22405, ← c22406] at e_351_7
  have hr := e_351_7
  linear_combination hr

theorem publicBatchWrapper86_f6671 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 351 35) = a (.wire 26 19) * a (.virt 4962) := by
  have c22407 := (publicBatchWrapper86_copies700 a h).2.2.2.2.2.2.2.1
  have c22408 := (publicBatchWrapper86_copies700 a h).2.2.2.2.2.2.2.2.1
  have c22409 := (publicBatchWrapper86_copies700 a h).2.2.2.2.2.2.2.2.2.1
  have e_351_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row351 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_351_8
  simp only [← c22407, ← c22408, ← c22409] at e_351_8
  have hr := e_351_8
  linear_combination hr

theorem publicBatchWrapper86_f6672 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 351 39) = a (.wire 26 19) * a (.virt 4963) := by
  have c22410 := (publicBatchWrapper86_copies700 a h).2.2.2.2.2.2.2.2.2.2.1
  have c22411 := (publicBatchWrapper86_copies700 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c22412 := (publicBatchWrapper86_copies700 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_351_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row351 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_351_9
  simp only [← c22410, ← c22411, ← c22412] at e_351_9
  have hr := e_351_9
  linear_combination hr

theorem publicBatchWrapper86_f6673 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 351 43) = a (.wire 26 19) * a (.virt 4964) := by
  have c22413 := (publicBatchWrapper86_copies700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22414 := (publicBatchWrapper86_copies700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22415 := (publicBatchWrapper86_copies700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_351_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row351 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_351_10
  simp only [← c22413, ← c22414, ← c22415] at e_351_10
  have hr := e_351_10
  linear_combination hr

theorem publicBatchWrapper86_f6674 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 351 47) = a (.wire 26 19) * a (.virt 4965) := by
  have c22416 := (publicBatchWrapper86_copies700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22417 := (publicBatchWrapper86_copies700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22418 := (publicBatchWrapper86_copies700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_351_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row351 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_351_11
  simp only [← c22416, ← c22417, ← c22418] at e_351_11
  have hr := e_351_11
  linear_combination hr

theorem publicBatchWrapper86_f6675 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 351 51) = a (.wire 26 19) * a (.virt 4966) := by
  have c22419 := (publicBatchWrapper86_copies700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22420 := (publicBatchWrapper86_copies700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22421 := (publicBatchWrapper86_copies700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_351_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row351 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_351_12
  simp only [← c22419, ← c22420, ← c22421] at e_351_12
  have hr := e_351_12
  linear_combination hr

theorem publicBatchWrapper86_f6676 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 351 55) = a (.wire 26 19) * a (.virt 4967) := by
  have c22422 := (publicBatchWrapper86_copies700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22423 := (publicBatchWrapper86_copies700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22424 := (publicBatchWrapper86_copies700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_351_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row351 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_351_13
  simp only [← c22422, ← c22423, ← c22424] at e_351_13
  have hr := e_351_13
  linear_combination hr

theorem publicBatchWrapper86_f6677 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 351 59) = a (.wire 26 19) * a (.virt 4968) := by
  have c22425 := (publicBatchWrapper86_copies700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22426 := (publicBatchWrapper86_copies700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22427 := (publicBatchWrapper86_copies700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_351_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row351 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_351_14
  simp only [← c22425, ← c22426, ← c22427] at e_351_14
  have hr := e_351_14
  linear_combination hr

theorem publicBatchWrapper86_f6678 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 351 63) = a (.wire 26 19) * a (.virt 4969) := by
  have c22428 := (publicBatchWrapper86_copies700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22429 := (publicBatchWrapper86_copies700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22430 := (publicBatchWrapper86_copies700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_351_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row351 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_351_15
  simp only [← c22428, ← c22429, ← c22430] at e_351_15
  have hr := e_351_15
  linear_combination hr

theorem publicBatchWrapper86_f6679 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 351 67) = a (.wire 26 55) * a (.virt 5010) := by
  have c22431 := (publicBatchWrapper86_copies700 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c22432 := (publicBatchWrapper86_copies701 a h).1
  have c22433 := (publicBatchWrapper86_copies701 a h).2.1
  have e_351_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row351 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_351_16
  simp only [← c22431, ← c22432, ← c22433] at e_351_16
  have hr := e_351_16
  linear_combination hr

theorem publicBatchWrapper86_f6680 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 351 71) = a (.wire 26 55) * a (.virt 5011) := by
  have c22434 := (publicBatchWrapper86_copies701 a h).2.2.1
  have c22435 := (publicBatchWrapper86_copies701 a h).2.2.2.1
  have c22436 := (publicBatchWrapper86_copies701 a h).2.2.2.2.1
  have e_351_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row351 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_351_17
  simp only [← c22434, ← c22435, ← c22436] at e_351_17
  have hr := e_351_17
  linear_combination hr

theorem publicBatchWrapper86_f6681 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 351 75) = a (.wire 26 55) * a (.virt 5012) := by
  have c22437 := (publicBatchWrapper86_copies701 a h).2.2.2.2.2.1
  have c22438 := (publicBatchWrapper86_copies701 a h).2.2.2.2.2.2.1
  have c22439 := (publicBatchWrapper86_copies701 a h).2.2.2.2.2.2.2.1
  have e_351_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row351 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_351_18
  simp only [← c22437, ← c22438, ← c22439] at e_351_18
  have hr := e_351_18
  linear_combination hr

theorem publicBatchWrapper86_f6682 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 351 79) = a (.wire 26 55) * a (.virt 5013) := by
  have c22440 := (publicBatchWrapper86_copies701 a h).2.2.2.2.2.2.2.2.1
  have c22441 := (publicBatchWrapper86_copies701 a h).2.2.2.2.2.2.2.2.2.1
  have c22442 := (publicBatchWrapper86_copies701 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_351_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row351 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_351_19
  simp only [← c22440, ← c22441, ← c22442] at e_351_19
  have hr := e_351_19
  linear_combination hr

theorem publicBatchWrapper86_f6683 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 352 3) = a (.wire 26 55) * a (.virt 5014) := by
  have c22443 := (publicBatchWrapper86_copies701 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c22444 := (publicBatchWrapper86_copies701 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22445 := (publicBatchWrapper86_copies701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_352_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row352 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_352_0
  simp only [← c22443, ← c22444, ← c22445] at e_352_0
  have hr := e_352_0
  linear_combination hr

theorem publicBatchWrapper86_f6684 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 352 7) = a (.wire 26 55) * a (.virt 5015) := by
  have c22446 := (publicBatchWrapper86_copies701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22447 := (publicBatchWrapper86_copies701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22448 := (publicBatchWrapper86_copies701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_352_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row352 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_352_1
  simp only [← c22446, ← c22447, ← c22448] at e_352_1
  have hr := e_352_1
  linear_combination hr

theorem publicBatchWrapper86_f6685 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 352 11) = a (.wire 26 55) * a (.virt 5016) := by
  have c22449 := (publicBatchWrapper86_copies701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22450 := (publicBatchWrapper86_copies701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22451 := (publicBatchWrapper86_copies701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_352_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row352 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_352_2
  simp only [← c22449, ← c22450, ← c22451] at e_352_2
  have hr := e_352_2
  linear_combination hr

theorem publicBatchWrapper86_f6686 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 352 15) = a (.wire 26 55) * a (.virt 5017) := by
  have c22452 := (publicBatchWrapper86_copies701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22453 := (publicBatchWrapper86_copies701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22454 := (publicBatchWrapper86_copies701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_352_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row352 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_352_3
  simp only [← c22452, ← c22453, ← c22454] at e_352_3
  have hr := e_352_3
  linear_combination hr

theorem publicBatchWrapper86_f6687 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 352 19) = a (.wire 26 55) * a (.virt 5018) := by
  have c22455 := (publicBatchWrapper86_copies701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22456 := (publicBatchWrapper86_copies701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22457 := (publicBatchWrapper86_copies701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_352_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row352 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_352_4
  simp only [← c22455, ← c22456, ← c22457] at e_352_4
  have hr := e_352_4
  linear_combination hr

theorem publicBatchWrapper86_f6688 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 352 23) = a (.wire 26 55) * a (.virt 5019) := by
  have c22458 := (publicBatchWrapper86_copies701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22459 := (publicBatchWrapper86_copies701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22460 := (publicBatchWrapper86_copies701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_352_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row352 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_352_5
  simp only [← c22458, ← c22459, ← c22460] at e_352_5
  have hr := e_352_5
  linear_combination hr

theorem publicBatchWrapper86_f6689 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 352 27) = a (.wire 26 55) * a (.virt 5020) := by
  have c22461 := (publicBatchWrapper86_copies701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22462 := (publicBatchWrapper86_copies701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22463 := (publicBatchWrapper86_copies701 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_352_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row352 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_352_6
  simp only [← c22461, ← c22462, ← c22463] at e_352_6
  have hr := e_352_6
  linear_combination hr

theorem publicBatchWrapper86_f6690 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 352 31) = a (.wire 26 55) * a (.virt 5021) := by
  have c22464 := (publicBatchWrapper86_copies702 a h).1
  have c22465 := (publicBatchWrapper86_copies702 a h).2.1
  have c22466 := (publicBatchWrapper86_copies702 a h).2.2.1
  have e_352_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row352 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_352_7
  simp only [← c22464, ← c22465, ← c22466] at e_352_7
  have hr := e_352_7
  linear_combination hr

theorem publicBatchWrapper86_f6691 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 352 35) = a (.wire 26 55) * a (.virt 5022) := by
  have c22467 := (publicBatchWrapper86_copies702 a h).2.2.2.1
  have c22468 := (publicBatchWrapper86_copies702 a h).2.2.2.2.1
  have c22469 := (publicBatchWrapper86_copies702 a h).2.2.2.2.2.1
  have e_352_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row352 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_352_8
  simp only [← c22467, ← c22468, ← c22469] at e_352_8
  have hr := e_352_8
  linear_combination hr

theorem publicBatchWrapper86_f6692 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 352 39) = a (.wire 26 55) * a (.virt 5023) := by
  have c22470 := (publicBatchWrapper86_copies702 a h).2.2.2.2.2.2.1
  have c22471 := (publicBatchWrapper86_copies702 a h).2.2.2.2.2.2.2.1
  have c22472 := (publicBatchWrapper86_copies702 a h).2.2.2.2.2.2.2.2.1
  have e_352_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row352 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_352_9
  simp only [← c22470, ← c22471, ← c22472] at e_352_9
  have hr := e_352_9
  linear_combination hr

theorem publicBatchWrapper86_f6693 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 352 43) = a (.wire 26 55) * a (.virt 5024) := by
  have c22473 := (publicBatchWrapper86_copies702 a h).2.2.2.2.2.2.2.2.2.1
  have c22474 := (publicBatchWrapper86_copies702 a h).2.2.2.2.2.2.2.2.2.2.1
  have c22475 := (publicBatchWrapper86_copies702 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_352_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row352 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_352_10
  simp only [← c22473, ← c22474, ← c22475] at e_352_10
  have hr := e_352_10
  linear_combination hr

theorem publicBatchWrapper86_f6694 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 352 47) = a (.wire 26 55) * a (.virt 5025) := by
  have c22476 := (publicBatchWrapper86_copies702 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22477 := (publicBatchWrapper86_copies702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22478 := (publicBatchWrapper86_copies702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_352_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row352 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_352_11
  simp only [← c22476, ← c22477, ← c22478] at e_352_11
  have hr := e_352_11
  linear_combination hr

theorem publicBatchWrapper86_f6695 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 352 51) = a (.wire 26 55) * a (.virt 5026) := by
  have c22479 := (publicBatchWrapper86_copies702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22480 := (publicBatchWrapper86_copies702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22481 := (publicBatchWrapper86_copies702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_352_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row352 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_352_12
  simp only [← c22479, ← c22480, ← c22481] at e_352_12
  have hr := e_352_12
  linear_combination hr

theorem publicBatchWrapper86_f6696 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 352 55) = a (.wire 26 55) * a (.virt 5027) := by
  have c22482 := (publicBatchWrapper86_copies702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22483 := (publicBatchWrapper86_copies702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22484 := (publicBatchWrapper86_copies702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_352_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row352 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_352_13
  simp only [← c22482, ← c22483, ← c22484] at e_352_13
  have hr := e_352_13
  linear_combination hr

theorem publicBatchWrapper86_f6697 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 352 59) = a (.wire 26 55) * a (.virt 5028) := by
  have c22485 := (publicBatchWrapper86_copies702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22486 := (publicBatchWrapper86_copies702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22487 := (publicBatchWrapper86_copies702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_352_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row352 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_352_14
  simp only [← c22485, ← c22486, ← c22487] at e_352_14
  have hr := e_352_14
  linear_combination hr

theorem publicBatchWrapper86_f6698 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 352 63) = a (.wire 26 55) * a (.virt 5029) := by
  have c22488 := (publicBatchWrapper86_copies702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22489 := (publicBatchWrapper86_copies702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22490 := (publicBatchWrapper86_copies702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_352_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row352 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_352_15
  simp only [← c22488, ← c22489, ← c22490] at e_352_15
  have hr := e_352_15
  linear_combination hr

theorem publicBatchWrapper86_f6699 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 352 67) = a (.wire 26 55) * a (.virt 5030) := by
  have c22491 := (publicBatchWrapper86_copies702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22492 := (publicBatchWrapper86_copies702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22493 := (publicBatchWrapper86_copies702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_352_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row352 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_352_16
  simp only [← c22491, ← c22492, ← c22493] at e_352_16
  have hr := e_352_16
  linear_combination hr

theorem publicBatchWrapper86_f6700 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 352 71) = a (.wire 26 55) * a (.virt 5031) := by
  have c22494 := (publicBatchWrapper86_copies702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22495 := (publicBatchWrapper86_copies702 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c22496 := (publicBatchWrapper86_copies703 a h).1
  have e_352_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row352 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_352_17
  simp only [← c22494, ← c22495, ← c22496] at e_352_17
  have hr := e_352_17
  linear_combination hr

theorem publicBatchWrapper86_f6701 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 352 75) = a (.wire 26 55) * a (.virt 5032) := by
  have c22497 := (publicBatchWrapper86_copies703 a h).2.1
  have c22498 := (publicBatchWrapper86_copies703 a h).2.2.1
  have c22499 := (publicBatchWrapper86_copies703 a h).2.2.2.1
  have e_352_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row352 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_352_18
  simp only [← c22497, ← c22498, ← c22499] at e_352_18
  have hr := e_352_18
  linear_combination hr

theorem publicBatchWrapper86_f6702 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 352 79) = a (.wire 26 55) * a (.virt 5033) := by
  have c22500 := (publicBatchWrapper86_copies703 a h).2.2.2.2.1
  have c22501 := (publicBatchWrapper86_copies703 a h).2.2.2.2.2.1
  have c22502 := (publicBatchWrapper86_copies703 a h).2.2.2.2.2.2.1
  have e_352_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row352 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_352_19
  simp only [← c22500, ← c22501, ← c22502] at e_352_19
  have hr := e_352_19
  linear_combination hr

theorem publicBatchWrapper86_f6703 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 353 3) = a (.wire 26 55) * a (.virt 5034) := by
  have c22503 := (publicBatchWrapper86_copies703 a h).2.2.2.2.2.2.2.1
  have c22504 := (publicBatchWrapper86_copies703 a h).2.2.2.2.2.2.2.2.1
  have c22505 := (publicBatchWrapper86_copies703 a h).2.2.2.2.2.2.2.2.2.1
  have e_353_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row353 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_353_0
  simp only [← c22503, ← c22504, ← c22505] at e_353_0
  have hr := e_353_0
  linear_combination hr

theorem publicBatchWrapper86_f6704 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 353 7) = a (.wire 26 55) * a (.virt 5035) := by
  have c22506 := (publicBatchWrapper86_copies703 a h).2.2.2.2.2.2.2.2.2.2.1
  have c22507 := (publicBatchWrapper86_copies703 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c22508 := (publicBatchWrapper86_copies703 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_353_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row353 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_353_1
  simp only [← c22506, ← c22507, ← c22508] at e_353_1
  have hr := e_353_1
  linear_combination hr

theorem publicBatchWrapper86_f6705 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 353 11) = a (.wire 26 55) * a (.virt 5036) := by
  have c22509 := (publicBatchWrapper86_copies703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22510 := (publicBatchWrapper86_copies703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22511 := (publicBatchWrapper86_copies703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_353_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row353 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_353_2
  simp only [← c22509, ← c22510, ← c22511] at e_353_2
  have hr := e_353_2
  linear_combination hr

theorem publicBatchWrapper86_f6706 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 353 15) = a (.wire 26 55) * a (.virt 5037) := by
  have c22512 := (publicBatchWrapper86_copies703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22513 := (publicBatchWrapper86_copies703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22514 := (publicBatchWrapper86_copies703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_353_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row353 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_353_3
  simp only [← c22512, ← c22513, ← c22514] at e_353_3
  have hr := e_353_3
  linear_combination hr

theorem publicBatchWrapper86_f6707 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 353 19) = a (.wire 26 55) * a (.virt 5038) := by
  have c22515 := (publicBatchWrapper86_copies703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22516 := (publicBatchWrapper86_copies703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22517 := (publicBatchWrapper86_copies703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_353_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row353 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_353_4
  simp only [← c22515, ← c22516, ← c22517] at e_353_4
  have hr := e_353_4
  linear_combination hr

theorem publicBatchWrapper86_f6708 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 353 23) = a (.wire 26 55) * a (.virt 5039) := by
  have c22518 := (publicBatchWrapper86_copies703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22519 := (publicBatchWrapper86_copies703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22520 := (publicBatchWrapper86_copies703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_353_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row353 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_353_5
  simp only [← c22518, ← c22519, ← c22520] at e_353_5
  have hr := e_353_5
  linear_combination hr

theorem publicBatchWrapper86_f6709 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 353 27) = a (.wire 26 55) * a (.virt 5040) := by
  have c22521 := (publicBatchWrapper86_copies703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22522 := (publicBatchWrapper86_copies703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22523 := (publicBatchWrapper86_copies703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_353_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row353 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_353_6
  simp only [← c22521, ← c22522, ← c22523] at e_353_6
  have hr := e_353_6
  linear_combination hr

theorem publicBatchWrapper86_f6710 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 353 31) = a (.wire 26 55) * a (.virt 5041) := by
  have c22524 := (publicBatchWrapper86_copies703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22525 := (publicBatchWrapper86_copies703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c22526 := (publicBatchWrapper86_copies703 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_353_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row353 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_353_7
  simp only [← c22524, ← c22525, ← c22526] at e_353_7
  have hr := e_353_7
  linear_combination hr

end Plonky2Spec.Generated
